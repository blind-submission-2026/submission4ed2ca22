"""Ablation table and figure for the state-node graph model (MIMIC-IV test).

For each ablation run, paired bootstrap ΔAUROC vs the full model (same seed, gnn_main_s0) at each landmark and for
the mean over landmarks. The full model's seed-to-seed SD (gnn_main_s*) is shown as a reference band.
Outputs: results/tables/ablation.csv, figures/fig_ablation.*
"""
import glob
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hgnn.plotstyle import GRID, INK2, SLOTS, save, setup  # noqa: E402

RUNS = ROOT / "results/runs"
ABLATIONS = [
    ("abl_init_berttrain_s0", "Concept init: Bio-ClinicalBERT, trainable"),
    ("abl_init_random_s0", "Concept init: random, frozen"),
    ("abl_init_learned_s0", "Concept init: learned embedding"),
    ("abl_init_zero_s0", "Concept init: zero (no variable identity)"),
    ("abl_edge_value_s0", "Edge attributes: value only"),
    ("abl_edge_none_s0", "Edge attributes: none"),
    ("abl_nohist_s0", "No history edges"),
    ("abl_gat_s0", "GATv2 instead of graph transformer"),
    ("abl_sage_s0", "GraphSAGE (cannot use edge attributes)"),
    ("abl_layers1_s0", "1 layer"),
    ("abl_layers3_s0", "3 layers"),
    ("gnn_ext_s0", "Extended edge attributes + whole-window look-back"),
]


def mean_auc(df):
    return np.mean([roc_auc_score(g["y"], g["p"]) for _, g in df.groupby("landmark")])


def paired(ref, alt, n_boot=1000, seed=0):
    j = ref.merge(alt, on=["stay_id", "landmark", "y"], suffixes=("_r", "_a"))
    rng = np.random.default_rng(seed)
    pats = j["stay_id"].unique()
    idx = {s: np.flatnonzero(j["stay_id"].values == s) for s in pats}
    out = {}
    for L in [3, 24, "mean"]:
        g = j if L == "mean" else j[j["landmark"] == L]
        f = lambda d, c: (mean_auc(d.rename(columns={c: "p"})) if L == "mean"  # noqa: E731
                          else roc_auc_score(d["y"], d[c]))
        pt = f(g, "prob_a") - f(g, "prob_r")
        bs = []
        gp = g["stay_id"].unique()
        gi = {s: np.flatnonzero(g["stay_id"].values == s) for s in gp}
        for _ in range(n_boot):
            rows = np.concatenate([gi[s] for s in rng.choice(gp, len(gp))])
            d = g.iloc[rows]
            bs.append(f(d, "prob_a") - f(d, "prob_r"))
        out[L] = (pt, *np.percentile(bs, [2.5, 97.5]))
    return out


def main():
    setup()
    ref = pd.read_parquet(RUNS / "gnn_main_s0/pred_test.parquet")
    seeds = [pd.read_parquet(f) for f in sorted(glob.glob(str(RUNS / "gnn_main_s*/pred_test.parquet")))]
    seed_means = [mean_auc(s.rename(columns={"prob": "p"})) for s in seeds]
    sd = np.std(seed_means, ddof=1) if len(seed_means) > 1 else np.nan
    rows = []
    for run, label in ABLATIONS:
        f = RUNS / run / "pred_test.parquet"
        if not f.exists():
            continue
        r = paired(ref, pd.read_parquet(f), n_boot=300)
        rec = {"run": run, "ablation": label}
        for k, (pt, lo, hi) in r.items():
            rec[f"d{k}"], rec[f"d{k}_lo"], rec[f"d{k}_hi"] = pt, lo, hi
        rows.append(rec)
    t = pd.DataFrame(rows)
    t["full_model_seed_sd_meanAUROC"] = sd
    t["full_model_seed_meanAUROC"] = np.mean(seed_means)
    t.to_csv(ROOT / "results/tables/ablation.csv", index=False)
    print(t.round(4).to_string(index=False))

    fig, ax = plt.subplots(figsize=(6.6, 0.32 * len(t) + 1.1))
    y = np.arange(len(t))[::-1]
    if not np.isnan(sd):
        ax.axvspan(-2 * sd, 2 * sd, color=GRID, zorder=0, label="±2 SD across seeds (full model)")
    ax.axvline(0, color=INK2, lw=1)
    for k, (L, c, mk, off) in enumerate([("mean", SLOTS[0], "o", 0.12), (3, SLOTS[1], "s", -0.12)]):
        pt, lo, hi = t[f"d{L}"], t[f"d{L}_lo"], t[f"d{L}_hi"]
        lab = "Mean over landmarks" if L == "mean" else "3 h landmark"
        ax.errorbar(pt, y + off, xerr=[pt - lo, hi - pt], fmt=mk, color=c, mec="white", ms=6, elinewidth=1.2,
                    label=lab)
    ax.set_yticks(y)
    ax.set_yticklabels(t["ablation"], fontsize=8)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Difference in AUROC from the full state-node model (paired bootstrap 95% CI)")
    ax.legend(fontsize=7.5, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3)
    fig.tight_layout()
    save(fig, ROOT / "figures/fig_ablation")


if __name__ == "__main__":
    main()
