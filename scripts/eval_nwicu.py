"""Zero-shot transport to NWICU (third health system; modified Sepsis-3; no NWICU data used for training or tuning).

For each model family the three MIMIC-trained transport-schema seeds are ensembled on the logit scale.
Reports AUROC/AUPRC with patient bootstrap CIs, raw calibration, seed spread, and paired ΔAUROC vs LightGBM-plus.
Outputs: results/tables/nwicu/{metrics,paired,seed_spread}.csv
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hgnn.metrics import bootstrap_ci, paired_bootstrap_diff, point_metrics  # noqa: E402

MODELS = {"lgbm_plus": "nw_lgbm_plus_s?", "gnn": "nw_gnn_s?", "grud": "nw_grud_s?", "strats": "nw_strats_s?"}


def load(pattern):
    files = sorted(glob.glob(str(ROOT / "results/runs" / pattern / "pred_ext.parquet")))
    dfs = [pd.read_parquet(f) for f in files]
    key = ["stay_id", "landmark"]
    base = dfs[0][key + ["y"]].copy()
    for k, d in enumerate(dfs):
        base = base.merge(d[key + ["prob"]].rename(columns={"prob": f"p{k}"}), on=key)
    cols = [f"p{k}" for k in range(len(dfs))]
    base["prob"] = expit(logit(base[cols].clip(1e-6, 1 - 1e-6)).mean(axis=1))
    return base, cols


def main(n_boot=1000, suffix="", extra=None, out="results/tables/nwicu"):
    """suffix '' uses nw_<model>_s?; suffix '_tuned' uses nw_<model>_tuned_s?. extra: {name: run pattern} added
    models, each compared with LightGBM-plus, STraTS, GRU-D and the graph model."""
    global MODELS
    MODELS = {k: v.replace("_s?", f"{suffix}_s?") for k, v in MODELS.items()}
    MODELS.update(extra or {})
    out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    preds, rows, spread = {}, [], []
    for name, pat in MODELS.items():
        d, cols = load(pat)
        preds[name] = d
        for L, g in d.groupby("landmark"):
            m = point_metrics(g["y"], g["prob"])
            lo, hi = bootstrap_ci(g["y"], g["prob"], roc_auc_score, n_boot)
            rows.append({"model": name, "landmark": L, **m, "auroc_lo": lo, "auroc_hi": hi})
            aucs = [roc_auc_score(g["y"], g[c]) for c in cols]
            spread.append({"model": name, "landmark": L, "seed_mean": np.mean(aucs), "seed_sd": np.std(aucs, ddof=1),
                           "n_seeds": len(cols)})
    paired = []
    pairs = [(m, "lgbm_plus") for m in preds if m != "lgbm_plus"] + [("gnn", "strats"), ("gnn", "grud")]
    pairs += [(m, r) for m in (extra or {}) for r in ("strats", "grud", "gnn")]
    for name, refname in pairs:
        j = preds[name].merge(preds[refname][["stay_id", "landmark", "prob"]], on=["stay_id", "landmark"],
                              suffixes=("", "_ref"))
        for L, g in j.groupby("landmark"):
            pt, lo, hi, p = paired_bootstrap_diff(g["y"].values, g["prob"].values, g["prob_ref"].values,
                                                  roc_auc_score, n_boot=2 * n_boot)
            paired.append({"model": name, "vs": refname, "landmark": L, "diff": pt, "lo": lo, "hi": hi, "p": p})
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(paired).to_csv(out / "paired.csv", index=False)
    pd.DataFrame(spread).to_csv(out / "seed_spread.csv", index=False)
    pd.set_option("display.width", 200)
    r = pd.DataFrame(rows)
    print(r.pivot(index="model", columns="landmark", values="auroc").round(3))
    print(r.pivot(index="model", columns="landmark", values="cal_slope").round(2))
    print(pd.DataFrame(paired).round(3).to_string(index=False))


if __name__ == "__main__":
    import argparse
    a = argparse.ArgumentParser()
    a.add_argument("suffix", nargs="?", default="")
    a.add_argument("--extra", nargs="*", default=[], help="name=run pattern, e.g. gnn_s1=nw_s1_s?")
    a.add_argument("--out", default="results/tables/nwicu")
    args = a.parse_args()
    main(suffix=args.suffix, extra=dict(x.split("=", 1) for x in args.extra), out=args.out)
