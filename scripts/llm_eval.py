"""Compare the StartLux-Decision baseline with LightGBM-plus and ObsGNN on the same sampled patients.

Inputs: results/llm/prompts.jsonl (sample, outcome), results/llm/pred_<tag>.jsonl (P(yes) from llm_run.py), and the
three-seed ensembles of LightGBM-plus and ObsGNN (MIMIC-IV test: *_v5 internal models; eICU-CRD held-out hospitals and
NWICU: transport-schema models, zero-shot).
For each setting and landmark: AUROC with bootstrap 95% CI, AUPRC, Brier score, calibration intercept and slope,
ratio of observed to expected deaths, and the paired AUROC difference of each model minus StartLux.
Output: results/tables/llm/<tag>_metrics.csv, results/tables/llm/<tag>_paired.csv

  python scripts/llm_eval.py --tags startlux2b startlux27b
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hgnn.metrics import bootstrap_ci, paired_bootstrap_diff, point_metrics  # noqa: E402

PATTERNS = {"MIMIC-IV test": ("{m}_v5_s?", "pred_test.parquet"),
            "eICU-CRD held-out hospitals": ("tr_{m}_v5_s?", "pred_ext.parquet"),
            "NWICU": ("nw_{m}_v5_s?", "pred_ext.parquet")}
NAMES = {"lgbm_plus": "LightGBM-plus", "gnn": "ObsGNN"}


def ensemble(pattern, fname):
    ds = [pd.read_parquet(f) for f in sorted(glob.glob(str(ROOT / "results/runs" / pattern / fname)))]
    d = ds[0][["stay_id", "landmark"]].copy()
    d["prob"] = expit(np.mean([logit(x["prob"].clip(1e-6, 1 - 1e-6)).values for x in ds], axis=0))
    return d


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--tags", nargs="+", required=True)
    a.add_argument("--n_boot", type=int, default=1000)
    args = a.parse_args()
    out = ROOT / "results/tables/llm"
    out.mkdir(parents=True, exist_ok=True)
    prompts = pd.DataFrame([json.loads(l) for l in open(ROOT / "results/llm/prompts.jsonl")])[
        ["id", "setting", "stay_id", "landmark", "y"]]
    for tag in args.tags:
        llm = pd.DataFrame([json.loads(l) for l in open(ROOT / f"results/llm/pred_{tag}.jsonl")])
        d = prompts.merge(llm[["id", "p_yes"]], on="id")
        rows, paired = [], []
        for setting, (pat, fname) in PATTERNS.items():
            s = d[d["setting"] == setting]
            for m in NAMES:
                s = s.merge(ensemble(pat.format(m=m), fname).rename(columns={"prob": m}),
                            on=["stay_id", "landmark"], how="left")
            for L, g in s.groupby("landmark"):
                g = g.dropna()
                for col, lab in [("p_yes", f"StartLux ({tag})"), ("lgbm_plus", NAMES["lgbm_plus"]),
                                 ("gnn", NAMES["gnn"])]:
                    pm = point_metrics(g["y"], g[col].clip(1e-6, 1 - 1e-6))
                    lo, hi = bootstrap_ci(g["y"], g[col], roc_auc_score, args.n_boot)
                    rows.append({"setting": setting, "landmark": L, "model": lab, **pm, "auroc_lo": lo, "auroc_hi": hi,
                                 "oe_ratio": g["y"].mean() / g[col].mean()})
                    if col != "p_yes":
                        df, dlo, dhi, p = paired_bootstrap_diff(g["y"].values, g[col].values, g["p_yes"].values,
                                                                roc_auc_score, n_boot=args.n_boot)
                        paired.append({"setting": setting, "landmark": L, "model": lab, "vs": f"StartLux ({tag})",
                                       "n": len(g), "diff": df, "lo": dlo, "hi": dhi, "p": p})
        r, pr = pd.DataFrame(rows), pd.DataFrame(paired)
        r.to_csv(out / f"{tag}_metrics.csv", index=False)
        pr.to_csv(out / f"{tag}_paired.csv", index=False)
        pd.set_option("display.width", 200)
        print(f"== {tag}: AUROC (n per cell = {r['n'].min()} to {r['n'].max()})")
        print(r.pivot_table(index=["setting", "model"], columns="landmark", values="auroc").round(3))
        print(r[r["model"].str.startswith("StartLux")].pivot_table(index="setting", columns="landmark",
                                                                   values=["cal_slope", "oe_ratio"]).round(2))


if __name__ == "__main__":
    main()
