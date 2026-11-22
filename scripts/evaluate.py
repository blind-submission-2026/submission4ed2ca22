"""Aggregate run predictions into landmark tables.

For each model (a run, or a group of seed runs averaged as an ensemble) and landmark:
  AUROC / AUPRC with 95% bootstrap CI, Brier, calibration intercept and slope (raw, and after logistic
  recalibration fitted on the validation predictions), and paired bootstrap differences vs a reference model.
Seed-level spread (mean +- SD of AUROC across seeds) is reported alongside the ensemble.

  python scripts/evaluate.py --models gnn=gnn_main_s* lgbm_plus=lgbm_plus_s0 --ref gnn --out results/tables/main
"""
import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hgnn.metrics import bootstrap_ci, paired_bootstrap_diff, point_metrics  # noqa: E402


def load_group(pattern, split, subdir="runs"):
    runs = sorted(glob.glob(str(ROOT / "results" / subdir / pattern)))
    if not runs:
        raise FileNotFoundError(pattern)
    dfs = [pd.read_parquet(Path(r) / f"pred_{split}.parquet") for r in runs]
    key = ["stay_id", "landmark"]
    base = dfs[0][key + ["y"]].copy()
    for k, d in enumerate(dfs):
        base = base.merge(d[key + ["prob"]].rename(columns={"prob": f"p{k}"}), on=key)
    pcols = [c for c in base.columns if c.startswith("p") and c[1:].isdigit()]
    # ensemble on the logit scale
    base["prob"] = 1 / (1 + np.exp(-logit(np.clip(base[pcols].values, 1e-6, 1 - 1e-6)).mean(1)))
    return base, pcols


def recalibrate(val, test):
    out = test.copy()
    for L, g in val.groupby("landmark"):
        lr = LogisticRegression(C=1e9).fit(logit(np.clip(g["prob"].values, 1e-6, 1 - 1e-6)).reshape(-1, 1), g["y"])
        m = out["landmark"] == L
        out.loc[m, "prob_cal"] = lr.predict_proba(logit(np.clip(out.loc[m, "prob"].values, 1e-6, 1 - 1e-6))
                                                  .reshape(-1, 1))[:, 1]
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--models", nargs="+", required=True, help="name=glob pattern under results/runs")
    a.add_argument("--ref", default=None)
    a.add_argument("--out", required=True)
    a.add_argument("--n_boot", type=int, default=1000)
    a.add_argument("--subdir", default="runs")
    args = a.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    preds, rows, seeds = {}, [], []
    for spec in args.models:
        name, pat = spec.split("=", 1)
        te, pcols = load_group(pat, "test", args.subdir)
        va, _ = load_group(pat, "val", args.subdir)
        te = recalibrate(va, te)
        preds[name] = te
        for L, g in te.groupby("landmark"):
            m = point_metrics(g["y"], g["prob"])
            mc = point_metrics(g["y"], g["prob_cal"])
            lo, hi = bootstrap_ci(g["y"], g["prob"], roc_auc_score, args.n_boot)
            plo, phi = bootstrap_ci(g["y"], g["prob"], average_precision_score, args.n_boot)
            rows.append({"model": name, "landmark": L, "n": m["n"], "deaths": m["events"],
                         "auroc": m["auroc"], "auroc_lo": lo, "auroc_hi": hi,
                         "auprc": m["auprc"], "auprc_lo": plo, "auprc_hi": phi,
                         "brier_raw": m["brier"], "cal_int_raw": m["cal_intercept"], "cal_slope_raw": m["cal_slope"],
                         "brier_cal": mc["brier"], "cal_int_cal": mc["cal_intercept"], "cal_slope_cal": mc["cal_slope"],
                         "n_seeds": len(pcols)})
            if len(pcols) > 1:
                aucs = [roc_auc_score(g["y"], g[c]) for c in pcols]
                seeds.append({"model": name, "landmark": L, "auroc_seed_mean": np.mean(aucs),
                              "auroc_seed_sd": np.std(aucs, ddof=1)})
    res = pd.DataFrame(rows)
    res.to_csv(out / "metrics.csv", index=False)
    if seeds:
        pd.DataFrame(seeds).to_csv(out / "seed_spread.csv", index=False)
    if args.ref:
        diffs = []
        ref = preds[args.ref]
        for name, d in preds.items():
            if name == args.ref:
                continue
            j = ref.merge(d[["stay_id", "landmark", "prob"]], on=["stay_id", "landmark"], suffixes=("_ref", ""))
            for L, g in j.groupby("landmark"):
                for metric, fn in [("auroc", roc_auc_score), ("auprc", average_precision_score)]:
                    pt, lo, hi, pv = paired_bootstrap_diff(g["y"].values, g["prob_ref"].values, g["prob"].values,
                                                           fn, n_boot=args.n_boot * 2)
                    diffs.append({"ref": args.ref, "vs": name, "landmark": L, "metric": metric, "n": len(g),
                                  "diff": pt, "lo": lo, "hi": hi, "p": pv})
        pd.DataFrame(diffs).to_csv(out / "paired_diff.csv", index=False)
    pd.set_option("display.width", 200)
    print(res[["model", "landmark", "n", "deaths", "auroc", "auroc_lo", "auroc_hi", "auprc", "brier_raw",
               "brier_cal", "cal_slope_raw"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
