"""Secondary analyses on the MIMIC-IV test set.

  realtime   : restrict each landmark to patients whose real-time onset (latest of SOFA >= 2, antibiotic and culture
               times) had occurred by t0 + L, i.e. sepsis would have been recognisable at prediction time
  outcome7d  : discrimination for death within 7 days of the landmark (same predictions)
  parity     : paired AUROC difference GNN - LightGBM-summary under an asymmetric comparison
               (LightGBM sees only [t0, L]) versus information parity (both see [t0 - 24 h, L])
Output: results/tables/secondary/{realtime,outcome7d,parity}.csv
"""
import argparse
import glob
import sys
from pathlib import Path

import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hgnn.metrics import bootstrap_ci, paired_bootstrap_diff  # noqa: E402

RUNS = ROOT / "results/runs"


def load(run):
    """A run name or a glob of seed runs (ensembled on the logit scale)."""
    files = sorted(glob.glob(str(RUNS / run / "pred_test.parquet")))
    dfs = [pd.read_parquet(f) for f in files]
    base = dfs[0][["stay_id", "landmark", "y"]].copy()
    lg = 0
    for d in dfs:
        lg = lg + logit(base[["stay_id", "landmark"]].merge(d, on=["stay_id", "landmark"])["prob"].clip(1e-6, 1 - 1e-6)
                        .values)
    base["prob"] = expit(lg / len(dfs))
    return base


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--models", nargs="+", default=["gnn=gnn_main_s0", "lgbm_plus=lgbm_plus_s0", "grud=grud_s0",
                                                   "strats=strats_s0", "sofa=sofa"])
    a.add_argument("--gnn", default="gnn_main_s0")
    a.add_argument("--n_boot", type=int, default=1000)
    a.add_argument("--out", default="results/tables/secondary")
    a.add_argument("--parity_asym", default="lgbm_summary_postonset_s0",
                   help="LightGBM-summary run restricted to data after onset (unequal input windows)")
    a.add_argument("--parity_same", default="lgbm_summary_s0", help="LightGBM-summary run with the shared window")
    args = a.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    pts = pd.read_parquet(ROOT / "data/processed/mimic/patients.parquet")
    rt, o7 = [], []
    for spec in args.models:
        name, run = spec.split("=")
        if not glob.glob(str(RUNS / run / "pred_test.parquet")):
            continue
        d = load(run).merge(pts, on=["stay_id"], suffixes=("", "_p"))
        for L, g in d.groupby("landmark"):
            s = g[g["realtime_onset_h"] <= L]
            lo, hi = bootstrap_ci(s["y"], s["prob"], roc_auc_score, args.n_boot)
            rt.append({"model": name, "landmark": L, "n": len(s), "frac_of_eligible": len(s) / len(g),
                       "auroc": roc_auc_score(s["y"], s["prob"]), "lo": lo, "hi": hi})
            y7 = g[f"y7d_{L}"]
            lo, hi = bootstrap_ci(y7, g["prob"], roc_auc_score, args.n_boot)
            o7.append({"model": name, "landmark": L, "n": len(g), "deaths_7d": int(y7.sum()),
                       "auroc_7d": roc_auc_score(y7, g["prob"]), "lo": lo, "hi": hi,
                       "auprc_7d": average_precision_score(y7, g["prob"])})
    pd.DataFrame(rt).to_csv(out / "realtime.csv", index=False)
    pd.DataFrame(o7).to_csv(out / "outcome7d.csv", index=False)

    par = []
    g = load(args.gnn)
    for proto, run in [("asymmetric comparison", args.parity_asym), ("information parity", args.parity_same)]:
        if not glob.glob(str(RUNS / run / "pred_test.parquet")):
            continue
        j = g.merge(load(run)[["stay_id", "landmark", "prob"]], on=["stay_id", "landmark"], suffixes=("_g", "_l"))
        for L, h in j.groupby("landmark"):
            pt, lo, hi, p = paired_bootstrap_diff(h["y"].values, h["prob_g"].values, h["prob_l"].values,
                                                  roc_auc_score, n_boot=args.n_boot * 2)
            par.append({"protocol": proto, "landmark": L, "n": len(h),
                        "auroc_gnn": roc_auc_score(h["y"], h["prob_g"]),
                        "auroc_lgbm": roc_auc_score(h["y"], h["prob_l"]),
                        "diff": pt, "lo": lo, "hi": hi, "p": p})
    pd.DataFrame(par).to_csv(out / "parity.csv", index=False)
    pd.set_option("display.width", 200)
    for f in ["parity", "realtime", "outcome7d"]:
        print(f"== {f}")
        print(pd.read_csv(out / f"{f}.csv").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
