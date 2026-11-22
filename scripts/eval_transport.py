"""Cross-database transport evaluation in eICU-CRD held-out hospitals.

Strategies per model family (all evaluated on the same held-out-hospital patients and landmarks):
  zero_shot      MIMIC-trained model applied unchanged             (tr_<model>  pred_ext)
  recalibrated   zero-shot logits recalibrated per landmark on the adaptation hospitals
  fine_tuned     MIMIC model fine-tuned on adaptation hospitals      (ad_ft_<model> pred_test)
  scratch        trained only on adaptation hospitals                (ad_scratch_<model> pred_test)
plus the internal MIMIC-IV test performance of the transport-schema model (tr_<model> pred_test).
Outputs: results/tables/transport/{pooled,meta}.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hgnn.meta import auc_var_hanley, cluster_bootstrap_ci, cluster_paired_diff, random_effects  # noqa: E402
from hgnn.metrics import point_metrics  # noqa: E402

RUNS = ROOT / "results/runs"


def lg(p):
    return logit(np.clip(p, 1e-6, 1 - 1e-6)).reshape(-1, 1)


def strategies(model, pts):
    out = {}
    tr = RUNS / f"tr_{model}"
    if (tr / "pred_ext.parquet").exists():
        ext = pd.read_parquet(tr / "pred_ext.parquet").merge(pts, on="stay_id")
        out["zero_shot"] = ext[ext["split"] == "test"]
        adapt = ext[ext["split"] != "test"]
        rec = []
        for L, g in out["zero_shot"].groupby("landmark"):
            a = adapt[adapt["landmark"] == L]
            lr = LogisticRegression(C=1e9).fit(lg(a["prob"].values), a["y"])
            rec.append(g.assign(prob=lr.predict_proba(lg(g["prob"].values))[:, 1]))
        out["recalibrated"] = pd.concat(rec)
        out["internal_mimic"] = pd.read_parquet(tr / "pred_test.parquet").assign(hospitalid=-1)
    for key, run in [("fine_tuned", f"ad_ft_{model}"), ("scratch", f"ad_scratch_{model}")]:
        f = RUNS / run / "pred_test.parquet"
        if f.exists():
            out[key] = pd.read_parquet(f).merge(pts[["stay_id", "hospitalid"]], on="stay_id")
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--models", nargs="+", default=["gnn_s0", "lgbm_plus_s0", "grud_s0", "strats_s0"])
    a.add_argument("--n_boot", type=int, default=500)
    a.add_argument("--min_n", type=int, default=50)
    a.add_argument("--min_events", type=int, default=5)
    a.add_argument("--skip_paired", action="store_true")
    a.add_argument("--out", default="results/tables/transport")
    args = a.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    pts = pd.read_parquet(ROOT / "data/processed/eicu/patients.parquet")[["stay_id", "hospitalid", "split"]]
    pooled, meta, frames, hosp_rows = [], [], {}, []
    for model in args.models:
        for strat, df in strategies(model, pts).items():
            frames[(model, strat)] = df
            for L, g in df.groupby("landmark"):
                m = point_metrics(g["y"], g["prob"])
                if strat == "internal_mimic":
                    lo = hi = np.nan
                else:
                    lo, hi = cluster_bootstrap_ci(g["y"], g["prob"], g["hospitalid"], roc_auc_score, args.n_boot)
                pooled.append({"model": model, "strategy": strat, "landmark": L, **m, "auroc_lo": lo,
                               "auroc_hi": hi})
                if strat == "internal_mimic":
                    continue
                est, var, hosp = [], [], []
                for h, gh in g.groupby("hospitalid"):
                    if len(gh) >= args.min_n and args.min_events <= gh["y"].sum() <= len(gh) - args.min_events:
                        e, v = auc_var_hanley(gh["y"].values, gh["prob"].values)
                        est.append(e), var.append(v), hosp.append(h)
                        hosp_rows.append({"model": model, "strategy": strat, "landmark": L, "hospitalid": h,
                                          "n": len(gh), "deaths": int(gh["y"].sum()), "auroc": e, "var": v})
                if len(est) >= 3:
                    meta.append({"model": model, "strategy": strat, "landmark": L,
                                 **random_effects(est, var), "hosp_auroc_min": np.min(est),
                                 "hosp_auroc_max": np.max(est)})
    # paired comparisons between models within each strategy (hospital-cluster bootstrap)
    paired = []
    for i, ma in enumerate([] if args.skip_paired else args.models):
        for mb in args.models[i + 1:]:
            for strat in ["zero_shot", "fine_tuned", "scratch"]:
                if (ma, strat) not in frames or (mb, strat) not in frames:
                    continue
                j = frames[(ma, strat)].merge(frames[(mb, strat)][["stay_id", "landmark", "prob"]],
                                              on=["stay_id", "landmark"], suffixes=("_a", "_b"))
                for L, g in j.groupby("landmark"):
                    pt, lo, hi, pv = cluster_paired_diff(g["y"].values, g["prob_a"].values, g["prob_b"].values,
                                                         g["hospitalid"].values, roc_auc_score, args.n_boot)
                    paired.append({"a": ma, "b": mb, "strategy": strat, "landmark": L, "n": len(g),
                                   "diff_auroc": pt, "lo": lo, "hi": hi, "p": pv})
    if not args.skip_paired:
        pd.DataFrame(paired).to_csv(out / "paired.csv", index=False)
    pd.DataFrame(pooled).to_csv(out / "pooled.csv", index=False)
    pd.DataFrame(meta).to_csv(out / "meta.csv", index=False)
    pd.DataFrame(hosp_rows).to_csv(out / "hospital_auroc.csv", index=False)
    pd.set_option("display.width", 220)
    pdf = pd.DataFrame(pooled)
    print(pdf.pivot_table(index=["model", "strategy"], columns="landmark", values="auroc").round(3))
    if meta:
        mdf = pd.DataFrame(meta)
        print(mdf[["model", "strategy", "landmark", "k", "pooled", "pi_lo", "pi_hi", "i2"]].round(3)
              .to_string(index=False))


if __name__ == "__main__":
    main()
