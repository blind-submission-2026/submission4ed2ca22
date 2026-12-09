"""Step 27: do the measurement-process features transport?

LightGBM-plus (summary features + number of measurements + time since the last one) against LightGBM-summary trained
with the same hyperparameters (scripts/run_summary_lgbm.sh), so that the two differ only in the process features.
  MIMIC-IV test set      lgbm72_s* vs sum_lgbm72_s*          three-seed ensembles, patient bootstrap
  eICU-CRD held-out      tr_lgbm72_s0 vs tr_sum_lgbm72_s0    seed 0 as in all eICU-CRD analyses, hospital bootstrap
  NWICU                  nw_lgbm72_s* vs nw_sum_lgbm72_s*    three-seed ensembles, patient bootstrap
Output: results/tables/process_features.csv (AUROC of both models and the paired difference plus minus summary)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hgnn.meta import cluster_paired_diff  # noqa: E402
from hgnn.metrics import calibration_intercept_slope, paired_bootstrap_diff  # noqa: E402

KEY = ["stay_id", "landmark"]


def ens(pattern, split, seeds=(0, 1, 2)):
    fr = [pd.read_parquet(ROOT / "results/runs" / pattern.format(s=s) / f"pred_{split}.parquet") for s in seeds]
    base = fr[0][KEY + ["y"]].copy()
    for k, d in enumerate(fr):
        base = base.merge(d[KEY + ["prob"]].rename(columns={"prob": f"p{k}"}), on=KEY)
    cols = [f"p{k}" for k in range(len(fr))]
    base["prob"] = expit(logit(base[cols].clip(1e-6, 1 - 1e-6)).mean(axis=1))
    return base.drop(columns=cols)


def main():
    rows = []
    pe = pd.read_parquet(ROOT / "data/processed/eicu/patients.parquet")[["stay_id", "hospitalid", "hosp_group"]]
    sets = [("MIMIC-IV test set", ens("lgbm72_s{s}", "test"), ens("sum_lgbm72_s{s}", "test"), None),
            ("eICU-CRD held-out hospitals", ens("tr_lgbm72_s{s}", "ext", (0,)), ens("tr_sum_lgbm72_s{s}", "ext", (0,)), pe),
            ("NWICU", ens("nw_lgbm72_s{s}", "ext"), ens("nw_sum_lgbm72_s{s}", "ext"), None)]
    for name, plus, summ, clus in sets:
        j = plus.merge(summ[KEY + ["prob"]], on=KEY, suffixes=("", "_s"))
        if clus is not None:
            j = j.merge(clus, on="stay_id")
            j = j[j["hosp_group"] == "heldout"]
        for L, g in j.groupby("landmark"):
            if clus is not None:
                pt, lo, hi, p = cluster_paired_diff(g["y"].values, g["prob"].values, g["prob_s"].values,
                                                    g["hospitalid"].values, roc_auc_score, 1000)
            else:
                pt, lo, hi, p = paired_bootstrap_diff(g["y"].values, g["prob"].values, g["prob_s"].values, roc_auc_score)
            rows.append({"setting": name, "landmark": L, "n": len(g), "auroc_plus": roc_auc_score(g["y"], g["prob"]),
                         "auroc_summary": roc_auc_score(g["y"], g["prob_s"]), "diff": pt, "lo": lo, "hi": hi, "p": p,
                         "cal_slope_plus": calibration_intercept_slope(g["y"].values, g["prob"].values)[1],
                         "cal_slope_summary": calibration_intercept_slope(g["y"].values, g["prob_s"].values)[1]})
    d = pd.DataFrame(rows)
    d.to_csv(ROOT / "results/tables/process_features.csv", index=False)
    print(d.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
