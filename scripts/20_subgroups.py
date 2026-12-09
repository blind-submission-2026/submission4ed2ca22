"""Step 20: performance by sex, age group and race or ethnicity (TRIPOD+AI items 14 and 23a).

Models: LightGBM-plus (lgbm_plus_v5_s*) and ObsGNN (gnn_v5_s*), three-seed ensembles (logit average).
Settings: MIMIC-IV test set (178-concept models), eICU-CRD held-out hospitals and NWICU (transport-schema models,
zero-shot). For each subgroup and landmark: number of patients and deaths, AUROC with bootstrap 95% CI, calibration
intercept and slope, and the ratio of observed to expected deaths (O/E), plus the paired AUROC difference
LightGBM-plus minus ObsGNN. Subgroups with fewer than --min_events deaths at a landmark are flagged.
In eICU-CRD, results are also given by the definition of suspected infection (si_mode: culture and antibiotic, or
antibiotics only), the sensitivity analysis restricted to stays with culture records.
Output: results/tables/subgroups.csv
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hgnn.metrics import bootstrap_ci, paired_bootstrap_diff, point_metrics  # noqa: E402

SETTINGS = {
    "MIMIC-IV test": ("mimic", "{m}_v5_s?", "pred_test.parquet", None),
    "eICU-CRD held-out hospitals": ("eicu", "tr_{m}_v5_s?", "pred_ext.parquet", "test"),
    "NWICU": ("nwicu", "nw_{m}_v5_s?", "pred_ext.parquet", None),
}
MODELS = {"lgbm_plus": "LightGBM-plus", "gnn": "ObsGNN"}
AGE = [(0, 50, "<50"), (50, 65, "50-64"), (65, 80, "65-79"), (80, 200, ">=80")]


def ensemble(pattern, fname):
    files = sorted(glob.glob(str(ROOT / "results/runs" / pattern / fname)))
    ds = [pd.read_parquet(f) for f in files]
    d = ds[0][["stay_id", "landmark", "y"]].copy()
    for k, x in enumerate(ds):
        d = d.merge(x[["stay_id", "landmark", "prob"]].rename(columns={"prob": f"p{k}"}), on=["stay_id", "landmark"])
    cols = [f"p{k}" for k in range(len(ds))]
    d["prob"] = expit(logit(d[cols].clip(1e-6, 1 - 1e-6)).mean(axis=1))
    return d.drop(columns=cols)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--n_boot", type=int, default=500)
    a.add_argument("--min_events", type=int, default=30)
    args = a.parse_args()
    race = pd.read_parquet(ROOT / "data/interim/race.parquet")
    rows = []
    for setting, (db, pat, fname, split) in SETTINGS.items():
        pts = pd.read_parquet(ROOT / f"data/processed/{db}/patients.parquet")
        pts = pts[["stay_id", "age", "male", "split"] + (["si_mode"] if "si_mode" in pts else [])]
        pts = pts.merge(race[race["database"] == db][["stay_id", "race_group"]], on="stay_id", how="left")
        pts["race_group"] = pts["race_group"].fillna("Other or unknown")
        pts["sex"] = np.where(pts["male"] == 1, "Male", "Female")
        pts["age_group"] = pd.cut(pts["age"], [lo for lo, _, _ in AGE] + [AGE[-1][1]], right=False,
                                  labels=[lab for _, _, lab in AGE]).astype(str)
        preds = {m: ensemble(pat.format(m=m), fname).merge(pts, on="stay_id") for m in MODELS}
        if split:
            preds = {m: d[d["split"] == split] for m, d in preds.items()}
        j = preds["lgbm_plus"].merge(preds["gnn"][["stay_id", "landmark", "prob"]], on=["stay_id", "landmark"],
                                     suffixes=("", "_gnn"))
        # eICU-CRD: suspected infection defined by culture and antibiotic, or by antibiotics only (no culture records)
        extra = ["si_mode"] if "si_mode" in j else []
        for var in ["all", "sex", "age_group", "race_group"] + extra:
            levels = ["All patients"] if var == "all" else sorted(j[var].unique())
            for lev in levels:
                for L, g in j.groupby("landmark"):
                    s = g if var == "all" else g[g[var] == lev]
                    if len(s) < 20 or s["y"].nunique() < 2:
                        continue
                    diff, lo_d, hi_d, p_d = paired_bootstrap_diff(s["y"].values, s["prob"].values,
                                                                  s["prob_gnn"].values, roc_auc_score,
                                                                  n_boot=args.n_boot)
                    for m, col in [("lgbm_plus", "prob"), ("gnn", "prob_gnn")]:
                        pm = point_metrics(s["y"], s[col])
                        lo, hi = bootstrap_ci(s["y"], s[col], roc_auc_score, args.n_boot)
                        rows.append({"setting": setting, "variable": var, "group": lev, "landmark": L,
                                     "model": MODELS[m], "n": pm["n"], "deaths": pm["events"],
                                     "small": pm["events"] < args.min_events, "auroc": pm["auroc"],
                                     "auroc_lo": lo, "auroc_hi": hi, "cal_intercept": pm["cal_intercept"],
                                     "cal_slope": pm["cal_slope"], "oe_ratio": s["y"].mean() / s[col].mean(),
                                     "lgbm_minus_gnn": diff if m == "lgbm_plus" else np.nan,
                                     "diff_lo": lo_d if m == "lgbm_plus" else np.nan,
                                     "diff_hi": hi_d if m == "lgbm_plus" else np.nan})
        print(setting, "done", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(ROOT / "results/tables/subgroups.csv", index=False)
    pd.set_option("display.width", 220)
    v = d[(d["landmark"] == 24) & (d["model"] == "LightGBM-plus")]
    print(v[["setting", "group", "n", "deaths", "auroc", "auroc_lo", "auroc_hi", "cal_slope", "oe_ratio"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
