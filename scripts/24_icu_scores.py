"""Step 24: standard ICU severity scores as comparators at the 24, 48 and 96 h landmarks.

MIMIC-IV test set: SAPS II, OASIS and APS III (mimiciv_derived tables; first 24 h of the ICU stay).
eICU-CRD held-out hospitals: APACHE IVa predicted hospital mortality (apachepatientresult; first ICU day).
These scores use the first 24 h after ICU admission. To avoid using data recorded after the landmark, a patient is
included at landmark L only if this window ends at or before the landmark (sepsis onset at least 24 - L hours after
ICU admission). Earlier landmarks are not evaluated. Comparators on the same patients: LightGBM-plus and ObsGNN as in
the main analyses (MIMIC-IV: three-seed ensembles, patient bootstrap; eICU-CRD: zero-shot seed-0 transport models,
hospital-cluster bootstrap).
Outputs: results/tables/scores/{auroc,paired}.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hgnn.db import connect  # noqa: E402
from hgnn.meta import cluster_bootstrap_ci, cluster_paired_diff  # noqa: E402
from hgnn.metrics import bootstrap_ci, paired_bootstrap_diff  # noqa: E402

KEY = ["stay_id", "landmark"]
LMS = [24, 48, 96]


def ens(pattern, split, seeds=(0, 1, 2)):
    fr = [pd.read_parquet(ROOT / "results/runs" / pattern.format(s=s) / f"pred_{split}.parquet") for s in seeds]
    base = fr[0][KEY + ["y"]].copy()
    for k, d in enumerate(fr):
        base = base.merge(d[KEY + ["prob"]].rename(columns={"prob": f"p{k}"}), on=KEY)
    cols = [f"p{k}" for k in range(len(fr))]
    base["prob"] = expit(logit(base[cols].clip(1e-6, 1 - 1e-6)).mean(axis=1))
    return base.drop(columns=cols)


def main():
    out = ROOT / "results/tables/scores"
    out.mkdir(parents=True, exist_ok=True)
    rows, paired = [], []

    # MIMIC-IV
    con = connect("mimiciv31")
    sc = pd.read_sql("select s.stay_id, s.sapsii_prob as \"SAPS II\", o.oasis_prob as \"OASIS\", "
                     "a.apsiii_prob as \"APS III\" from mimiciv_derived.sapsii s "
                     "left join mimiciv_derived.oasis o using (stay_id) "
                     "left join mimiciv_derived.apsiii a using (stay_id)", con)
    pts = pd.read_parquet(ROOT / "data/processed/mimic/patients.parquet")[["stay_id", "t0_from_intime_h"]]
    models = {"LightGBM-plus": ens("lgbm_plus_v5_s{s}", "test"), "ObsGNN": ens("gnn_v5_s{s}", "test")}
    base = models["LightGBM-plus"].rename(columns={"prob": "LightGBM-plus"}).merge(
        models["ObsGNN"][KEY + ["prob"]].rename(columns={"prob": "ObsGNN"}), on=KEY)
    base = base.merge(pts, on="stay_id").merge(sc, on="stay_id", how="left")
    for L in LMS:
        g = base[(base["landmark"] == L) & (base["t0_from_intime_h"] >= 24 - L)]
        n_excl = int(((base["landmark"] == L) & (base["t0_from_intime_h"] < 24 - L)).sum())
        for s in ["SAPS II", "OASIS", "APS III", "LightGBM-plus", "ObsGNN"]:
            h = g.dropna(subset=[s])
            lo, hi = bootstrap_ci(h["y"], h[s], roc_auc_score, 1000)
            rows.append({"setting": "MIMIC-IV test", "landmark": L, "model": s, "n": len(h),
                         "deaths": int(h["y"].sum()), "auroc": roc_auc_score(h["y"], h[s]), "lo": lo, "hi": hi,
                         "excluded_onset_before_window_end": n_excl})
        for s in ["SAPS II", "OASIS", "APS III"]:
            h = g.dropna(subset=[s])
            pt, lo, hi, p = paired_bootstrap_diff(h["y"].values, h["LightGBM-plus"].values, h[s].values, roc_auc_score)
            paired.append({"setting": "MIMIC-IV test", "landmark": L, "a": "LightGBM-plus", "b": s, "n": len(h),
                           "diff": pt, "lo": lo, "hi": hi, "p": p})

    # eICU-CRD held-out hospitals
    con = connect("eicu")
    ap = pd.read_sql("select patientunitstayid as stay_id, predictedhospitalmortality::float as \"APACHE IVa\" "
                     "from eicu_crd.apachepatientresult where apacheversion = 'IVa'", con)
    ap = ap[ap["APACHE IVa"] >= 0]
    pe = pd.read_parquet(ROOT / "data/processed/eicu/patients.parquet")[["stay_id", "hospitalid", "t0_from_intime_h",
                                                                         "hosp_group"]]
    lg = pd.read_parquet(ROOT / "results/runs/tr_lgbm_plus_v5_s0/pred_ext.parquet")
    gn = pd.read_parquet(ROOT / "results/runs/tr_gnn_v5_s0/pred_ext.parquet")
    base = lg.rename(columns={"prob": "LightGBM-plus"}).merge(
        gn[KEY + ["prob"]].rename(columns={"prob": "ObsGNN"}), on=KEY).merge(pe, on="stay_id")
    base = base[base["hosp_group"] == "heldout"].merge(ap, on="stay_id", how="left")
    for L in LMS:
        g = base[(base["landmark"] == L) & (base["t0_from_intime_h"] >= 24 - L)]
        n_missing = int(g["APACHE IVa"].isna().sum())
        h = g.dropna(subset=["APACHE IVa"])
        for s in ["APACHE IVa", "LightGBM-plus", "ObsGNN"]:
            lo, hi = cluster_bootstrap_ci(h["y"], h[s], h["hospitalid"], roc_auc_score, 1000)
            rows.append({"setting": "eICU-CRD held-out", "landmark": L, "model": s, "n": len(h),
                         "deaths": int(h["y"].sum()), "auroc": roc_auc_score(h["y"], h[s]), "lo": lo, "hi": hi,
                         "no_apache": n_missing, "o_e": h["y"].sum() / h[s].sum()})
        for s in ["APACHE IVa", "ObsGNN"]:
            pt, lo, hi, p = cluster_paired_diff(h["y"].values, h["LightGBM-plus"].values, h[s].values,
                                                h["hospitalid"].values, roc_auc_score, 1000)
            paired.append({"setting": "eICU-CRD held-out", "landmark": L, "a": "LightGBM-plus", "b": s, "n": len(h),
                           "diff": pt, "lo": lo, "hi": hi, "p": p})
    pd.DataFrame(rows).to_csv(out / "auroc.csv", index=False)
    pd.DataFrame(paired).to_csv(out / "paired.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(pd.DataFrame(paired).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
