"""Step 23: COVID-19 and transport to NWICU (admissions 2020 to 2022).

COVID-19 = ICD-10 U07.1 among the diagnoses of the admission. For each zero-shot transport model (three-seed
ensembles, mean logit; LightGBM-plus, ObsGNN, STraTS, GRU-D and the schema-matched LightGBM-plus on the 73 concepts
NWICU records) we report AUROC (patient bootstrap 95% CI), calibration slope and the ratio of observed to expected
deaths in all NWICU patients, in patients without COVID-19 and in patients with COVID-19, and the paired AUROC
difference (LightGBM-plus minus each model) in patients without COVID-19. The share of COVID-19 in the MIMIC-IV test
set is reported for comparison.
Outputs: results/tables/covid/{metrics,paired,share}.csv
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
from hgnn.metrics import bootstrap_ci, calibration_intercept_slope, paired_bootstrap_diff  # noqa: E402

KEY = ["stay_id", "landmark"]
MODELS = {"lgbm_plus": "nw_lgbm_plus_v5_s{s}", "gnn": "nw_gnn_v5_s{s}", "strats": "nw_strats_v5_s{s}",
          "grud": "nw_grud_v5_s{s}", "lgbm_plus_73": "tr73_lgbm72_s{s}"}


def ens(pattern):
    fr = [pd.read_parquet(ROOT / "results/runs" / pattern.format(s=s) / "pred_ext.parquet") for s in range(3)]
    base = fr[0][KEY + ["y"]].copy()
    for k, d in enumerate(fr):
        base = base.merge(d[KEY + ["prob"]].rename(columns={"prob": f"p{k}"}), on=KEY)
    cols = [f"p{k}" for k in range(3)]
    base["prob"] = expit(logit(base[cols].clip(1e-6, 1 - 1e-6)).mean(axis=1))
    return base.drop(columns=cols)


def covid_hadm(db, schema):
    sql = f"select distinct hadm_id from {schema}.diagnoses_icd where icd_version = 10 and icd_code like 'U071%'"
    return set(pd.read_sql(sql, connect(db))["hadm_id"])


def main():
    out = ROOT / "results/tables/covid"
    out.mkdir(parents=True, exist_ok=True)
    nw = pd.read_parquet(ROOT / "data/interim/nwicu_cohort.parquet")[["stay_id", "hadm_id"]]
    nw["covid"] = nw["hadm_id"].isin(covid_hadm("nwicu", "nw_hosp"))
    mm = pd.read_parquet(ROOT / "data/processed/mimic/patients.parquet")[["stay_id", "split", "y"]].merge(
        pd.read_parquet(ROOT / "data/interim/mimic_cohort.parquet")[["stay_id", "hadm_id"]], on="stay_id")
    mm["covid"] = mm["hadm_id"].isin(covid_hadm("mimiciv31", "mimiciv_hosp"))
    nwp = pd.read_parquet(ROOT / "data/processed/nwicu/patients.parquet")[["stay_id", "y"]].merge(nw, on="stay_id")
    share = [{"setting": "NWICU (all patients)", "n": len(nwp), "covid": int(nwp["covid"].sum()),
              "mortality_covid": nwp.loc[nwp["covid"], "y"].mean(), "mortality_other": nwp.loc[~nwp["covid"], "y"].mean()},
             {"setting": "MIMIC-IV test set", "n": int((mm["split"] == "test").sum()),
              "covid": int(mm.loc[mm["split"] == "test", "covid"].sum()),
              "mortality_covid": mm.loc[(mm["split"] == "test") & mm["covid"], "y"].mean(),
              "mortality_other": mm.loc[(mm["split"] == "test") & ~mm["covid"], "y"].mean()}]
    pd.DataFrame(share).to_csv(out / "share.csv", index=False)

    preds = {m: ens(p).merge(nw[["stay_id", "covid"]], on="stay_id") for m, p in MODELS.items()}
    rows = []
    for m, d in preds.items():
        for L, g in d.groupby("landmark"):
            for grp, sel in (("all", np.ones(len(g), bool)), ("without COVID-19", ~g["covid"].values),
                             ("with COVID-19", g["covid"].values)):
                h = g[sel]
                lo, hi = bootstrap_ci(h["y"], h["prob"], roc_auc_score, 1000)
                _, slope = calibration_intercept_slope(h["y"].values, h["prob"].values)
                rows.append({"model": m, "landmark": L, "group": grp, "n": len(h), "deaths": int(h["y"].sum()),
                             "auroc": roc_auc_score(h["y"], h["prob"]), "lo": lo, "hi": hi, "cal_slope": slope,
                             "o_e": h["y"].sum() / h["prob"].sum()})
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
    paired = []
    ref = preds["lgbm_plus"]
    for m in ["gnn", "strats", "grud", "lgbm_plus_73"]:
        j = ref.merge(preds[m][KEY + ["prob"]], on=KEY, suffixes=("", "_b"))
        j = j[~j["covid"]]
        for L, g in j.groupby("landmark"):
            pt, lo, hi, p = paired_bootstrap_diff(g["y"].values, g["prob"].values, g["prob_b"].values, roc_auc_score)
            paired.append({"a": "lgbm_plus", "b": m, "group": "without COVID-19", "landmark": L, "n": len(g),
                           "diff": pt, "lo": lo, "hi": hi, "p": p})
    pd.DataFrame(paired).to_csv(out / "paired.csv", index=False)
    print(pd.DataFrame(share).round(3).to_string(index=False))
    r = pd.DataFrame(rows)
    print(r.pivot_table(index=["model", "landmark"], columns="group", values="auroc").round(3).to_string())
    print(r[r["model"] == "lgbm_plus"].pivot_table(index="landmark", columns="group", values="o_e").round(2))
    print(pd.DataFrame(paired).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
