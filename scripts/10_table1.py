"""Step 10: Table 1 (MIMIC-IV vs eICU-CRD) and landmark eligibility table.

Outputs: results/tables/table1.csv, results/tables/landmarks.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LANDMARKS = [3, 6, 12, 24, 48, 96]


def med_iqr(x):
    x = pd.Series(x).dropna()
    return f"{x.median():.1f} [{x.quantile(.25):.1f}–{x.quantile(.75):.1f}]"


def n_pct(m):
    return f"{int(m.sum()):,} ({100 * m.mean():.1f}%)"


def describe(p, sofa0, name):
    dead = p["y"] == 1
    rows = {
        "Patients, n": f"{len(p):,}",
        "Hospitals, n": f"{p['hospitalid'].nunique()}" if "hospitalid" in p else "1",
        "Age, years": med_iqr(p["age"]),
        "Male sex": n_pct(p["male"] == 1),
        "SOFA at onset": med_iqr(sofa0),
        "Onset after ICU admission, h": med_iqr(p["t0_from_intime_h"]),
        "ICU stay after onset, h": med_iqr(p["icu_out_h"]),
        "In-hospital death": n_pct(dead),
        "Onset to death, h (non-survivors)": med_iqr(p.loc[dead, "death_h"]),
        "Onset to discharge, h (survivors)": med_iqr(p.loc[~dead, "disch_h"]),
        "Death within 24 h of onset": n_pct(dead & (p["death_h"] <= 24)),
    }
    return pd.Series(rows, name=name)


def main():
    out = ROOT / "results/tables"
    out.mkdir(parents=True, exist_ok=True)
    m = pd.read_parquet(ROOT / "data/processed/mimic/patients.parquet")
    mc = pd.read_parquet(ROOT / "data/interim/mimic_cohort.parquet")
    e = pd.read_parquet(ROOT / "data/processed/eicu/patients.parquet")
    ec = pd.read_parquet(ROOT / "data/interim/eicu_cohort.parquet")
    t1 = pd.concat([
        describe(m, m["stay_id"].map(mc.set_index("stay_id")["sofa_score"]), "MIMIC-IV"),
        describe(e, e["stay_id"].map(ec.set_index("stay_id")["sofa_24h"]), "eICU-CRD"),
        describe(e[e["hosp_group"] == "heldout"],
                 e.loc[e["hosp_group"] == "heldout", "stay_id"].map(ec.set_index("stay_id")["sofa_24h"]),
                 "eICU-CRD held-out hospitals"),
    ], axis=1)
    nf = ROOT / "data/processed/nwicu/patients.parquet"
    if nf.exists():
        n = pd.read_parquet(nf)
        nc = pd.read_parquet(ROOT / "data/interim/nwicu_cohort.parquet")
        col = describe(n, n["stay_id"].map(nc.set_index("stay_id")["msofa_24h"]), "NWICU")
        col["SOFA at onset"] += " (modified)"
        t1 = pd.concat([t1, col], axis=1)
    t1.to_csv(out / "table1.csv")
    rows = []
    for db, p in [("MIMIC-IV (all)", m), ("MIMIC-IV (test)", m[m["split"] == "test"]),
                  ("eICU-CRD (held-out hospitals)", e[e["hosp_group"] == "heldout"])] + (
                     [("NWICU", pd.read_parquet(ROOT / "data/processed/nwicu/patients.parquet"))]
                     if (ROOT / "data/processed/nwicu/patients.parquet").exists() else []):
        n0 = len(p)
        for L in LANDMARKS:
            el = p[p[f"elig_{L}"] == 1]
            died_before = (p["death_h"].notna() & (p["death_h"] <= L)).sum()
            left_icu_alive = ((p["icu_out_h"] <= L) & ~(p["death_h"].notna() & (p["death_h"] <= L))).sum()
            rows.append({"cohort": db, "landmark_h": L, "eligible": len(el), "deaths": int(el["y"].sum()),
                         "mortality": el["y"].mean(), "died_before_L": int(died_before),
                         "left_icu_alive_before_L": int(left_icu_alive), "cohort_n": n0,
                         "deaths_within_7d_of_L": int(el[f"y7d_{L}"].sum())})
    lm = pd.DataFrame(rows)
    lm.to_csv(out / "landmarks.csv", index=False)
    pd.set_option("display.width", 200)
    print(t1.to_string())
    print(lm.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
