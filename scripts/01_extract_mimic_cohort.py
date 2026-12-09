"""Step 01: MIMIC-IV sepsis cohort (one ICU stay per patient).

Cohort = first ICU stay per subject meeting Sepsis-3 in mimiciv_derived.sepsis3, age >= 18.
Stores all candidate onset times so the primary and real-time onset definitions can be built later:
  - sofa_time, suspected_infection_time, antibiotic_time, culture_time
Also stores hospital/ICU timing needed for landmark eligibility and time-to-event reporting.

Output: data/interim/mimic_cohort.parquet
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hgnn.db import connect  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/interim/mimic_cohort.parquet"

SQL = """
WITH s AS (
    SELECT s.subject_id, s.stay_id, icu.hadm_id, icu.intime, icu.outtime, icu.first_careunit,
           s.antibiotic_time, s.culture_time, s.suspected_infection_time, s.sofa_time, s.sofa_score,
           ROW_NUMBER() OVER (PARTITION BY s.subject_id ORDER BY icu.intime, s.stay_id) AS rn,
           COUNT(*) OVER () AS n_sepsis_stays
    FROM mimiciv_derived.sepsis3 s
    JOIN mimiciv_icu.icustays icu ON s.stay_id = icu.stay_id
    WHERE s.sepsis3
)
SELECT s.*, adm.admittime, adm.dischtime, adm.deathtime, adm.hospital_expire_flag,
       adm.admission_type, adm.race, pt.gender, pt.dod, ag.age
FROM s
JOIN mimiciv_hosp.admissions adm ON s.hadm_id = adm.hadm_id
JOIN mimiciv_hosp.patients pt ON s.subject_id = pt.subject_id
LEFT JOIN mimiciv_derived.age ag ON s.hadm_id = ag.hadm_id
"""


def main():
    with connect("mimiciv31") as conn:
        df = pd.read_sql(SQL, conn)
    flow = {"sepsis3_stays": int(df["n_sepsis_stays"].iloc[0]),
            "sepsis3_stays_all_rows": len(df),
            "unique_subjects": df["subject_id"].nunique()}
    df = df[df["rn"] == 1].drop(columns=["rn", "n_sepsis_stays"])
    flow["first_stay_per_subject"] = len(df)
    df = df[df["age"] >= 18]
    flow["age_ge_18"] = len(df)
    df = df[df["hospital_expire_flag"].notna()]
    flow["outcome_available"] = len(df)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    for k, v in flow.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
