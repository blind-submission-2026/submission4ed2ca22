"""Step 19: race and ethnicity as recorded in each database, harmonised to five groups (for subgroup analyses).

Groups: White, Black, Hispanic, Asian, Other or unknown. Race and ethnicity are recorded by the hospitals and are used
only to describe model performance across groups; they are not model inputs.
  MIMIC-IV  mimiciv_hosp.admissions.race (via mimiciv_icu.icustays)
  eICU-CRD  eicu_crd.patient.ethnicity
  NWICU     nw_hosp.admissions.race (no separate Hispanic category; "multiple race/ethnicity" -> Other or unknown)
Output: data/interim/race.parquet (database, stay_id, race_group)
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hgnn.db import connect  # noqa: E402

QUERIES = {
    "mimic": ("mimiciv31", "SELECT i.stay_id, a.race FROM mimiciv_icu.icustays i JOIN mimiciv_hosp.admissions a "
                           "USING (hadm_id)"),
    "eicu": ("eicu", "SELECT patientunitstayid AS stay_id, ethnicity AS race FROM eicu_crd.patient"),
    "nwicu": ("nwicu", "SELECT i.stay_id, a.race FROM nw_icu.icustays i JOIN nw_hosp.admissions a USING (hadm_id)"),
}


def group(race):
    r = (race or "").upper()
    if "HISPANIC" in r or "LATINO" in r or "SOUTH AMERICAN" in r:
        return "Hispanic"
    if "MULTIPLE" in r:
        return "Other or unknown"
    if "WHITE" in r or "CAUCASIAN" in r:
        return "White"
    if "BLACK" in r or "AFRICAN" in r:
        return "Black"
    if "ASIAN" in r:
        return "Asian"
    return "Other or unknown"


def main():
    rows = []
    for name, (db, sql) in QUERIES.items():
        cur = connect(db).cursor()
        cur.execute(sql)
        d = pd.DataFrame(cur.fetchall(), columns=["stay_id", "race"])
        keep = set(pd.read_parquet(ROOT / f"data/processed/{name}/patients.parquet")["stay_id"])
        d = d[d["stay_id"].isin(keep)].drop_duplicates("stay_id")
        d["race_group"] = d["race"].map(group)
        d["database"] = name
        rows.append(d[["database", "stay_id", "race_group"]])
        print(name, len(d), d["race_group"].value_counts().to_dict())
    pd.concat(rows).to_parquet(ROOT / "data/interim/race.parquet", index=False)


if __name__ == "__main__":
    main()
