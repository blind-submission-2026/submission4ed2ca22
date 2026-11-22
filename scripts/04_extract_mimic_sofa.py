"""Step 04: hourly SOFA (24-h rolling) for the MIMIC-IV cohort, from mimiciv_derived.sofa.

Output: data/interim/mimic_sofa_hourly.parquet (stay_id, end_min [minutes from ICU intime], sofa_24h)
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hgnn.db import connect  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    ids = pd.read_parquet(ROOT / "data/interim/mimic_cohort.parquet")["stay_id"].astype(int).tolist()
    sql = """
        SELECT s.stay_id, (EXTRACT(EPOCH FROM (s.endtime - icu.intime)) / 60)::real AS end_min,
               s.sofa_24hours AS sofa_24h
        FROM mimiciv_derived.sofa s JOIN mimiciv_icu.icustays icu USING (stay_id)
        WHERE s.stay_id = ANY(%s)"""
    with connect("mimiciv31") as conn, conn.cursor() as cur:
        cur.execute(sql, (ids,))
        df = pd.DataFrame(cur.fetchall(), columns=["stay_id", "end_min", "sofa_24h"])
    df.to_parquet(ROOT / "data/interim/mimic_sofa_hourly.parquet", index=False)
    print(df.shape, df["stay_id"].nunique())


if __name__ == "__main__":
    main()
