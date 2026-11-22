"""Step 02: MIMIC-IV numeric events for the cohort.

Window per stay: [ICU intime - 24 h, min(ICU outtime, sofa_time + 96 h)]
  - labevents are taken by hadm_id (so pre-ICU labs from the same admission inside the window are kept)
  - chartevents are taken by stay_id
Only rows with numeric valuenum are kept. Times are stored as minutes relative to ICU intime;
landmark windows are applied later, so the same events feed every model.

Outputs:
  data/raw/mimic_events/part-*.parquet  (stay_id, src, itemid, t_min, value)
  data/raw/mimic_items.parquet          (src, itemid, label, uom, n)
"""
import sys
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hgnn.db import connect  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data/raw/mimic_events"
BATCH = 1500
HORIZON_MAX_H = 96

SQL = """
WITH c AS (
    SELECT stay_id, hadm_id, intime,
           LEAST(outtime, sofa_time + INTERVAL '{h} hours') AS t_end
    FROM mimiciv_icu.icustays icu
    JOIN mimiciv_derived.sepsis3 s USING (stay_id)
    WHERE stay_id = ANY(%(ids)s)
)
SELECT c.stay_id, 'lab' AS src, le.itemid,
       (EXTRACT(EPOCH FROM (le.charttime - c.intime)) / 60)::real AS t_min,
       le.valuenum::real AS value
FROM c JOIN mimiciv_hosp.labevents le ON le.hadm_id = c.hadm_id
WHERE le.valuenum IS NOT NULL
  AND le.charttime >= c.intime - INTERVAL '24 hours' AND le.charttime <= c.t_end
UNION ALL
SELECT c.stay_id, 'chart' AS src, ce.itemid,
       (EXTRACT(EPOCH FROM (ce.charttime - c.intime)) / 60)::real AS t_min,
       ce.valuenum::real AS value
FROM c JOIN mimiciv_icu.chartevents ce ON ce.stay_id = c.stay_id
WHERE ce.valuenum IS NOT NULL
  AND ce.charttime >= c.intime AND ce.charttime <= c.t_end
""".format(h=HORIZON_MAX_H)

ITEMS_SQL = """
SELECT 'lab' AS src, itemid, label, NULL::text AS uom FROM mimiciv_hosp.d_labitems
UNION ALL
SELECT 'chart', itemid, label, unitname FROM mimiciv_icu.d_items
"""

SCHEMA = pa.schema([("stay_id", pa.int32()), ("src", pa.string()), ("itemid", pa.int32()),
                    ("t_min", pa.float32()), ("value", pa.float32())])


def main():
    cohort = pd.read_parquet(ROOT / "data/interim/mimic_cohort.parquet")
    ids = cohort["stay_id"].astype(int).tolist()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with connect("mimiciv31") as conn:
        items = pd.read_sql(ITEMS_SQL, conn)
        items.to_parquet(ROOT / "data/raw/mimic_items.parquet", index=False)
        for i in tqdm(range(0, len(ids), BATCH), desc="batches"):
            out = OUT_DIR / f"part-{i // BATCH:03d}.parquet"
            if out.exists():
                continue
            with conn.cursor() as cur:
                cur.execute(SQL, {"ids": ids[i:i + BATCH]})
                rows = cur.fetchall()
            df = pd.DataFrame(rows, columns=["stay_id", "src", "itemid", "t_min", "value"])
            tbl = pa.Table.from_pandas(df.astype({"stay_id": "int32", "itemid": "int32",
                                                  "t_min": "float32", "value": "float32"}),
                                       schema=SCHEMA, preserve_index=False)
            pq.write_table(tbl, out, compression="zstd")
    print("done")


if __name__ == "__main__":
    main()
