"""Step 05: eICU-CRD numeric events for the cohort.

Window per stay (unit offsets, minutes from unit admission):
    [sofa_time - 24 h, min(unit discharge, sofa_time + 96 h)]
Sources:
  lab              labname / labresult (numeric only)
  vitalperiodic    5-minute vitals aggregated to the hourly median (time stamp = last reading in the hour),
                   to keep observation density comparable with MIMIC-IV hourly charting
  vitalaperiodic   non-invasive blood pressure (event-level)
  pivoted_gcs      GCS components
  pivoted_o2       O2 flow
Output: data/raw/eicu_events/part-*.parquet (stay_id, src, label, t_min, value)
"""
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hgnn.db import connect  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data/raw/eicu_events"
BATCH = 1500
S = "eicu_crd"

VITALS = ["heartrate", "respiration", "sao2", "temperature", "systemicsystolic", "systemicdiastolic",
          "systemicmean", "cvp"]

SQL = f"""
WITH w AS (
    SELECT unnest(%(ids)s::int[]) AS stay_id, unnest(%(lo)s::int[]) AS lo, unnest(%(hi)s::int[]) AS hi
)
SELECT l.patientunitstayid, 'lab', l.labname, l.labresultoffset::real, l.labresult::real
FROM {S}.lab l JOIN w ON l.patientunitstayid = w.stay_id
WHERE l.labresult IS NOT NULL AND l.labresultoffset BETWEEN w.lo AND w.hi
UNION ALL
SELECT patientunitstayid, 'vital', var, MAX(observationoffset)::real,
       percentile_cont(0.5) WITHIN GROUP (ORDER BY val)::real
FROM (
    SELECT v.patientunitstayid, v.observationoffset, x.var, x.val
    FROM {S}.vitalperiodic v JOIN w ON v.patientunitstayid = w.stay_id
    CROSS JOIN LATERAL (VALUES {", ".join(f"('{c}', v.{c}::real)" for c in VITALS)}) AS x(var, val)
    WHERE v.observationoffset BETWEEN w.lo AND w.hi AND x.val IS NOT NULL
) z
GROUP BY patientunitstayid, var, FLOOR(observationoffset / 60.0)
UNION ALL
SELECT a.patientunitstayid, 'vital', x.var, a.observationoffset::real, x.val
FROM {S}.vitalaperiodic a JOIN w ON a.patientunitstayid = w.stay_id
CROSS JOIN LATERAL (VALUES ('nibp_systolic', a.noninvasivesystolic::real),
                           ('nibp_diastolic', a.noninvasivediastolic::real),
                           ('nibp_mean', a.noninvasivemean::real)) AS x(var, val)
WHERE a.observationoffset BETWEEN w.lo AND w.hi AND x.val IS NOT NULL
UNION ALL
SELECT g.patientunitstayid, 'gcs', x.var, g.chartoffset::real, x.val
FROM {S}.pivoted_gcs g JOIN w ON g.patientunitstayid = w.stay_id
CROSS JOIN LATERAL (VALUES ('gcs_eyes', g.gcseyes::real), ('gcs_motor', g.gcsmotor::real),
                           ('gcs_verbal', g.gcsverbal::real)) AS x(var, val)
WHERE g.chartoffset BETWEEN w.lo AND w.hi AND x.val IS NOT NULL
UNION ALL
SELECT o.patientunitstayid, 'o2', 'o2_flow', o.chartoffset::real, o.o2_flow::real
FROM {S}.pivoted_o2 o JOIN w ON o.patientunitstayid = w.stay_id
WHERE o.chartoffset BETWEEN w.lo AND w.hi AND o.o2_flow IS NOT NULL
"""


def main():
    coh = pd.read_parquet(ROOT / "data/interim/eicu_cohort.parquet")
    coh["lo"] = (coh["sofa_time_min"] - 24 * 60).astype(int)
    coh["hi"] = coh[["unitdischargeoffset"]].join((coh["sofa_time_min"] + 96 * 60).rename("x")).min(axis=1).astype(int)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with connect("eicu") as conn:
        for i in tqdm(range(0, len(coh), BATCH), desc="batches"):
            out = OUT_DIR / f"part-{i // BATCH:03d}.parquet"
            if out.exists():
                continue
            b = coh.iloc[i:i + BATCH]
            with conn.cursor() as cur:
                cur.execute(SQL, {"ids": b["stay_id"].astype(int).tolist(), "lo": b["lo"].tolist(),
                                  "hi": b["hi"].tolist()})
                rows = cur.fetchall()
            df = pd.DataFrame(rows, columns=["stay_id", "src", "label", "t_min", "value"])
            df = df.astype({"stay_id": "int32", "t_min": "float32", "value": "float32"})
            df.to_parquet(out, index=False, compression="zstd")
    print("done")


if __name__ == "__main__":
    main()
