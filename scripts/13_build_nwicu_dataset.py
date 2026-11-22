"""Step 13: NWICU events and processed dataset in the MIMIC-IV concept space (third-system stress test).

Window per stay: [t0 - 24 h, min(ICU discharge, t0 + 96 h)] (laboratory from the same admission, charted vitals).
Mapping to MIMIC-IV concepts:
  charted vitals: PULSE -> Heart rate, PULSE OXIMETRY -> SpO2, RESPIRATIONS -> Respiratory rate,
                  BP SYSTOLIC / R ARTERIAL LINE (320050) -> Systolic BP, BP DIASTOLIC / (320051) -> Diastolic BP,
                  TEMPERATURE (F) -> Temperature (C); Mean arterial pressure derived as (SBP + 2 DBP) / 3 from pairs
                  charted at the same time (NWICU does not chart MAP)
  laboratory    : blood labels resolved with the MIMIC-IV concept dictionary (NWICU uses MIMIC-style labels);
                  chemistry "Total CO2" -> Bicarbonate
Standardisation uses MIMIC-IV training statistics only. All patients are evaluation patients (split = 'test').
Outputs: data/processed/nwicu/{patients,events}.parquet, concepts.csv, concept_bert.pt, alignment_audit.csv
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hgnn.concepts import concept_for  # noqa: E402
from hgnn.db import connect  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MIMIC = ROOT / "data/processed/mimic"
OUT = ROOT / "data/processed/nwicu"
LANDMARKS = [3, 6, 12, 24, 48, 96]
VITALS = {320045: "Heart rate", 320277: "SpO2", 320210: "Respiratory rate", 320179: "Systolic BP",
          320050: "Systolic BP", 320180: "Diastolic BP", 320051: "Diastolic BP", 323761: "Temperature"}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copy(MIMIC / "concepts.csv", OUT / "concepts.csv")
    shutil.copy(MIMIC / "concept_bert.pt", OUT / "concept_bert.pt")
    concepts = pd.read_csv(MIMIC / "concepts.csv").set_index("concept")
    c = pd.read_parquet(ROOT / "data/interim/nwicu_cohort.parquet")
    c["t0"] = c["intime"] + pd.to_timedelta(c["sofa_time_min"], unit="m")
    ids = c["stay_id"].astype(int).tolist()
    with connect("nwicu") as conn, conn.cursor() as cur:
        cur.execute("""
            WITH w AS (SELECT unnest(%(ids)s::int[]) AS stay_id, unnest(%(t0)s::timestamp[]) AS t0)
            SELECT i.stay_id, 'chart' AS src, ce.itemid::text AS label, ce.charttime, ce.valuenum
            FROM w JOIN nw_icu.icustays i USING (stay_id)
            JOIN nw_icu.chartevents ce ON ce.stay_id = i.stay_id
            WHERE ce.itemid = ANY(%(vit)s) AND ce.valuenum IS NOT NULL
              AND ce.charttime >= w.t0 - interval '24 hours' AND ce.charttime <= LEAST(i.outtime, w.t0 + interval '96 hours')
            UNION ALL
            SELECT i.stay_id, 'lab', d.label, le.charttime, le.valuenum
            FROM w JOIN nw_icu.icustays i USING (stay_id)
            JOIN nw_hosp.labevents le ON le.hadm_id = i.hadm_id
            JOIN nw_hosp.d_labitems d ON d.itemid = le.itemid
            WHERE d.fluid = 'Blood' AND le.valuenum IS NOT NULL
              AND le.charttime >= w.t0 - interval '24 hours' AND le.charttime <= LEAST(i.outtime, w.t0 + interval '96 hours')
        """, {"ids": ids, "t0": c["t0"].dt.to_pydatetime().tolist(), "vit": list(VITALS)})
        ev = pd.DataFrame(cur.fetchall(), columns=["stay_id", "src", "label", "charttime", "value"])
    ev = ev.merge(c[["stay_id", "t0"]], on="stay_id")
    ev["t_h"] = (ev["charttime"] - ev["t0"]).dt.total_seconds() / 3600
    ev["value"] = ev["value"].astype(float)

    # concept mapping
    chart = ev["src"] == "chart"
    ev.loc[chart, "concept"] = ev.loc[chart, "label"].astype(int).map(VITALS)
    temp = chart & (ev["label"] == "323761")
    ev.loc[temp, "value"] = (ev.loc[temp, "value"] - 32) * 5 / 9
    lab_map = {lb: concept_for(lb, "lab", None, "Blood") for lb in ev.loc[~chart, "label"].unique()}
    # NWICU reports the chemistry-panel CO2 content as "Total CO2" (serum bicarbonate); MIMIC-IV's "Total CO2"
    # concept is the blood-gas calculated value, so the chemistry item is mapped to Bicarbonate
    lab_map["Total CO2"] = "Bicarbonate"
    ev.loc[~chart, "concept"] = ev.loc[~chart, "label"].map(lab_map)
    # derived MAP from SBP/DBP charted at the same time
    bp = ev[chart & ev["concept"].isin(["Systolic BP", "Diastolic BP"])]
    bpw = bp.pivot_table(index=["stay_id", "charttime", "t_h"], columns="concept", values="value", aggfunc="mean")
    bpw = bpw.dropna()
    mp = pd.DataFrame({"stay_id": bpw.index.get_level_values(0), "t_h": bpw.index.get_level_values(2),
                       "value": (bpw["Systolic BP"] + 2 * bpw["Diastolic BP"]).values / 3,
                       "concept": "Mean arterial pressure", "src": "derived", "label": "MAP (SBP+2DBP)/3"})
    ev = pd.concat([ev[["stay_id", "t_h", "value", "concept", "src", "label"]], mp], ignore_index=True)

    audit, parts = [], []
    for (src, label), g in ev.groupby(["src", "label"]):
        cpt = g["concept"].iloc[0]
        rec = {"src": src, "nwicu_label": label, "n_obs": len(g), "n_patients": g["stay_id"].nunique()}
        if not isinstance(cpt, str) or cpt not in concepts.index:
            audit.append({**rec, "decision": "unmapped" if not isinstance(cpt, str) else "concept_not_in_schema",
                          "concept": cpt if isinstance(cpt, str) else None})
            continue
        r = concepts.loc[cpt]
        v = g["value"].values
        ok = (v >= r["lo"]) & (v <= r["hi"])
        parts.append(pd.DataFrame({"stay_id": g["stay_id"].values[ok], "cid": int(r["cid"]),
                                   "t_h": g["t_h"].values[ok], "value": v[ok],
                                   "z": np.clip((v[ok] - r["median"]) / r["robust_sd"], -10, 10)}))
        audit.append({**rec, "decision": "mapped", "concept": cpt, "frac_out_of_mimic_range": 1 - ok.mean(),
                      "nwicu_median": np.median(v[ok]) if ok.any() else np.nan, "mimic_median": r["median"],
                      "median_shift_in_mimic_iqr": (np.median(v[ok]) - r["median"]) / max(r["q75"] - r["q25"], 1e-6)
                      if ok.any() else np.nan})
    out = pd.concat(parts).astype({"cid": "int16", "t_h": "float32", "value": "float32", "z": "float32"})
    out = out[(out["t_h"] >= -24) & (out["t_h"] <= 96)].sort_values(["stay_id", "t_h", "cid"])
    out.to_parquet(OUT / "events.parquet", index=False)
    pd.DataFrame(audit).sort_values("n_patients", ascending=False).to_csv(OUT / "alignment_audit.csv", index=False)

    t0h = c["sofa_time_min"] / 60
    p = pd.DataFrame({"stay_id": c["stay_id"].astype(int), "subject_id": c["subject_id"].astype(int),
                      "y": c["death"].astype(int), "age": c["age"].astype(float),
                      "male": (c["gender"] == "M").astype(int), "t0_from_intime_h": t0h.values})
    p["icu_out_h"] = ((c["outtime"] - c["intime"]).dt.total_seconds() / 3600 - t0h).values
    death_time = c["deathtime"].where(c["deathtime"].notna(), c["dischtime"])
    p["death_h"] = np.where(c["death"] == 1, (death_time - c["intime"]).dt.total_seconds() / 3600 - t0h, np.nan)
    p["disch_h"] = ((c["dischtime"] - c["intime"]).dt.total_seconds() / 3600 - t0h).values
    for L in LANDMARKS:
        alive = p["death_h"].isna() | (p["death_h"] > L)
        p[f"elig_{L}"] = (alive & (p["icu_out_h"] > L)).astype(int)
        p[f"y7d_{L}"] = (p["death_h"].notna() & (p["death_h"] <= L + 168)).astype(int)
    p["split"] = "test"
    p.to_parquet(OUT / "patients.parquet", index=False)
    a = pd.DataFrame(audit)
    print(a["decision"].value_counts().to_dict(), "| mapped concepts:", out["cid"].nunique(), "| events:", len(out))
    tc = set(pd.read_csv(ROOT / "data/processed/transport_concepts.csv")["concept"])
    have = set(concepts.reset_index().set_index("cid").loc[out["cid"].unique(), "concept"])
    print(f"transport-schema concepts present in NWICU: {len(have & tc)}/{len(tc)}; missing:",
          sorted(tc - have))
    for L in LANDMARKS:
        e = p[p[f"elig_{L}"] == 1]
        print(f"L={L}h eligible {len(e)} deaths {e['y'].sum()} ({e['y'].mean():.3f})")


if __name__ == "__main__":
    main()
