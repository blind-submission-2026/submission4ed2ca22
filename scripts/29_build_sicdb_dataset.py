"""Step 29: Build processed SICdb dataset in the MIMIC-IV concept space (European external validation).

  - Window per stay: [t0 - 24 h, min(ICU discharge, t0 + 96 h)], where t0 = icuoffset + sofa_time_min * 60.
  - Concept mapping & unit harmonization strictly via `hgnn.sicdb_map` (83 of 89 transport concepts;
    6 truly unrecorded: GCS eye/motor/verbal, Cortisol, TIBC, PT in seconds).
  - Multi-channel `data_float_h` signals (HR, RR, BP, FiO2, O2 flow, TV) deduplicated per (caseid, offset, concept)
    by channel priority so measurement-process features are never inflated by parallel sensors.
  - Outlier bounds [lo, hi] and z-score standardization use MIMIC-IV training statistics ONLY (zero target leakage).
  - All patients are evaluation patients (split = 'test'); preserves native `saps3` and clinical sensitivity flags.

Outputs (data/processed/sicdb/):
  - patients.parquet, events.parquet, concepts.csv, concept_bert.pt, alignment_audit.csv, alignment_by_concept.csv
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hgnn.db import connect  # noqa: E402
from hgnn.sicdb_map import FLOAT_MAP, LAB_MAP, UNRECORDED_CONCEPTS  # noqa: E402

MIMIC = ROOT / "data/processed/mimic"
OUT = ROOT / "data/processed/sicdb"
LANDMARKS = [3, 6, 12, 24, 48, 96]
BATCH = 3000


def q(conn, sql, params=None):
    with conn.cursor() as cur:
        cur.execute(sql, params)
        return pd.DataFrame(cur.fetchall(), columns=[c[0] for c in cur.description])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copy(MIMIC / "concepts.csv", OUT / "concepts.csv")
    shutil.copy(MIMIC / "concept_bert.pt", OUT / "concept_bert.pt")

    concepts = pd.read_csv(MIMIC / "concepts.csv").set_index("concept")
    tc_all = pd.read_csv(ROOT / "data/processed/transport_concepts.csv")
    c = pd.read_parquet(ROOT / "data/interim/sicdb_cohort.parquet")

    # Compute exact onset offset (seconds in SICdb case timeline) and extraction bounds
    c["t0_offset_s"] = c["icuoffset"].astype(float) + c["sofa_time_min"].astype(float) * 60.0
    c["win_lo_s"] = c["t0_offset_s"] - 24.0 * 3600.0
    c["win_hi_s"] = np.minimum(c["timeofstay"].astype(float), c["t0_offset_s"] + 96.0 * 3600.0)

    lab_ids = sorted(LAB_MAP.keys())
    flt_ids = sorted(FLOAT_MAP.keys())

    lab_chunks, flt_chunks = [], []
    with connect("sicdb") as conn:
        dref = q(conn, "SELECT referenceglobalid, referencevalue, referenceunit, loinc_code FROM sicdb.d_references").set_index("referenceglobalid")
        for i in tqdm(range(0, len(c), BATCH), desc="Extract SICdb events"):
            sub = c.iloc[i:i + BATCH]
            ids = sub["caseid"].astype(int).tolist()
            lo_s = np.floor(sub["win_lo_s"].values).astype(int).tolist()
            hi_s = np.ceil(sub["win_hi_s"].values).astype(int).tolist()

            lb = q(conn, """
                WITH w AS (
                    SELECT unnest(%(ids)s::int[]) AS caseid,
                           unnest(%(lo)s::int[]) AS win_lo,
                           unnest(%(hi)s::int[]) AS win_hi
                )
                SELECT l.caseid, l."offset", l.laboratoryid AS itemid, l.laboratoryvalue AS value
                FROM w
                JOIN sicdb.laboratory l ON l.caseid = w.caseid
                WHERE l.laboratoryid = ANY(%(lids)s)
                  AND l.laboratoryvalue IS NOT NULL
                  AND l."offset" >= w.win_lo AND l."offset" <= w.win_hi
            """, {"ids": ids, "lo": lo_s, "hi": hi_s, "lids": lab_ids})
            if len(lb):
                lab_chunks.append(lb)

            fl = q(conn, """
                WITH w AS (
                    SELECT unnest(%(ids)s::int[]) AS caseid,
                           unnest(%(lo)s::int[]) AS win_lo,
                           unnest(%(hi)s::int[]) AS win_hi
                )
                SELECT f.caseid, f."offset", f.dataid AS itemid, f.val AS value
                FROM w
                JOIN sicdb.data_float_h f ON f.caseid = w.caseid
                WHERE f.dataid = ANY(%(fids)s)
                  AND f.val IS NOT NULL
                  AND f."offset" >= w.win_lo AND f."offset" <= w.win_hi
            """, {"ids": ids, "lo": lo_s, "hi": hi_s, "fids": flt_ids})
            if len(fl):
                flt_chunks.append(fl)

    meta_map = c.set_index("caseid")[["t0_offset_s", "admissionyear"]]

    # Harmonize & priority-deduplicate data_float_h events
    flt_raw = pd.concat(flt_chunks, ignore_index=True)
    flt_raw["t0_offset_s"] = flt_raw["caseid"].map(meta_map["t0_offset_s"])
    flt_raw["admissionyear"] = flt_raw["caseid"].map(meta_map["admissionyear"])
    flt_raw["t_h"] = (flt_raw["offset"].astype(float) - flt_raw["t0_offset_s"]) / 3600.0
    flt_raw = flt_raw[(flt_raw["t_h"] >= -24.0) & (flt_raw["t_h"] <= 96.0)].copy()

    flt_parts = []
    for fid, (cpt, fn, prio, note) in FLOAT_MAP.items():
        g = flt_raw[flt_raw["itemid"] == fid].copy()
        if not len(g):
            continue
        v = g["value"].values.astype(float)
        if fn is not None:
            v = fn(v, g["admissionyear"].values)
        g["value"] = v
        g = g[g["value"].notna()].copy()
        if not len(g):
            continue
        g["concept"] = cpt
        g["prio"] = prio
        g["src"] = "float"
        flt_parts.append(g[["caseid", "offset", "t_h", "itemid", "src", "concept", "prio", "value"]])
    flt_all = pd.concat(flt_parts, ignore_index=True)
    n_flt_pre = len(flt_all)
    flt_dedup = (
        flt_all.sort_values(["caseid", "offset", "concept", "prio"])
        .drop_duplicates(["caseid", "offset", "concept"], keep="first")
        .drop(columns="prio")
    )
    print(f"data_float_h: {n_flt_pre:,} -> {len(flt_dedup):,} after priority deduplication ({n_flt_pre - len(flt_dedup):,} parallel-sensor duplicates dropped)")

    # Harmonize laboratory events
    lab_raw = pd.concat(lab_chunks, ignore_index=True)
    lab_raw["t0_offset_s"] = lab_raw["caseid"].map(meta_map["t0_offset_s"])
    lab_raw["admissionyear"] = lab_raw["caseid"].map(meta_map["admissionyear"])
    lab_raw["t_h"] = (lab_raw["offset"].astype(float) - lab_raw["t0_offset_s"]) / 3600.0
    lab_raw = lab_raw[(lab_raw["t_h"] >= -24.0) & (lab_raw["t_h"] <= 96.0)].copy()

    lab_parts = []
    for lid, (cpt, fn, note) in LAB_MAP.items():
        g = lab_raw[lab_raw["itemid"] == lid].copy()
        if not len(g):
            continue
        v = g["value"].values.astype(float)
        if fn is not None:
            v = fn(v, g["admissionyear"].values)
        g["value"] = v
        g = g[g["value"].notna()].copy()
        if not len(g):
            continue
        g["concept"] = cpt
        g["src"] = "lab"
        lab_parts.append(g[["caseid", "offset", "t_h", "itemid", "src", "concept", "value"]])
    lab_all = pd.concat(lab_parts, ignore_index=True)
    print(f"laboratory: {len(lab_all):,} harmonized observations")

    ev = pd.concat([flt_dedup, lab_all], ignore_index=True)

    # Filter by MIMIC-IV training [lo, hi], z-score standardize with MIMIC-IV training median/robust_sd
    audit_item, parts = [], []
    for (src, itemid), g in ev.groupby(["src", "itemid"]):
        cpt = g["concept"].iloc[0]
        r = concepts.loc[cpt]
        v = g["value"].values.astype(float)
        ok = (v >= r["lo"]) & (v <= r["hi"])
        lbl = str(dref.loc[itemid, "referencevalue"]) if itemid in dref.index else str(itemid)
        uom = str(dref.loc[itemid, "referenceunit"]) if itemid in dref.index and pd.notna(dref.loc[itemid, "referenceunit"]) else ""
        if ok.any():
            z = np.clip((v[ok] - r["median"]) / r["robust_sd"], -10.0, 10.0)
            parts.append(pd.DataFrame({
                "stay_id": g["caseid"].values[ok].astype(np.int64),
                "cid": np.int16(r["cid"]),
                "t_h": g["t_h"].values[ok].astype(np.float32),
                "value": v[ok].astype(np.float32),
                "z": z.astype(np.float32),
            }))
            q25, q50, q75 = np.percentile(v[ok], [25, 50, 75])
            shift = (q50 - r["median"]) / max(r["q75"] - r["q25"], 1e-6)
        else:
            q25 = q50 = q75 = shift = np.nan
        audit_item.append({
            "src": src,
            "sicdb_id": int(itemid),
            "sicdb_label": lbl,
            "sicdb_unit": uom,
            "concept": cpt,
            "decision": "mapped",
            "n_obs": int(len(g)),
            "n_obs_in_range": int(ok.sum()),
            "n_patients": int(g["caseid"].nunique()),
            "frac_out_of_mimic_range": round(float(1.0 - ok.mean()), 5),
            "sicdb_q25": round(float(q25), 4) if pd.notna(q25) else np.nan,
            "sicdb_median": round(float(q50), 4) if pd.notna(q50) else np.nan,
            "sicdb_q75": round(float(q75), 4) if pd.notna(q75) else np.nan,
            "mimic_median": round(float(r["median"]), 4),
            "median_shift_in_mimic_iqr": round(float(shift), 4) if pd.notna(shift) else np.nan,
        })

    out = pd.concat(parts, ignore_index=True)
    out = out[(out["t_h"] >= -24.0) & (out["t_h"] <= 96.0)].sort_values(["stay_id", "t_h", "cid"]).reset_index(drop=True)
    out.to_parquet(OUT / "events.parquet", index=False)

    audit_df = pd.DataFrame(audit_item).sort_values("n_patients", ascending=False)
    audit_df.to_csv(OUT / "alignment_audit.csv", index=False)

    # Concept-level alignment summary across all 89 transport concepts
    cid_to_name = concepts.reset_index().set_index("cid")["concept"].to_dict()
    c_rows = []
    for r_tc in tc_all.sort_values("cid").itertuples():
        cid = int(r_tc.cid)
        cpt = r_tc.concept
        mr = concepts.loc[cpt]
        sub = out[out["cid"] == cid]
        if not len(sub):
            c_rows.append({
                "cid": cid, "concept": cpt, "present": 0, "n_obs": 0, "n_patients": 0,
                "coverage_pct": 0.0, "sicdb_median": np.nan, "mimic_median": round(float(mr["median"]), 4),
                "median_shift_in_mimic_iqr": np.nan, "note": UNRECORDED_CONCEPTS.get(cpt, "zero_in_cohort"),
            })
        else:
            q50 = float(sub["value"].median())
            shift = (q50 - float(mr["median"])) / max(float(mr["q75"] - mr["q25"]), 1e-6)
            npat = int(sub["stay_id"].nunique())
            c_rows.append({
                "cid": cid, "concept": cpt, "present": 1, "n_obs": int(len(sub)), "n_patients": npat,
                "coverage_pct": round(100.0 * npat / len(c), 2), "sicdb_median": round(q50, 4),
                "mimic_median": round(float(mr["median"]), 4), "median_shift_in_mimic_iqr": round(shift, 4),
                "note": "",
            })
    c_audit = pd.DataFrame(c_rows)
    c_audit.to_csv(OUT / "alignment_by_concept.csv", index=False)

    # Build patients.parquet with exact standard columns + SAPS 3 + sensitivity flags
    t0h = c["sofa_time_min"].values.astype(float) / 60.0
    icu_los_h = (c["timeofstay"].values.astype(float) - c["icuoffset"].values.astype(float)) / 3600.0
    p = pd.DataFrame({
        "stay_id": c["caseid"].astype(int).values,
        "subject_id": c["patientid"].astype(int).values,
        "y": c["death"].astype(int).values,
        "age": c["age"].astype(float).values,
        "male": c["male"].astype(int).values,
        "t0_from_intime_h": t0h,
        "icu_out_h": icu_los_h - t0h,
        "death_h": np.where(
            c["death"].values == 1,
            (c["death_offset_s"].values.astype(float) - c["icuoffset"].values.astype(float)) / 3600.0 - t0h,
            np.nan,
        ),
        "disch_h": (c["disch_offset_s"].values.astype(float) - c["icuoffset"].values.astype(float)) / 3600.0 - t0h,
    })
    for L in LANDMARKS:
        alive = p["death_h"].isna() | (p["death_h"] > L)
        p[f"elig_{L}"] = (alive & (p["icu_out_h"] > L)).astype(int)
        p[f"y7d_{L}"] = (p["death_h"].notna() & (p["death_h"] <= L + 168.0)).astype(int)
    p["split"] = "test"

    # Append SAPS 3 and clinical sensitivity / subgroup columns
    extra_cols = [
        "saps3", "admissionyear", "hospitalunit", "hospitalunit_name", "surgicaladmissiontype_name",
        "has_sepsis_flag", "is_cardiac_surg", "is_prophylaxis_only_24h", "is_prophylaxis_only_48h",
        "is_non_surgical", "is_elective_surg", "is_urgent_surg", "is_icu_ward", "is_covid",
        "msofa_24h", "si_min",
    ]
    for col in extra_cols:
        p[col] = c[col].values

    # Integrity assertions
    assert p["stay_id"].is_unique and p["subject_id"].is_unique
    assert (out["t_h"] >= -24.0 - 1e-4).all() and (out["t_h"] <= 96.0 + 1e-4).all()
    for L in LANDMARKS:
        e = p[p[f"elig_{L}"] == 1]
        assert (e["icu_out_h"] > L).all()
        assert (e["death_h"].isna() | (e["death_h"] > L)).all()

    p.to_parquet(OUT / "patients.parquet", index=False)

    # Summary print
    tc_set = set(tc_all["concept"])
    have_set = {cid_to_name[x] for x in out["cid"].unique()}
    print(f"\nSaved data/processed/sicdb/: {len(p):,} patients, {len(out):,} events")
    print(f"Transport-schema concepts present in SICdb cohort: {len(have_set & tc_set)}/{len(tc_set)}")
    print("Missing transport concepts:", sorted(tc_set - have_set))
    present_c = c_audit[c_audit["present"] == 1]
    print(f"Median |shift_in_mimic_iqr| across present concepts: {present_c['median_shift_in_mimic_iqr'].abs().median():.3f}")
    print("\nLandmark eligibility:")
    for L in LANDMARKS:
        e = p[p[f"elig_{L}"] == 1]
        print(f"  L={L:2d}h: n={len(e):5d}, deaths={int(e['y'].sum()):4d} ({e['y'].mean():.4f}), y7d={int(e[f'y7d_{L}'].sum()):4d} ({e[f'y7d_{L}'].mean():.4f})")


if __name__ == "__main__":
    main()
