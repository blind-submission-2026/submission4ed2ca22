"""Phase 0 reproducible audit: SICdb 89-concept mapping, unit harmonization, systemic antibiotic whitelist,
and in-hospital mortality / time-origin verification.

Outputs:
  - data/processed/transport_concepts_sicdb.csv                     (83 recorded transport concepts)
  - data/interim/sicdb_audit/sicdb_89_concept_mapping_audit.csv     (complete 89-row mapping & missingness audit)
  - data/interim/sicdb_audit/sicdb_antibiotic_whitelist_audit.csv   (40 included systemic ABX + excluded traps)
  - data/interim/sicdb_audit/sicdb_mortality_time_audit.json        (verified mortality & time-origin breakdown)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hgnn.db import connect  # noqa: E402
from hgnn.sicdb_map import (  # noqa: E402
    FLOAT_MAP,
    HOSP_DEATH_TYPE,
    ICU_DEATH_STATE,
    LAB_MAP,
    PATHOLOGY_UNIT,
    PROPHYLAXIS_CEPH_IDS,
    SYSTEMIC_ABX,
    SYSTEMIC_ABX_IDS,
    UNRECORDED_CONCEPTS,
)

AUDIT_DIR = ROOT / "data/interim/sicdb_audit"

EXCLUDED_DRUG_AUDIT = [
    # False-positive regex traps
    (1412, "EXCLUDED_FALSE_POSITIVE", "Thyroid hormone (trapped by naive %levo% regex)"),
    (1548, "EXCLUDED_FALSE_POSITIVE", "Calcium sensitizer inodilator (trapped by naive %levo% regex)"),
    (1416, "EXCLUDED_FALSE_POSITIVE", "Anticonvulsant (trapped by naive %levo% regex)"),
    (1419, "EXCLUDED_FALSE_POSITIVE", "Antiparkinsonian (trapped by naive %levo% regex)"),
    (1885, "EXCLUDED_FALSE_POSITIVE", "Antiparkinsonian (trapped by naive %levo% regex)"),
    (1728, "EXCLUDED_FALSE_POSITIVE", "Antiparkinsonian (trapped by naive %levo% regex)"),
    (1490, "EXCLUDED_FALSE_POSITIVE", "Antipsychotic (trapped by naive %levo% regex)"),
    (2008, "EXCLUDED_FALSE_POSITIVE", "Antihistamine (trapped by naive %levo% regex)"),
    # Prokinetic low-dose erythromycin
    (1431, "EXCLUDED_PROKINETIC", "99.9% given at 100-125 mg IV as GI prokinetic (motilin agonist), not antibacterial"),
    # Non-absorbable oral gut agents
    (1809, "EXCLUDED_NON_SYSTEMIC", "Non-absorbable oral gut antibiotic (hepatic encephalopathy prophylaxis)"),
    (1486, "EXCLUDED_NON_SYSTEMIC", "Non-absorbable oral aminoglycoside (gut decontamination/HE)"),
    # Topical / drops / irrigation
    (1543, "EXCLUDED_TOPICAL_DROPS", "Ophthalmic/otic drops (unit=drops)"),
    (1927, "EXCLUDED_TOPICAL_DROPS", "Ophthalmic/otic drops (unit=drops)"),
    (1781, "EXCLUDED_TOPICAL_ORAL", "Oral suspension (unit=ml, Ampho-Moronal for oral thrush)"),
    (1636, "EXCLUDED_TOPICAL", "Topical antifungal paste (Mycostatin Zinkoxid Paste)"),
    (1919, "EXCLUDED_ANTISEPTIC", "Topical/oral antiseptic (Chlorhexidin)"),
    (2146, "EXCLUDED_IRRIGATION", "Fluid category: Rifampicin+NaCl irrigation solution (Spuelloesung)"),
    # Ambiguous unlisted bucket
    (1586, "EXCLUDED_UNLISTED_AMBIGUOUS", "Unlisted anti-infective bucket (only 21 cases lack a named systemic antibacterial)"),
    # Systemic antifungals (excluded to match MIMIC-IV/eICU/NWICU antibacterial definitions)
    (1466, "EXCLUDED_ANTIFUNGAL", "Echinocandin antifungal (aligned with MIMIC/eICU/NWICU antibacterial-only rule)"),
    (1465, "EXCLUDED_ANTIFUNGAL", "Azole antifungal"),
    (1464, "EXCLUDED_ANTIFUNGAL", "Echinocandin antifungal"),
    (1579, "EXCLUDED_ANTIFUNGAL", "Azole antifungal"),
    (1716, "EXCLUDED_ANTIFUNGAL", "Azole antifungal"),
    (1856, "EXCLUDED_ANTIFUNGAL", "Echinocandin antifungal"),
    (1463, "EXCLUDED_ANTIFUNGAL", "Liposomal amphotericin B antifungal"),
    # Antivirals & antimycobacterials
    (1669, "EXCLUDED_ANTIVIRAL", "Antiviral"),
    (1467, "EXCLUDED_ANTIVIRAL", "Antiviral"),
    (1921, "EXCLUDED_ANTIVIRAL", "Antiviral (influenza)"),
    (1668, "EXCLUDED_ANTIVIRAL", "Antiviral (CMV)"),
    (1604, "EXCLUDED_ANTIVIRAL", "Antiviral (CMV)"),
    (1839, "EXCLUDED_ANTIMYCOBACTERIAL", "Antituberculous drug"),
    (1993, "EXCLUDED_ANTIMYCOBACTERIAL", "Antituberculous drug"),
]


def query_df(conn, sql, params=None):
    with conn.cursor() as cur:
        cur.execute(sql, params)
        return pd.DataFrame(cur.fetchall(), columns=[c[0] for c in cur.description])


def main():
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    tc = pd.read_csv(ROOT / "data/processed/transport_concepts.csv")
    mimic_c = pd.read_csv(ROOT / "data/processed/mimic/concepts.csv").set_index("concept")
    mimic_u = pd.read_csv(ROOT / "data/processed/mimic/concept_units.csv").set_index("concept")

    # 1. Verify complete partition of 89 transport concepts
    mapped_concepts = {v[0] for v in LAB_MAP.values()} | {v[0] for v in FLOAT_MAP.values()}
    unrec_concepts = set(UNRECORDED_CONCEPTS.keys())
    all_89 = set(tc["concept"].tolist())
    assert mapped_concepts.isdisjoint(unrec_concepts), f"Overlap: {mapped_concepts & unrec_concepts}"
    assert mapped_concepts | unrec_concepts == all_89, (
        f"Missing: {all_89 - (mapped_concepts | unrec_concepts)}, Extra: {(mapped_concepts | unrec_concepts) - all_89}"
    )
    assert len(mapped_concepts) == 83 and len(unrec_concepts) == 6

    # Export data/processed/transport_concepts_sicdb.csv (exact mirror of transport_concepts_nwicu.csv)
    tc_sic = tc[tc["concept"].isin(mapped_concepts)].sort_values("cid").reset_index(drop=True)
    tc_sic.to_csv(ROOT / "data/processed/transport_concepts_sicdb.csv", index=False)
    print(f"Wrote data/processed/transport_concepts_sicdb.csv ({len(tc_sic)} concepts)")

    with connect("sicdb") as conn:
        dref = query_df(conn, "SELECT * FROM sicdb.d_references").set_index("referenceglobalid")

        # Validate every mapped item ID & antibiotic ID exists in d_references
        for lid in LAB_MAP:
            assert lid in dref.index and dref.loc[lid, "referencename"] == "Laboratory", f"Bad labid {lid}"
        for fid in FLOAT_MAP:
            assert fid in dref.index, f"Bad float dataid {fid}"
        for did in SYSTEMIC_ABX_IDS:
            assert did in dref.index and dref.loc[did, "referencename"] == "Drug", f"Bad drugid {did}"
        excluded_ids = {x[0] for x in EXCLUDED_DRUG_AUDIT}
        assert set(SYSTEMIC_ABX_IDS).isdisjoint(excluded_ids), "Whitelist overlaps excluded traps!"

        # 2. Mortality & time-origin audit across ALL 27,350 cases
        cases = query_df(conn, """
            SELECT caseid, patientid, admissionyear, ageonadmission, icuoffset, timeofstay,
                   weightonadmission, heightonadmission, saps3,
                   hospitaldischargetype, dischargestate, dischargeunit,
                   hospitaldischargeday, hospitalstaydays, offsetofdeath,
                   admissionformhassepsis, heartsurgeryadditionaldata, surgicaladmissiontype, hospitalunit
            FROM sicdb.cases
        """)
        in_hosp_death = (
            (cases["hospitaldischargetype"] == HOSP_DEATH_TYPE)
            | ((cases["dischargestate"] == ICU_DEATH_STATE) & (cases["dischargeunit"] == PATHOLOGY_UNIT))
            | (
                (cases["dischargestate"] == ICU_DEATH_STATE)
                & cases["offsetofdeath"].notna()
                & (cases["offsetofdeath"] <= cases["timeofstay"] + 3600)
            )
            | (cases["offsetofdeath"].notna() & (cases["offsetofdeath"] <= cases["timeofstay"]))
        )
        adult = cases["ageonadmission"] >= 18
        valid_los = cases["timeofstay"] > cases["icuoffset"]
        mort_audit = {
            "total_cases": int(len(cases)),
            "unique_patients": int(cases["patientid"].nunique()),
            "admission_years": [int(cases["admissionyear"].min()), int(cases["admissionyear"].max())],
            "adult_cases_ge18": int(adult.sum()),
            "valid_los_tos_gt_icuoffset": int((adult & valid_los).sum()),
            "excluded_tos_le_icuoffset_all": int((~valid_los).sum()),
            "saps3_nonnull_all": int(cases["saps3"].notna().sum()),
            "weight_unit": "grams (divide by 1000 for kg)",
            "weight_median_g_adult": float(cases.loc[adult, "weightonadmission"].median()),
            "height_unit": "cm",
            "height_median_cm_adult": float(cases.loc[adult, "heightonadmission"].median()),
            "icuoffset_nonzero_cases": int((cases["icuoffset"] > 0).sum()),
            "icuoffset_median_s": float(cases["icuoffset"].median()),
            "icu_los_median_h_adult_valid": float(
                ((cases.loc[adult & valid_los, "timeofstay"] - cases.loc[adult & valid_los, "icuoffset"]) / 3600.0).median()
            ),
            "mortality_all_cases": {
                "hospitaldischargetype_3130_sterbefall": int((cases["hospitaldischargetype"] == HOSP_DEATH_TYPE).sum()),
                "dischargestate_2215_verstorben": int((cases["dischargestate"] == ICU_DEATH_STATE).sum()),
                "any_offsetofdeath_incl_1yr_postdischarge": int(cases["offsetofdeath"].notna().sum()),
                "verified_in_hospital_death_total": int(in_hosp_death.sum()),
                "verified_in_hospital_death_rate_all": round(float(in_hosp_death.mean()), 5),
                "verified_in_hospital_death_added_beyond_3130": int((in_hosp_death & (cases["hospitaldischargetype"] != HOSP_DEATH_TYPE)).sum()),
                "post_discharge_only_deaths_excluded": int((cases["offsetofdeath"].notna() & (~in_hosp_death)).sum()),
                "dischargestate_2215_typo_survivors_excluded": int(
                    ((cases["dischargestate"] == ICU_DEATH_STATE) & (~in_hosp_death)).sum()
                ),
            },
            "admissionformhassepsis_yes_adult": int((adult & (cases["admissionformhassepsis"] == 740)).sum()),
            "heartsurgeryadditionaldata_yes_adult": int((adult & (cases["heartsurgeryadditionaldata"] == 740)).sum()),
        }
        (AUDIT_DIR / "sicdb_mortality_time_audit.json").write_text(json.dumps(mort_audit, indent=2))
        print("Wrote sicdb_mortality_time_audit.json")

        # 3. Antibiotic whitelist audit table
        audit_drug_ids = sorted(set(SYSTEMIC_ABX_IDS) | excluded_ids)
        drug_stats = query_df(conn, """
            SELECT drugid, count(*) AS n_obs, count(DISTINCT caseid) AS n_cases,
                   avg(issingledose) AS frac_single_dose,
                   percentile_cont(0.25) WITHIN GROUP (ORDER BY amount) AS p25_amt,
                   percentile_cont(0.50) WITHIN GROUP (ORDER BY amount) AS p50_amt,
                   percentile_cont(0.75) WITHIN GROUP (ORDER BY amount) AS p75_amt
            FROM sicdb.medication
            WHERE drugid = ANY(%s)
            GROUP BY drugid
        """, (audit_drug_ids,)).set_index("drugid")

        abx_rows = []
        for did in SYSTEMIC_ABX_IDS:
            name, cls = SYSTEMIC_ABX[did]
            st = drug_stats.loc[did] if did in drug_stats.index else None
            abx_rows.append({
                "drugid": did,
                "referencevalue": dref.loc[did, "referencevalue"],
                "referencename": dref.loc[did, "referencename"],
                "unit": dref.loc[did, "referenceunit"],
                "decision": "INCLUDED_SYSTEMIC_ABX",
                "drug_class": cls,
                "is_prophylaxis_candidate": did in PROPHYLAXIS_CEPH_IDS,
                "n_cases_all_db": int(st["n_cases"]) if st is not None else 0,
                "n_obs_all_db": int(st["n_obs"]) if st is not None else 0,
                "p25_amount": round(float(st["p25_amt"]), 5) if st is not None and pd.notna(st["p25_amt"]) else np.nan,
                "p50_amount": round(float(st["p50_amt"]), 5) if st is not None and pd.notna(st["p50_amt"]) else np.nan,
                "p75_amount": round(float(st["p75_amt"]), 5) if st is not None and pd.notna(st["p75_amt"]) else np.nan,
                "rationale": "Named systemic antibacterial (prophylaxis-flagged)" if did in PROPHYLAXIS_CEPH_IDS else "Named systemic antibacterial",
            })
        for did, dec, rat in EXCLUDED_DRUG_AUDIT:
            st = drug_stats.loc[did] if did in drug_stats.index else None
            abx_rows.append({
                "drugid": did,
                "referencevalue": dref.loc[did, "referencevalue"],
                "referencename": dref.loc[did, "referencename"],
                "unit": dref.loc[did, "referenceunit"],
                "decision": dec,
                "drug_class": "excluded",
                "is_prophylaxis_candidate": False,
                "n_cases_all_db": int(st["n_cases"]) if st is not None else 0,
                "n_obs_all_db": int(st["n_obs"]) if st is not None else 0,
                "p25_amount": round(float(st["p25_amt"]), 5) if st is not None and pd.notna(st["p25_amt"]) else np.nan,
                "p50_amount": round(float(st["p50_amt"]), 5) if st is not None and pd.notna(st["p50_amt"]) else np.nan,
                "p75_amount": round(float(st["p75_amt"]), 5) if st is not None and pd.notna(st["p75_amt"]) else np.nan,
                "rationale": rat,
            })
        abx_df = pd.DataFrame(abx_rows).sort_values(["decision", "n_cases_all_db"], ascending=[True, False])
        abx_df.to_csv(AUDIT_DIR / "sicdb_antibiotic_whitelist_audit.csv", index=False)
        print(f"Wrote sicdb_antibiotic_whitelist_audit.csv ({len(abx_df)} rows: {len(SYSTEMIC_ABX_IDS)} included, {len(EXCLUDED_DRUG_AUDIT)} notable exclusions)")

        # 4. Full 89-concept mapping & quantitative distribution alignment audit (on SI preview cohort)
        si_cases = query_df(conn, """
            WITH ad AS (
                SELECT caseid, admissionyear, icuoffset, timeofstay
                FROM sicdb.cases
                WHERE ageonadmission >= 18 AND timeofstay > icuoffset
            ),
            abx AS (
                SELECT DISTINCT m.caseid, m."offset" - ad.icuoffset AS rel_s
                FROM sicdb.medication m JOIN ad USING (caseid)
                WHERE m.drugid = ANY(%s)
                  AND m."offset" >= ad.icuoffset - 86400 AND m."offset" <= ad.timeofstay
            ),
            ord AS (
                SELECT caseid, rel_s, LEAD(rel_s) OVER (PARTITION BY caseid ORDER BY rel_s) - rel_s AS dt
                FROM abx
            )
            SELECT DISTINCT ad.caseid, ad.admissionyear
            FROM ord JOIN ad USING (caseid)
            WHERE dt IS NOT NULL AND dt <= 86400
        """, (SYSTEMIC_ABX_IDS,))
        si_list = si_cases["caseid"].tolist()
        yr_map = dict(zip(si_cases["caseid"], si_cases["admissionyear"]))
        si_sub = [c for c in si_list if c % 10 == 0]
        print(f"SI preview stays (>=2 systemic ABX <=24h, adult, valid LOS): {len(si_list)}")

        # Exact full-DB and SI-preview patient counts per item
        lab_ids = sorted(LAB_MAP.keys())
        flt_ids = sorted(FLOAT_MAP.keys())

        lab_all_cnt = query_df(conn, """
            SELECT laboratoryid AS itemid, count(DISTINCT caseid) AS n_cases_all
            FROM sicdb.laboratory WHERE laboratoryid = ANY(%s) AND laboratoryvalue IS NOT NULL GROUP BY 1
        """, (lab_ids,)).set_index("itemid")["n_cases_all"].to_dict()
        lab_si_cnt = query_df(conn, """
            SELECT laboratoryid AS itemid, count(DISTINCT caseid) AS n_cases_si
            FROM sicdb.laboratory WHERE laboratoryid = ANY(%s) AND caseid = ANY(%s) AND laboratoryvalue IS NOT NULL GROUP BY 1
        """, (lab_ids, si_list)).set_index("itemid")["n_cases_si"].to_dict()
        flt_all_cnt = query_df(conn, """
            SELECT dataid AS itemid, count(DISTINCT caseid) AS n_cases_all
            FROM sicdb.data_float_h WHERE dataid = ANY(%s) AND val IS NOT NULL GROUP BY 1
        """, (flt_ids,)).set_index("itemid")["n_cases_all"].to_dict()
        flt_si_cnt = query_df(conn, """
            SELECT dataid AS itemid, count(DISTINCT caseid) AS n_cases_si
            FROM sicdb.data_float_h WHERE dataid = ANY(%s) AND caseid = ANY(%s) AND val IS NOT NULL GROUP BY 1
        """, (flt_ids, si_list)).set_index("itemid")["n_cases_si"].to_dict()

        # Pull 10% SI sample for frequent items, 100% SI for rare labs (<500 SI cases)
        big_lab = [i for i in lab_ids if lab_si_cnt.get(i, 0) >= 500]
        rare_lab = [i for i in lab_ids if lab_si_cnt.get(i, 0) < 500]
        df_lab = pd.concat([
            query_df(conn, """
                SELECT caseid, "offset", laboratoryid AS itemid, laboratoryvalue AS val
                FROM sicdb.laboratory
                WHERE laboratoryid = ANY(%s) AND caseid = ANY(%s) AND laboratoryvalue IS NOT NULL
            """, (big_lab, si_sub)),
            query_df(conn, """
                SELECT caseid, "offset", laboratoryid AS itemid, laboratoryvalue AS val
                FROM sicdb.laboratory
                WHERE laboratoryid = ANY(%s) AND caseid = ANY(%s) AND laboratoryvalue IS NOT NULL
            """, (rare_lab, si_list)) if rare_lab else pd.DataFrame(columns=["caseid", "offset", "itemid", "val"]),
        ], ignore_index=True)

        df_flt = query_df(conn, """
            SELECT caseid, "offset", dataid AS itemid, val
            FROM sicdb.data_float_h
            WHERE dataid = ANY(%s) AND caseid = ANY(%s) AND val IS NOT NULL
        """, (flt_ids, si_sub))

        # Apply conversions + priority deduplication per (caseid, offset) for data_float_h
        flt_parts = []
        for fid, (cpt, fn, prio, _) in FLOAT_MAP.items():
            sub = df_flt[df_flt["itemid"] == fid].copy()
            if not len(sub):
                continue
            v = sub["val"].values.astype(float)
            if fn is not None:
                v = fn(v, sub["caseid"].map(yr_map).values)
            sub["val"] = v
            sub = sub[sub["val"].notna()]
            sub["concept"] = cpt
            sub["prio"] = prio
            flt_parts.append(sub[["caseid", "offset", "concept", "prio", "val"]])
        flt_dedup = (
            pd.concat(flt_parts, ignore_index=True)
            .sort_values(["caseid", "offset", "concept", "prio"])
            .drop_duplicates(["caseid", "offset", "concept"], keep="first")
        )

        lab_parts = []
        for lid, (cpt, fn, _) in LAB_MAP.items():
            sub = df_lab[df_lab["itemid"] == lid].copy()
            if not len(sub):
                continue
            v = sub["val"].values.astype(float)
            if fn is not None:
                v = fn(v, sub["caseid"].map(yr_map).values)
            sub["val"] = v
            sub = sub[sub["val"].notna()]
            sub["concept"] = cpt
            lab_parts.append(sub[["caseid", "offset", "concept", "val"]])
        lab_all = pd.concat(lab_parts, ignore_index=True)
        ev_all = pd.concat([flt_dedup[["concept", "val"]], lab_all[["concept", "val"]]], ignore_index=True)

        # Build concept -> items index
        cpt_labs = {}
        for lid, (cpt, _, note) in LAB_MAP.items():
            cpt_labs.setdefault(cpt, []).append((lid, note))
        cpt_flts = {}
        for fid, (cpt, _, prio, note) in FLOAT_MAP.items():
            cpt_flts.setdefault(cpt, []).append((fid, prio, note))

        rows = []
        for r_tc in tc.sort_values("cid").itertuples():
            cid = int(r_tc.cid)
            cpt = r_tc.concept
            mc = mimic_c.loc[cpt]
            mu = mimic_u.loc[cpt, "uom"]
            if cpt in UNRECORDED_CONCEPTS:
                rows.append({
                    "cid": cid,
                    "concept": cpt,
                    "mimic_uom": mu,
                    "sicdb_status": "UNRECORDED",
                    "sicdb_tables": "none",
                    "sicdb_ids": "",
                    "sicdb_labels": "",
                    "sicdb_units": "",
                    "loinc_codes": "",
                    "conversion_rule": "UNRECORDED",
                    "n_cases_all_db_max_item": 0,
                    "n_cases_si_max_item": 0,
                    "frac_out_mimic_range": np.nan,
                    "sicdb_q25": np.nan,
                    "sicdb_median": np.nan,
                    "sicdb_q75": np.nan,
                    "mimic_median": round(float(mc["median"]), 4),
                    "shift_in_mimic_iqr": np.nan,
                    "notes": UNRECORDED_CONCEPTS[cpt],
                })
                continue

            l_items = sorted(cpt_labs.get(cpt, []), key=lambda x: x[0])
            f_items = sorted(cpt_flts.get(cpt, []), key=lambda x: (x[1], x[0]))
            tables = []
            if f_items:
                tables.append("data_float_h")
            if l_items:
                tables.append("laboratory")
            ids = [x[0] for x in f_items] + [x[0] for x in l_items]
            labels = [str(dref.loc[i, "referencevalue"]) for i in ids]
            units = [str(dref.loc[i, "referenceunit"]) if pd.notna(dref.loc[i, "referenceunit"]) else "" for i in ids]
            loincs = [str(dref.loc[i, "loinc_code"]) for i in ids if pd.notna(dref.loc[i, "loinc_code"]) and str(dref.loc[i, "loinc_code"]).strip()]
            convs = list(dict.fromkeys([x[2] for x in f_items] + [x[1] for x in l_items]))
            n_all = max([flt_all_cnt.get(x[0], 0) for x in f_items] + [lab_all_cnt.get(x[0], 0) for x in l_items])
            n_si = max([flt_si_cnt.get(x[0], 0) for x in f_items] + [lab_si_cnt.get(x[0], 0) for x in l_items])

            v = ev_all.loc[ev_all["concept"] == cpt, "val"].values
            ok = (v >= mc["lo"]) & (v <= mc["hi"])
            assert ok.any(), f"No in-range values for {cpt}!"
            q25, q50, q75 = np.percentile(v[ok], [25, 50, 75])
            iqr = max(float(mc["q75"] - mc["q25"]), 1e-6)
            shift = (q50 - float(mc["median"])) / iqr
            rows.append({
                "cid": cid,
                "concept": cpt,
                "mimic_uom": mu,
                "sicdb_status": "MAPPED",
                "sicdb_tables": "+".join(tables),
                "sicdb_ids": "|".join(map(str, ids)),
                "sicdb_labels": " | ".join(labels),
                "sicdb_units": " | ".join(units),
                "loinc_codes": "|".join(dict.fromkeys(loincs)),
                "conversion_rule": " ; ".join(convs),
                "n_cases_all_db_max_item": int(n_all),
                "n_cases_si_max_item": int(n_si),
                "frac_out_mimic_range": round(float(1.0 - ok.mean()), 4),
                "sicdb_q25": round(float(q25), 4),
                "sicdb_median": round(float(q50), 4),
                "sicdb_q75": round(float(q75), 4),
                "mimic_median": round(float(mc["median"]), 4),
                "shift_in_mimic_iqr": round(float(shift), 3),
                "notes": "",
            })

        out_df = pd.DataFrame(rows)
        out_df.to_csv(AUDIT_DIR / "sicdb_89_concept_mapping_audit.csv", index=False)
        print("Wrote sicdb_89_concept_mapping_audit.csv (89 rows)")

        mapped_df = out_df[out_df["sicdb_status"] == "MAPPED"]
        print(f"\n=== Phase 0 Final Audit Verification ===")
        print(f"Mapped concepts: {len(mapped_df)}/89 | Unrecorded: {(out_df['sicdb_status'] == 'UNRECORDED').sum()}/89")
        print(f"Median |shift_in_mimic_iqr| across 83 mapped concepts: {mapped_df['shift_in_mimic_iqr'].abs().median():.3f}")
        print(f"Concepts with |shift_in_mimic_iqr| <= 0.75: {(mapped_df['shift_in_mimic_iqr'].abs() <= 0.75).sum()}/83")
        print(f"O2 flow after excluding 3143 Optiflow: med={mapped_df.loc[mapped_df['concept']=='O2 flow', 'sicdb_median'].iloc[0]} (MIMIC 4.0, shift={mapped_df.loc[mapped_df['concept']=='O2 flow', 'shift_in_mimic_iqr'].iloc[0]})")
        print(f"Tidal volume after >=50 mL & 717 fallback: med={mapped_df.loc[mapped_df['concept']=='Tidal volume', 'sicdb_median'].iloc[0]} (MIMIC 452.0, frac_out={mapped_df.loc[mapped_df['concept']=='Tidal volume', 'frac_out_mimic_range'].iloc[0]}, shift={mapped_df.loc[mapped_df['concept']=='Tidal volume', 'shift_in_mimic_iqr'].iloc[0]})")
        print(f"Free T4 after mid-2014 pmol/L->ng/dL fix: med={mapped_df.loc[mapped_df['concept']=='Thyroxine (T4), Free', 'sicdb_median'].iloc[0]} (MIMIC 1.1, frac_out={mapped_df.loc[mapped_df['concept']=='Thyroxine (T4), Free', 'frac_out_mimic_range'].iloc[0]}, shift={mapped_df.loc[mapped_df['concept']=='Thyroxine (T4), Free', 'shift_in_mimic_iqr'].iloc[0]})")
        print("\nRemaining |shift_in_mimic_iqr| > 0.75:")
        print(mapped_df[mapped_df["shift_in_mimic_iqr"].abs() > 0.75][
            ["cid", "concept", "sicdb_median", "mimic_median", "shift_in_mimic_iqr", "frac_out_mimic_range"]
        ].to_string(index=False))


if __name__ == "__main__":
    main()
