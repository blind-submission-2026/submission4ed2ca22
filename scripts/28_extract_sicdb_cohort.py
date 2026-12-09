"""Step 28: Extract European SICdb (Salzburg Intensive Care Database) Sepsis-3 cohort.

Operationalization aligned with MIMIC-IV / eICU-CRD / NWICU:
  - Adult stays (ageonadmission >= 18) with valid ICU LOS (timeofstay > icuoffset).
  - Time origin: `cases.icuoffset` (seconds) is ICU admission (`intime`); `cases.timeofstay` (seconds)
    is ICU discharge (`outtime`). Pre-ICU OR monitoring occurs at offset < icuoffset.
  - Suspected infection (SI): >= 2 distinct administration timestamps <= 24 h apart of the 40-drug
    audited systemic antibacterial whitelist (`hgnn.sicdb_map.SYSTEMIC_ABX_IDS`) in
    `[icuoffset - 24 h, timeofstay]`; `si_min` = first qualifying timestamp relative to `icuoffset`.
  - Organ dysfunction: hourly 5-organ modified SOFA (24-h rolling worst over first 10 ICU days,
    mimic-code thresholds; CNS/GCS omitted because SICdb does not record GCS):
      * Respiratory: PaO2 (689) / FiO2 (2283/3142/3140/684) + BGA P/F (3135) with mechanical
        ventilation from airway range (720, 3041) or ventilator float signals.
      * Coagulation: Platelets (314, 315).
      * Liver: Total bilirubin (333).
      * Cardiovascular: MAP (703, 706) + dose-based norepinephrine (773, g/h/kg -> ug/kg/min),
        dobutamine (2307), and continuous epinephrine/dopamine/vasopressin infusions (medication,
        using weightonadmission / 1000.0 kg).
      * Renal: Creatinine (367, 368) + 24-h rolling urine output (725, scored once hr >= 23 with
        >= 6 hourly observations in the 24-h window to prevent first-hour oliguria artifacts).
  - Onset t0: first ICU hour `hr >= 0` with `(hr + 1) * 60` in `[si_min - 48 h, si_min + 24 h]`
    and `msofa_24h >= 2`; `sofa_time_min = (hr + 1) * 60`.
  - Outcome: verified in-hospital mortality (`hospitaldischargetype == 3130` OR ICU death confirmed
    by pathology transfer / in-stay death offset; strictly excludes post-discharge 1-year deaths).
  - Deduplication: first qualifying Sepsis-3 stay per `patientid`.
  - Preserves native `saps3` and clinical sensitivity flags (`has_sepsis_flag`, `is_cardiac_surg`,
    `is_prophylaxis_only_24h`, `is_prophylaxis_only_48h`, `is_non_surgical`, `is_icu_ward`, `is_covid`).

Outputs:
  - data/interim/sicdb_cohort.parquet
  - data/interim/sicdb_flow.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hgnn.db import connect  # noqa: E402
from hgnn.sicdb_map import (  # noqa: E402
    AIRWAY_RANGE_IDS,
    ELECTIVE_SURG_REF_ID,
    HOSP_DEATH_TYPE,
    ICU_DEATH_STATE,
    NO_SURGERY_REF_ID,
    PATHOLOGY_UNIT,
    PROPHYLAXIS_CEPH_IDS,
    SEX_MALE_ID,
    SYSTEMIC_ABX_IDS,
    URGENT_SURG_REF_ID,
    URINE_FLOAT_ID,
    VENT_FLOAT_IDS,
    WEIGHT_G_TO_KG,
    YES_REF_ID,
    _fio2_percent,
)

SOFA_MAX_H = 24 * 10  # first 10 ICU days (matches eICU/NWICU)
BATCH = 3000


def q(conn, sql, params=None):
    with conn.cursor() as cur:
        cur.execute(sql, params)
        return pd.DataFrame(cur.fetchall(), columns=[c[0] for c in cur.description])


def score_cuts(x, cuts, higher_worse=True):
    s = np.zeros(len(x), dtype=np.float32)
    for pts, c in cuts:
        m = (x >= c) if higher_worse else (x < c)
        s = np.where(m & (s < pts), pts, s)
    return np.where(np.isnan(x), 0.0, s)


def compute_sofa_batch(conn, batch_df):
    """Compute hourly 24-h rolling 5-organ modified SOFA for a batch of SI stays."""
    ids = batch_df["caseid"].astype(int).tolist()
    icu_map = dict(zip(batch_df["caseid"].astype(int), batch_df["icuoffset"].astype(int)))
    wt_map = {}
    for r in batch_df.itertuples():
        w_kg = float(r.weightonadmission) * WEIGHT_G_TO_KG if pd.notna(r.weightonadmission) and r.weightonadmission > 0 else 75.0
        wt_map[int(r.caseid)] = np.clip(w_kg, 30.0, 250.0)

    # 1. Labs: Platelets (314,315), Bilirubin (333), Creatinine (367,368), PaO2 (689), FiO2 BGA (684), PaO2/FiO2 (3135)
    lab = q(conn, """
        SELECT l.caseid, l."offset" - c.icuoffset AS rel_s, l.laboratoryid, l.laboratoryvalue
        FROM sicdb.laboratory l
        JOIN sicdb.cases c USING (caseid)
        WHERE l.caseid = ANY(%s)
          AND l.laboratoryid IN (314, 315, 333, 367, 368, 689, 684, 3135)
          AND l.laboratoryvalue IS NOT NULL
          AND l."offset" >= c.icuoffset
          AND l."offset" < LEAST(c.timeofstay, c.icuoffset + %s)
    """, (ids, SOFA_MAX_H * 3600))

    # 2. Float signals: MAP (703,706), FiO2 (2283,3142,3140), Urine (725), Norepi/Dobut wt-adj (773,2307), Vent markers
    flt_ids = sorted({703, 706, 2283, 3142, 3140, URINE_FLOAT_ID, 773, 2307} | VENT_FLOAT_IDS)
    flt = q(conn, """
        SELECT f.caseid, f."offset" - c.icuoffset AS rel_s, f.dataid, f.val
        FROM sicdb.data_float_h f
        JOIN sicdb.cases c USING (caseid)
        WHERE f.caseid = ANY(%s)
          AND f.dataid = ANY(%s)
          AND f.val IS NOT NULL
          AND f."offset" >= c.icuoffset
          AND f."offset" < LEAST(c.timeofstay, c.icuoffset + %s)
    """, (ids, flt_ids, SOFA_MAX_H * 3600))

    # 3. Airway invasive tube ranges (720 EndotrachealTube, 3041 TrachealCannula)
    air = q(conn, """
        SELECT r.caseid, r."offset" - c.icuoffset AS start_s, r.offsetend - c.icuoffset AS end_s
        FROM sicdb.data_range r
        JOIN sicdb.cases c USING (caseid)
        WHERE r.caseid = ANY(%s)
          AND r.dataid = ANY(%s)
          AND r.offsetend > c.icuoffset
          AND r."offset" < LEAST(c.timeofstay, c.icuoffset + %s)
    """, (ids, sorted(AIRWAY_RANGE_IDS), SOFA_MAX_H * 3600))

    # 4. Continuous non-NE/dobutamine vasopressors in medication: Epinephrine (1502), Dopamine (1618), Vasopressin (1550)
    med_vaso = q(conn, """
        SELECT m.caseid, m.drugid,
               m."offset" - c.icuoffset AS start_s,
               GREATEST(m.offsetdrugend, m."offset" + 60) - c.icuoffset AS end_s,
               m.amountperminute
        FROM sicdb.medication m
        JOIN sicdb.cases c USING (caseid)
        WHERE m.caseid = ANY(%s)
          AND m.drugid IN (1502, 1618, 1550)
          AND m.issingledose = 0
          AND m.amountperminute IS NOT NULL AND m.amountperminute > 0
          AND COALESCE(m.offsetdrugend, m."offset" + 60) > c.icuoffset
          AND m."offset" < LEAST(c.timeofstay, c.icuoffset + %s)
    """, (ids, SOFA_MAX_H * 3600))

    # Build hourly aggregates per variable
    parts = {}
    if len(lab):
        lab["hr"] = (lab["rel_s"] // 3600).astype(int)
        lab = lab[(lab["hr"] >= 0) & (lab["hr"] < SOFA_MAX_H)]
        plt_df = lab[lab["laboratoryid"].isin([314, 315]) & (lab["laboratoryvalue"] > 0) & (lab["laboratoryvalue"] <= 2000)]
        bili_df = lab[(lab["laboratoryid"] == 333) & (lab["laboratoryvalue"] >= 0) & (lab["laboratoryvalue"] <= 100)]
        cr_df = lab[lab["laboratoryid"].isin([367, 368]) & (lab["laboratoryvalue"] > 0) & (lab["laboratoryvalue"] <= 30)]
        po2_df = lab[(lab["laboratoryid"] == 689) & (lab["laboratoryvalue"] >= 20) & (lab["laboratoryvalue"] <= 700)]
        pf_bga_df = lab[(lab["laboratoryid"] == 3135) & (lab["laboratoryvalue"] >= 20) & (lab["laboratoryvalue"] <= 750)]
        fio2_bga_df = lab[lab["laboratoryid"] == 684].copy()
        if len(fio2_bga_df):
            fio2_bga_df["v"] = _fio2_percent(fio2_bga_df["laboratoryvalue"].values.astype(float))
            fio2_bga_df = fio2_bga_df.dropna(subset=["v"])

        parts["plt"] = plt_df.groupby(["caseid", "hr"])["laboratoryvalue"].min()
        parts["bili"] = bili_df.groupby(["caseid", "hr"])["laboratoryvalue"].max()
        parts["cr"] = cr_df.groupby(["caseid", "hr"])["laboratoryvalue"].max()
        parts["po2"] = po2_df.groupby(["caseid", "hr"])["laboratoryvalue"].min()
        parts["pf_bga"] = pf_bga_df.groupby(["caseid", "hr"])["laboratoryvalue"].min()
    else:
        fio2_bga_df = pd.DataFrame(columns=["caseid", "hr", "v"])

    if len(flt):
        flt["hr"] = (flt["rel_s"] // 3600).astype(int)
        flt = flt[(flt["hr"] >= 0) & (flt["hr"] < SOFA_MAX_H)]
        map_df = flt[flt["dataid"].isin([703, 706]) & (flt["val"] >= 10) & (flt["val"] <= 250)]
        parts["map"] = map_df.groupby(["caseid", "hr"])["val"].min()

        uo_df = flt[(flt["dataid"] == URINE_FLOAT_ID) & (flt["val"] >= 0) & (flt["val"] <= 5000)]
        parts["uo"] = uo_df.groupby(["caseid", "hr"])["val"].sum()

        # Norepinephrine (773): g/h/kg -> ug/kg/min (x 1e6 / 60)
        ne_df = flt[(flt["dataid"] == 773) & (flt["val"] > 0)].copy()
        if len(ne_df):
            ne_df["ug_kg_min"] = ne_df["val"] * (1e6 / 60.0)
            parts["ne_rate"] = ne_df.groupby(["caseid", "hr"])["ug_kg_min"].max()

        # Dobutamine (2307): g/h/kg > 0
        dob_df = flt[(flt["dataid"] == 2307) & (flt["val"] > 0)]
        if len(dob_df):
            parts["dobut"] = dob_df.groupby(["caseid", "hr"])["val"].max().gt(0).astype(np.float32)

        # FiO2 from float channels (2283, 3142, 3140)
        fio2_flt = flt[flt["dataid"].isin([2283, 3142, 3140])].copy()
        if len(fio2_flt):
            fio2_flt["v"] = _fio2_percent(fio2_flt["val"].values.astype(float))
            fio2_flt = fio2_flt.dropna(subset=["v"])
        else:
            fio2_flt = pd.DataFrame(columns=["caseid", "hr", "v"])

        fio2_comb = pd.concat(
            [fio2_flt[["caseid", "hr", "v"]], fio2_bga_df[["caseid", "hr", "v"]]],
            ignore_index=True,
        )
        if len(fio2_comb):
            parts["fio2"] = fio2_comb.groupby(["caseid", "hr"])["v"].max()

        # Vent marker from ventilator float channels
        vf_df = flt[flt["dataid"].isin(VENT_FLOAT_IDS)]
        if len(vf_df):
            parts["vent_flt"] = vf_df.groupby(["caseid", "hr"]).size().gt(0).astype(np.float32)

    if not parts:
        return pd.DataFrame()

    h = pd.concat(parts, axis=1)
    h.index.names = ["caseid", "hr"]

    # Build contiguous hourly clock grid [0..max_hr] per stay
    frames = []
    for cid, sub in h.groupby(level=0):
        max_hr = int(sub.index.get_level_values(1).max())
        idx = pd.MultiIndex.from_product([[cid], range(0, max_hr + 1)], names=["caseid", "hr"])
        frames.append(sub.reindex(idx))
    h = pd.concat(frames)

    for col in ["plt", "bili", "cr", "po2", "pf_bga", "fio2", "map", "uo", "ne_rate", "dobut", "vent_flt"]:
        if col not in h.columns:
            h[col] = np.nan

    # Add airway range hours to vent indicator
    vent_s = h["vent_flt"].fillna(0.0).copy()
    if len(air):
        valid_cids = set(h.index.get_level_values(0).unique())
        max_hr_map = h.groupby(level=0).size().sub(1).to_dict()
        vent_pairs = []
        for r in air.itertuples():
            cid = int(r.caseid)
            if cid not in valid_cids:
                continue
            a = max(0, int(r.start_s // 3600))
            e = min(max_hr_map[cid], int(r.end_s // 3600))
            if e >= a:
                vent_pairs.extend((cid, x) for x in range(a, e + 1))
        if vent_pairs:
            vent_s.loc[pd.MultiIndex.from_tuples(list(set(vent_pairs)), names=["caseid", "hr"])] = 1.0
    h["vent"] = vent_s.values

    # Add continuous Epinephrine / Dopamine / Vasopressin infusions to hourly CV score
    cv_med = pd.Series(0.0, index=h.index)
    if len(med_vaso):
        valid_cids = set(h.index.get_level_values(0).unique())
        max_hr_map = h.groupby(level=0).size().sub(1).to_dict()
        med_hr_pts = {}
        for r in med_vaso.itertuples():
            cid = int(r.caseid)
            if cid not in valid_cids:
                continue
            a = max(0, int(r.start_s // 3600))
            e = min(max_hr_map[cid], int(r.end_s // 3600))
            if e < a:
                continue
            if r.drugid == 1550:  # vasopressin continuous
                pts = 3.0
            else:
                ug_kg_min = float(r.amountperminute) * 1e6 / wt_map[cid]
                if r.drugid == 1502:  # epinephrine
                    pts = 4.0 if ug_kg_min > 0.1 else 3.0
                else:  # dopamine (1618)
                    pts = 4.0 if ug_kg_min > 15.0 else (3.0 if ug_kg_min > 5.0 else 2.0)
            for x in range(a, e + 1):
                key = (cid, x)
                if pts > med_hr_pts.get(key, 0.0):
                    med_hr_pts[key] = pts
        if med_hr_pts:
            idx_m = pd.MultiIndex.from_tuples(list(med_hr_pts.keys()), names=["caseid", "hr"])
            cv_med.loc[idx_m] = list(med_hr_pts.values())

    # Compute hourly CV score directly before 24-h rolling max
    cv_hr = np.where(h["map"].values < 70.0, 1.0, 0.0)
    cv_hr = np.where(h["dobut"].fillna(0.0).values > 0, np.maximum(cv_hr, 2.0), cv_hr)
    ne_v = h["ne_rate"].values
    cv_hr = np.where((~np.isnan(ne_v)) & (ne_v > 0.0), np.maximum(cv_hr, 3.0), cv_hr)
    cv_hr = np.where((~np.isnan(ne_v)) & (ne_v > 0.1), 4.0, cv_hr)
    cv_hr = np.maximum(cv_hr, cv_med.values)
    h["cv_hr"] = cv_hr

    # Compute hourly P/F ratio (forward-fill FiO2 up to 6 hours within each stay; combine with BGA P/F 3135)
    fio2_ff = h.groupby(level=0)["fio2"].ffill(limit=6)
    pf_calc = h["po2"] / (fio2_ff / 100.0)
    pf_calc = pf_calc.where((pf_calc >= 20.0) & (pf_calc <= 750.0))
    h["pf"] = np.fmin(pf_calc.values, h["pf_bga"].values)  # fmin ignores NaN

    # 24-hour rolling worst per stay
    roll = h.groupby(level=0).rolling(24, min_periods=1)
    w = pd.DataFrame({
        "plt": roll["plt"].min(),
        "bili": roll["bili"].max(),
        "cr": roll["cr"].max(),
        "pf": roll["pf"].min(),
        "vent": roll["vent"].max(),
        "cv": roll["cv_hr"].max(),
        "uo_sum": roll["uo"].sum(),
        "uo_cnt": roll["uo"].count(),
    })
    w.index = w.index.droplevel(0)
    hrs = w.index.get_level_values(1).values

    resp = score_cuts(w["pf"].values, [(1, 400.0), (2, 300.0)], higher_worse=False)
    resp = np.where((w["vent"].values > 0) & (w["pf"].values < 200.0), np.maximum(resp, 3.0), resp)
    resp = np.where((w["vent"].values > 0) & (w["pf"].values < 100.0), 4.0, resp)
    coag = score_cuts(w["plt"].values, [(1, 150.0), (2, 100.0), (3, 50.0), (4, 20.0)], higher_worse=False)
    liver = score_cuts(w["bili"].values, [(1, 1.2), (2, 2.0), (3, 6.0), (4, 12.0)], higher_worse=True)
    cv = np.nan_to_num(w["cv"].values, nan=0.0)
    renal = score_cuts(w["cr"].values, [(1, 1.2), (2, 2.0), (3, 3.5), (4, 5.0)], higher_worse=True)
    # Only score 24-h urine output once a full 24-h ICU window has elapsed (hr >= 23) with >= 6 hourly records
    uo_valid = (hrs >= 23) & (w["uo_cnt"].values >= 6)
    renal = np.where(uo_valid & (w["uo_sum"].values < 500.0), np.maximum(renal, 3.0), renal)
    renal = np.where(uo_valid & (w["uo_sum"].values < 200.0), 4.0, renal)

    out = pd.DataFrame(
        {
            "resp": resp,
            "coag": coag,
            "liver": liver,
            "cv": cv,
            "renal": renal,
            "msofa_24h": resp + coag + liver + cv + renal,
        },
        index=w.index,
    ).reset_index()
    return out


def main():
    flow = {}
    with connect("sicdb") as conn:
        st = q(conn, """
            SELECT c.caseid, c.patientid, c.admissionyear, c.offsetafterfirstadmission,
                   c.ageonadmission AS age, c.sex, c.weightonadmission, c.heightonadmission,
                   c.icuoffset, c.timeofstay, c.saps3,
                   c.hospitaldischargetype, c.dischargestate, c.dischargeunit,
                   c.hospitaldischargeday, c.hospitalstaydays, c.offsetofdeath,
                   c.admissionformhassepsis, c.heartsurgeryadditionaldata,
                   c.surgicaladmissiontype, c.hospitalunit,
                   du.referencevalue AS hospitalunit_name,
                   ds.referencevalue AS surgicaladmissiontype_name,
                   COALESCE(cov.is_covid, 0) AS is_covid
            FROM sicdb.cases c
            LEFT JOIN sicdb.d_references du ON du.referenceglobalid = c.hospitalunit
            LEFT JOIN sicdb.d_references ds ON ds.referenceglobalid = c.surgicaladmissiontype
            LEFT JOIN (
                SELECT caseid, 1 AS is_covid
                FROM sicdb.data_ref
                WHERE fieldid = 3109 AND refid = 740
            ) cov ON cov.caseid = c.caseid
        """)
        flow["all_icu_stays"] = int(len(st))
        flow["unique_patients_all"] = int(st["patientid"].nunique())

        st = st[st["age"] >= 18].copy()
        flow["adult_stays"] = int(len(st))

        st = st[st["timeofstay"] > st["icuoffset"]].copy()
        flow["valid_icu_los_stays"] = int(len(st))

        # Verified in-hospital mortality (strictly excludes post-discharge 1-year deaths)
        st["death"] = (
            (st["hospitaldischargetype"] == HOSP_DEATH_TYPE)
            | ((st["dischargestate"] == ICU_DEATH_STATE) & (st["dischargeunit"] == PATHOLOGY_UNIT))
            | (
                (st["dischargestate"] == ICU_DEATH_STATE)
                & st["offsetofdeath"].notna()
                & (st["offsetofdeath"] <= st["timeofstay"] + 3600)
            )
            | (st["offsetofdeath"].notna() & (st["offsetofdeath"] <= st["timeofstay"]))
        ).astype(int)

        # Resolve death_offset_s (only when death == 1) and hospital disch_offset_s
        hdisch_s = np.where(
            st["hospitaldischargeday"].notna() & (st["hospitaldischargeday"] >= 0),
            np.maximum(st["timeofstay"].values.astype(float), st["hospitaldischargeday"].values.astype(float) * 86400.0),
            st["timeofstay"].values.astype(float),
        )
        ood = st["offsetofdeath"].values.astype(float)
        # Guard the 3 edge cases where hospitaldischargetype=3130 has a far-post-discharge offsetofdeath
        ood_valid = (~np.isnan(ood)) & (
            (~st["hospitaldischargeday"].notna().values)
            | (st["hospitaldischargeday"].values < 0)
            | (ood <= (st["hospitaldischargeday"].values.astype(float) + 2.0) * 86400.0)
        )
        fallback_death_s = np.where(st["dischargestate"].values == ICU_DEATH_STATE, st["timeofstay"].values.astype(float), hdisch_s)
        death_offset_s = np.where(st["death"].values == 1, np.where(ood_valid, ood, fallback_death_s), np.nan)
        st["death_offset_s"] = death_offset_s
        st["disch_offset_s"] = np.where(
            (st["death"].values == 1) & (~np.isnan(death_offset_s)),
            np.maximum(hdisch_s, death_offset_s),
            hdisch_s,
        )

        # Pull all systemic antibacterial administrations in [icuoffset - 24h, timeofstay]
        valid_ids = st["caseid"].astype(int).tolist()
        abx = q(conn, """
            SELECT m.caseid, m.drugid, m."offset" - c.icuoffset AS rel_s
            FROM sicdb.medication m
            JOIN sicdb.cases c USING (caseid)
            WHERE m.caseid = ANY(%s)
              AND m.drugid = ANY(%s)
              AND m."offset" >= c.icuoffset - 86400
              AND m."offset" <= c.timeofstay
        """, (valid_ids, SYSTEMIC_ABX_IDS))

        # Suspected infection: >= 2 distinct administration timestamps <= 24 h apart
        si_rows = []
        for cid, g in abx.groupby("caseid"):
            t = np.sort(g["rel_s"].unique())
            ok = np.flatnonzero(np.diff(t) <= 86400)
            if not len(ok):
                continue
            si_s = float(t[ok[0]])
            drugs_used = set(g["drugid"].unique().tolist())
            only_proph_ceph = drugs_used.issubset(PROPHYLAXIS_CEPH_IDS)
            span_h = float((t[-1] - t[0]) / 3600.0)
            si_rows.append((
                int(cid),
                si_s / 60.0,
                int(only_proph_ceph and span_h <= 24.0),
                int(only_proph_ceph and span_h <= 48.0),
                int(len(t)),
                span_h,
            ))
        si_df = pd.DataFrame(
            si_rows,
            columns=["caseid", "si_min", "is_prophylaxis_only_24h", "is_prophylaxis_only_48h", "n_abx_doses", "abx_span_h"],
        )
        flow["suspected_infection_stays"] = int(len(si_df))

        # Hourly 5-organ modified SOFA in batches
        si_meta = st[["caseid", "icuoffset", "weightonadmission"]].merge(si_df[["caseid", "si_min"]], on="caseid")
        found = []
        for i in tqdm(range(0, len(si_meta), BATCH), desc="SICdb SOFA batches"):
            b_df = si_meta.iloc[i:i + BATCH]
            sofa = compute_sofa_batch(conn, b_df)
            if sofa.empty:
                continue
            sofa = sofa.merge(b_df[["caseid", "si_min"]], on="caseid")
            end_min = (sofa["hr"] + 1) * 60.0
            inwin = (end_min >= sofa["si_min"] - 48.0 * 60.0) & (end_min <= sofa["si_min"] + 24.0 * 60.0)
            hit = sofa[inwin & (sofa["msofa_24h"] >= 2.0)].sort_values(["caseid", "hr"])
            first = hit.groupby("caseid").head(1)
            found.append(first.assign(sofa_time_min=(first["hr"] + 1) * 60.0))

    sep = pd.concat(found, ignore_index=True)[
        ["caseid", "sofa_time_min", "msofa_24h", "resp", "coag", "liver", "cv", "renal"]
    ]
    flow["sepsis3_stays"] = int(len(sep))

    coh = st.merge(si_df, on="caseid").merge(sep, on="caseid")
    coh = coh.sort_values(["patientid", "admissionyear", "offsetafterfirstadmission", "caseid"])
    coh = coh.groupby("patientid").head(1).reset_index(drop=True)

    # Sensitivity flags
    coh["male"] = (coh["sex"] == SEX_MALE_ID).astype(int)
    coh["has_sepsis_flag"] = (coh["admissionformhassepsis"] == YES_REF_ID).astype(int)
    coh["is_cardiac_surg"] = (coh["heartsurgeryadditionaldata"] == YES_REF_ID).astype(int)
    coh["is_non_surgical"] = (coh["surgicaladmissiontype"] == NO_SURGERY_REF_ID).astype(int)
    coh["is_elective_surg"] = (coh["surgicaladmissiontype"] == ELECTIVE_SURG_REF_ID).astype(int)
    coh["is_urgent_surg"] = (coh["surgicaladmissiontype"] == URGENT_SURG_REF_ID).astype(int)
    coh["is_icu_ward"] = coh["hospitalunit_name"].isin(["CWIN", "INBD"]).astype(int)

    flow["first_sepsis_stay_per_patient"] = int(len(coh))
    flow["in_hospital_deaths"] = int(coh["death"].sum())
    flow["mortality"] = round(float(coh["death"].mean()), 5)
    flow["saps3_nonnull"] = int(coh["saps3"].notna().sum())
    flow["subgroups"] = {
        "has_sepsis_flag_yes": {
            "n": int(coh["has_sepsis_flag"].sum()),
            "deaths": int(coh.loc[coh["has_sepsis_flag"] == 1, "death"].sum()),
            "mortality": round(float(coh.loc[coh["has_sepsis_flag"] == 1, "death"].mean()), 4),
        },
        "non_cardiac_surg": {
            "n": int((coh["is_cardiac_surg"] == 0).sum()),
            "deaths": int(coh.loc[coh["is_cardiac_surg"] == 0, "death"].sum()),
            "mortality": round(float(coh.loc[coh["is_cardiac_surg"] == 0, "death"].mean()), 4),
        },
        "excl_prophylaxis_only_24h": {
            "n": int((coh["is_prophylaxis_only_24h"] == 0).sum()),
            "deaths": int(coh.loc[coh["is_prophylaxis_only_24h"] == 0, "death"].sum()),
            "mortality": round(float(coh.loc[coh["is_prophylaxis_only_24h"] == 0, "death"].mean()), 4),
        },
        "excl_prophylaxis_only_48h": {
            "n": int((coh["is_prophylaxis_only_48h"] == 0).sum()),
            "deaths": int(coh.loc[coh["is_prophylaxis_only_48h"] == 0, "death"].sum()),
            "mortality": round(float(coh.loc[coh["is_prophylaxis_only_48h"] == 0, "death"].mean()), 4),
        },
        "excl_cardiac_and_prophylaxis_24h": {
            "n": int(((coh["is_cardiac_surg"] == 0) & (coh["is_prophylaxis_only_24h"] == 0)).sum()),
            "deaths": int(coh.loc[(coh["is_cardiac_surg"] == 0) & (coh["is_prophylaxis_only_24h"] == 0), "death"].sum()),
            "mortality": round(float(coh.loc[(coh["is_cardiac_surg"] == 0) & (coh["is_prophylaxis_only_24h"] == 0), "death"].mean()), 4),
        },
        "non_surgical_medical": {
            "n": int((coh["is_non_surgical"] == 1).sum()),
            "deaths": int(coh.loc[coh["is_non_surgical"] == 1, "death"].sum()),
            "mortality": round(float(coh.loc[coh["is_non_surgical"] == 1, "death"].mean()), 4),
        },
        "icu_wards_CWIN_INBD": {
            "n": int((coh["is_icu_ward"] == 1).sum()),
            "deaths": int(coh.loc[coh["is_icu_ward"] == 1, "death"].sum()),
            "mortality": round(float(coh.loc[coh["is_icu_ward"] == 1, "death"].mean()), 4),
        },
    }

    out_dir = ROOT / "data/interim"
    out_dir.mkdir(parents=True, exist_ok=True)
    coh.to_parquet(out_dir / "sicdb_cohort.parquet", index=False)
    (out_dir / "sicdb_flow.json").write_text(json.dumps(flow, indent=2))
    print(json.dumps(flow, indent=2))


if __name__ == "__main__":
    main()
