"""Step 12: NWICU (Northwestern ICU, MIMIC-IV-like schema) sepsis cohort for a third-system stress test.

NWICU lacks microbiology, GCS, urine output and arterial blood gases, so Sepsis-3 is approximated:
  suspected infection  >= 2 administrations of a systemic antibiotic within 24 h (eMAR 'Confirmed'/'Applied');
                       SI time = first administration (antibiotic-only rule, as for eICU stays without cultures)
  organ dysfunction    hourly modified SOFA (24-h rolling worst) without CNS and urine-output components:
                         coagulation (platelets), liver (bilirubin), renal (creatinine),
                         cardiovascular (MAP < 70 from charted SBP/DBP -> 1; dobutamine -> 2; any other
                         vasopressor administered -> 3),
                         respiratory surrogate from ventilatory support orders (invasive -> 3, non-invasive -> 2)
  onset t0             first hour within [SI - 48 h, SI + 24 h] with modified SOFA >= 2
Outcome: in-hospital death = discharge_location 'EXPIRED' or recorded death time during the admission
(the native hospital_expire_flag is incomplete in NWICU; deathtime also records post-discharge deaths).
One stay per patient (first qualifying stay).
Output: data/interim/nwicu_cohort.parquet, data/interim/nwicu_flow.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hgnn.db import connect  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SOFA_MAX_H = 24 * 10
BATCH = 3000
ABX = ["%cef%", "%piperacillin%", "%meropenem%", "%imipenem%", "%ertapenem%", "%ciprofloxacin%",
       "%levofloxacin%", "%moxifloxacin%", "%azithromycin%", "%doxycycline%", "%vancomycin%", "%linezolid%",
       "%daptomycin%", "%gentamicin%", "%amikacin%", "%tobramycin%", "%metronidazole%", "%clindamycin%",
       "%ampicillin%", "%amoxicillin%", "%aztreonam%", "%oxacillin%", "%nafcillin%", "%sulfamethoxazole%",
       "%tigecycline%", "%colistin%", "%polymyxin%", "%penicillin%"]
NON_SYSTEMIC = ["%ophth%", "%otic%", "%topical%", "%cream%", "%ointment%", "%eye%", "%gel%", "%inhal%", "%neb%",
                "%vaginal%", "%irrig%", "%lock%"]
PRESSORS = ["%norepinephrine%", "%epinephrine%", "%vasopressin%", "%phenylephrine%", "%dopamine%"]


def q(conn, sql, params=None):
    with conn.cursor() as cur:
        cur.execute(sql, params)
        return pd.DataFrame(cur.fetchall(), columns=[c[0] for c in cur.description])


def main():
    flow = {}
    with connect("nwicu") as conn:
        st = q(conn, """
            SELECT i.subject_id, i.hadm_id, i.stay_id, i.intime, i.outtime, i.first_careunit,
                   a.admittime, a.dischtime, a.deathtime, a.discharge_location, p.gender, p.anchor_age AS age
            FROM nw_icu.icustays i JOIN nw_hosp.admissions a USING (hadm_id)
            JOIN nw_hosp.patients p ON p.subject_id = i.subject_id""")
        flow["icu_stays"] = len(st)
        st = st[st["age"] >= 18]
        flow["adult_stays"] = len(st)
        st["death"] = ((st["discharge_location"] == "EXPIRED") |
                       (st["deathtime"].notna() & (st["deathtime"] >= st["admittime"]) &
                        (st["deathtime"] <= st["dischtime"] + pd.Timedelta(hours=1)))).astype(int)
        hadm = st["hadm_id"].astype(int).tolist()

        abx = q(conn, """SELECT hadm_id, charttime FROM nw_hosp.emar
                         WHERE event_txt IN ('Confirmed', 'Applied') AND medication ILIKE ANY(%s)
                           AND NOT medication ILIKE ANY(%s) AND hadm_id = ANY(%s)""", (ABX, NON_SYSTEMIC, hadm))
        prs = q(conn, """SELECT hadm_id, charttime, medication ILIKE '%%dobutamine%%' AS dobut FROM nw_hosp.emar
                         WHERE event_txt IN ('Confirmed', 'Applied') AND hadm_id = ANY(%s)
                           AND (medication ILIKE ANY(%s) OR medication ILIKE '%%dobutamine%%')""", (hadm, PRESSORS))
        vent = q(conn, """SELECT p.stay_id, p.starttime, COALESCE(p.endtime, p.starttime + interval '24 hours') AS endtime,
                                 d.label ILIKE '%%NON-INVASIVE%%' AS niv
                          FROM nw_icu.procedureevents p JOIN nw_icu.d_items d USING (itemid)
                          WHERE d.label IN ('MECHANICAL VENTILATION', 'NON-INVASIVE VENTILATION')""")

    # suspected infection: first antibiotic administration followed by another within 24 h
    st = st.set_index("stay_id")
    si = {}
    abx = abx.merge(st.reset_index()[["stay_id", "hadm_id", "intime", "outtime"]], on="hadm_id")
    abx["t"] = (abx["charttime"] - abx["intime"]).dt.total_seconds() / 60
    abx = abx[(abx["t"] >= -24 * 60) & (abx["charttime"] <= abx["outtime"])]
    for sid, g in abx.groupby("stay_id"):
        t = np.sort(g["t"].unique())
        ok = np.flatnonzero(np.diff(t) <= 24 * 60)
        if len(ok):
            si[sid] = t[ok[0]]
    flow["suspected_infection_stays"] = len(si)

    sids = list(si)
    found = []
    with connect("nwicu") as conn:
        for i in tqdm(range(0, len(sids), BATCH), desc="SOFA batches"):
            b = [int(x) for x in sids[i:i + BATCH]]
            lab = q(conn, """SELECT i.stay_id, (EXTRACT(EPOCH FROM (l.charttime - i.intime)) / 3600)::int AS hr,
                                    d.label, l.valuenum
                             FROM nw_icu.icustays i JOIN nw_hosp.labevents l ON l.hadm_id = i.hadm_id
                             JOIN nw_hosp.d_labitems d USING (itemid)
                             WHERE i.stay_id = ANY(%s) AND l.valuenum IS NOT NULL AND d.fluid = 'Blood'
                               AND d.label IN ('Platelet Count', 'Bilirubin, Total', 'Creatinine')
                               AND l.charttime >= i.intime AND l.charttime < i.intime + interval '240 hours'""", (b,))
            bp = q(conn, """SELECT stay_id, (EXTRACT(EPOCH FROM (charttime - intime)) / 3600)::int AS hr, itemid, valuenum
                            FROM nw_icu.chartevents c JOIN nw_icu.icustays i USING (stay_id)
                            WHERE stay_id = ANY(%s) AND itemid IN (320179, 320180, 320050, 320051)
                              AND valuenum IS NOT NULL AND charttime >= intime
                              AND charttime < intime + interval '240 hours'""", (b,))
            h = lab.pivot_table(index=["stay_id", "hr"], columns="label", values="valuenum", aggfunc="min")
            h = h.rename(columns={"Platelet Count": "plt", "Bilirubin, Total": "bili", "Creatinine": "cr"})
            if "bili" in h:  # worst bilirubin / creatinine is the maximum
                h["bili"] = lab[lab["label"] == "Bilirubin, Total"].groupby(["stay_id", "hr"])["valuenum"].max()
            if "cr" in h:
                h["cr"] = lab[lab["label"] == "Creatinine"].groupby(["stay_id", "hr"])["valuenum"].max()
            bp["kind"] = np.where(bp["itemid"].isin([320179, 320050]), "sbp", "dbp")
            bpw = bp.pivot_table(index=["stay_id", "hr"], columns="kind", values="valuenum", aggfunc="mean")
            bpw["map"] = (bpw["sbp"] + 2 * bpw["dbp"]) / 3
            h = h.join(bpw[["map"]], how="outer")
            frames = []
            for sid, sub in h.groupby(level=0):
                hrs = sub.index.get_level_values(1)
                hrs = hrs[(hrs >= 0) & (hrs < SOFA_MAX_H)]
                if not len(hrs):
                    continue
                idx = pd.MultiIndex.from_product([[sid], range(0, int(hrs.max()) + 1)], names=["stay_id", "hr"])
                frames.append(sub.reindex(idx))
            if not frames:
                continue
            h = pd.concat(frames)
            # vasopressors / ventilation per hour
            intime = st.loc[h.index.get_level_values(0).unique(), ["hadm_id", "intime"]]
            pr = prs.merge(intime.reset_index(), on="hadm_id")
            pr["hr"] = ((pr["charttime"] - pr["intime"]).dt.total_seconds() // 3600).astype(int)
            pmax = pr.groupby(["stay_id", "hr"]).agg(dobut=("dobut", "max"), n=("dobut", "size"))
            pmax["pressor"] = pr[~pr["dobut"]].groupby(["stay_id", "hr"]).size().reindex(pmax.index).fillna(0) > 0
            h["pressor"] = pmax["pressor"].reindex(h.index).fillna(False).astype(float).values
            h["dobut"] = pmax["dobut"].reindex(h.index).fillna(False).astype(float).values
            vv = vent[vent["stay_id"].isin(h.index.get_level_values(0).unique())].merge(
                intime.reset_index()[["stay_id", "intime"]], on="stay_id")
            resp = pd.Series(0.0, index=h.index)
            for r in vv.itertuples():
                a = int(max(0, (r.starttime - r.intime).total_seconds() // 3600))
                e = int(min(SOFA_MAX_H - 1, (r.endtime - r.intime).total_seconds() // 3600))
                if e < a:
                    continue
                key = [(r.stay_id, x) for x in range(a, e + 1) if (r.stay_id, x) in resp.index]
                resp.loc[key] = np.maximum(resp.loc[key].values, 2.0 if r.niv else 3.0)
            h["resp"] = resp.values
            roll = h.groupby(level=0).rolling(24, min_periods=1)
            w = pd.DataFrame({"plt": roll["plt"].min(), "bili": roll["bili"].max(), "cr": roll["cr"].max(),
                              "map": roll["map"].min(), "pressor": roll["pressor"].max(),
                              "dobut": roll["dobut"].max(), "resp": roll["resp"].max()})
            w.index = w.index.droplevel(0)

            def score(x, cuts, higher=True):
                s = np.zeros(len(x))
                for pts, c in cuts:
                    m = (x >= c) if higher else (x < c)
                    s = np.where(m & (s < pts), pts, s)
                return np.where(np.isnan(x), 0, s)

            coag = score(w["plt"].values, [(1, 150), (2, 100), (3, 50), (4, 20)], higher=False)
            liver = score(w["bili"].values, [(1, 1.2), (2, 2), (3, 6), (4, 12)])
            renal = score(w["cr"].values, [(1, 1.2), (2, 2), (3, 3.5), (4, 5)])
            cv = np.where(w["map"].values < 70, 1, 0)
            cv = np.where(w["dobut"].values > 0, 2, cv)
            cv = np.where(w["pressor"].values > 0, 3, cv)
            sofa = pd.DataFrame({"msofa_24h": coag + liver + renal + cv + w["resp"].values}, index=w.index).reset_index()
            sofa["si_min"] = sofa["stay_id"].map(si)
            end = (sofa["hr"] + 1) * 60
            hit = sofa[(end >= sofa["si_min"] - 48 * 60) & (end <= sofa["si_min"] + 24 * 60) & (sofa["msofa_24h"] >= 2)]
            first = hit.sort_values(["stay_id", "hr"]).groupby("stay_id").head(1)
            found.append(first.assign(sofa_time_min=(first["hr"] + 1) * 60))
    sep = pd.concat(found)[["stay_id", "si_min", "sofa_time_min", "msofa_24h"]]
    flow["sepsis_stays"] = len(sep)
    coh = st.reset_index().merge(sep, on="stay_id").sort_values(["subject_id", "intime"])
    coh = coh.groupby("subject_id").head(1)
    flow["first_sepsis_stay_per_patient"] = len(coh)
    flow["mortality"] = float(coh["death"].mean())
    coh.to_parquet(ROOT / "data/interim/nwicu_cohort.parquet", index=False)
    (ROOT / "data/interim/nwicu_flow.json").write_text(json.dumps(flow, indent=2))
    print(json.dumps(flow, indent=2))


if __name__ == "__main__":
    main()
