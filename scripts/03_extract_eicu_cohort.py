"""Step 03: eICU-CRD Sepsis-3 cohort, operationalized to mirror mimiciv_derived.sepsis3.

Suspected infection (SI):
  - antibiotics: medication (non-cancelled, systemic routes), infusiondrug, treatment ('antibacterials')
  - cultures: microlab.culturetakenoffset, treatment strings containing 'cultures'
  - culture-paired rule (as MIMIC-IV): culture followed by antibiotic within 72 h, or antibiotic followed by
    culture within 24 h; SI time = earlier of the pair.
  - eICU documents cultures incompletely, so stays without any culture record use an antibiotic-only rule
    (>= 2 antibiotic records within 24 h; SI time = first). The rule used is stored in `si_mode` and the
    culture-paired subset is analysed as a sensitivity cohort.
Organ dysfunction: hourly SOFA (24-h rolling worst per component, mimic-code thresholds) from the eicu-code
pivoted tables; sofa_time = first hour within [SI - 48 h, SI + 24 h] with SOFA >= 2.
Vasopressor doses are not reliably recorded in eICU; any vasopressor infusion scores cardiovascular 3
(dobutamine alone 2).

Output: data/interim/eicu_cohort.parquet, data/interim/eicu_flow.json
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
S = "eicu_crd"
SOFA_MAX_H = 24 * 10  # hourly SOFA is computed over the first 10 ICU days
BATCH = 4000

ABX = ["%cef%", "%ceph%", "%piperacillin%", "%zosyn%", "%meropenem%", "%imipenem%", "%ertapenem%",
       "%ciprofloxacin%", "%levofloxacin%", "%moxifloxacin%", "%azithromycin%", "%clarithromycin%",
       "%doxycycline%", "%vancomycin%", "%linezolid%", "%daptomycin%", "%gentamicin%", "%amikacin%",
       "%tobramycin%", "%metronidazole%", "%flagyl%", "%clindamycin%", "%ampicillin%", "%amoxicillin%",
       "%unasyn%", "%aztreonam%", "%oxacillin%", "%nafcillin%", "%sulfamethoxazole%", "%bactrim%",
       "%tigecycline%", "%colistin%", "%polymyxin%", "%penicillin%", "%rocephin%", "%maxipime%",
       "%merrem%", "%levaquin%", "%zithromax%", "%cipro%"]
NON_SYSTEMIC_ROUTES = ["%topical%", "%ophth%", "%otic%", "%eye%", "%ear%", "%inhal%", "%neb%", "%vaginal%",
                       "%rectal%", "%irrig%"]


def q(conn, sql, params=None):
    with conn.cursor() as cur:
        cur.execute(sql, params)
        cols = [c[0] for c in cur.description]
        return pd.DataFrame(cur.fetchall(), columns=cols)


def base_stays(conn):
    df = q(conn, f"""
        SELECT patientunitstayid AS stay_id, uniquepid, patienthealthsystemstayid, hospitalid, gender, age,
               ethnicity, unitvisitnumber, hospitaldischargeyear, hospitaladmitoffset, hospitaldischargeoffset,
               hospitaldischargestatus, unitdischargeoffset, unitdischargestatus, unittype, apacheadmissiondx
        FROM {S}.patient""")
    df["age_num"] = pd.to_numeric(df["age"].replace({"> 89": "90"}), errors="coerce")
    return df


def abx_events(conn):
    med = q(conn, f"""
        SELECT patientunitstayid AS stay_id, drugstartoffset AS t FROM {S}.medication
        WHERE drugname ILIKE ANY(%s) AND COALESCE(drugordercancelled, 'No') <> 'Yes'
          AND NOT (COALESCE(routeadmin, '') ILIKE ANY(%s))""", (ABX, NON_SYSTEMIC_ROUTES))
    inf = q(conn, f"""SELECT patientunitstayid AS stay_id, infusionoffset AS t FROM {S}.infusiondrug
                      WHERE drugname ILIKE ANY(%s)""", (ABX,))
    trt = q(conn, f"""SELECT patientunitstayid AS stay_id, treatmentoffset AS t FROM {S}.treatment
                      WHERE treatmentstring ILIKE '%%antibacterials%%'""")
    return pd.concat([med, inf, trt]).dropna()


def culture_events(conn):
    mic = q(conn, f"SELECT patientunitstayid AS stay_id, culturetakenoffset AS t FROM {S}.microlab")
    trt = q(conn, f"""SELECT patientunitstayid AS stay_id, treatmentoffset AS t FROM {S}.treatment
                      WHERE treatmentstring ILIKE '%%cultures%%'""")
    return pd.concat([mic, trt]).dropna()


def suspected_infection(abx, cul):
    abx_g = {k: np.sort(v.unique()) for k, v in abx.groupby("stay_id")["t"]}
    cul_g = {k: np.sort(v.unique()) for k, v in cul.groupby("stay_id")["t"]}
    rows = []
    for sid, a in abx_g.items():
        c = cul_g.get(sid)
        si, mode = None, None
        if c is not None and len(c):
            cands = []
            for ct in c:  # culture then antibiotic within 72 h
                j = np.searchsorted(a, ct, side="left")
                if j < len(a) and a[j] <= ct + 72 * 60:
                    cands.append(ct)
            for at in a:  # antibiotic then culture within 24 h
                j = np.searchsorted(c, at, side="left")
                if j < len(c) and c[j] <= at + 24 * 60:
                    cands.append(at)
            if cands:
                si, mode = min(cands), "culture_paired"
        else:
            for i in range(len(a) - 1):
                if a[i + 1] - a[i] <= 24 * 60:
                    si, mode = a[i], "antibiotic_only"
                    break
        if si is not None:
            rows.append((sid, float(si), mode))
    return pd.DataFrame(rows, columns=["stay_id", "si_min", "si_mode"])


def _hourly(df, col, how):
    df = df.dropna(subset=[col])
    df = df[(df["chartoffset"] >= 0) & (df["chartoffset"] < SOFA_MAX_H * 60)]
    df = df.assign(hr=(df["chartoffset"] // 60).astype(int))
    g = df.groupby(["stay_id", "hr"])[col]
    return getattr(g, how)()


def sofa_hourly(conn, ids, vent):
    p = {"ids": list(map(int, ids))}
    lab = q(conn, f"""SELECT patientunitstayid AS stay_id, chartoffset, platelets, bilirubin, creatinine
                      FROM {S}.pivoted_lab WHERE patientunitstayid = ANY(%(ids)s)""", p)
    bg = q(conn, f"""SELECT patientunitstayid AS stay_id, chartoffset, pao2, fio2
                     FROM {S}.pivoted_bg WHERE patientunitstayid = ANY(%(ids)s)""", p)
    vit = q(conn, f"""SELECT patientunitstayid AS stay_id, chartoffset, COALESCE(ibp_mean, nibp_mean) AS map
                      FROM {S}.pivoted_vital WHERE patientunitstayid = ANY(%(ids)s)""", p)
    gcs = q(conn, f"""SELECT patientunitstayid AS stay_id, chartoffset, gcs
                      FROM {S}.pivoted_gcs WHERE patientunitstayid = ANY(%(ids)s)""", p)
    uo = q(conn, f"""SELECT patientunitstayid AS stay_id, chartoffset, urineoutput
                     FROM {S}.pivoted_uo WHERE patientunitstayid = ANY(%(ids)s)""", p)
    inf = q(conn, f"""SELECT patientunitstayid AS stay_id, chartoffset,
                             GREATEST(COALESCE(norepinephrine,0), COALESCE(epinephrine,0), COALESCE(dopamine,0),
                                      COALESCE(vasopressin,0), COALESCE(phenylephrine,0)) AS pressor,
                             COALESCE(dobutamine,0) AS dobut
                      FROM {S}.pivoted_infusion WHERE patientunitstayid = ANY(%(ids)s)""", p)
    trt = q(conn, f"""SELECT patientunitstayid AS stay_id, chartoffset, vasopressor AS pressor, 0 AS dobut
                      FROM {S}.pivoted_treatment_vasopressor WHERE patientunitstayid = ANY(%(ids)s)""", p)
    inf = pd.concat([inf, trt], ignore_index=True)
    for d in (lab, bg, vit, gcs, uo, inf):
        for c in d.columns[1:]:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    bg["fio2"] = np.where(bg["fio2"] > 1, bg["fio2"] / 100, bg["fio2"])
    bg["pf"] = bg["pao2"] / bg["fio2"].where(bg["fio2"] >= 0.21)

    parts = {
        "plt": _hourly(lab, "platelets", "min"), "bili": _hourly(lab, "bilirubin", "max"),
        "cr": _hourly(lab, "creatinine", "max"), "pf": _hourly(bg, "pf", "min"),
        "map": _hourly(vit, "map", "min"), "gcs": _hourly(gcs, "gcs", "min"),
        "uo": _hourly(uo, "urineoutput", "sum"), "pressor": _hourly(inf, "pressor", "max"),
        "dobut": _hourly(inf, "dobut", "max"),
    }
    h = pd.concat(parts, axis=1)
    # full hourly grid per stay so the 24-h rolling window is in clock time
    grid = []
    for sid, sub in h.groupby(level=0):
        hrs = sub.index.get_level_values(1)
        idx = pd.MultiIndex.from_product([[sid], range(0, int(hrs.max()) + 1)], names=["stay_id", "hr"])
        grid.append(sub.reindex(idx))
    if not grid:
        return pd.DataFrame()
    h = pd.concat(grid)
    v = vent.set_index(["stay_id", "hr"])["vent"] if len(vent) else None
    h["vent"] = 0 if v is None else v.reindex(h.index).fillna(0).values
    roll = h.groupby(level=0).rolling(24, min_periods=1)
    worst = pd.DataFrame({
        "plt": roll["plt"].min(), "bili": roll["bili"].max(), "cr": roll["cr"].max(), "pf": roll["pf"].min(),
        "map": roll["map"].min(), "gcs": roll["gcs"].min(), "uo": roll["uo"].sum(),
        "pressor": roll["pressor"].max(), "dobut": roll["dobut"].max(), "vent": roll["vent"].max(),
        "n_uo_h": roll["uo"].count(),
    })
    worst.index = worst.index.droplevel(0)
    w = worst

    def score(x, cuts, higher_worse=True):
        s = np.zeros(len(x))
        for pts, c in cuts:
            m = (x >= c) if higher_worse else (x < c)
            s = np.where(m & (s < pts), pts, s)
        return np.where(np.isnan(x), 0, s)

    resp = score(w["pf"].values, [(1, 400), (2, 300)], higher_worse=False)
    resp = np.where((w["vent"].values > 0) & (w["pf"].values < 200), 3, resp)
    resp = np.where((w["vent"].values > 0) & (w["pf"].values < 100), 4, resp)
    coag = score(w["plt"].values, [(1, 150), (2, 100), (3, 50), (4, 20)], higher_worse=False)
    liver = score(w["bili"].values, [(1, 1.2), (2, 2), (3, 6), (4, 12)])
    cns = score(w["gcs"].values, [(1, 15), (2, 13), (3, 10), (4, 6)], higher_worse=False)
    cv = np.where(w["map"].values < 70, 1, 0)
    cv = np.where(w["dobut"].values > 0, 2, cv)
    cv = np.where(w["pressor"].values > 0, 3, cv)
    renal = score(w["cr"].values, [(1, 1.2), (2, 2), (3, 3.5), (4, 5)])
    uo_ok = w["n_uo_h"].values > 0
    renal = np.where(uo_ok & (w["uo"].values < 500), np.maximum(renal, 3), renal)
    renal = np.where(uo_ok & (w["uo"].values < 200), 4, renal)
    out = pd.DataFrame({"resp": resp, "coag": coag, "liver": liver, "cv": cv, "cns": cns, "renal": renal},
                       index=w.index)
    out["sofa_24h"] = out.sum(axis=1)
    return out.reset_index()


def vent_hours(conn, ids):
    ev = q(conn, f"""SELECT patientunitstayid AS stay_id, chartoffset, event FROM {S}.ventilation_events
                     WHERE patientunitstayid = ANY(%s) ORDER BY 1, 2""", (list(map(int, ids)),))
    rows = []
    for sid, sub in ev.groupby("stay_id"):
        start = None
        for t, e in zip(sub["chartoffset"], sub["event"]):
            if e == "mechvent start":
                start = t
            elif e == "mechvent end" and start is not None:
                for hr in range(max(0, int(start // 60)), min(SOFA_MAX_H, int(t // 60) + 1)):
                    rows.append((sid, hr, 1))
                start = None
    return pd.DataFrame(rows, columns=["stay_id", "hr", "vent"]).drop_duplicates(["stay_id", "hr"])


def main():
    flow = {}
    with connect("eicu") as conn:
        base = base_stays(conn)
        flow["all_icu_stays"] = len(base)
        base = base[base["age_num"] >= 18]
        flow["adult_stays"] = len(base)
        base = base[base["hospitaldischargestatus"].isin(["Alive", "Expired"])]
        flow["outcome_available"] = len(base)
        base = base[base["unitdischargeoffset"] > 0]

        abx, cul = abx_events(conn), culture_events(conn)
        abx = abx[abx["stay_id"].isin(base["stay_id"])]
        si = suspected_infection(abx[(abx["t"] >= -24 * 60)], cul)
        si = si.merge(base[["stay_id", "unitdischargeoffset"]], on="stay_id")
        si = si[si["si_min"] <= si["unitdischargeoffset"]].drop(columns="unitdischargeoffset")
        flow["suspected_infection_stays"] = len(si)
        flow["si_culture_paired"] = int((si["si_mode"] == "culture_paired").sum())

        found = []
        ids = si["stay_id"].tolist()
        for i in tqdm(range(0, len(ids), BATCH), desc="SOFA batches"):
            b = ids[i:i + BATCH]
            sofa = sofa_hourly(conn, b, vent_hours(conn, b))
            if sofa.empty:
                continue
            sofa = sofa.merge(si, on="stay_id")
            end_min = (sofa["hr"] + 1) * 60
            inwin = (end_min >= sofa["si_min"] - 48 * 60) & (end_min <= sofa["si_min"] + 24 * 60)
            hit = sofa[inwin & (sofa["sofa_24h"] >= 2)].sort_values(["stay_id", "hr"])
            first = hit.groupby("stay_id").head(1)
            found.append(first.assign(sofa_time_min=(first["hr"] + 1) * 60))
        sep = pd.concat(found)[["stay_id", "si_min", "si_mode", "sofa_time_min", "sofa_24h"]]
        flow["sepsis3_stays"] = len(sep)

    coh = base.merge(sep, on="stay_id")
    coh = coh.sort_values(["uniquepid", "hospitaldischargeyear", "patienthealthsystemstayid", "unitvisitnumber"])
    coh = coh.groupby("uniquepid").head(1)
    flow["first_sepsis_stay_per_patient"] = len(coh)
    coh["death"] = (coh["hospitaldischargestatus"] == "Expired").astype(int)
    flow["hospitals"] = int(coh["hospitalid"].nunique())
    flow["mortality"] = float(coh["death"].mean())
    coh.to_parquet(ROOT / "data/interim/eicu_cohort.parquet", index=False)
    (ROOT / "data/interim/eicu_flow.json").write_text(json.dumps(flow, indent=2))
    print(json.dumps(flow, indent=2))


if __name__ == "__main__":
    main()
