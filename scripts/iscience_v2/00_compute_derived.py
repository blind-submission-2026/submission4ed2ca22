"""Phase 4 / step 0: derived quantities that the iscience_v2 figures and tables need but that no earlier step wrote
in a uniform way. Everything is computed from the stored 3-seed prediction files (mean-logit ensembles), never
re-trained.

Outputs (results/tables/iscience_v2/derived/):
  ext_calibration.csv  cohort x model x landmark: raw and 5-fold OOF logistic-recalibrated Brier / intercept / slope /
                       O:E / ICI for eICU-CRD (159 held-out hospitals), NWICU and SICdb (identical method everywhere)
  ext_calbins.csv      decile calibration bins (raw and recalibrated) for the same + MIMIC-IV internal (fair window)
  ext_dca.csv          decision curves (net benefit raw / recalibrated, treat-all) for all cohorts
  coverage_4db.csv     share of patients with >=1 value of each of the 89 transport concepts by 24 h, four databases
  coverage_summary_4db.csv  per database x landmark: concepts never recorded / recorded in <10% of patients
  absent_concepts.csv  concepts never recorded in NWICU (16) and SICdb (6) with concept group
  table1_sicdb.csv     Table 1 column for SICdb (same definitions as scripts/10_table1.py) + extra SICdb rows
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from _style import DER, LM, ROOT  # noqa: E402

sys.path.insert(0, str(ROOT / "src"))
from hgnn.data import WINDOW_START_H, load_cohort  # noqa: E402
from hgnn.metrics import calibration_intercept_slope  # noqa: E402

RUNS = ROOT / "results/runs"
KEY = ["stay_id", "landmark"]
THR = np.round(np.arange(0.02, 0.61, 0.01), 2)

EXT = {
    "eicu": {"lgbm_plus": "tr_lgbm72_s{s}", "gnn": "tr_s1_s{s}", "grud": "tr_grud_tuned_s{s}",
             "strats": "tr_strats_tuned_s{s}"},
    "nwicu": {"lgbm_plus": "nw_lgbm72_s{s}", "gnn": "nw_s1_s{s}", "grud": "nw_grud_tuned_s{s}",
              "strats": "nw_strats_tuned_s{s}"},
    "sicdb": {m: f"SICDB:{m}" for m in ("lgbm_plus", "gnn", "grud", "strats")},
}
# internal MIMIC-IV fair-window models of results/tables/main (verified: 24-h AUROC 0.8745 / 0.8709 / 0.8681 / 0.8718)
INTERNAL = {"lgbm_plus": "lgbm72_s{s}", "gnn": "final_s1_s{s}", "grud": "hp_grud_c1_s{s}",
            "strats": "hp_strats_c2_s{s}"}


def lg(p):
    return logit(np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6))


def ens(frames):
    base = frames[0][KEY + ["y"]].copy()
    for k, d in enumerate(frames):
        base = base.merge(d[KEY + ["prob"]].rename(columns={"prob": f"p{k}"}), on=KEY)
    cols = [f"p{k}" for k in range(len(frames))]
    base["prob"] = expit(lg(base[cols].values).mean(axis=1))
    return base.drop(columns=cols)


def read(pattern, split):
    if pattern.startswith("SICDB:"):
        m = pattern.split(":")[1]
        fr = [pd.read_parquet(ROOT / f"results/tables/sicdb/preds/{m}_s{s}.parquet") for s in range(3)]
    else:
        fr = [pd.read_parquet(RUNS / pattern.format(s=s) / f"pred_{split}.parquet") for s in range(3)]
    return ens(fr)


def oof_recal(y, p, seed=0):
    lp = lg(p).reshape(-1, 1)
    out = np.zeros(len(y))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=seed).split(lp, y):
        out[va] = LogisticRegression(C=1e9, max_iter=1000).fit(lp[tr], y[tr]).predict_proba(lp[va])[:, 1]
    return out


def ici(y, p):
    # Austin & Steyerberg (2019): binary-outcome LOWESS must use it=0 (no Tukey robustness reweighting)
    from statsmodels.nonparametric.smoothers_lowess import lowess
    delta = 0.005 * float(np.ptp(p)) if len(p) > 2000 else 0.0
    sm = lowess(np.asarray(y, float), np.asarray(p, float), frac=0.3, it=0, delta=delta, return_sorted=False)
    return float(np.mean(np.abs(np.clip(sm, 0.0, 1.0) - p)))


def nb(y, p, t):
    pr = p >= t
    return np.sum(pr & (y == 1)) / len(y) - np.sum(pr & (y == 0)) / len(y) * t / (1 - t)


def task(args):
    cohort, model, L, y, p, do_recal = args
    rows, bins, dca = [], [], []
    modes = [("raw", p)]
    if do_recal:
        modes.append(("recal", oof_recal(y, p)))
    r = {"cohort": cohort, "model": model, "landmark": int(L), "n": len(y), "events": int(y.sum())}
    for mode, pv in modes:
        a, b = calibration_intercept_slope(y, pv)
        r.update({f"brier_{mode}": brier_score_loss(y, pv), f"intercept_{mode}": a, f"slope_{mode}": b,
                  f"oe_{mode}": y.sum() / pv.sum(), f"ici_{mode}": ici(y, pv)})
        q = pd.qcut(pv, 10, labels=False, duplicates="drop")
        for k in np.unique(q):
            mk = q == k
            bins.append({"cohort": cohort, "model": model, "landmark": int(L), "mode": mode, "bin": int(k),
                         "pred": pv[mk].mean(), "obs": y[mk].mean(), "n": int(mk.sum())})
    prev = y.mean()
    for t in THR:
        d = {"cohort": cohort, "model": model, "landmark": int(L), "threshold": t,
             "nb_raw": nb(y, p, t), "treat_all": prev - (1 - prev) * t / (1 - t)}
        if do_recal:
            d["nb_recal"] = nb(y, modes[1][1], t)
        dca.append(d)
    rows.append(r)
    return rows, bins, dca


def calibration():
    ept = pd.read_parquet(ROOT / "data/processed/eicu/patients.parquet")[["stay_id", "split"]]
    jobs = []
    for cohort, spec in EXT.items():
        for model, pat in spec.items():
            d = read(pat, "ext")
            if cohort == "eicu":
                d = d.merge(ept, on="stay_id")
                d = d[d["split"] == "test"]
            for L, g in d.groupby("landmark"):
                jobs.append((cohort, model, L, g["y"].values.astype(int), g["prob"].values, True))
            print(f"[load] {cohort}/{model}: {len(d)} rows", flush=True)
    for model, pat in INTERNAL.items():
        d = read(pat, "test")
        for L, g in d.groupby("landmark"):
            jobs.append(("mimic", model, L, g["y"].values.astype(int), g["prob"].values, False))
    R, B, D = [], [], []
    with ProcessPoolExecutor(12) as ex:
        for r, b, dd in ex.map(task, jobs):
            R += r
            B += b
            D += dd
    pd.DataFrame(R).to_csv(DER / "ext_calibration.csv", index=False)
    pd.DataFrame(B).to_csv(DER / "ext_calbins.csv", index=False)
    pd.DataFrame(D).to_csv(DER / "ext_dca.csv", index=False)
    print(pd.DataFrame(R).query("landmark == 24")[["cohort", "model", "slope_raw", "oe_raw", "slope_recal",
                                                       "oe_recal"]].round(3).to_string(index=False))


GROUPS = {
    "Glasgow Coma Scale": ["GCS eye", "GCS motor", "GCS verbal"],
    "Arterial blood gas": ["pH arterial", "PaO2", "PaCO2", "Base excess", "SaO2", "Carboxyhemoglobin",
                           "Methemoglobin", "Total CO2"],
    "Oxygen & ventilation": ["FiO2", "PEEP", "Peak inspiratory pressure", "Tidal volume", "O2 flow"],
    "Haemodynamic": ["Central venous pressure"],
    "Coagulation": ["INR", "PT", "PTT", "Fibrinogen"],
}


def concept_group(c):
    for g, cs in GROUPS.items():
        if c in cs:
            return g
    return "Other laboratory"


def coverage():
    names = pd.read_csv(ROOT / "data/processed/transport_concepts.csv")["concept"].tolist()
    old = pd.read_csv(ROOT / "results/tables/coverage_concepts.csv").set_index("concept")
    rows, cov = [], None
    c = load_cohort(ROOT / "data/processed/sicdb", names)
    p = c.patients
    for L in LM:
        ix = np.flatnonzero(p[f"elig_{L}"].values == 1)
        seen = np.zeros((len(ix), c.n_concepts), bool)
        nobs = np.zeros(len(ix))
        for r, i in enumerate(ix):
            cid, t, _ = c.events(i)
            m = (t >= WINDOW_START_H) & (t <= L)
            seen[r, np.unique(cid[m])] = True
            nobs[r] = m.sum()
        frac = seen.mean(0)
        rows.append({"database": "SICdb", "landmark": L, "patients": len(ix), "deaths": int(p["y"].values[ix].sum()),
                     "obs_median": np.median(nobs), "concepts_median": np.median(seen.sum(1)),
                     "concepts_never": int((frac == 0).sum()), "concepts_lt10pct": int((frac < 0.1).sum())})
        if L == 24:
            cov = pd.Series(frac, index=c.concepts["concept"].values)
    cv = old.copy()
    cv["SICdb"] = cov.reindex(cv.index).fillna(0.0)
    cv["group"] = [concept_group(x) for x in cv.index]
    cv.reset_index().to_csv(DER / "coverage_4db.csv", index=False)
    s = pd.concat([pd.read_csv(ROOT / "results/tables/coverage_summary.csv"), pd.DataFrame(rows)])
    s.to_csv(DER / "coverage_summary_4db.csv", index=False)
    allc = set(names)
    nw = set(pd.read_csv(ROOT / "data/processed/transport_concepts_nwicu.csv")["concept"])
    sc = set(pd.read_csv(ROOT / "data/processed/transport_concepts_sicdb.csv")["concept"])
    ab = [{"cohort": "NWICU", "concept": x, "group": concept_group(x)} for x in sorted(allc - nw)]
    ab += [{"cohort": "SICdb", "concept": x, "group": concept_group(x)} for x in sorted(allc - sc)]
    ab = pd.DataFrame(ab)
    ab.to_csv(DER / "absent_concepts.csv", index=False)
    print(ab.to_string(index=False))
    print(pd.DataFrame(rows).to_string(index=False))


def med_iqr(x):
    x = pd.Series(x).dropna()
    return f"{x.median():.1f} [{x.quantile(.25):.1f}–{x.quantile(.75):.1f}]"


def n_pct(m):
    return f"{int(m.sum()):,} ({100 * m.mean():.1f}%)"


def table1_sicdb():
    p = pd.read_parquet(ROOT / "data/processed/sicdb/patients.parquet")
    dead = p["y"] == 1
    rows = {
        "Patients, n": f"{len(p):,}",
        "Hospitals, n": "1",
        "Age, years": med_iqr(p["age"]),
        "Male sex": n_pct(p["male"] == 1),
        "SOFA at onset": med_iqr(p["msofa_24h"]) + " (modified)",
        "Onset after ICU admission, h": med_iqr(p["t0_from_intime_h"]),
        "ICU stay after onset, h": med_iqr(p["icu_out_h"]),
        "In-hospital death": n_pct(dead),
        "Onset to death, h (non-survivors)": med_iqr(p.loc[dead, "death_h"]),
        "Onset to discharge, h (survivors)": med_iqr(p.loc[~dead, "disch_h"]),
        "Death within 24 h of onset": n_pct(dead & (p["death_h"] <= 24)),
        "SAPS 3 at ICU admission": med_iqr(p["saps3"]),
        "Admission years": f"{int(p['admissionyear'].min())}–{int(p['admissionyear'].max())}",
        "Surgical admission (elective or urgent)": n_pct((p["is_elective_surg"] == 1) | (p["is_urgent_surg"] == 1)),
        "Cardiac surgery": n_pct(p["is_cardiac_surg"] == 1),
        "General ICU wards (CWIN/INBD)": n_pct(p["is_icu_ward"] == 1),
    }
    pd.Series(rows, name="SICdb").to_csv(DER / "table1_sicdb.csv")
    print(pd.Series(rows).to_string())
    lm = []
    for L in LM:
        el = p[p[f"elig_{L}"] == 1]
        lm.append({"cohort": "SICdb", "landmark_h": L, "eligible": len(el), "deaths": int(el["y"].sum()),
                   "mortality": el["y"].mean(), "cohort_n": len(p), "deaths_within_7d_of_L": int(el[f"y7d_{L}"].sum())})
    pd.DataFrame(lm).to_csv(DER / "landmarks_sicdb.csv", index=False)


if __name__ == "__main__":
    what = sys.argv[1:] or ["table1", "coverage", "calibration"]
    if "table1" in what:
        table1_sicdb()
    if "coverage" in what:
        coverage()
    if "calibration" in what:
        calibration()
