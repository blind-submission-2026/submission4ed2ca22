"""Step 26: do the findings on unrecorded concepts generalise beyond NWICU? (LightGBM-plus, transport schema)

A. Which concepts matter. The 16 concepts that NWICU never records are split into four groups (Glasgow Coma Scale,
   arterial blood gases, oxygen and ventilation, other). Each group is removed from the MIMIC-IV test data on its own
   and the fall in AUROC of the 89-concept model (three-seed ensemble) is estimated with a paired patient bootstrap.
B. Emulated absence in eICU-CRD. The 16 concepts are removed from the data of the 159 held-out eICU-CRD hospitals,
   which record them. The 89-concept model (seed 0, as in all eICU-CRD analyses) predicts with and without removal,
   and the model trained on the 73 other concepts (tr73_lgbm72_s0) predicts the same patients. Pooled AUROC and
   paired differences use a hospital-cluster bootstrap.
C. Natural variation between eICU-CRD hospitals. For every held-out hospital in the meta-analysis, the concepts with
   no value in any eligible patient are removed from the MIMIC-IV test data; the resulting fall in AUROC (predicted
   loss) is compared with the observed loss (MIMIC-IV AUROC minus the AUROC of that hospital).
Outputs: results/tables/missing/{groups,eicu_emulation,eicu_emulation_paired,hospital_absence,hospital_summary}.csv

  python scripts/26_missing_generalise.py [--n_boot 2000]
"""
import argparse
import re
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from hgnn.data import LANDMARKS, load_cohort  # noqa: E402
from hgnn.features import landmark_features  # noqa: E402
from hgnn.meta import cluster_bootstrap_ci, cluster_paired_diff  # noqa: E402
from hgnn.metrics import bootstrap_ci, paired_bootstrap_diff  # noqa: E402
from train_lgbm import eligible  # noqa: E402

GROUPS = {
    "Glasgow Coma Scale": ["GCS eye", "GCS motor", "GCS verbal"],
    "Arterial blood gases": ["pH arterial", "PaO2", "PaCO2", "Base excess", "Total CO2"],
    "Oxygen and ventilation": ["FiO2", "O2 flow", "Peak inspiratory pressure"],
    "Other": ["INR", "LDH", "Haptoglobin", "Bands %", "Central venous pressure"],
}
RUNS = ROOT / "results/runs"


def lg(p):
    return logit(np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6))


def clean(X):
    return X.rename(columns=lambda c: re.sub(r"[^0-9A-Za-z_]", "_", c))


def mask(X, concepts):
    X = X.copy()
    for c in concepts:
        for s in ["mean", "min", "max", "std", "last", "since_last"]:
            X[f"{c}__{s}"] = np.nan
        X[f"{c}__count"] = 0.0
    return X


def booster(run, L):
    return lgb.Booster(model_file=str(RUNS / run / "models" / f"lgbm_{L}h.txt"))


def predict(bst, X):
    """Predict with the columns the model was trained on, selected by name."""
    Xc = clean(X)
    return bst.predict(Xc[bst.feature_name()])


def gain_table(out, n_boot=2000):
    """Gain in AUROC from training on the 73 recorded concepts when the 16 others are absent, in three settings:
    MIMIC-IV test set (16 removed; three-seed ensembles, from scripts/22_missing_concepts.py), held-out eICU-CRD
    hospitals (16 removed; seed 0) and NWICU (not recorded; three-seed ensembles). Output: gain.csv"""
    key = ["stay_id", "landmark"]
    pr = pd.read_parquet(out / "preds.parquet")
    a = pr[pr["setting"] == "mimic_lgbm73"].merge(pr[pr["setting"] == "mimic_lgbm_masked"][key + ["prob"]], on=key,
                                                  suffixes=("", "_b"))
    rows = []
    for L, g in a.groupby("landmark"):
        pt, lo, hi, p = paired_bootstrap_diff(g["y"].values, g["prob"].values, g["prob_b"].values, roc_auc_score, n_boot)
        rows.append({"setting": "MIMIC-IV test set, 16 concepts removed", "landmark": L, "n": len(g), "diff": pt,
                     "lo": lo, "hi": hi, "p": p})
    if (out / "eicu_emulation_paired.csv").exists():
        e = pd.read_csv(out / "eicu_emulation_paired.csv")
        e = e[e["comparison"].str.startswith("gain from training")]
        rows += [{"setting": "Held-out eICU-CRD hospitals, 16 concepts removed", "landmark": r.landmark, "n": r.n,
                  "diff": r["diff"], "lo": r.lo, "hi": r.hi, "p": r.p} for _, r in e.iterrows()]
    n = pd.read_csv(out / "paired.csv")
    n = n[n["comparison"] == "lgbm: 73 - 89 concepts (NWICU)"]
    rows += [{"setting": "NWICU, 16 concepts not recorded", "landmark": r.landmark, "n": r.n, "diff": r["diff"],
              "lo": r.lo, "hi": r.hi, "p": r.p} for _, r in n.iterrows()]
    pd.DataFrame(rows).to_csv(out / "gain.csv", index=False)
    return pd.DataFrame(rows)


def share_table(out, n_boot=2000, seed=0):
    """Share of the loss of AUROC from MIMIC-IV to NWICU that removal of the 16 concepts reproduces in MIMIC-IV:
    (AUROC full - AUROC removed) / (AUROC full - AUROC NWICU), for LightGBM-plus and ObsGNN (three-seed ensembles).
    95% CI by bootstrap: MIMIC-IV test patients and NWICU patients are resampled independently. Output: share.csv"""
    pr = pd.read_parquet(out / "preds.parquet")
    rng = np.random.default_rng(seed)
    rows = []
    for model, nw in (("lgbm", "nwicu_lgbm89"), ("gnn", "nwicu_gnn89")):
        for L in LANDMARKS:
            f_ = pr[(pr["setting"] == f"mimic_{model}_full") & (pr["landmark"] == L)].sort_values("stay_id")
            m_ = pr[(pr["setting"] == f"mimic_{model}_masked") & (pr["landmark"] == L)].sort_values("stay_id")
            n_ = pr[(pr["setting"] == nw) & (pr["landmark"] == L)]
            assert (f_["stay_id"].values == m_["stay_id"].values).all()
            y, pf_, pm_ = f_["y"].values, f_["prob"].values, m_["prob"].values
            yn, pn = n_["y"].values, n_["prob"].values
            af, am, an = roc_auc_score(y, pf_), roc_auc_score(y, pm_), roc_auc_score(yn, pn)
            bs = []
            for _ in range(n_boot):
                i = rng.integers(0, len(y), len(y))
                k = rng.integers(0, len(yn), len(yn))
                bf = roc_auc_score(y[i], pf_[i])
                bs.append((bf - roc_auc_score(y[i], pm_[i])) / (bf - roc_auc_score(yn[k], pn[k])))
            rows.append({"model": model, "landmark": L, "loss_reproduced": af - am, "loss_total": af - an,
                         "share": (af - am) / (af - an), "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5)})
    d = pd.DataFrame(rows)
    d.to_csv(out / "share.csv", index=False)
    return d


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--n_boot", type=int, default=2000)
    a.add_argument("--gain_only", action="store_true", help="only rebuild gain.csv from existing outputs")
    args = a.parse_args()
    out = ROOT / "results/tables/missing"
    out.mkdir(parents=True, exist_ok=True)
    if args.gain_only:
        print(gain_table(out, args.n_boot).round(3).to_string(index=False))
        print(share_table(out, args.n_boot).round(3).to_string(index=False))
        return
    names89 = pd.read_csv(ROOT / "data/processed/transport_concepts.csv")["concept"].tolist()
    cov = pd.read_csv(ROOT / "results/tables/coverage_concepts.csv").set_index("concept")
    absent = sorted(set(cov.index[cov["NWICU"] == 0]) & set(names89))
    assert sorted(sum(GROUPS.values(), [])) == absent, "groups must partition the concepts NWICU never records"
    mim = load_cohort(ROOT / "data/processed/mimic", names89)
    eic = load_cohort(ROOT / "data/processed/eicu", names89)
    pe = eic.patients
    hosp = pd.read_csv(ROOT / "results/tables/transport/hospital_auroc.csv")
    hosp = hosp[(hosp["model"] == "lgbm_plus_v5_s0") & (hosp["strategy"] == "zero_shot")]
    stored = pd.read_parquet(RUNS / "tr_lgbm72_s0/pred_ext.parquet").set_index(["stay_id", "landmark"])["prob"]

    g_rows, e_rows, e_pair, h_rows = [], [], [], []
    for L in LANDMARKS:
        # ---------------- MIMIC-IV test set
        ixm = eligible(mim, "test", L)
        ym = mim.patients["y"].values[ixm]
        Xm = landmark_features(mim, ixm, L, "plus")
        b89 = [booster(f"tr_lgbm72_s{s}", L) for s in range(3)]
        ens = lambda X: expit(np.mean([lg(predict(b, X)) for b in b89], axis=0))  # noqa: E731
        p_full = ens(Xm)
        for name, concepts in list(GROUPS.items()) + [("All 16 concepts", absent)]:
            p_m = ens(mask(Xm, concepts))
            pt, lo, hi, p = paired_bootstrap_diff(ym, p_full, p_m, roc_auc_score, args.n_boot)
            g_rows.append({"group": name, "n_concepts": len(concepts), "landmark": L, "n": len(ym),
                           "auroc_full": roc_auc_score(ym, p_full), "auroc_removed": roc_auc_score(ym, p_m),
                           "loss": pt, "lo": lo, "hi": hi, "p": p})
        # ---------------- eICU-CRD held-out hospitals: emulated absence of the 16 concepts
        ie = np.flatnonzero((pe[f"elig_{L}"].values == 1) & (pe["hosp_group"].values == "heldout"))
        ye, hid, sid = pe["y"].values[ie], pe["hospitalid"].values[ie], pe["stay_id"].values[ie]
        Xe = landmark_features(eic, ie, L, "plus")
        p89 = predict(b89[0], Xe)
        ref = stored.reindex(pd.MultiIndex.from_arrays([sid, np.full(len(sid), L)])).values
        assert np.nanmax(np.abs(p89 - ref)) < 1e-9, "unmasked predictions must reproduce the stored zero-shot predictions"
        p89m = predict(b89[0], mask(Xe, absent))
        p73 = predict(booster("tr73_lgbm72_s0", L), Xe)
        for name, p in (("89 concepts, all recorded", p89), ("89 concepts, 16 removed", p89m),
                        ("73 concepts (trained without the 16)", p73)):
            lo, hi = cluster_bootstrap_ci(ye, p, hid, roc_auc_score, 1000)
            e_rows.append({"model": name, "landmark": L, "n": len(ye), "deaths": int(ye.sum()),
                           "auroc": roc_auc_score(ye, p), "lo": lo, "hi": hi})
        for name, pa, pb in (("loss from removal: all recorded minus 16 removed (89-concept model)", p89, p89m),
                             ("gain from training on recorded concepts: 73-concept model minus 89-concept model, "
                              "16 removed", p73, p89m),
                             ("73-concept model minus 89-concept model with all concepts recorded", p73, p89)):
            pt, lo, hi, p = cluster_paired_diff(ye, pa, pb, hid, roc_auc_score, 1000)
            e_pair.append({"comparison": name, "landmark": L, "n": len(ye), "diff": pt, "lo": lo, "hi": hi, "p": p})
        # ---------------- natural variation between eICU-CRD hospitals
        pres = Xe[[f"{c}__count" for c in names89]].values > 0
        base = roc_auc_score(ym, predict(b89[0], Xm))
        hl = hosp[hosp["landmark"] == L].set_index("hospitalid")
        for h in hl.index:
            m = hid == h
            miss = [c for c, v in zip(names89, pres[m].any(axis=0)) if not v]
            pl = base - roc_auc_score(ym, predict(b89[0], mask(Xm, miss))) if miss else 0.0
            h_rows.append({"hospitalid": h, "landmark": L, "n": int(m.sum()), "n_never_recorded": len(miss),
                           "predicted_loss": pl, "auroc": hl.loc[h, "auroc"], "var": hl.loc[h, "var"],
                           "observed_loss": base - hl.loc[h, "auroc"], "never_recorded": "; ".join(miss)})
        print(f"L={L}h done", flush=True)

    pd.DataFrame(g_rows).to_csv(out / "groups.csv", index=False)
    pd.DataFrame(e_rows).to_csv(out / "eicu_emulation.csv", index=False)
    pd.DataFrame(e_pair).to_csv(out / "eicu_emulation_paired.csv", index=False)
    gain_table(out, args.n_boot)
    share_table(out, args.n_boot)
    h = pd.DataFrame(h_rows)
    h.to_csv(out / "hospital_absence.csv", index=False)
    rng = np.random.default_rng(0)
    s_rows = []
    for L, d in h.groupby("landmark"):
        r = spearmanr(d["predicted_loss"], d["observed_loss"])
        bs = []
        for _ in range(2000):
            i = rng.integers(0, len(d), len(d))
            bs.append(spearmanr(d["predicted_loss"].values[i], d["observed_loss"].values[i]).correlation)
        s_rows.append({"landmark": L, "hospitals": len(d),
                       "never_recorded_median": d["n_never_recorded"].median(),
                       "never_recorded_q25": d["n_never_recorded"].quantile(0.25),
                       "never_recorded_q75": d["n_never_recorded"].quantile(0.75),
                       "predicted_loss_median": d["predicted_loss"].median(),
                       "predicted_loss_q75": d["predicted_loss"].quantile(0.75),
                       "predicted_loss_max": d["predicted_loss"].max(),
                       "observed_loss_weighted_mean": np.average(d["observed_loss"], weights=1 / d["var"]),
                       "spearman": r.correlation, "spearman_lo": np.nanpercentile(bs, 2.5),
                       "spearman_hi": np.nanpercentile(bs, 97.5), "p": r.pvalue})
    pd.DataFrame(s_rows).to_csv(out / "hospital_summary.csv", index=False)
    print(pd.DataFrame(g_rows).pivot(index="landmark", columns="group", values="loss").round(3).to_string())
    print(pd.DataFrame(e_rows).pivot(index="landmark", columns="model", values="auroc").round(3).to_string())
    print(pd.DataFrame(e_pair).round(3).to_string(index=False))
    print(pd.DataFrame(s_rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
