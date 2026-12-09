"""Step 30b: Counterfactual 6-concept masking on MIMIC-IV & LightGBM-plus 83-concept zero-target-data recovery on SICdb.

Mirrors scripts/22_missing_concepts.py for the European SICdb cohort:
  A. Counterfactual masking on MIMIC-IV test set (89-concept tr_lgbm72_s0..2):
       - All 6 SICdb unrecorded concepts (GCS eye/motor/verbal, Cortisol, TIBC, PT)
       - GCS-only subset (GCS eye/motor/verbal)
       - Non-GCS subset (Cortisol, TIBC, PT)
  B. Zero-target-data schema-matched retraining (83-concept tr83_lgbm72_s0..2 on MIMIC-IV only):
       - Recovery (83 - 89 concepts) on full SICdb and key clinical sensitivity subgroups
       - Internal cost (83 - 89 concepts) on MIMIC-IV test set
       - Fraction of actual MIMIC -> SICdb drop explained by the 6 unrecorded concepts (and by GCS alone)

Outputs (results/tables/missing_sicdb/):
  - auroc.csv, paired.csv, decomposition.csv, subgroup_recovery.csv, preds.parquet
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
import re
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from hgnn.data import LANDMARKS, load_cohort  # noqa: E402
from hgnn.features import landmark_features  # noqa: E402
from hgnn.metrics import bootstrap_ci, paired_bootstrap_diff  # noqa: E402
from hgnn.sicdb_map import UNRECORDED_CONCEPTS  # noqa: E402
from train_lgbm import eligible  # noqa: E402

KEY = ["stay_id", "landmark"]
MIMIC = ROOT / "data/processed/mimic"
SICDB = ROOT / "data/processed/sicdb"
OUT = ROOT / "results/tables/missing_sicdb"


def lg(p):
    return logit(np.clip(np.asarray(p, float), 1e-6, 1.0 - 1e-6))


def ens(frames):
    base = frames[0][KEY + ["y"]].copy()
    for k, d in enumerate(frames):
        base = base.merge(d[KEY + ["prob"]].rename(columns={"prob": f"p{k}"}), on=KEY)
    cols = [f"p{k}" for k in range(len(frames))]
    base["prob"] = expit(lg(base[cols].values).mean(axis=1))
    return base.drop(columns=cols)


def read_runs(pattern, split):
    return ens([pd.read_parquet(ROOT / "results/runs" / pattern.format(s=s) / f"pred_{split}.parquet") for s in range(3)])


def mask_cols(X, concepts):
    Xm = X.copy()
    for c in concepts:
        for s in ["mean", "min", "max", "std", "last", "since_last"]:
            col = f"{c}__{s}"
            if col in Xm.columns:
                Xm[col] = np.nan
        ccol = f"{c}__count"
        if ccol in Xm.columns:
            Xm[ccol] = 0.0
    Xm.columns = [re.sub(r"[^0-9A-Za-z_]", "_", c) for c in Xm.columns]
    return Xm


def lgbm_masked_sets(c89, mask_groups):
    out = {k: [] for k in ["full", *mask_groups.keys()]}
    for L in LANDMARKS:
        ix = eligible(c89, "test", L)
        X = landmark_features(c89, ix, L, "plus")
        boosters = [lgb.Booster(model_file=str(ROOT / f"results/runs/tr_lgbm72_s{s}/models/lgbm_{L}h.txt"))
                    for s in range(3)]
        y = c89.patients["y"].values[ix]
        sid = c89.patients["stay_id"].values[ix]

        X_full = X.copy()
        X_full.columns = [re.sub(r"[^0-9A-Za-z_]", "_", c) for c in X_full.columns]
        p_full = expit(np.mean([lg(b.predict(X_full)) for b in boosters], axis=0))
        out["full"].append(pd.DataFrame({"stay_id": sid, "landmark": L, "y": y, "prob": p_full}))

        for gname, cpts in mask_groups.items():
            Xm = mask_cols(X, cpts)
            pm = expit(np.mean([lg(b.predict(Xm)) for b in boosters], axis=0))
            out[gname].append(pd.DataFrame({"stay_id": sid, "landmark": L, "y": y, "prob": pm}))
        print(f"MIMIC-IV masking L={L}h n={len(ix)} done", flush=True)
    return {k: pd.concat(v, ignore_index=True) for k, v in out.items()}


def _boot_auroc_task(task):
    setting, L, y, p, n_boot = task
    lo, hi = bootstrap_ci(y, p, roc_auc_score, n_boot)
    return {
        "setting": setting, "landmark": int(L), "n": int(len(y)), "events": int(y.sum()),
        "auroc": float(roc_auc_score(y, p)), "lo": lo, "hi": hi,
    }


def _paired_task(task):
    label, L, y, pa, pb, n_boot = task
    pt, lo, hi, p = paired_bootstrap_diff(y, pa, pb, roc_auc_score, n_boot)
    return {"comparison": label, "landmark": int(L), "n": int(len(y)), "diff": pt, "lo": lo, "hi": hi, "p": p}


def _subgroup_rec_task(task):
    sname, L, y, p89, p83, n_boot = task
    a89 = float(roc_auc_score(y, p89))
    a83 = float(roc_auc_score(y, p83))
    pt, lo, hi, pval = paired_bootstrap_diff(y, p83, p89, roc_auc_score, n_boot)
    return {
        "subgroup": sname, "landmark": int(L), "n": int(len(y)), "deaths": int(y.sum()),
        "auroc_89": a89, "auroc_83": a83, "recovery": pt, "lo": lo, "hi": hi, "p": pval,
    }


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--n_boot", type=int, default=2000)
    a.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4))
    a.add_argument("--reuse_preds", action="store_true")
    args = a.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    names89 = pd.read_csv(ROOT / "data/processed/transport_concepts.csv")["concept"].tolist()
    names83 = pd.read_csv(ROOT / "data/processed/transport_concepts_sicdb.csv")["concept"].tolist()
    absent6 = sorted(set(names89) - set(names83))
    assert set(absent6) == set(UNRECORDED_CONCEPTS.keys())
    gcs3 = ["GCS eye", "GCS motor", "GCS verbal"]
    non_gcs3 = sorted(set(absent6) - set(gcs3))
    print(f"SICdb absent ({len(absent6)}): {absent6} | GCS3={gcs3} | Non-GCS3={non_gcs3}", flush=True)

    if args.reuse_preds and (OUT / "preds.parquet").exists():
        all_p = pd.read_parquet(OUT / "preds.parquet")
        preds = {k: g.drop(columns=["setting"]).reset_index(drop=True) for k, g in all_p.groupby("setting")}
        print(f"Reused {OUT / 'preds.parquet'} ({len(preds)} settings)", flush=True)
    else:
        c89 = load_cohort(MIMIC, names89)
        masked = lgbm_masked_sets(c89, {"masked_sicdb6": absent6, "masked_gcs3": gcs3, "masked_non_gcs3": non_gcs3})

        preds = {
            "mimic_lgbm89_full": masked["full"],
            "mimic_lgbm89_masked_sicdb6": masked["masked_sicdb6"],
            "mimic_lgbm89_masked_gcs3": masked["masked_gcs3"],
            "mimic_lgbm89_masked_non_gcs3": masked["masked_non_gcs3"],
            "mimic_lgbm83": read_runs("tr83_lgbm72_s{s}", "test"),
            "sicdb_lgbm89": ens([pd.read_parquet(ROOT / f"results/tables/sicdb/preds/lgbm_plus_s{s}.parquet") for s in range(3)]),
            "sicdb_lgbm83": read_runs("tr83_lgbm72_s{s}", "ext"),
            "sicdb_gnn89": ens([pd.read_parquet(ROOT / f"results/tables/sicdb/preds/gnn_s{s}.parquet") for s in range(3)]),
        }

        # Verify exact match with stored MIMIC-IV test predictions
        ref = read_runs("tr_lgbm72_s{s}", "test").merge(preds["mimic_lgbm89_full"], on=KEY, suffixes=("_ref", ""))
        max_err = float(np.abs(ref["prob"] - ref["prob_ref"]).max())
        print(f"Sanity check mimic_lgbm89_full vs stored: max |diff| = {max_err:.2e} (n={len(ref)})", flush=True)
        assert max_err < 1e-5

        pd.concat([d.assign(setting=k) for k, d in preds.items()], ignore_index=True).to_parquet(OUT / "preds.parquet", index=False)

    # 1. AUROC table (parallel)
    if args.reuse_preds and (OUT / "auroc.csv").exists():
        auroc_df = pd.read_csv(OUT / "auroc.csv")
        print(f"Reused {OUT / 'auroc.csv'} ({len(auroc_df)} rows)", flush=True)
    else:
        auroc_tasks = [
            (k, int(L), g["y"].values, g["prob"].values, 1000)
            for k, d in preds.items()
            for L, g in d.groupby("landmark")
        ]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            rows = list(ex.map(_boot_auroc_task, auroc_tasks))
        auroc_df = pd.DataFrame(rows)
        auroc_df.to_csv(OUT / "auroc.csv", index=False)

    # 2. Paired ΔAUROC comparisons (parallel)
    sic_pts = pd.read_parquet(SICDB / "patients.parquet")[[
        "stay_id", "has_sepsis_flag", "is_cardiac_surg", "is_prophylaxis_only_24h",
        "is_prophylaxis_only_48h", "is_non_surgical", "is_icu_ward", "saps3",
    ]]
    pair_specs = [
        ("MIMIC lgbm89: full - masked_sicdb6", "mimic_lgbm89_full", "mimic_lgbm89_masked_sicdb6"),
        ("MIMIC lgbm89: full - masked_gcs3", "mimic_lgbm89_full", "mimic_lgbm89_masked_gcs3"),
        ("MIMIC lgbm89: full - masked_non_gcs3", "mimic_lgbm89_full", "mimic_lgbm89_masked_non_gcs3"),
        ("MIMIC: lgbm83 - lgbm89", "mimic_lgbm83", "mimic_lgbm89_full"),
        ("SICdb: lgbm83 - lgbm89", "sicdb_lgbm83", "sicdb_lgbm89"),
        ("SICdb: lgbm83 - gnn89", "sicdb_lgbm83", "sicdb_gnn89"),
    ]
    pair_tasks = []
    for label, a_key, b_key in pair_specs:
        j = preds[a_key].merge(preds[b_key][KEY + ["prob"]], on=KEY, suffixes=("", "_b"))
        for L, g in j.groupby("landmark"):
            pair_tasks.append((label, int(L), g["y"].values, g["prob"].values, g["prob_b"].values, args.n_boot))
    # Also paired SICdb lgbm83 vs SAPS 3
    j_saps = preds["sicdb_lgbm83"].merge(sic_pts[["stay_id", "saps3"]], on="stay_id")
    for L, g in j_saps.groupby("landmark"):
        pair_tasks.append(("SICdb: lgbm83 - SAPS 3", int(L), g["y"].values, g["prob"].values, g["saps3"].values, args.n_boot))

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        paired_df = pd.DataFrame(list(ex.map(_paired_task, pair_tasks)))
    paired_df.to_csv(OUT / "paired.csv", index=False)
    print(f"Paired ΔAUROC done ({len(paired_df)} rows)", flush=True)

    # 3. Decomposition: predicted drop (6 absent, GCS3, non-GCS3) vs actual MIMIC -> SICdb drop & recovery
    piv = auroc_df.pivot(index="landmark", columns="setting", values="auroc")
    sic_j = (
        preds["sicdb_lgbm89"].rename(columns={"prob": "p89"})
        .merge(preds["sicdb_lgbm83"][KEY + ["prob"]].rename(columns={"prob": "p83"}), on=KEY)
        .merge(sic_pts, on="stay_id")
    )

    decomp = []
    for L in LANDMARKS:
        m_full = float(piv.loc[L, "mimic_lgbm89_full"])
        m_m6 = float(piv.loc[L, "mimic_lgbm89_masked_sicdb6"])
        m_gcs = float(piv.loc[L, "mimic_lgbm89_masked_gcs3"])
        m_ngcs = float(piv.loc[L, "mimic_lgbm89_masked_non_gcs3"])
        s_89 = float(piv.loc[L, "sicdb_lgbm89"])
        s_83 = float(piv.loc[L, "sicdb_lgbm83"])
        pred_drop_6 = m_full - m_m6
        pred_drop_gcs = m_full - m_gcs
        pred_drop_ngcs = m_full - m_ngcs
        actual_drop_all = m_full - s_89

        # Also check matched-acuity ICU ward subgroup (CWIN/INBD) actual drop
        g_icu = sic_j[(sic_j["landmark"] == L) & (sic_j["is_icu_ward"] == 1)]
        s_icu_89 = float(roc_auc_score(g_icu["y"], g_icu["p89"]))
        s_icu_83 = float(roc_auc_score(g_icu["y"], g_icu["p83"]))
        actual_drop_icu = m_full - s_icu_89

        decomp.append({
            "landmark": int(L),
            "mimic_89": m_full,
            "mimic_masked6": m_m6,
            "pred_drop_6": pred_drop_6,
            "pred_drop_gcs3": pred_drop_gcs,
            "pred_drop_non_gcs3": pred_drop_ngcs,
            "gcs_share_of_pred_drop_pct": 100.0 * pred_drop_gcs / max(pred_drop_6, 1e-6),
            "sicdb_all_89": s_89,
            "sicdb_all_83": s_83,
            "sicdb_all_recovery": s_83 - s_89,
            "actual_drop_all": actual_drop_all,
            "pct_explained_all": 100.0 * pred_drop_6 / actual_drop_all if actual_drop_all > 0.001 else np.nan,
            "sicdb_icu_89": s_icu_89,
            "sicdb_icu_83": s_icu_83,
            "sicdb_icu_recovery": s_icu_83 - s_icu_89,
            "actual_drop_icu": actual_drop_icu,
            "pct_explained_icu": 100.0 * pred_drop_6 / actual_drop_icu if actual_drop_icu > 0.001 else np.nan,
        })
    decomp_df = pd.DataFrame(decomp)
    decomp_df.to_csv(OUT / "decomposition.csv", index=False)

    # 4. Recovery (83 - 89) across SICdb clinical sensitivity subgroups (parallel)
    sub_defs = [
        ("all", lambda d: np.ones(len(d), dtype=bool)),
        ("admission_sepsis_yes", lambda d: d["has_sepsis_flag"] == 1),
        ("non_cardiac_surg", lambda d: d["is_cardiac_surg"] == 0),
        ("excl_prophylaxis_24h", lambda d: d["is_prophylaxis_only_24h"] == 0),
        ("excl_prophylaxis_48h", lambda d: d["is_prophylaxis_only_48h"] == 0),
        ("excl_cardiac_and_proph24", lambda d: (d["is_cardiac_surg"] == 0) & (d["is_prophylaxis_only_24h"] == 0)),
        ("non_surgical_medical", lambda d: d["is_non_surgical"] == 1),
        ("icu_wards_CWIN_INBD", lambda d: d["is_icu_ward"] == 1),
    ]
    sub_tasks = []
    for sname, mfn in sub_defs:
        sd = sic_j[mfn(sic_j)]
        for L in LANDMARKS:
            g = sd[sd["landmark"] == L]
            if len(g) < 20 or g["y"].sum() < 5:
                continue
            sub_tasks.append((sname, int(L), g["y"].values, g["p89"].values, g["p83"].values, args.n_boot))
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        sub_rec_df = pd.DataFrame(list(ex.map(_subgroup_rec_task, sub_tasks)))
    sub_rec_df.to_csv(OUT / "subgroup_recovery.csv", index=False)

    print("\n=== MIMIC-IV Masking & SICdb 83-Concept Retrain AUROC ===")
    print(piv.round(4).to_string())
    print("\n=== Decomposition: Predicted Drop vs Actual Drop & Recovery ===")
    print(decomp_df.round(4).to_string(index=False))
    print("\n=== Paired ΔAUROC Tests ===")
    print(paired_df.round(4).to_string(index=False))
    print("\n=== Subgroup Recovery (83 - 89) at all landmarks ===")
    print(sub_rec_df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
