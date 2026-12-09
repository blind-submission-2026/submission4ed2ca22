"""Step 31: 5-scenario clinical EHR schema-gap stress test (3-seed LightGBM-plus, pure CPU) & pre-deployment law validation.

Tests 5 clinically realistic hospital EHR schema gaps on MIMIC-IV (internal) and 159 held-out eICU-CRD hospitals:
  1. GCS_only        (3 concepts): GCS eye, GCS motor, GCS verbal (European RASS/CAM-ICU replacement)
  2. ABG_FiO2        (7 concepts): pH arterial, PaO2, PaCO2, Base excess, Total CO2, SaO2, FiO2
  3. Vent_CVP        (5 concepts): PEEP, Peak inspiratory pressure, Tidal volume, O2 flow, Central venous pressure
  4. Coag_Lactate    (5 concepts): INR, PT, PTT, Fibrinogen, Lactate
  5. NWICU_16_broad (16 concepts): Exact 16 concepts unrecorded in NWICU (reuses tr73_lgbm72_s0..2)

For each scenario, compares 3-seed LightGBM-plus (mean logit):
  - 89-concept full (no missing schema)
  - 89-concept direct transfer under schema gap (masked)
  - Source-subset retrained on MIMIC-IV excluding the absent concepts (zero target-hospital data)

Then compiles a unified quantitative validation table ("source-predicted drop/recovery vs target-observed drop/recovery")
combining the 5 eICU-CRD 3-seed scenarios with real NWICU (16 absent) and real European SICdb (6 absent; full & ICU wards).

Outputs (results/tables/stress_test/):
  - stress_auroc.csv, stress_paired.csv, law_validation.csv, law_correlation.csv, preds.parquet
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import re
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from hgnn.data import LANDMARKS, load_cohort  # noqa: E402
from hgnn.features import landmark_features  # noqa: E402
from hgnn.meta import cluster_bootstrap_ci, cluster_paired_diff  # noqa: E402
from hgnn.metrics import bootstrap_ci, paired_bootstrap_diff  # noqa: E402
from train_lgbm import PARAMS, eligible  # noqa: E402

KEY = ["stay_id", "landmark"]
RUNS = ROOT / "results/runs"
OUT = ROOT / "results/tables/stress_test"


def lg(p):
    return logit(np.clip(np.asarray(p, float), 1e-6, 1.0 - 1e-6))


def clean(X):
    return X.rename(columns=lambda c: re.sub(r"[^0-9A-Za-z_]", "_", c))


def concept_cols(concepts):
    cols = []
    for c in concepts:
        for s in ["mean", "min", "max", "std", "last", "since_last", "count"]:
            cols.append(re.sub(r"[^0-9A-Za-z_]", "_", f"{c}__{s}"))
    return cols


def mask_clean(Xc, concepts):
    Xm = Xc.copy()
    for c in concepts:
        for s in ["mean", "min", "max", "std", "last", "since_last"]:
            col = re.sub(r"[^0-9A-Za-z_]", "_", f"{c}__{s}")
            if col in Xm.columns:
                Xm[col] = np.nan
        ccol = re.sub(r"[^0-9A-Za-z_]", "_", f"{c}__count")
        if ccol in Xm.columns:
            Xm[ccol] = 0.0
    return Xm


def ens_predict(boosters, Xc):
    ps = [lg(b.predict(Xc[b.feature_name()])) for b in boosters]
    return expit(np.mean(ps, axis=0))


def load_tr_hp(seed):
    cfg = json.loads((RUNS / f"tr_lgbm72_s{seed}/args.json").read_text())
    return dict(
        PARAMS,
        seed=seed,
        num_leaves=cfg["num_leaves"],
        learning_rate=cfg["learning_rate"],
        min_child_samples=cfg["min_child_samples"],
        feature_fraction=cfg["feature_fraction"],
        lambda_l2=cfg["lambda_l2"],
        bagging_fraction=cfg["bagging_fraction"],
    )


def _boot_mimic_auroc(task):
    sc, setting, L, y, p, n_boot = task
    lo, hi = bootstrap_ci(y, p, roc_auc_score, n_boot)
    return {"cohort": "MIMIC-IV", "scenario": sc, "setting": setting, "landmark": int(L),
            "n": int(len(y)), "deaths": int(y.sum()), "auroc": float(roc_auc_score(y, p)), "lo": lo, "hi": hi}


def _boot_eicu_auroc(task):
    sc, setting, L, y, p, hid, n_boot = task
    lo, hi = cluster_bootstrap_ci(y, p, hid, roc_auc_score, n_boot)
    return {"cohort": "eICU-CRD_159", "scenario": sc, "setting": setting, "landmark": int(L),
            "n": int(len(y)), "deaths": int(y.sum()), "auroc": float(roc_auc_score(y, p)), "lo": lo, "hi": hi}


def _boot_mimic_pair(task):
    sc, comp, L, y, pa, pb, n_boot = task
    pt, lo, hi, pv = paired_bootstrap_diff(y, pa, pb, roc_auc_score, n_boot)
    return {"cohort": "MIMIC-IV", "scenario": sc, "comparison": comp, "landmark": int(L),
            "n": int(len(y)), "diff": pt, "lo": lo, "hi": hi, "p": pv}


def _boot_eicu_pair(task):
    sc, comp, L, y, pa, pb, hid, n_boot = task
    pt, lo, hi, pv = cluster_paired_diff(y, pa, pb, hid, roc_auc_score, n_boot)
    return {"cohort": "eICU-CRD_159", "scenario": sc, "comparison": comp, "landmark": int(L),
            "n": int(len(y)), "diff": pt, "lo": lo, "hi": hi, "p": pv}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--n_boot_mimic", type=int, default=2000)
    a.add_argument("--n_boot_eicu", type=int, default=1000)
    a.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4))
    a.add_argument("--reuse_models", action="store_true", help="reuse saved tr_stress_* models if present")
    args = a.parse_args()

    t_start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    names89 = pd.read_csv(ROOT / "data/processed/transport_concepts.csv")["concept"].tolist()
    names73 = pd.read_csv(ROOT / "data/processed/transport_concepts_nwicu.csv")["concept"].tolist()
    nwicu16 = sorted(set(names89) - set(names73))

    scenarios = {
        "GCS_only": ["GCS eye", "GCS motor", "GCS verbal"],
        "ABG_FiO2": ["pH arterial", "PaO2", "PaCO2", "Base excess", "Total CO2", "SaO2", "FiO2"],
        "Vent_CVP": ["PEEP", "Peak inspiratory pressure", "Tidal volume", "O2 flow", "Central venous pressure"],
        "Coag_Lactate": ["INR", "PT", "PTT", "Fibrinogen", "Lactate"],
        "NWICU_16_broad": nwicu16,
    }
    for sname, cpts in scenarios.items():
        missing_in_89 = set(cpts) - set(names89)
        assert not missing_in_89, f"{sname} has unknown concepts: {missing_in_89}"
        print(f"Scenario {sname:15s}: {len(cpts):2d} absent -> {cpts}", flush=True)

    mim = load_cohort(ROOT / "data/processed/mimic", names89)
    eic = load_cohort(ROOT / "data/processed/eicu", names89)
    pm, pe = mim.patients, eic.patients

    # Verify stored 3-seed predictions on eICU heldout & MIMIC test
    stored_mim_te = []
    stored_eic_ext = []
    for s in range(3):
        stored_mim_te.append(pd.read_parquet(RUNS / f"tr_lgbm72_s{s}/pred_test.parquet"))
        stored_eic_ext.append(pd.read_parquet(RUNS / f"tr_lgbm72_s{s}/pred_ext.parquet"))

    def ens_stored(dfs):
        base = dfs[0][KEY + ["y"]].copy()
        for k, d in enumerate(dfs):
            base = base.merge(d[KEY + ["prob"]].rename(columns={"prob": f"p{k}"}), on=KEY)
        base["prob"] = expit(lg(base[[f"p{k}" for k in range(len(dfs))]].values).mean(axis=1))
        return base.set_index(KEY)["prob"]

    ref_mim = ens_stored(stored_mim_te)
    ref_eic = ens_stored(stored_eic_ext)

    pred_rows = []
    auroc_mim_tasks, auroc_eic_tasks = [], []
    pair_mim_tasks, pair_eic_tasks = [], []

    for L in LANDMARKS:
        tL = time.time()
        ix_tr = eligible(mim, "train", L)
        ix_va = eligible(mim, "val", L)
        ix_te = eligible(mim, "test", L)
        ie_ho = np.flatnonzero((pe[f"elig_{L}"].values == 1) & (pe["hosp_group"].values == "heldout"))

        Xm_tr = clean(landmark_features(mim, ix_tr, L, "plus"))
        Xm_va = clean(landmark_features(mim, ix_va, L, "plus"))
        Xm_te = clean(landmark_features(mim, ix_te, L, "plus"))
        Xe_ho = clean(landmark_features(eic, ie_ho, L, "plus"))

        ym_tr, ym_va, ym_te = pm["y"].values[ix_tr], pm["y"].values[ix_va], pm["y"].values[ix_te]
        sm_te = pm["stay_id"].values[ix_te]
        ye_ho, se_ho, he_ho = pe["y"].values[ie_ho], pe["stay_id"].values[ie_ho], pe["hospitalid"].values[ie_ho]

        # 89-concept full 3-seed boosters
        b89 = [lgb.Booster(model_file=str(RUNS / f"tr_lgbm72_s{s}/models/lgbm_{L}h.txt")) for s in range(3)]
        pm_full = ens_predict(b89, Xm_te)
        pe_full = ens_predict(b89, Xe_ho)

        # Sanity check exact match against stored 3-seed predictions
        err_m = float(np.nanmax(np.abs(pm_full - ref_mim.reindex(pd.MultiIndex.from_arrays([sm_te, np.full(len(sm_te), L)])).values)))
        err_e = float(np.nanmax(np.abs(pe_full - ref_eic.reindex(pd.MultiIndex.from_arrays([se_ho, np.full(len(se_ho), L)])).values)))
        assert err_m < 1e-6 and err_e < 1e-6, f"L={L}h sanity failed: err_m={err_m}, err_e={err_e}"

        auroc_mim_tasks.append(("baseline_89", "full", L, ym_te, pm_full, 1000))
        auroc_eic_tasks.append(("baseline_89", "full", L, ye_ho, pe_full, he_ho, args.n_boot_eicu))
        pred_rows.append(pd.DataFrame({"cohort": "MIMIC-IV", "scenario": "baseline_89", "setting": "full",
                                       "stay_id": sm_te, "landmark": L, "y": ym_te, "prob": pm_full}))
        pred_rows.append(pd.DataFrame({"cohort": "eICU-CRD_159", "scenario": "baseline_89", "setting": "full",
                                       "stay_id": se_ho, "landmark": L, "y": ye_ho, "prob": pe_full}))

        for sname, cpts in scenarios.items():
            # 1) Direct masked predictions (89-concept model under target gap)
            pm_mask = ens_predict(b89, mask_clean(Xm_te, cpts))
            pe_mask = ens_predict(b89, mask_clean(Xe_ho, cpts))

            # 2) Source-subset retrained boosters (3 seeds)
            if sname == "NWICU_16_broad":
                b_sub = [lgb.Booster(model_file=str(RUNS / f"tr73_lgbm72_s{s}/models/lgbm_{L}h.txt")) for s in range(3)]
            else:
                drop_c = set(concept_cols(cpts))
                keep_cols = [c for c in Xm_tr.columns if c not in drop_c]
                b_sub = []
                for s in range(3):
                    mdir = RUNS / f"tr_stress_{sname}_s{s}" / "models"
                    mpath = mdir / f"lgbm_{L}h.txt"
                    if args.reuse_models and mpath.exists():
                        b_sub.append(lgb.Booster(model_file=str(mpath)))
                    else:
                        mdir.mkdir(parents=True, exist_ok=True)
                        params = load_tr_hp(s)
                        dtr = lgb.Dataset(Xm_tr[keep_cols], ym_tr)
                        dva = lgb.Dataset(Xm_va[keep_cols], ym_va, reference=dtr)
                        bst = lgb.train(params, dtr, num_boost_round=3000, valid_sets=[dva],
                                        callbacks=[lgb.early_stopping(100, verbose=False)])
                        bst.save_model(str(mpath))
                        b_sub.append(bst)
            pm_ret = ens_predict(b_sub, Xm_te)
            pe_ret = ens_predict(b_sub, Xe_ho)

            for setting, arr_m, arr_e in [("masked_89", pm_mask, pe_mask), ("retrained_sub", pm_ret, pe_ret)]:
                auroc_mim_tasks.append((sname, setting, L, ym_te, arr_m, 1000))
                auroc_eic_tasks.append((sname, setting, L, ye_ho, arr_e, he_ho, args.n_boot_eicu))
                pred_rows.append(pd.DataFrame({"cohort": "MIMIC-IV", "scenario": sname, "setting": setting,
                                               "stay_id": sm_te, "landmark": L, "y": ym_te, "prob": arr_m}))
                pred_rows.append(pd.DataFrame({"cohort": "eICU-CRD_159", "scenario": sname, "setting": setting,
                                               "stay_id": se_ho, "landmark": L, "y": ye_ho, "prob": arr_e}))

            # Paired comparisons
            pair_mim_tasks.append((sname, "direct_drop (full - masked)", L, ym_te, pm_full, pm_mask, args.n_boot_mimic))
            pair_mim_tasks.append((sname, "recovery (retrained - masked)", L, ym_te, pm_ret, pm_mask, args.n_boot_mimic))
            pair_mim_tasks.append((sname, "internal_cost (retrained - full)", L, ym_te, pm_ret, pm_full, args.n_boot_mimic))

            pair_eic_tasks.append((sname, "direct_drop (full - masked)", L, ye_ho, pe_full, pe_mask, he_ho, args.n_boot_eicu))
            pair_eic_tasks.append((sname, "recovery (retrained - masked)", L, ye_ho, pe_ret, pe_mask, he_ho, args.n_boot_eicu))
            pair_eic_tasks.append((sname, "residual_gap (retrained - full)", L, ye_ho, pe_ret, pe_full, he_ho, args.n_boot_eicu))

        print(f"Landmark L={L}h trained & predicted in {time.time() - tL:.1f}s (sanity err_m={err_m:.1e}, err_e={err_e:.1e})", flush=True)

    pd.concat(pred_rows, ignore_index=True).to_parquet(OUT / "preds.parquet", index=False)

    print(f"Running parallel bootstraps ({args.workers} workers)...", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        auroc_df = pd.DataFrame(
            list(ex.map(_boot_mimic_auroc, auroc_mim_tasks)) +
            list(ex.map(_boot_eicu_auroc, auroc_eic_tasks))
        )
        paired_df = pd.DataFrame(
            list(ex.map(_boot_mimic_pair, pair_mim_tasks)) +
            list(ex.map(_boot_eicu_pair, pair_eic_tasks))
        )
    auroc_df.to_csv(OUT / "stress_auroc.csv", index=False)
    paired_df.to_csv(OUT / "stress_paired.csv", index=False)

    # Assemble unified "Source-Predicted Drop/Recovery vs Target-Observed Drop/Recovery" validation table
    # 1) 5 eICU-CRD 3-seed simulated scenarios
    law_rows = []
    pm_p = paired_df[paired_df["cohort"] == "MIMIC-IV"].set_index(["scenario", "comparison", "landmark"])
    pe_p = paired_df[paired_df["cohort"] == "eICU-CRD_159"].set_index(["scenario", "comparison", "landmark"])
    am_p = auroc_df[auroc_df["cohort"] == "MIMIC-IV"].set_index(["scenario", "setting", "landmark"])
    ae_p = auroc_df[auroc_df["cohort"] == "eICU-CRD_159"].set_index(["scenario", "setting", "landmark"])

    for sname, cpts in scenarios.items():
        for L in LANDMARKS:
            sd = float(pm_p.loc[(sname, "direct_drop (full - masked)", L), "diff"])
            sr = float(pm_p.loc[(sname, "recovery (retrained - masked)", L), "diff"])
            td = float(pe_p.loc[(sname, "direct_drop (full - masked)", L), "diff"])
            tr = float(pe_p.loc[(sname, "recovery (retrained - masked)", L), "diff"])
            law_rows.append({
                "source_type": "eICU_simulated_3seed",
                "target": f"eICU_159_{sname}",
                "n_absent": len(cpts),
                "landmark": int(L),
                "source_full_auroc": float(am_p.loc[("baseline_89", "full", L), "auroc"]),
                "target_ref_auroc": float(ae_p.loc[("baseline_89", "full", L), "auroc"]),
                "target_direct_auroc": float(ae_p.loc[(sname, "masked_89", L), "auroc"]),
                "target_retrained_auroc": float(ae_p.loc[(sname, "retrained_sub", L), "auroc"]),
                "source_pred_drop": sd,
                "target_obs_drop": td,
                "drop_pct_explained": 100.0 * sd / td if td > 0.001 else np.nan,
                "source_pred_recovery": sr,
                "target_obs_recovery": tr,
                "recovery_p": float(pe_p.loc[(sname, "recovery (retrained - masked)", L), "p"]),
            })

    # 2) Real NWICU (16 absent, 3-seed) from results/tables/missing/
    nw_auc = pd.read_csv(ROOT / "results/tables/missing/auroc.csv").set_index(["setting", "landmark"])
    nw_pair = pd.read_csv(ROOT / "results/tables/missing/paired.csv").set_index(["comparison", "landmark"])
    for L in LANDMARKS:
        mf = float(nw_auc.loc[("mimic_lgbm_full", L), "auroc"])
        mm = float(nw_auc.loc[("mimic_lgbm_masked", L), "auroc"])
        m73 = float(nw_auc.loc[("mimic_lgbm73", L), "auroc"])
        t89 = float(nw_auc.loc[("nwicu_lgbm89", L), "auroc"])
        t73 = float(nw_auc.loc[("nwicu_lgbm73", L), "auroc"])
        sd = mf - mm
        td = mf - t89
        law_rows.append({
            "source_type": "Real_US_external",
            "target": "NWICU_real_16absent",
            "n_absent": 16,
            "landmark": int(L),
            "source_full_auroc": mf,
            "target_ref_auroc": mf,
            "target_direct_auroc": t89,
            "target_retrained_auroc": t73,
            "source_pred_drop": sd,
            "target_obs_drop": td,
            "drop_pct_explained": 100.0 * sd / td if td > 0.001 else np.nan,
            "source_pred_recovery": m73 - mm,
            "target_obs_recovery": t73 - t89,
            "recovery_p": float(nw_pair.loc[("lgbm: 73 - 89 concepts (NWICU)", L), "p"]),
        })

    # 3) Real European SICdb (6 absent, 3-seed) from results/tables/missing_sicdb/
    sic_dec = pd.read_csv(ROOT / "results/tables/missing_sicdb/decomposition.csv").set_index("landmark")
    sic_auc = pd.read_csv(ROOT / "results/tables/missing_sicdb/auroc.csv").set_index(["setting", "landmark"])
    sic_sub = pd.read_csv(ROOT / "results/tables/missing_sicdb/subgroup_recovery.csv").set_index(["subgroup", "landmark"])
    for tlabel, sname_sub, col_89, col_83, col_drop in [
        ("SICdb_real_all_6absent", "all", "sicdb_all_89", "sicdb_all_83", "actual_drop_all"),
        ("SICdb_real_ICU_wards_6absent", "icu_wards_CWIN_INBD", "sicdb_icu_89", "sicdb_icu_83", "actual_drop_icu"),
        ("SICdb_real_medical_6absent", "non_surgical_medical", None, None, None),
    ]:
        for L in LANDMARKS:
            mf = float(sic_dec.loc[L, "mimic_89"])
            mm = float(sic_dec.loc[L, "mimic_masked6"])
            m83 = float(sic_auc.loc[("mimic_lgbm83", L), "auroc"])
            sd = float(sic_dec.loc[L, "pred_drop_6"])
            if col_89 is not None:
                t89 = float(sic_dec.loc[L, col_89])
                t83 = float(sic_dec.loc[L, col_83])
                td = float(sic_dec.loc[L, col_drop])
            else:
                t89 = float(sic_sub.loc[(sname_sub, L), "auroc_89"])
                t83 = float(sic_sub.loc[(sname_sub, L), "auroc_83"])
                td = mf - t89
            law_rows.append({
                "source_type": "Real_EU_external",
                "target": tlabel,
                "n_absent": 6,
                "landmark": int(L),
                "source_full_auroc": mf,
                "target_ref_auroc": mf,
                "target_direct_auroc": t89,
                "target_retrained_auroc": t83,
                "source_pred_drop": sd,
                "target_obs_drop": td,
                "drop_pct_explained": 100.0 * sd / td if td > 0.001 else np.nan,
                "source_pred_recovery": m83 - mm,
                "target_obs_recovery": t83 - t89,
                "recovery_p": float(sic_sub.loc[(sname_sub, L), "p"]),
            })

    law_df = pd.DataFrame(law_rows)
    law_df.to_csv(OUT / "law_validation.csv", index=False)

    # Quantitative concordance statistics across scenarios
    corr_rows = []
    subsets = [
        ("eICU_5_scenarios_all_landmarks (n=30)", law_df[law_df["source_type"] == "eICU_simulated_3seed"]),
        ("eICU_5_scenarios + NWICU + SICdb_ICU (n=42)",
         law_df[law_df["target"].isin([f"eICU_159_{s}" for s in scenarios] + ["NWICU_real_16absent", "SICdb_real_ICU_wards_6absent"])]),
        ("eICU_5_scenarios + NWICU + SICdb_medical (n=42)",
         law_df[law_df["target"].isin([f"eICU_159_{s}" for s in scenarios] + ["NWICU_real_16absent", "SICdb_real_medical_6absent"])]),
        ("eICU_5_scenarios + NWICU + SICdb_all (n=42)",
         law_df[law_df["target"].isin([f"eICU_159_{s}" for s in scenarios] + ["NWICU_real_16absent", "SICdb_real_all_6absent"])]),
    ]
    for label, sub in subsets:
        pr_d, pp_d = pearsonr(sub["source_pred_drop"], sub["target_obs_drop"])
        sr_d, sp_d = spearmanr(sub["source_pred_drop"], sub["target_obs_drop"])
        mae_d = float(np.mean(np.abs(sub["source_pred_drop"] - sub["target_obs_drop"])))
        pr_r, pp_r = pearsonr(sub["source_pred_recovery"], sub["target_obs_recovery"])
        sr_r, sp_r = spearmanr(sub["source_pred_recovery"], sub["target_obs_recovery"])
        mae_r = float(np.mean(np.abs(sub["source_pred_recovery"] - sub["target_obs_recovery"])))
        corr_rows.append({
            "subset": label, "n_points": len(sub),
            "drop_pearson_r": pr_d, "drop_pearson_p": pp_d,
            "drop_spearman_rho": sr_d, "drop_spearman_p": sp_d, "drop_mae": mae_d,
            "recovery_pearson_r": pr_r, "recovery_pearson_p": pp_r,
            "recovery_spearman_rho": sr_r, "recovery_spearman_p": sp_r, "recovery_mae": mae_r,
        })
    corr_df = pd.DataFrame(corr_rows)
    corr_df.to_csv(OUT / "law_correlation.csv", index=False)

    print(f"\nDone in {time.time() - t_start:.1f}s!")
    print("\n=== eICU 5-Scenario Stress Test: Direct Drop vs Zero-Target-Data Recovery (3-seed) ===")
    e_p = paired_df[paired_df["cohort"] == "eICU-CRD_159"]
    print(e_p.pivot_table(index=["scenario", "comparison"], columns="landmark", values="diff").round(4).to_string())
    print("\n=== Pre-Deployment Law Concordance ===")
    print(corr_df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
