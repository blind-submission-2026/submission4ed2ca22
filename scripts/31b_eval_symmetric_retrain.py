"""Step 31b: Evaluate symmetric source-subset retrained models across all available model families (3-seed ensembles).

Evaluates every model family whose 3-seed runs exist:
  - NWICU 73-concept symmetric retrain:
      lgbm_plus : tr73_lgbm72_s{0..2}   vs 89-concept nw_lgbm72_s{0..2}
      gnn       : tr73_s1_s{0..2}       vs 89-concept nw_s1_s{0..2}
      grud      : tr73_grud_s{0..2}     vs 89-concept nw_grud_tuned_s{0..2}
      strats    : tr73_strats_s{0..2}   vs 89-concept nw_strats_tuned_s{0..2}
  - SICdb 83-concept symmetric retrain:
      lgbm_plus : tr83_lgbm72_s{0..2}   vs 89-concept results/tables/sicdb/preds/lgbm_plus_s{0..2}.parquet
      gnn       : tr83_s1_s{0..2}       vs 89-concept results/tables/sicdb/preds/gnn_s{0..2}.parquet
      grud      : tr83_grud_s{0..2}     vs 89-concept results/tables/sicdb/preds/grud_s{0..2}.parquet
      strats    : tr83_strats_s{0..2}   vs 89-concept results/tables/sicdb/preds/strats_s{0..2}.parquet

Computes:
  - Target external AUROC/AUPRC/Brier/intercept/slope/O-E (89 direct vs subset retrained)
  - Paired zero-target-data recovery (subset - 89 direct) on NWICU, SICdb full, SICdb ICU wards (CWIN/INBD),
    and SICdb non-surgical medical sepsis (2,000 patient bootstraps)
  - Internal MIMIC-IV cost (subset - 89 full) and predicted recovery (subset - 89 masked on MIMIC-IV)
  - Cross-architecture recovery comparisons

Outputs (results/tables/symmetric_retrain/):
  - metrics.csv, recovery_paired.csv, mimic_cost_and_pred_recovery.csv
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hgnn.data import LANDMARKS  # noqa: E402
from hgnn.metrics import bootstrap_ci, paired_bootstrap_diff, point_metrics  # noqa: E402

KEY = ["stay_id", "landmark"]
RUNS = ROOT / "results/runs"
OUT = ROOT / "results/tables/symmetric_retrain"


def lg(p):
    return logit(np.clip(np.asarray(p, float), 1e-6, 1.0 - 1e-6))


def ens(frames):
    base = frames[0][KEY + ["y"]].copy()
    for k, d in enumerate(frames):
        base = base.merge(d[KEY + ["prob"]].rename(columns={"prob": f"p{k}"}), on=KEY)
    cols = [f"p{k}" for k in range(len(frames))]
    base["prob"] = expit(lg(base[cols].values).mean(axis=1))
    return base.drop(columns=cols)


def has_3seeds(pattern, split):
    return all((RUNS / pattern.format(s=s) / f"pred_{split}.parquet").exists() for s in range(3))


def read_3seeds(pattern, split):
    return ens([pd.read_parquet(RUNS / pattern.format(s=s) / f"pred_{split}.parquet") for s in range(3)])


def _boot_metric(task):
    target, model, schema, L, y, p, n_boot = task
    pm = point_metrics(y, p)
    lo, hi = bootstrap_ci(y, p, roc_auc_score, n_boot)
    return {
        "target": target, "model": model, "schema": schema, "landmark": int(L),
        "n": pm["n"], "events": pm["events"], "auroc": pm["auroc"], "auroc_lo": lo, "auroc_hi": hi,
        "auprc": pm["auprc"], "brier": pm["brier"], "cal_intercept": pm["cal_intercept"],
        "cal_slope": pm["cal_slope"], "o_e": float(y.mean() / np.mean(p)),
    }


def _boot_pair(task):
    target, model, comp, L, y, pa, pb, n_boot = task
    pt, lo, hi, pv = paired_bootstrap_diff(y, pa, pb, roc_auc_score, n_boot)
    return {
        "target": target, "model": model, "comparison": comp, "landmark": int(L),
        "n": int(len(y)), "deaths": int(y.sum()),
        "auroc_a": float(roc_auc_score(y, pa)), "auroc_b": float(roc_auc_score(y, pb)),
        "diff": pt, "lo": lo, "hi": hi, "p": pv,
    }


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--n_boot", type=int, default=2000)
    a.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4))
    args = a.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    sic_pts = pd.read_parquet(ROOT / "data/processed/sicdb/patients.parquet")[[
        "stay_id", "is_icu_ward", "is_non_surgical", "is_cardiac_surg", "is_prophylaxis_only_48h"
    ]]

    # Optional MIMIC-IV masked predictions from Step 31a (for source-predicted recovery)
    mask_path = ROOT / "results/tables/phase3_deep_masking/preds.parquet"
    mask_p = pd.read_parquet(mask_path) if mask_path.exists() else None

    specs = {
        "lgbm_plus": {
            "mimic89": "tr_lgbm72_s{s}",
            "nw89": "nw_lgbm72_s{s}",
            "tr73": "tr73_lgbm72_s{s}",
            "tr83": "tr83_lgbm72_s{s}",
        },
        "gnn": {
            "mimic89": "tr_s1_s{s}",
            "nw89": "nw_s1_s{s}",
            "tr73": "tr73_s1_s{s}",
            "tr83": "tr83_s1_s{s}",
        },
        "grud": {
            "mimic89": "tr_grud_tuned_s{s}",
            "nw89": "nw_grud_tuned_s{s}",
            "tr73": "tr73_grud_s{s}",
            "tr83": "tr83_grud_s{s}",
        },
        "strats": {
            "mimic89": "tr_strats_tuned_s{s}",
            "nw89": "nw_strats_tuned_s{s}",
            "tr73": "tr73_strats_s{s}",
            "tr83": "tr83_strats_s{s}",
        },
    }

    metric_tasks, pair_tasks, mimic_tasks = [], [], []
    status_lines = []

    for m, cfg in specs.items():
        m89_te = read_3seeds(cfg["mimic89"], "test")
        # --- NWICU 73-concept ---
        nw89 = read_3seeds(cfg["nw89"], "ext")
        has73 = has_3seeds(cfg["tr73"], "ext") and has_3seeds(cfg["tr73"], "test")
        status_lines.append(f"{m:10s} | NWICU-73: {'READY' if has73 else 'PENDING'}")
        for L, g in nw89.groupby("landmark"):
            metric_tasks.append(("NWICU", m, "89_direct", int(L), g["y"].values, g["prob"].values, 1000))
        if has73:
            nw73 = read_3seeds(cfg["tr73"], "ext")
            m73_te = read_3seeds(cfg["tr73"], "test")
            for L, g in nw73.groupby("landmark"):
                metric_tasks.append(("NWICU", m, "73_retrained", int(L), g["y"].values, g["prob"].values, 1000))
            j = nw73.merge(nw89[KEY + ["prob"]], on=KEY, suffixes=("_sub", "_89"))
            for L, g in j.groupby("landmark"):
                pair_tasks.append(("NWICU", m, "73_retrained - 89_direct", int(L),
                                   g["y"].values, g["prob_sub"].values, g["prob_89"].values, args.n_boot))
            jm = m73_te.merge(m89_te[KEY + ["prob"]], on=KEY, suffixes=("_sub", "_89"))
            for L, g in jm.groupby("landmark"):
                mimic_tasks.append(("MIMIC_NWICU73", m, "internal_cost (73 - 89_full)", int(L),
                                    g["y"].values, g["prob_sub"].values, g["prob_89"].values, args.n_boot))
            if mask_p is not None:
                mm = mask_p[(mask_p["model"] == m) & (mask_p["scenario"] == "masked_nwicu16")]
                jmm = m73_te.merge(mm[KEY + ["prob"]], on=KEY, suffixes=("_sub", "_mask"))
                for L, g in jmm.groupby("landmark"):
                    mimic_tasks.append(("MIMIC_NWICU73", m, "pred_recovery (73 - 89_masked16)", int(L),
                                        g["y"].values, g["prob_sub"].values, g["prob_mask"].values, args.n_boot))

        # --- SICdb 83-concept ---
        sic89 = ens([pd.read_parquet(ROOT / f"results/tables/sicdb/preds/{m}_s{s}.parquet") for s in range(3)])
        has83 = has_3seeds(cfg["tr83"], "ext") and has_3seeds(cfg["tr83"], "test")
        status_lines[-1] += f" | SICdb-83: {'READY' if has83 else 'PENDING'}"
        for L, g in sic89.groupby("landmark"):
            metric_tasks.append(("SICdb_all", m, "89_direct", int(L), g["y"].values, g["prob"].values, 1000))
        if has83:
            sic83 = read_3seeds(cfg["tr83"], "ext")
            m83_te = read_3seeds(cfg["tr83"], "test")
            for L, g in sic83.groupby("landmark"):
                metric_tasks.append(("SICdb_all", m, "83_retrained", int(L), g["y"].values, g["prob"].values, 1000))
            js = sic83.merge(sic89[KEY + ["prob"]], on=KEY, suffixes=("_sub", "_89")).merge(sic_pts, on="stay_id")
            for tname, filt in [
                ("SICdb_all", np.ones(len(js), dtype=bool)),
                ("SICdb_ICU_wards", js["is_icu_ward"].values == 1),
                ("SICdb_medical", js["is_non_surgical"].values == 1),
                ("SICdb_non_cardiac", js["is_cardiac_surg"].values == 0),
                ("SICdb_excl_proph48", js["is_prophylaxis_only_48h"].values == 0),
            ]:
                sub = js[filt]
                for L, g in sub.groupby("landmark"):
                    pair_tasks.append((tname, m, "83_retrained - 89_direct", int(L),
                                       g["y"].values, g["prob_sub"].values, g["prob_89"].values, args.n_boot))
            jm = m83_te.merge(m89_te[KEY + ["prob"]], on=KEY, suffixes=("_sub", "_89"))
            for L, g in jm.groupby("landmark"):
                mimic_tasks.append(("MIMIC_SICdb83", m, "internal_cost (83 - 89_full)", int(L),
                                    g["y"].values, g["prob_sub"].values, g["prob_89"].values, args.n_boot))
            if mask_p is not None:
                mm = mask_p[(mask_p["model"] == m) & (mask_p["scenario"] == "masked_sicdb6")]
                jmm = m83_te.merge(mm[KEY + ["prob"]], on=KEY, suffixes=("_sub", "_mask"))
                for L, g in jmm.groupby("landmark"):
                    mimic_tasks.append(("MIMIC_SICdb83", m, "pred_recovery (83 - 89_masked6)", int(L),
                                        g["y"].values, g["prob_sub"].values, g["prob_mask"].values, args.n_boot))

    print("=== Symmetric Retrain Availability ===")
    print("\n".join(status_lines), flush=True)

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        metrics_df = pd.DataFrame(list(ex.map(_boot_metric, metric_tasks)))
        recovery_df = pd.DataFrame(list(ex.map(_boot_pair, pair_tasks)))
        mimic_df = pd.DataFrame(list(ex.map(_boot_pair, mimic_tasks)))

    metrics_df.to_csv(OUT / "metrics.csv", index=False)
    recovery_df.to_csv(OUT / "recovery_paired.csv", index=False)
    mimic_df.to_csv(OUT / "mimic_cost_and_pred_recovery.csv", index=False)

    print("\n=== Target Zero-Target-Data Recovery (subset - 89_direct) ===")
    if len(recovery_df):
        print(recovery_df.pivot_table(index=["target", "model"], columns="landmark", values="diff").round(4).to_string())
    print("\n=== MIMIC-IV Internal Cost & Predicted Recovery ===")
    if len(mimic_df):
        print(mimic_df.pivot_table(index=["target", "comparison", "model"], columns="landmark", values="diff").round(4).to_string())


if __name__ == "__main__":
    main()
