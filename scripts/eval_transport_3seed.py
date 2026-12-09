"""Unified 3-seed eICU-CRD held-out hospital transport evaluation (159 held-out hospitals).

Eliminates the historical single-seed (Table 3) vs 3-seed (Table S30) discrepancy by evaluating 3-seed
mean-logit ensembles across ALL strategies (zero_shot, recalibrated, fine_tuned, scratch, internal_mimic)
and ALL 4 main model families (+ lgbm_summary zero-shot for 3-seed measurement-process comparison).

Computes:
  - Pooled AUROC/AUPRC/Brier/intercept/slope/O-E with hospital-cluster bootstrap 95% CIs (n_boot=1000)
  - Hospital-level meta-analysis with BOTH REML/HKSJ (primary) and DerSimonian-Laird (sensitivity)
  - Hospital-cluster paired ΔAUROC between models within each strategy AND between strategies within each model
  - Cross-check vs 3-seed subgroups.csv & APACHE IVa benchmark

Outputs (results/tables/transport_3seed/):
  - pooled.csv, meta_reml.csv, paired_models.csv, paired_strategies.csv, hospital_auroc.csv, seed_spread.csv
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hgnn.meta import (  # noqa: E402
    auc_var_hanley,
    cluster_bootstrap_ci,
    cluster_paired_diff,
    random_effects,
    random_effects_reml,
)
from hgnn.metrics import point_metrics  # noqa: E402

KEY = ["stay_id", "landmark"]
RUNS = ROOT / "results/runs"
OUT = ROOT / "results/tables/transport_3seed"

MODEL_SPECS = {
    "lgbm_plus": ("tr_lgbm72_s{s}", "ad_ft_lgbm72_s{s}", "ad_scratch_lgbm72_s{s}"),
    "gnn": ("tr_s1_s{s}", "ad_ft_s1_s{s}", "ad_scratch_s1_s{s}"),
    "grud": ("tr_grud_tuned_s{s}", "ad_ft_grud_tuned_s{s}", "ad_scratch_grud_tuned_s{s}"),
    "strats": ("tr_strats_tuned_s{s}", "ad_ft_strats_tuned_s{s}", "ad_scratch_strats_tuned_s{s}"),
    "lgbm_summary": ("tr_sum_lgbm72_s{s}", None, None),
}


def lg(p):
    return logit(np.clip(np.asarray(p, float), 1e-6, 1.0 - 1e-6))


def read_ens(pattern, split):
    dfs = [pd.read_parquet(RUNS / pattern.format(s=s) / f"pred_{split}.parquet") for s in range(3)]
    base = dfs[0][KEY + ["y"]].copy()
    for k, d in enumerate(dfs):
        base = base.merge(d[KEY + ["prob"]].rename(columns={"prob": f"p{k}"}), on=KEY)
    cols = [f"p{k}" for k in range(3)]
    base["prob"] = expit(lg(base[cols].values).mean(axis=1))
    return base, cols


def load_strategies(model, pts):
    tr_pat, ft_pat, sc_pat = MODEL_SPECS[model]
    out, spread = {}, []

    # zero_shot, recalibrated, internal_mimic
    ext, cols = read_ens(tr_pat, "ext")
    ext = ext.merge(pts, on="stay_id")
    zs = ext[ext["split"] == "test"].copy()
    adapt = ext[ext["split"] != "test"].copy()
    out["zero_shot"] = zs[KEY + ["y", "prob", "hospitalid"]]
    for L, g in zs.groupby("landmark"):
        aucs = [roc_auc_score(g["y"], g[c]) for c in cols]
        spread.append({"model": model, "strategy": "zero_shot", "landmark": int(L),
                       "seed_mean": float(np.mean(aucs)), "seed_sd": float(np.std(aucs, ddof=1)), "n_seeds": 3})

    rec = []
    for L, g in zs.groupby("landmark"):
        a = adapt[adapt["landmark"] == L]
        lr = LogisticRegression(C=1e9).fit(lg(a["prob"].values).reshape(-1, 1), a["y"])
        rec.append(g[KEY + ["y", "hospitalid"]].assign(prob=lr.predict_proba(lg(g["prob"].values).reshape(-1, 1))[:, 1]))
    out["recalibrated"] = pd.concat(rec, ignore_index=True)

    mim, _ = read_ens(tr_pat, "test")
    out["internal_mimic"] = mim[KEY + ["y", "prob"]].assign(hospitalid=-1)

    for sname, pat in [("fine_tuned", ft_pat), ("scratch", sc_pat)]:
        if pat is None:
            continue
        if all((RUNS / pat.format(s=s) / "pred_test.parquet").exists() for s in range(3)):
            df, scols = read_ens(pat, "test")
            df = df.merge(pts[["stay_id", "hospitalid"]], on="stay_id")
            out[sname] = df[KEY + ["y", "prob", "hospitalid"]]
            for L, g in df.groupby("landmark"):
                aucs = [roc_auc_score(g["y"], g[c]) for c in scols]
                spread.append({"model": model, "strategy": sname, "landmark": int(L),
                               "seed_mean": float(np.mean(aucs)), "seed_sd": float(np.std(aucs, ddof=1)), "n_seeds": 3})
        else:
            print(f"WARNING: missing 3 seeds for {model} / {sname} ({pat})", flush=True)
    return out, spread


def _boot_pooled(task):
    model, strat, L, y, p, hid, n_boot = task
    pm = point_metrics(y, p)
    if strat == "internal_mimic":
        lo = hi = np.nan
    else:
        lo, hi = cluster_bootstrap_ci(y, p, hid, roc_auc_score, n_boot)
    return {
        "model": model, "strategy": strat, "landmark": int(L), **pm,
        "auroc_lo": lo, "auroc_hi": hi, "o_e": float(y.mean() / np.mean(p)),
    }


def _boot_pair(task):
    tag, a_name, b_name, strat_or_model, L, y, pa, pb, hid, n_boot = task
    pt, lo, hi, pv = cluster_paired_diff(y, pa, pb, hid, roc_auc_score, n_boot)
    return {
        "tag": tag, "a": a_name, "b": b_name, "group": strat_or_model, "landmark": int(L),
        "n": int(len(y)), "diff_auroc": pt, "lo": lo, "hi": hi, "p": pv,
    }


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--n_boot", type=int, default=1000)
    a.add_argument("--min_n", type=int, default=50)
    a.add_argument("--min_events", type=int, default=5)
    a.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4))
    a.add_argument("--apache_only", action="store_true")
    args = a.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    pts = pd.read_parquet(ROOT / "data/processed/eicu/patients.parquet")[
        ["stay_id", "hospitalid", "split", "t0_from_intime_h", "hosp_group"]
    ]

    main_models = ["lgbm_plus", "gnn", "grud", "strats"]
    if args.apache_only:
        from hgnn.db import connect
        con = connect("eicu")
        ap = pd.read_sql(
            "select patientunitstayid as stay_id, predictedhospitalmortality::float as apache_prob "
            "from eicu_crd.apachepatientresult where apacheversion = 'IVa'", con
        )
        ap = ap[ap["apache_prob"] >= 0]
        ap_rows = []
        for m in main_models:
            ext, _ = read_ens(MODEL_SPECS[m][0], "ext")
            j = ext.merge(pts, on="stay_id")
            j = j[j["hosp_group"] == "heldout"].merge(ap, on="stay_id", how="inner")
            for L in [24, 48, 96]:
                g = j[(j["landmark"] == L) & (j["t0_from_intime_h"] >= 24 - L)]
                lo_m, hi_m = cluster_bootstrap_ci(g["y"].values, g["prob"].values, g["hospitalid"].values, roc_auc_score, args.n_boot)
                lo_a, hi_a = cluster_bootstrap_ci(g["y"].values, g["apache_prob"].values, g["hospitalid"].values, roc_auc_score, args.n_boot)
                pt, lo, hi, pv = cluster_paired_diff(
                    g["y"].values, g["prob"].values, g["apache_prob"].values,
                    g["hospitalid"].values, roc_auc_score, args.n_boot,
                )
                ap_rows.append({
                    "model": m, "landmark": L, "n": len(g), "deaths": int(g["y"].sum()),
                    "model_auroc": float(roc_auc_score(g["y"], g["prob"])), "model_lo": lo_m, "model_hi": hi_m,
                    "apache_auroc": float(roc_auc_score(g["y"], g["apache_prob"])), "apache_lo": lo_a, "apache_hi": hi_a,
                    "diff": pt, "lo": lo, "hi": hi, "p": pv,
                    "model_oe": float(g["y"].sum() / g["prob"].sum()),
                    "apache_oe": float(g["y"].sum() / g["apache_prob"].sum()),
                })
        ap_df = pd.DataFrame(ap_rows)
        ap_df.to_csv(OUT / "apache_paired_3seed.csv", index=False)
        print(ap_df[["model", "landmark", "n", "deaths", "model_auroc", "apache_auroc", "diff", "lo", "hi", "p", "model_oe", "apache_oe"]].round(4).to_string(index=False))
        return

    frames = {}
    spread_rows = []
    pooled_tasks = []
    hosp_rows = []
    meta_rows = []

    for m in MODEL_SPECS:
        st_dict, sp = load_strategies(m, pts)
        spread_rows.extend(sp)
        for strat, df in st_dict.items():
            frames[(m, strat)] = df
            for L, g in df.groupby("landmark"):
                pooled_tasks.append((m, strat, int(L), g["y"].values, g["prob"].values, g["hospitalid"].values, args.n_boot))
                if strat == "internal_mimic":
                    continue
                est, var = [], []
                for h, gh in g.groupby("hospitalid"):
                    if len(gh) >= args.min_n and args.min_events <= gh["y"].sum() <= len(gh) - args.min_events:
                        e, v = auc_var_hanley(gh["y"].values, gh["prob"].values)
                        est.append(e)
                        var.append(v)
                        hosp_rows.append({"model": m, "strategy": strat, "landmark": int(L), "hospitalid": int(h),
                                          "n": len(gh), "deaths": int(gh["y"].sum()), "auroc": e, "var": v})
                if len(est) >= 3:
                    reml = random_effects_reml(np.asarray(est), np.asarray(var))
                    dl = random_effects(np.asarray(est), np.asarray(var))
                    meta_rows.append({
                        "model": m, "strategy": strat, "landmark": int(L),
                        **reml,
                        "pooled_dl": dl["pooled"], "pi_lo_dl": dl["pi_lo"], "pi_hi_dl": dl["pi_hi"], "i2_dl": dl["i2"],
                        "hosp_auroc_min": float(np.min(est)), "hosp_auroc_max": float(np.max(est)),
                    })

    # Paired between models within each strategy
    pair_model_tasks = []
    main_models = ["lgbm_plus", "gnn", "grud", "strats"]
    for strat in ["zero_shot", "fine_tuned", "scratch"]:
        for i, ma in enumerate(main_models):
            for mb in main_models[i + 1:]:
                if (ma, strat) in frames and (mb, strat) in frames:
                    j = frames[(ma, strat)].merge(frames[(mb, strat)][KEY + ["prob"]], on=KEY, suffixes=("_a", "_b"))
                    for L, g in j.groupby("landmark"):
                        pair_model_tasks.append(("model", ma, mb, strat, int(L), g["y"].values,
                                                 g["prob_a"].values, g["prob_b"].values, g["hospitalid"].values, args.n_boot))
    # Also lgbm_plus vs lgbm_summary zero-shot (3-seed eICU measurement process test!)
    if ("lgbm_plus", "zero_shot") in frames and ("lgbm_summary", "zero_shot") in frames:
        j = frames[("lgbm_plus", "zero_shot")].merge(frames[("lgbm_summary", "zero_shot")][KEY + ["prob"]],
                                                     on=KEY, suffixes=("_a", "_b"))
        for L, g in j.groupby("landmark"):
            pair_model_tasks.append(("model", "lgbm_plus", "lgbm_summary", "zero_shot", int(L), g["y"].values,
                                     g["prob_a"].values, g["prob_b"].values, g["hospitalid"].values, args.n_boot))

    # Paired between strategies within each model
    pair_strat_tasks = []
    for m in main_models:
        for sa, sb in [("fine_tuned", "zero_shot"), ("zero_shot", "scratch"), ("fine_tuned", "scratch")]:
            if (m, sa) in frames and (m, sb) in frames:
                j = frames[(m, sa)].merge(frames[(m, sb)][KEY + ["prob"]], on=KEY, suffixes=("_a", "_b"))
                for L, g in j.groupby("landmark"):
                    pair_strat_tasks.append(("strategy", sa, sb, m, int(L), g["y"].values,
                                             g["prob_a"].values, g["prob_b"].values, g["hospitalid"].values, args.n_boot))

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        pooled_df = pd.DataFrame(list(ex.map(_boot_pooled, pooled_tasks)))
        pm_df = pd.DataFrame(list(ex.map(_boot_pair, pair_model_tasks))).drop(columns=["tag"]).rename(columns={"group": "strategy"})
        ps_df = pd.DataFrame(list(ex.map(_boot_pair, pair_strat_tasks))).drop(columns=["tag"]).rename(columns={"group": "model"})

    meta_df = pd.DataFrame(meta_rows)
    pooled_df.to_csv(OUT / "pooled.csv", index=False)
    meta_df.to_csv(OUT / "meta_reml.csv", index=False)
    pm_df.to_csv(OUT / "paired_models.csv", index=False)
    ps_df.to_csv(OUT / "paired_strategies.csv", index=False)
    pd.DataFrame(hosp_rows).to_csv(OUT / "hospital_auroc.csv", index=False)
    pd.DataFrame(spread_rows).to_csv(OUT / "seed_spread.csv", index=False)

    # Also verify APACHE IVa 3-seed comparison if available
    ap_path = ROOT / "data/interim/eicu_apache.parquet"
    if ap_path.exists():
        ap = pd.read_parquet(ap_path)[["stay_id", "apache_prob"]].dropna()
        ap_rows = []
        for m in main_models:
            j = frames[(m, "zero_shot")].merge(ap, on="stay_id")
            for L in [24, 48, 96]:
                g = j[j["landmark"] == L]
                pt, lo, hi, pv = cluster_paired_diff(g["y"].values, g["prob"].values, g["apache_prob"].values,
                                                     g["hospitalid"].values, roc_auc_score, args.n_boot)
                ap_rows.append({
                    "model": m, "landmark": L, "n": len(g), "deaths": int(g["y"].sum()),
                    "model_auroc": float(roc_auc_score(g["y"], g["prob"])),
                    "apache_auroc": float(roc_auc_score(g["y"], g["apache_prob"])),
                    "diff": pt, "lo": lo, "hi": hi, "p": pv,
                })
        ap_df = pd.DataFrame(ap_rows)
        ap_df.to_csv(OUT / "apache_paired_3seed.csv", index=False)
        print("\n=== eICU 3-Seed Zero-Shot vs APACHE IVa ===")
        print(ap_df.round(4).to_string(index=False))

    print("\n=== eICU 159 Held-Out Hospitals: 3-Seed Pooled AUROC ===")
    print(pooled_df.pivot_table(index=["model", "strategy"], columns="landmark", values="auroc").round(4).to_string())
    print("\n=== eICU REML/HKSJ Pooled AUROC & 95% PI at 24h ===")
    print(meta_df[meta_df["landmark"] == 24][["model", "strategy", "k", "pooled", "ci_lo", "ci_hi", "pi_lo", "pi_hi", "i2"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
