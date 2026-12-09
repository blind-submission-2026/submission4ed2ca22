"""Step 30: Zero-shot evaluation of all 5 MIMIC-trained 89-concept model families on European SICdb,
native SAPS 3 benchmarking, calibration/recalibration, DCA, and clinical sensitivity/subgroup analyses.

Models evaluated (all 3-seed mean-logit ensembles, zero SICdb training/tuning data):
  - lgbm_plus    : results/runs/tr_lgbm72_s{0,1,2}
  - lgbm_summary : results/runs/tr_sum_lgbm72_s{0,1,2}
  - gnn (ObsGNN) : results/runs/tr_s1_s{0,1,2}
  - grud (GRU-D) : results/runs/tr_grud_tuned_s{0,1,2}
  - strats       : results/runs/tr_strats_tuned_s{0,1,2}

Outputs (results/tables/sicdb/):
  - preds/<model>_s{0,1,2}.parquet, preds_ens.parquet
  - metrics.csv, seed_spread.csv, paired.csv
  - dca.csv, calibration_bins.csv
  - saps3_auroc.csv, saps3_paired.csv
  - subgroups.csv, subgroups_paired.csv
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import re
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from hgnn.data import LANDMARKS, load_cohort  # noqa: E402
from hgnn.features import landmark_features  # noqa: E402
from hgnn.graph import GraphDataset, make_loader  # noqa: E402
from hgnn.metrics import bootstrap_ci, calibration_intercept_slope, ici, paired_bootstrap_diff, point_metrics  # noqa: E402
from hgnn.models.gnn import ObsGraphNet  # noqa: E402
from hgnn.sequence import GRUD, SeqDataset  # noqa: E402
from hgnn.strats import EvalSet, STraTS, collate as strats_collate  # noqa: E402
from train_gnn import predict as predict_gnn  # noqa: E402
from train_seq import predict as predict_seq  # noqa: E402
from train_strats import predict as predict_strats  # noqa: E402

MIMIC = ROOT / "data/processed/mimic"
SICDB = ROOT / "data/processed/sicdb"
OUT = ROOT / "results/tables/sicdb"
KEY = ["stay_id", "landmark"]
THRESHOLDS = np.round(np.arange(0.02, 0.61, 0.01), 2)


def lg_clip(p):
    return logit(np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6))


def ensemble_seeds(frames):
    base = frames[0][KEY + ["y"]].copy()
    for k, d in enumerate(frames):
        base = base.merge(d[KEY + ["prob"]].rename(columns={"prob": f"p{k}"}), on=KEY)
    cols = [f"p{k}" for k in range(len(frames))]
    base["prob"] = expit(lg_clip(base[cols].values).mean(axis=1))
    return base, cols


def oof_logistic_recal(y, p, n_splits=5, seed=0):
    """5-fold stratified out-of-fold logistic recalibration (intercept + slope on logits)."""
    y = np.asarray(y, dtype=int)
    lp = lg_clip(p).reshape(-1, 1)
    if y.sum() < n_splits or (len(y) - y.sum()) < n_splits:
        return np.asarray(p, dtype=float)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    p_rec = np.zeros(len(y), dtype=float)
    for tr, va in skf.split(lp, y):
        lr = LogisticRegression(C=1e9, max_iter=1000).fit(lp[tr], y[tr])
        p_rec[va] = lr.predict_proba(lp[va])[:, 1]
    return p_rec


def fast_ici(y, p, frac=0.3):
    """Fast Cleveland LOWESS ICI (delta = 0.005 * range; standard for N > 5,000, agrees to ~1e-4)."""
    from statsmodels.nonparametric.smoothers_lowess import lowess
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    delta = 0.005 * float(np.ptp(p)) if len(p) > 2000 else 0.0
    sm = lowess(y, p, frac=frac, delta=delta, return_sorted=False)
    return float(np.mean(np.abs(sm - p)))


def _eval_model_landmark(task):
    name, L, y, p, seed_probs, n_boot = task
    m = point_metrics(y, p)
    auc_lo, auc_hi = bootstrap_ci(y, p, roc_auc_score, n_boot)
    ap_lo, ap_hi = bootstrap_ci(y, p, average_precision_score, n_boot)
    oe = float(y.sum() / max(p.sum(), 1e-9))
    ici_raw = fast_ici(y, p)
    p_rec = oof_logistic_recal(y, p)
    ic_rec, sl_rec = calibration_intercept_slope(y, p_rec)
    row = {
        "model": name, "landmark": int(L), **m,
        "auroc_lo": auc_lo, "auroc_hi": auc_hi,
        "auprc_lo": ap_lo, "auprc_hi": ap_hi,
        "o_e": oe, "ici": ici_raw,
        "brier_recal": float(brier_score_loss(y, p_rec)),
        "cal_intercept_recal": float(ic_rec),
        "cal_slope_recal": float(sl_rec),
        "ici_recal": fast_ici(y, p_rec),
    }
    aucs = [roc_auc_score(y, sp) for sp in seed_probs]
    sp_row = {
        "model": name, "landmark": int(L),
        "seed_mean": float(np.mean(aucs)), "seed_sd": float(np.std(aucs, ddof=1)), "n_seeds": len(seed_probs),
    }
    prev = float(y.mean())
    dca_rows = [{
        "model": name, "landmark": int(L), "threshold": float(t),
        "nb_raw": float(net_benefit(y, p, t)),
        "nb_recal": float(net_benefit(y, p_rec, t)),
        "treat_all": float(prev - (1.0 - prev) * t / (1.0 - t)),
    } for t in THRESHOLDS]
    cal_rows = []
    for mode_lbl, pv in [("raw", p), ("recal", p_rec)]:
        q = pd.qcut(pv, 10, labels=False, duplicates="drop")
        for b in np.unique(q):
            mb = q == b
            cal_rows.append({
                "model": name, "mode": mode_lbl, "landmark": int(L), "bin": int(b),
                "pred": float(pv[mb].mean()), "obs": float(y[mb].mean()), "n": int(mb.sum()),
            })
    return row, sp_row, dca_rows, cal_rows


def _eval_paired_task(task):
    meta, y, pa, pb, n_boot = task
    pt, lo, hi, pval = paired_bootstrap_diff(y, pa, pb, roc_auc_score, n_boot=n_boot)
    return {**meta, "n": int(len(y)), "diff": pt, "lo": lo, "hi": hi, "p": pval}


def _eval_boot_auc_ap_task(task):
    meta, y, v, n_boot, need_ap = task
    lo, hi = bootstrap_ci(y, v, roc_auc_score, n_boot)
    out = {**meta, "n": int(len(y)), "deaths": int(y.sum()), "auroc": float(roc_auc_score(y, v)),
           "auroc_lo": lo, "auroc_hi": hi, "auprc": float(average_precision_score(y, v))}
    if need_ap:
        ap_lo, ap_hi = bootstrap_ci(y, v, average_precision_score, n_boot)
        out["auprc_lo"] = ap_lo
        out["auprc_hi"] = ap_hi
    return out


def net_benefit(y, p, t):
    n = len(y)
    pred = p >= t
    tp = np.sum(pred & (y == 1)) / n
    fp = np.sum(pred & (y == 0)) / n
    return tp - fp * t / (1.0 - t)


def infer_lgbm(cohort, run_pat, kind):
    frames = {s: [] for s in range(3)}
    t0 = time.time()
    for L in LANDMARKS:
        ix = np.flatnonzero(cohort.patients[f"elig_{L}"].values == 1)
        X = landmark_features(cohort, ix, L, kind)
        X.columns = [re.sub(r"[^0-9A-Za-z_]", "_", c) for c in X.columns]
        sid = cohort.patients["stay_id"].values[ix]
        y = cohort.patients["y"].values[ix]
        for s in range(3):
            b = lgb.Booster(model_file=str(ROOT / "results/runs" / run_pat.format(s=s) / f"models/lgbm_{L}h.txt"))
            p = b.predict(X)
            frames[s].append(pd.DataFrame({"stay_id": sid, "landmark": L, "y": y, "prob": p}))
    out = [pd.concat(frames[s], ignore_index=True) for s in range(3)]
    print(f"[infer] {run_pat} ({kind}): done in {time.time() - t0:.1f}s", flush=True)
    return out


def infer_gnn(cohort, run_pat, workers=6):
    t0 = time.time()
    full_c = pd.read_csv(MIMIC / "concepts.csv")
    keep = full_c.set_index("concept").loc[cohort.concepts["concept"], "cid"].values
    emb_all = torch.load(MIMIC / "concept_bert.pt", map_location="cpu")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg0 = json.loads((ROOT / "results/runs" / run_pat.format(s=0) / "args.json").read_text())
    knn = np.load(MIMIC / cfg0["knn_file"])
    new = -np.ones(len(full_c), dtype=np.int64)
    new[keep] = np.arange(len(keep))
    knn = np.where(knn >= 0, new[np.maximum(knn, 0)], -1)[keep]

    ds = GraphDataset(cohort, np.arange(len(cohort.patients)), lookback=cfg0["lookback"],
                      event_k=cfg0["event_k"], knn=knn)
    dl = make_loader(ds, cfg0["batch"], False, workers)

    out = []
    for s in range(3):
        run_dir = ROOT / "results/runs" / run_pat.format(s=s)
        cfg = json.loads((run_dir / "args.json").read_text())
        m = ObsGraphNet(
            cohort.n_concepts, emb_all[keep], cfg["hidden"], cfg["heads"],
            cfg["var_layers"], cfg["layers"], cfg["dropout"],
            jk=cfg["jk"], dropedge=cfg["dropedge"],
        ).to(device)
        m.load_state_dict(torch.load(run_dir / "model.pt", map_location=device))
        df = predict_gnn(m, dl, device, cohort)
        out.append(df)
        del m
        torch.cuda.empty_cache()
    print(f"[infer] {run_pat} (ObsGNN): done in {time.time() - t0:.1f}s", flush=True)
    return out


def infer_grud(cohort, run_pat, workers=6):
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg0 = json.loads((ROOT / "results/runs" / run_pat.format(s=0) / "args.json").read_text())
    dl = torch.utils.data.DataLoader(
        SeqDataset(cohort, np.arange(len(cohort.patients))),
        batch_size=cfg0["batch"] * 2, shuffle=False, num_workers=workers,
    )
    out = []
    for s in range(3):
        run_dir = ROOT / "results/runs" / run_pat.format(s=s)
        cfg = json.loads((run_dir / "args.json").read_text())
        m = GRUD(cohort.n_concepts, cfg["hidden"], cfg["dropout"]).to(device)
        m.load_state_dict(torch.load(run_dir / "model.pt", map_location=device))
        out.append(predict_seq(m, dl, device, cohort))
        del m
        torch.cuda.empty_cache()
    print(f"[infer] {run_pat} (GRU-D): done in {time.time() - t0:.1f}s", flush=True)
    return out


def infer_strats(cohort, run_pat, workers=6):
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg0 = json.loads((ROOT / "results/runs" / run_pat.format(s=0) / "args.json").read_text())
    dl = torch.utils.data.DataLoader(
        EvalSet(cohort, np.arange(len(cohort.patients))),
        batch_size=cfg0["batch"] * 2, shuffle=False, collate_fn=strats_collate, num_workers=workers,
    )
    out = []
    for s in range(3):
        run_dir = ROOT / "results/runs" / run_pat.format(s=s)
        cfg = json.loads((run_dir / "args.json").read_text())
        m = STraTS(cohort.n_concepts, cfg["d"], cfg["layers"], dropout=cfg["dropout"]).to(device)
        m.load_state_dict(torch.load(run_dir / "model.pt", map_location=device))
        out.append(predict_strats(m, dl, device, cohort))
        del m
        torch.cuda.empty_cache()
    print(f"[infer] {run_pat} (STraTS): done in {time.time() - t0:.1f}s", flush=True)
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--n_boot", type=int, default=1000)
    a.add_argument("--workers", type=int, default=6)
    a.add_argument("--reuse_preds", action="store_true", help="reuse saved seed predictions if present")
    args = a.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "preds").mkdir(parents=True, exist_ok=True)

    names89 = pd.read_csv(ROOT / "data/processed/transport_concepts.csv")["concept"].tolist()
    sic89 = load_cohort(SICDB, names89)
    pts = sic89.patients.copy()
    print(f"Loaded SICdb cohort: {len(pts):,} patients, {sic89.n_concepts} concepts", flush=True)

    specs = [
        ("lgbm_plus", "tr_lgbm72_s{s}", lambda: infer_lgbm(sic89, "tr_lgbm72_s{s}", "plus")),
        ("lgbm_summary", "tr_sum_lgbm72_s{s}", lambda: infer_lgbm(sic89, "tr_sum_lgbm72_s{s}", "summary")),
        ("gnn", "tr_s1_s{s}", lambda: infer_gnn(sic89, "tr_s1_s{s}", args.workers)),
        ("grud", "tr_grud_tuned_s{s}", lambda: infer_grud(sic89, "tr_grud_tuned_s{s}", args.workers)),
        ("strats", "tr_strats_tuned_s{s}", lambda: infer_strats(sic89, "tr_strats_tuned_s{s}", args.workers)),
    ]

    preds, seed_cols = {}, {}
    for name, pat, fn in specs:
        pfiles = [OUT / "preds" / f"{name}_s{s}.parquet" for s in range(3)]
        if args.reuse_preds and all(f.exists() for f in pfiles):
            sframes = [pd.read_parquet(f) for f in pfiles]
            print(f"[load] {name} from cached seed parquets", flush=True)
        else:
            sframes = fn()
            for s, df in enumerate(sframes):
                df.to_parquet(pfiles[s], index=False)
        ens_df, cols = ensemble_seeds(sframes)
        preds[name] = ens_df
        seed_cols[name] = cols

    # Verify identical stay_id/landmark evaluation set across all 5 model families
    ref_keys = set(map(tuple, preds["lgbm_plus"][KEY].values))
    for name, df in preds.items():
        cur_keys = set(map(tuple, df[KEY].values))
        assert cur_keys == ref_keys, f"Key mismatch for {name}: {len(cur_keys)} vs {len(ref_keys)}"
    print(f"Verified identical evaluation rows across all 5 model families: {len(ref_keys):,} patient-landmarks", flush=True)

    # Save combined ensemble predictions
    ens_all = pd.concat([d[KEY + ["y", "prob"]].assign(model=m) for m, d in preds.items()], ignore_index=True)
    ens_all.to_parquet(OUT / "preds_ens.parquet", index=False)

    # 1. Main metrics, calibration, OOF recalibration, seed spread (parallel across CPU cores)
    t_stat = time.time()
    n_cpu = max(1, min(12, args.workers * 2))
    main_tasks = []
    for name, d in preds.items():
        cols = seed_cols[name]
        for L, g in d.groupby("landmark"):
            main_tasks.append((name, int(L), g["y"].values, g["prob"].values, [g[c].values for c in cols], args.n_boot))

    rows, spread, dca_rows, cal_rows = [], [], [], []
    with ProcessPoolExecutor(max_workers=n_cpu) as ex:
        for row, sp_row, dr, cr in ex.map(_eval_model_landmark, main_tasks):
            rows.append(row)
            spread.append(sp_row)
            dca_rows.extend(dr)
            cal_rows.extend(cr)
    print(f"[stats] Main metrics + calibration + DCA done in {time.time() - t_stat:.1f}s", flush=True)

    # 2. Paired ΔAUROC comparisons across model families (2,000 bootstrap, parallel)
    t_stat = time.time()
    pairs = [(m, "lgbm_plus") for m in preds if m != "lgbm_plus"] + [("gnn", "grud"), ("gnn", "strats"), ("strats", "grud")]
    pair_tasks = []
    for m_a, m_b in pairs:
        j = preds[m_a][KEY + ["y", "prob"]].merge(preds[m_b][KEY + ["prob"]], on=KEY, suffixes=("_a", "_b"))
        for L, g in j.groupby("landmark"):
            pair_tasks.append(({"model": m_a, "vs": m_b, "landmark": int(L)}, g["y"].values, g["prob_a"].values, g["prob_b"].values, 2 * args.n_boot))
    with ProcessPoolExecutor(max_workers=n_cpu) as ex:
        paired_rows = list(ex.map(_eval_paired_task, pair_tasks))
    print(f"[stats] Paired model comparisons done in {time.time() - t_stat:.1f}s", flush=True)

    # 3. Native European SAPS 3 comparison (all landmarks + 24/48/96h focus)
    t_stat = time.time()
    saps3_df = pts[["stay_id", "saps3", "t0_from_intime_h"]].copy()
    saps3_raw_max = float(saps3_df["saps3"].max())
    print(f"Native SAPS 3 summary: n_nonnull={saps3_df['saps3'].notna().sum()}, min={saps3_df['saps3'].min():.1f}, med={saps3_df['saps3'].median():.1f}, max={saps3_raw_max:.1f}", flush=True)
    if saps3_raw_max > 1.0:
        saps3_df["saps3_prob_gen"] = expit(-32.6659 + np.log(saps3_df["saps3"].clip(lower=0) + 20.5958) * 7.3068)
        saps3_df["saps3_prob_cwe"] = expit(-36.0877 + np.log(saps3_df["saps3"].clip(lower=0) + 22.2655) * 8.2209)
    else:
        saps3_df["saps3_prob_gen"] = saps3_df["saps3"]
        saps3_df["saps3_prob_cwe"] = saps3_df["saps3"]

    saps_base = preds["lgbm_plus"][KEY + ["y", "prob"]].rename(columns={"prob": "lgbm_plus"})
    for name in ["lgbm_summary", "gnn", "grud", "strats"]:
        saps_base = saps_base.merge(preds[name][KEY + ["prob"]].rename(columns={"prob": name}), on=KEY)
    saps_base = saps_base.merge(saps3_df, on="stay_id", how="left")

    saps_auc_tasks, saps_pair_tasks = [], []
    for L in LANDMARKS:
        g = saps_base[saps_base["landmark"] == L].dropna(subset=["saps3"])
        y = g["y"].values
        saps_auc_tasks.append((
            {"landmark": int(L), "model": "SAPS 3",
             "o_e_gen": float(y.sum() / g["saps3_prob_gen"].sum()),
             "o_e_cwe": float(y.sum() / g["saps3_prob_cwe"].sum())},
            y, g["saps3"].values, args.n_boot, True,
        ))
        for name in ["lgbm_plus", "lgbm_summary", "gnn", "grud", "strats"]:
            saps_auc_tasks.append((
                {"landmark": int(L), "model": name, "o_e_gen": np.nan, "o_e_cwe": np.nan},
                y, g[name].values, args.n_boot, True,
            ))
            saps_pair_tasks.append((
                {"landmark": int(L), "model": name, "vs": "SAPS 3"},
                y, g[name].values, g["saps3"].values, 2 * args.n_boot,
            ))
    with ProcessPoolExecutor(max_workers=n_cpu) as ex:
        saps_rows = list(ex.map(_eval_boot_auc_ap_task, saps_auc_tasks))
        saps_paired = list(ex.map(_eval_paired_task, saps_pair_tasks))
    print(f"[stats] SAPS 3 comparison done in {time.time() - t_stat:.1f}s", flush=True)

    # 4. Clinical Sensitivity & Subgroup Analyses (parallel)
    t_stat = time.time()
    sub_meta = pts[[
        "stay_id", "age", "male", "has_sepsis_flag", "is_cardiac_surg",
        "is_prophylaxis_only_24h", "is_prophylaxis_only_48h", "is_non_surgical",
        "is_icu_ward", "is_covid", "hospitalunit_name", "saps3",
    ]].copy()
    sub_base = saps_base.drop(columns=["saps3", "t0_from_intime_h", "saps3_prob_gen", "saps3_prob_cwe"]).merge(sub_meta, on="stay_id")

    subgroups = [
        ("all", lambda d: np.ones(len(d), dtype=bool)),
        ("admission_sepsis_yes", lambda d: d["has_sepsis_flag"] == 1),
        ("non_cardiac_surg", lambda d: d["is_cardiac_surg"] == 0),
        ("excl_prophylaxis_24h", lambda d: d["is_prophylaxis_only_24h"] == 0),
        ("excl_prophylaxis_48h", lambda d: d["is_prophylaxis_only_48h"] == 0),
        ("excl_cardiac_and_proph24", lambda d: (d["is_cardiac_surg"] == 0) & (d["is_prophylaxis_only_24h"] == 0)),
        ("non_surgical_medical", lambda d: d["is_non_surgical"] == 1),
        ("icu_wards_CWIN_INBD", lambda d: d["is_icu_ward"] == 1),
        ("unit_CWIN", lambda d: d["hospitalunit_name"] == "CWIN"),
        ("unit_INBD", lambda d: d["hospitalunit_name"] == "INBD"),
        ("unit_INIC", lambda d: d["hospitalunit_name"] == "INIC"),
        ("unit_INID", lambda d: d["hospitalunit_name"] == "INID"),
        ("sex_male", lambda d: d["male"] == 1),
        ("sex_female", lambda d: d["male"] == 0),
        ("age_lt65", lambda d: d["age"] < 65),
        ("age_65_79", lambda d: (d["age"] >= 65) & (d["age"] < 80)),
        ("age_ge80", lambda d: d["age"] >= 80),
    ]

    sub_auc_tasks, sub_pair_tasks = [], []
    for sname, mask_fn in subgroups:
        sd = sub_base[mask_fn(sub_base)]
        for L in LANDMARKS:
            g = sd[sd["landmark"] == L]
            y = g["y"].values
            if len(g) < 20 or y.sum() < 5 or (len(y) - y.sum()) < 5:
                continue
            for mname in ["lgbm_plus", "lgbm_summary", "gnn", "grud", "strats", "saps3"]:
                v = g[mname].values
                ok = ~np.isnan(v)
                yy, vv = y[ok], v[ok]
                if len(yy) < 20 or yy.sum() < 5:
                    continue
                sub_auc_tasks.append((
                    {"subgroup": sname, "landmark": int(L), "model": "SAPS 3" if mname == "saps3" else mname,
                     "mortality": round(float(yy.mean()), 4)},
                    yy, vv, args.n_boot, False,
                ))
            for ref_col, ref_lbl in [("gnn", "gnn"), ("saps3", "SAPS 3")]:
                ok = ~np.isnan(g[ref_col].values)
                if ok.sum() < 20 or y[ok].sum() < 5:
                    continue
                sub_pair_tasks.append((
                    {"subgroup": sname, "landmark": int(L), "model": "lgbm_plus", "vs": ref_lbl,
                     "deaths": int(y[ok].sum())},
                    y[ok], g["lgbm_plus"].values[ok], g[ref_col].values[ok], args.n_boot,
                ))
    with ProcessPoolExecutor(max_workers=n_cpu) as ex:
        sub_rows = list(ex.map(_eval_boot_auc_ap_task, sub_auc_tasks))
        sub_paired = list(ex.map(_eval_paired_task, sub_pair_tasks))
    print(f"[stats] 17 subgroups done in {time.time() - t_stat:.1f}s", flush=True)

    pd.DataFrame(rows).to_csv(OUT / "metrics.csv", index=False)
    pd.DataFrame(spread).to_csv(OUT / "seed_spread.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(OUT / "paired.csv", index=False)
    pd.DataFrame(dca_rows).to_csv(OUT / "dca.csv", index=False)
    pd.DataFrame(cal_rows).to_csv(OUT / "calibration_bins.csv", index=False)
    pd.DataFrame(saps_rows).to_csv(OUT / "saps3_auroc.csv", index=False)
    pd.DataFrame(saps_paired).to_csv(OUT / "saps3_paired.csv", index=False)
    pd.DataFrame(sub_rows).to_csv(OUT / "subgroups.csv", index=False)
    pd.DataFrame(sub_paired).to_csv(OUT / "subgroups_paired.csv", index=False)

    # Concise console summary
    r_df = pd.DataFrame(rows)
    print("\n=== SICdb Zero-Shot AUROC (3-seed ensembles, 89-concept models) ===")
    print(r_df.pivot(index="model", columns="landmark", values="auroc").round(4).to_string())
    print("\n=== SICdb Zero-Shot AUPRC ===")
    print(r_df.pivot(index="model", columns="landmark", values="auprc").round(4).to_string())
    print("\n=== SICdb Raw Calibration Slope & Intercept ===")
    print(r_df.pivot(index="model", columns="landmark", values="cal_slope").round(3).to_string())
    print(r_df.pivot(index="model", columns="landmark", values="cal_intercept").round(3).to_string())
    print("\n=== SICdb vs Native SAPS 3 (AUROC) ===")
    sr = pd.DataFrame(saps_rows)
    print(sr.pivot(index="model", columns="landmark", values="auroc").round(4).to_string())
    print("\n=== Paired ΔAUROC: lgbm_plus vs SAPS 3 ===")
    sp = pd.DataFrame(saps_paired)
    print(sp[sp["model"] == "lgbm_plus"].round(4).to_string(index=False))
    print("\n=== Key Sensitivity Subgroups (LightGBM-plus vs ObsGNN vs SAPS 3 at 24h) ===")
    sub_df = pd.DataFrame(sub_rows)
    s24 = sub_df[(sub_df["landmark"] == 24) & (sub_df["model"].isin(["lgbm_plus", "gnn", "grud", "strats", "SAPS 3"]))]
    print(s24.pivot(index="subgroup", columns="model", values="auroc").round(4).to_string())


if __name__ == "__main__":
    main()
