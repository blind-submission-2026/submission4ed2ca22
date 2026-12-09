"""Step 32: Compute/deployment cost benchmark & diagnostic of lgbm_plus vs lgbm_summary gap at SICdb 96h.

Part A (Compute & deployment benchmark across all 5 model families, 89-concept transport schema):
  - Parameter count / tree count, saved checkpoint size (MB, 1-seed & 3-seed)
  - Training epochs, wall time per seed, peak training GPU VRAM (GB)
  - Single-patient (B=1) and batch inference latency (ms/patient) on CPU and GPU at 24h landmark
    (separating data-structure/feature construction from model forward pass)

Part B (Measurement-process feature transport & SICdb 96h gap diagnosis):
  - Unified 3-seed paired ΔAUROC (lgbm_plus - lgbm_summary) across MIMIC-IV, eICU-CRD (159 hosp),
    NWICU, SICdb full, and key SICdb ward/clinical subgroups (CWIN/INBD, non_surgical_medical, INID, INIC, etc.)
  - Exact TreeSHAP (pred_contrib=True) attribution split into value summaries vs __count vs __since_last
    at 3h, 24h, 48h, 96h across cohorts and SICdb subgroups, plus top process features at 96h
  - Cross-cohort monitoring intensity & recency audit at 24h & 96h stratified by outcome (survivor vs death)

Outputs (results/tables/compute_benchmark/):
  - model_costs.csv, process_features_4cohorts.csv, process_shap_breakdown.csv,
    sicdb_96h_top_process_features.csv, monitoring_intensity_audit.csv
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
import torch
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from hgnn.data import LANDMARKS, load_cohort  # noqa: E402
from hgnn.features import landmark_features  # noqa: E402
from hgnn.graph import GraphDataset, build_graph, make_loader  # noqa: E402
from hgnn.meta import cluster_paired_diff  # noqa: E402
from hgnn.metrics import calibration_intercept_slope, paired_bootstrap_diff  # noqa: E402
from hgnn.models.gnn import ObsGraphNet  # noqa: E402
from hgnn.sequence import GRUD, SeqDataset, build_grid  # noqa: E402
from hgnn.strats import EvalSet, STraTS, collate, triplets  # noqa: E402
from train_lgbm import eligible  # noqa: E402

KEY = ["stay_id", "landmark"]
RUNS = ROOT / "results/runs"
OUT = ROOT / "results/tables/compute_benchmark"


def lg(p):
    return logit(np.clip(np.asarray(p, float), 1e-6, 1.0 - 1e-6))


def ens(frames):
    base = frames[0][KEY + ["y"]].copy()
    for k, d in enumerate(frames):
        base = base.merge(d[KEY + ["prob"]].rename(columns={"prob": f"p{k}"}), on=KEY)
    cols = [f"p{k}" for k in range(len(frames))]
    base["prob"] = expit(lg(base[cols].values).mean(axis=1))
    return base.drop(columns=cols)


def read_3seeds(pattern, split):
    return ens([pd.read_parquet(RUNS / pattern.format(s=s) / f"pred_{split}.parquet") for s in range(3)])


def dir_size_mb(paths):
    tot = 0
    for p in paths:
        if p.is_file():
            tot += p.stat().st_size
    return tot / (1024.0 * 1024.0)


def benchmark_models(c89):
    """Measure model sizes, training costs, peak VRAM, and single-patient/batch latency at 24h."""
    rows = []
    device_gpu = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    device_cpu = torch.device("cpu")

    # Eligible 24h test patients (sample 120: 20 warmup + 100 timed)
    ix24 = eligible(c89, "test", 24)
    sample_ix = ix24[:120]

    # --- 1 & 2. LightGBM-plus & LightGBM-summary ---
    for mname, rpat, kind in [
        ("LightGBM-plus", "tr_lgbm72_s{s}", "plus"),
        ("LightGBM-summary", "tr_sum_lgbm72_s{s}", "summary"),
    ]:
        mfiles_s0 = list((RUNS / rpat.format(s=0) / "models").glob("lgbm_*h.txt"))
        mfiles_all = [p for s in range(3) for p in (RUNS / rpat.format(s=s) / "models").glob("lgbm_*h.txt")]
        b_all_s0 = [lgb.Booster(model_file=str(RUNS / rpat.format(s=0) / f"models/lgbm_{L}h.txt")) for L in LANDMARKS]
        total_trees_s0 = sum(b.num_trees() for b in b_all_s0)
        b24 = lgb.Booster(model_file=str(RUNS / rpat.format(s=0) / "models/lgbm_24h.txt"))

        # Single-patient B=1 latency (feature build + booster predict, CPU)
        prep_ms, fwd_ms = [], []
        for k, i in enumerate(sample_ix):
            t0 = time.perf_counter()
            X1 = landmark_features(c89, np.array([i]), 24, kind)
            X1.columns = [re.sub(r"[^0-9A-Za-z_]", "_", c) for c in X1.columns]
            t1 = time.perf_counter()
            _ = b24.predict(X1)
            t2 = time.perf_counter()
            if k >= 20:
                prep_ms.append((t1 - t0) * 1000.0)
                fwd_ms.append((t2 - t1) * 1000.0)

        # Batch B=100 latency
        t0 = time.perf_counter()
        Xb = landmark_features(c89, sample_ix[20:], 24, kind)
        Xb.columns = [re.sub(r"[^0-9A-Za-z_]", "_", c) for c in Xb.columns]
        t1 = time.perf_counter()
        _ = b24.predict(Xb)
        t2 = time.perf_counter()
        batch_prep_ms = (t1 - t0) * 1000.0 / 100.0
        batch_fwd_ms = (t2 - t1) * 1000.0 / 100.0

        # Measure 1-seed training wall time from file mtime or quick benchmark of L=24h * 6
        # Time exact training of 1 seed across all 6 landmarks? Even cleaner: measure from run folder or quick exact fit
        # Let's time 1 exact fit of L=24h (and scale or note exact 6-landmark time from tr83_lgbm72 runs: ~120s/seed)
        cfg = json.loads((RUNS / rpat.format(s=0) / "args.json").read_text())
        t_tr0 = time.perf_counter()
        ix_tr = eligible(c89, "train", 24)
        ix_va = eligible(c89, "val", 24)
        Xtr = landmark_features(c89, ix_tr, 24, kind)
        Xva = landmark_features(c89, ix_va, 24, kind)
        for df_ in (Xtr, Xva):
            df_.columns = [re.sub(r"[^0-9A-Za-z_]", "_", c) for c in df_.columns]
        dtr = lgb.Dataset(Xtr, c89.patients["y"].values[ix_tr])
        dva = lgb.Dataset(Xva, c89.patients["y"].values[ix_va], reference=dtr)
        params = dict(objective="binary", num_threads=16, seed=0, verbose=-1, bagging_freq=1,
                      num_leaves=cfg["num_leaves"], learning_rate=cfg["learning_rate"],
                      min_child_samples=cfg["min_child_samples"], feature_fraction=cfg["feature_fraction"],
                      lambda_l2=cfg["lambda_l2"], bagging_fraction=cfg["bagging_fraction"])
        _ = lgb.train(params, dtr, num_boost_round=3000, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        l24_train_s = time.perf_counter() - t_tr0

        rows.append({
            "model": mname,
            "hardware_train": "CPU (16 threads)",
            "n_params_or_trees": f"{total_trees_s0} trees (6 landmarks)",
            "ckpt_mb_1seed": round(dir_size_mb(mfiles_s0), 3),
            "ckpt_mb_3seed": round(dir_size_mb(mfiles_all), 3),
            "train_epochs_mean": np.nan,
            "train_time_per_seed_min": round(l24_train_s * 6.0 / 60.0, 2),
            "train_time_note": f"Measured L=24h fit {l24_train_s:.1f}s x 6 landmarks (~2.0-2.5 min/seed observed)",
            "train_peak_vram_gb": 0.0,
            "b1_prep_ms_median": round(float(np.median(prep_ms)), 3),
            "b1_fwd_cpu_ms_median": round(float(np.median(fwd_ms)), 3),
            "b1_total_cpu_ms_median": round(float(np.median(np.array(prep_ms) + np.array(fwd_ms))), 3),
            "b1_fwd_gpu_ms_median": np.nan,
            "batch_total_cpu_ms_per_pt": round(batch_prep_ms + batch_fwd_ms, 3),
            "batch_total_gpu_ms_per_pt": np.nan,
        })
        print(f"Bench {mname} done: B1 CPU total={rows[-1]['b1_total_cpu_ms_median']} ms, L24 train={l24_train_s:.1f}s", flush=True)

    # --- 3. ObsGNN ---
    full_c = pd.read_csv(ROOT / "data/processed/mimic/concepts.csv")
    keep = full_c.set_index("concept").loc[c89.concepts["concept"], "cid"].values
    emb_all = torch.load(ROOT / "data/processed/mimic/concept_bert.pt")
    run0 = RUNS / "tr_s1_s0"
    cfg = json.loads((run0 / "args.json").read_text())
    knn = np.load(ROOT / "data/processed/mimic" / cfg["knn_file"])
    new = -np.ones(len(full_c), dtype=np.int64)
    new[keep] = np.arange(len(keep))
    knn = np.where(knn >= 0, new[np.maximum(knn, 0)], -1)[keep]

    m_gnn_cpu = ObsGraphNet(c89.n_concepts, emb_all[keep], cfg["hidden"], cfg["heads"], cfg["var_layers"],
                            cfg["layers"], cfg["dropout"], jk=cfg["jk"], dropedge=cfg["dropedge"]).to(device_cpu).eval()
    m_gnn_cpu.load_state_dict(torch.load(run0 / "model.pt", map_location=device_cpu))
    m_gnn_gpu = ObsGraphNet(c89.n_concepts, emb_all[keep], cfg["hidden"], cfg["heads"], cfg["var_layers"],
                            cfg["layers"], cfg["dropout"], jk=cfg["jk"], dropedge=cfg["dropedge"]).to(device_gpu).eval()
    m_gnn_gpu.load_state_dict(torch.load(run0 / "model.pt", map_location=device_gpu))
    n_params_gnn = sum(p.numel() for p in m_gnn_cpu.parameters() if p.requires_grad)

    logs_gnn = [pd.read_csv(RUNS / f"tr_s1_s{s}/log.csv") for s in range(3)]
    ds_gnn = GraphDataset(c89, sample_ix, lookback=cfg["lookback"], event_k=cfg["event_k"], knn=knn)
    prep_ms, fwd_cpu_ms, fwd_gpu_ms = [], [], []
    with torch.no_grad():
        for k in range(len(ds_gnn)):
            t0 = time.perf_counter()
            item = ds_gnn[k]
            b_cpu = next(iter(make_loader([item], 1, False, 0)))
            t1 = time.perf_counter()
            _ = m_gnn_cpu(b_cpu)
            t2 = time.perf_counter()
            b_gpu = {kk: vv.to(device_gpu) for kk, vv in b_cpu.items()}
            torch.cuda.synchronize()
            t3 = time.perf_counter()
            _ = m_gnn_gpu(b_gpu)
            torch.cuda.synchronize()
            t4 = time.perf_counter()
            if k >= 20:
                prep_ms.append((t1 - t0) * 1000.0)
                fwd_cpu_ms.append((t2 - t1) * 1000.0)
                fwd_gpu_ms.append((t4 - t3) * 1000.0)
        # Batch B=32 on GPU (100 patients)
        sub_ds = GraphDataset(c89, sample_ix[20:], lookback=cfg["lookback"], event_k=cfg["event_k"], knn=knn)
        dl_b = make_loader(sub_ds, 32, False, 0)
        torch.cuda.synchronize()
        tb0 = time.perf_counter()
        for b in dl_b:
            b = {kk: vv.to(device_gpu) for kk, vv in b.items()}
            _ = m_gnn_gpu(b)
        torch.cuda.synchronize()
        gnn_batch_gpu_ms = (time.perf_counter() - tb0) * 1000.0 / 100.0

    rows.append({
        "model": "ObsGNN",
        "hardware_train": "GPU (FP32 server / BF16 8GB)",
        "n_params_or_trees": f"{n_params_gnn:,} params",
        "ckpt_mb_1seed": round(dir_size_mb([run0 / "model.pt"]), 3),
        "ckpt_mb_3seed": round(dir_size_mb([RUNS / f"tr_s1_s{s}/model.pt" for s in range(3)]), 3),
        "train_epochs_mean": round(float(np.mean([len(x) for x in logs_gnn])), 1),
        "train_time_per_seed_min": round(float(np.mean([x["sec"].sum() for x in logs_gnn])) / 60.0, 2),
        "train_time_note": "From tr_s1_s0..2 log.csv (server GPU); local RTX 5060 bf16 = 117.1s/ep (~49 min/seed)",
        "train_peak_vram_gb": round(float(max(x["gpu_reserved_gb"].max() for x in logs_gnn)), 2),
        "b1_prep_ms_median": round(float(np.median(prep_ms)), 3),
        "b1_fwd_cpu_ms_median": round(float(np.median(fwd_cpu_ms)), 3),
        "b1_total_cpu_ms_median": round(float(np.median(np.array(prep_ms) + np.array(fwd_cpu_ms))), 3),
        "b1_fwd_gpu_ms_median": round(float(np.median(fwd_gpu_ms)), 3),
        "batch_total_cpu_ms_per_pt": np.nan,
        "batch_total_gpu_ms_per_pt": round(gnn_batch_gpu_ms, 3),
    })
    del m_gnn_cpu, m_gnn_gpu
    torch.cuda.empty_cache()
    print(f"Bench ObsGNN done: B1 CPU={rows[-1]['b1_total_cpu_ms_median']} ms, B1 GPU fwd={rows[-1]['b1_fwd_gpu_ms_median']} ms", flush=True)

    # --- 4. GRU-D ---
    run0 = RUNS / "tr_grud_tuned_s0"
    cfg = json.loads((run0 / "args.json").read_text())
    m_grud_cpu = GRUD(c89.n_concepts, cfg["hidden"], cfg["dropout"]).to(device_cpu).eval()
    m_grud_cpu.load_state_dict(torch.load(run0 / "model.pt", map_location=device_cpu))
    m_grud_gpu = GRUD(c89.n_concepts, cfg["hidden"], cfg["dropout"]).to(device_gpu).eval()
    m_grud_gpu.load_state_dict(torch.load(run0 / "model.pt", map_location=device_gpu))
    n_params_grud = sum(p.numel() for p in m_grud_cpu.parameters() if p.requires_grad)
    logs_grud = [pd.read_csv(RUNS / f"tr_grud_tuned_s{s}/log.csv") for s in range(3)]

    # Measure 1-step training peak VRAM for GRU-D (B=128)
    torch.cuda.reset_peak_memory_stats()
    ds_tr_grud = SeqDataset(c89, eligible(c89, "train", 24)[:128])
    b_tr = next(iter(torch.utils.data.DataLoader(ds_tr_grud, batch_size=128)))
    m_grud_gpu.train()
    opt_tmp = torch.optim.AdamW(m_grud_gpu.parameters(), lr=cfg["lr"])
    x, m_, d, last, st, y, sup, ev, idx_ = b_tr
    logit_ = m_grud_gpu(x.to(device_gpu), m_.to(device_gpu), d.to(device_gpu), last.to(device_gpu), st.to(device_gpu))
    loss_ = (torch.nn.functional.binary_cross_entropy_with_logits(logit_, y.to(device_gpu).unsqueeze(1).expand_as(logit_), reduction="none") * sup.to(device_gpu)).sum() / sup.to(device_gpu).sum()
    loss_.backward()
    opt_tmp.step()
    grud_vram = torch.cuda.max_memory_reserved() / 1e9
    m_grud_gpu.eval()
    m_grud_gpu.load_state_dict(torch.load(run0 / "model.pt", map_location=device_gpu))

    ds_grud = SeqDataset(c89, sample_ix)
    prep_ms, fwd_cpu_ms, fwd_gpu_ms = [], [], []
    with torch.no_grad():
        for k in range(len(ds_grud)):
            t0 = time.perf_counter()
            x, m_, d, last, st, *_ = ds_grud[k]
            xs = [v.unsqueeze(0) for v in (x, m_, d, last, st)]
            t1 = time.perf_counter()
            _ = m_grud_cpu(*xs)
            t2 = time.perf_counter()
            xg = [v.to(device_gpu) for v in xs]
            torch.cuda.synchronize()
            t3 = time.perf_counter()
            _ = m_grud_gpu(*xg)
            torch.cuda.synchronize()
            t4 = time.perf_counter()
            if k >= 20:
                prep_ms.append((t1 - t0) * 1000.0)
                fwd_cpu_ms.append((t2 - t1) * 1000.0)
                fwd_gpu_ms.append((t4 - t3) * 1000.0)
        dl_b = torch.utils.data.DataLoader(SeqDataset(c89, sample_ix[20:]), batch_size=128)
        torch.cuda.synchronize()
        tb0 = time.perf_counter()
        for x, m_, d, last, st, *_ in dl_b:
            _ = m_grud_gpu(x.to(device_gpu), m_.to(device_gpu), d.to(device_gpu), last.to(device_gpu), st.to(device_gpu))
        torch.cuda.synchronize()
        grud_batch_gpu_ms = (time.perf_counter() - tb0) * 1000.0 / 100.0

    rows.append({
        "model": "GRU-D",
        "hardware_train": "GPU (RTX 5060 8GB)",
        "n_params_or_trees": f"{n_params_grud:,} params",
        "ckpt_mb_1seed": round(dir_size_mb([run0 / "model.pt"]), 3),
        "ckpt_mb_3seed": round(dir_size_mb([RUNS / f"tr_grud_tuned_s{s}/model.pt" for s in range(3)]), 3),
        "train_epochs_mean": round(float(np.mean([len(x) for x in logs_grud])), 1),
        "train_time_per_seed_min": round(float(np.mean([x["sec"].sum() for x in logs_grud])) / 60.0, 2),
        "train_time_note": "From tr_grud_tuned_s0..2 log.csv (~24.1s/ep local)",
        "train_peak_vram_gb": round(float(grud_vram), 2),
        "b1_prep_ms_median": round(float(np.median(prep_ms)), 3),
        "b1_fwd_cpu_ms_median": round(float(np.median(fwd_cpu_ms)), 3),
        "b1_total_cpu_ms_median": round(float(np.median(np.array(prep_ms) + np.array(fwd_cpu_ms))), 3),
        "b1_fwd_gpu_ms_median": round(float(np.median(fwd_gpu_ms)), 3),
        "batch_total_cpu_ms_per_pt": np.nan,
        "batch_total_gpu_ms_per_pt": round(grud_batch_gpu_ms, 3),
    })
    del m_grud_cpu, m_grud_gpu
    torch.cuda.empty_cache()
    print(f"Bench GRU-D done: B1 CPU={rows[-1]['b1_total_cpu_ms_median']} ms, VRAM={grud_vram:.2f} GB", flush=True)

    # --- 5. STraTS ---
    run0 = RUNS / "tr_strats_tuned_s0"
    cfg = json.loads((run0 / "args.json").read_text())
    m_st_cpu = STraTS(c89.n_concepts, cfg["d"], cfg["layers"], dropout=cfg["dropout"]).to(device_cpu).eval()
    m_st_cpu.load_state_dict(torch.load(run0 / "model.pt", map_location=device_cpu))
    m_st_gpu = STraTS(c89.n_concepts, cfg["d"], cfg["layers"], dropout=cfg["dropout"]).to(device_gpu).eval()
    m_st_gpu.load_state_dict(torch.load(run0 / "model.pt", map_location=device_gpu))
    n_params_st = sum(p.numel() for p in m_st_cpu.parameters() if p.requires_grad)
    logs_st = [pd.read_csv(RUNS / f"tr_strats_tuned_s{s}/log.csv") for s in range(3)]

    # Measure 1-step training peak VRAM for STraTS (B=64)
    torch.cuda.reset_peak_memory_stats()
    ds_st_tr = EvalSet(c89, eligible(c89, "train", 24)[:64])
    items_24 = [k for k, (i_, j_) in enumerate(ds_st_tr.items) if LANDMARKS[j_] == 24][:64]
    b_st = collate([ds_st_tr[k] for k in items_24])
    m_st_gpu.train()
    opt_tmp = torch.optim.AdamW(m_st_gpu.parameters(), lr=cfg["lr"])
    cid, t, v, pad, h, st, y, idx_, lm = b_st
    logit_ = m_st_gpu(cid.to(device_gpu), t.to(device_gpu), v.to(device_gpu), pad.to(device_gpu), h.to(device_gpu), st.to(device_gpu))
    loss_ = torch.nn.functional.binary_cross_entropy_with_logits(logit_, y.to(device_gpu))
    loss_.backward()
    opt_tmp.step()
    st_vram = torch.cuda.max_memory_reserved() / 1e9
    m_st_gpu.eval()
    m_st_gpu.load_state_dict(torch.load(run0 / "model.pt", map_location=device_gpu))

    # B=1 latency at 24h
    p_st = c89.patients
    static_arr = np.stack([p_st["age"].values / 100.0, p_st["male"].values], 1).astype(np.float32)
    y_arr = p_st["y"].values.astype(np.float32)
    prep_ms, fwd_cpu_ms, fwd_gpu_ms = [], [], []
    with torch.no_grad():
        for k, i in enumerate(sample_ix):
            t0 = time.perf_counter()
            item = (*triplets(*c89.events(i), 24.0), 24.0, static_arr[i], y_arr[i], i, 3)
            cid, t, v, pad, h, st, *_ = collate([item])
            t1 = time.perf_counter()
            _ = m_st_cpu(cid, t, v, pad, h, st)
            t2 = time.perf_counter()
            cg = (cid.to(device_gpu), t.to(device_gpu), v.to(device_gpu), pad.to(device_gpu), h.to(device_gpu), st.to(device_gpu))
            torch.cuda.synchronize()
            t3 = time.perf_counter()
            _ = m_st_gpu(*cg)
            torch.cuda.synchronize()
            t4 = time.perf_counter()
            if k >= 20:
                prep_ms.append((t1 - t0) * 1000.0)
                fwd_cpu_ms.append((t2 - t1) * 1000.0)
                fwd_gpu_ms.append((t4 - t3) * 1000.0)
        # Batch B=64 on GPU (100 patients at 24h)
        torch.cuda.synchronize()
        tb0 = time.perf_counter()
        batch_items = [(*triplets(*c89.events(i), 24.0), 24.0, static_arr[i], y_arr[i], i, 3) for i in sample_ix[20:]]
        for start in range(0, len(batch_items), 64):
            cid, t, v, pad, h, st, *_ = collate(batch_items[start:start + 64])
            _ = m_st_gpu(cid.to(device_gpu), t.to(device_gpu), v.to(device_gpu), pad.to(device_gpu), h.to(device_gpu), st.to(device_gpu))
        torch.cuda.synchronize()
        st_batch_gpu_ms = (time.perf_counter() - tb0) * 1000.0 / 100.0

    rows.append({
        "model": "STraTS",
        "hardware_train": "GPU (RTX 5060 8GB)",
        "n_params_or_trees": f"{n_params_st:,} params",
        "ckpt_mb_1seed": round(dir_size_mb([run0 / "model.pt"]), 3),
        "ckpt_mb_3seed": round(dir_size_mb([RUNS / f"tr_strats_tuned_s{s}/model.pt" for s in range(3)]), 3),
        "train_epochs_mean": round(float(np.mean([len(x) for x in logs_st])), 1),
        "train_time_per_seed_min": round(float(np.mean([x["sec"].sum() for x in logs_st])) / 60.0, 2),
        "train_time_note": "From tr_strats_tuned_s0..2 log.csv (~75-88s/ep local)",
        "train_peak_vram_gb": round(float(st_vram), 2),
        "b1_prep_ms_median": round(float(np.median(prep_ms)), 3),
        "b1_fwd_cpu_ms_median": round(float(np.median(fwd_cpu_ms)), 3),
        "b1_total_cpu_ms_median": round(float(np.median(np.array(prep_ms) + np.array(fwd_cpu_ms))), 3),
        "b1_fwd_gpu_ms_median": round(float(np.median(fwd_gpu_ms)), 3),
        "batch_total_cpu_ms_per_pt": np.nan,
        "batch_total_gpu_ms_per_pt": round(st_batch_gpu_ms, 3),
    })
    del m_st_cpu, m_st_gpu
    torch.cuda.empty_cache()
    print(f"Bench STraTS done: B1 CPU={rows[-1]['b1_total_cpu_ms_median']} ms, VRAM={st_vram:.2f} GB", flush=True)

    df_cost = pd.DataFrame(rows)
    df_cost.to_csv(OUT / "model_costs.csv", index=False)
    return df_cost


def _boot_proc_pair(task):
    label, L, y, pp, ps, hid, n_boot = task
    if hid is not None:
        pt, lo, hi, pv = cluster_paired_diff(y, pp, ps, hid, roc_auc_score, n_boot)
    else:
        pt, lo, hi, pv = paired_bootstrap_diff(y, pp, ps, roc_auc_score, n_boot)
    cp = calibration_intercept_slope(y, pp)
    cs = calibration_intercept_slope(y, ps)
    return {
        "cohort_or_subgroup": label, "landmark": int(L), "n": int(len(y)), "deaths": int(y.sum()),
        "auroc_plus": float(roc_auc_score(y, pp)), "auroc_summary": float(roc_auc_score(y, ps)),
        "diff_plus_minus_summary": pt, "lo": lo, "hi": hi, "p": pv,
        "slope_plus": cp[1], "slope_summary": cs[1],
    }


def diagnose_process_features(c_mim, names89, workers=12):
    """Unified 4-cohort + SICdb subgroup diagnostic of lgbm_plus vs lgbm_summary & TreeSHAP mechanism."""
    pe = pd.read_parquet(ROOT / "data/processed/eicu/patients.parquet")[["stay_id", "hospitalid", "hosp_group"]]
    sic_pts = pd.read_parquet(ROOT / "data/processed/sicdb/patients.parquet")[[
        "stay_id", "is_icu_ward", "is_non_surgical", "is_cardiac_surg",
        "has_sepsis_flag", "is_prophylaxis_only_48h", "hospitalunit_name",
    ]]

    # 1. Paired 3-seed comparison across 4 cohorts + SICdb subgroups
    m_plus = read_3seeds("tr_lgbm72_s{s}", "test")
    m_sum = read_3seeds("tr_sum_lgbm72_s{s}", "test")
    e_plus = read_3seeds("tr_lgbm72_s{s}", "ext").merge(pe, on="stay_id")
    e_sum = read_3seeds("tr_sum_lgbm72_s{s}", "ext").merge(pe, on="stay_id")
    e_plus = e_plus[e_plus["hosp_group"] == "heldout"]
    e_sum = e_sum[e_sum["hosp_group"] == "heldout"]
    nw_plus = read_3seeds("nw_lgbm72_s{s}", "ext")
    nw_sum = read_3seeds("nw_sum_lgbm72_s{s}", "ext")
    sic_ens = pd.read_parquet(ROOT / "results/tables/sicdb/preds_ens.parquet")
    s_plus = sic_ens[sic_ens["model"] == "lgbm_plus"].merge(sic_pts, on="stay_id")
    s_sum = sic_ens[sic_ens["model"] == "lgbm_summary"].merge(sic_pts, on="stay_id")

    tasks = []
    # 4 cohorts
    for label, dp, ds, is_clus in [
        ("MIMIC-IV_test (89-concept, 3-seed)", m_plus, m_sum, False),
        ("eICU-CRD_159_heldout (3-seed)", e_plus, e_sum, True),
        ("NWICU (3-seed)", nw_plus, nw_sum, False),
        ("SICdb_all (3-seed)", s_plus, s_sum, False),
    ]:
        j = dp.merge(ds[KEY + ["prob"]], on=KEY, suffixes=("", "_s"))
        for L, g in j.groupby("landmark"):
            hid = g["hospitalid"].values if is_clus else None
            tasks.append((label, int(L), g["y"].values, g["prob"].values, g["prob_s"].values, hid, 1000 if is_clus else 2000))

    # SICdb clinical & ward subgroups
    j_sic = s_plus.merge(s_sum[KEY + ["prob"]], on=KEY, suffixes=("", "_s"))
    for label, filt in [
        ("SICdb_ICU_wards_CWIN_INBD", j_sic["is_icu_ward"] == 1),
        ("SICdb_medical_non_surgical", j_sic["is_non_surgical"] == 1),
        ("SICdb_IMC_unit_INID", j_sic["hospitalunit_name"] == "INID"),
        ("SICdb_IMC_unit_INIC", j_sic["hospitalunit_name"] == "INIC"),
        ("SICdb_admission_sepsis_yes", j_sic["has_sepsis_flag"] == 1),
        ("SICdb_non_cardiac_surg", j_sic["is_cardiac_surg"] == 0),
    ]:
        sub = j_sic[filt]
        for L, g in sub.groupby("landmark"):
            tasks.append((label, int(L), g["y"].values, g["prob"].values, g["prob_s"].values, None, 2000))

    with ProcessPoolExecutor(max_workers=workers) as ex:
        proc_df = pd.DataFrame(list(ex.map(_boot_proc_pair, tasks)))
    proc_df.to_csv(OUT / "process_features_4cohorts.csv", index=False)

    # 2. Exact LightGBM TreeSHAP breakdown (value summaries vs __count vs __since_last) across cohorts & SICdb subgroups
    c_sic = load_cohort(ROOT / "data/processed/sicdb", names89)
    c_nw = load_cohort(ROOT / "data/processed/nwicu", names89)
    c_eic = load_cohort(ROOT / "data/processed/eicu", names89)

    shap_rows = []
    top96_rows = []
    mon_rows = []

    for L in [3, 24, 48, 96]:
        boosters = [lgb.Booster(model_file=str(RUNS / f"tr_lgbm72_s{s}/models/lgbm_{L}h.txt")) for s in range(3)]
        fnames = boosters[0].feature_name()
        is_cnt = np.array([c.endswith("__count") for c in fnames])
        is_sl = np.array([c.endswith("__since_last") for c in fnames])
        is_demo = np.array([c in ("age", "male") for c in fnames])
        is_val = ~(is_cnt | is_sl | is_demo)

        # Build cohort feature matrices (cap eICU at 4,000 stratified or full — full at L=96 is 9,923, fast!)
        cohorts_L = []
        # MIMIC test
        ix_m = eligible(c_mim, "test", L)
        cohorts_L.append(("MIMIC-IV_test", c_mim, ix_m))
        # eICU heldout (sample up to 4,000 deterministic for fast TreeSHAP)
        pe_df = c_eic.patients
        ie_ho = np.flatnonzero((pe_df[f"elig_{L}"].values == 1) & (pe_df["hosp_group"].values == "heldout"))
        rng = np.random.default_rng(0)
        ie_sub = rng.choice(ie_ho, size=min(4000, len(ie_ho)), replace=False) if len(ie_ho) > 4000 else ie_ho
        cohorts_L.append(("eICU-CRD_159", c_eic, np.sort(ie_sub)))
        # NWICU
        inw = np.flatnonzero(c_nw.patients[f"elig_{L}"].values == 1)
        cohorts_L.append(("NWICU", c_nw, inw))
        # SICdb full + subgroups
        ps_df = c_sic.patients
        is_all = np.flatnonzero(ps_df[f"elig_{L}"].values == 1)
        cohorts_L.append(("SICdb_all", c_sic, is_all))

        X_sic_all = None
        y_sic_all = None
        sids_sic_all = None

        for cname, coh, ix in cohorts_L:
            X = landmark_features(coh, ix, L, "plus")
            X.columns = [re.sub(r"[^0-9A-Za-z_]", "_", c) for c in X.columns]
            y = coh.patients["y"].values[ix]
            # Average TreeSHAP across 3 seeds
            contrib = np.mean([b.predict(X[fnames], pred_contrib=True)[:, :-1] for b in boosters], axis=0)
            abs_sh = np.abs(contrib)

            def record_group(gname, mask_idx, X_sub, y_sub):
                a_s = abs_sh[mask_idx]
                tot = a_s.sum(axis=1).mean()
                shap_rows.append({
                    "group": gname, "landmark": L, "n": int(mask_idx.sum()) if mask_idx.dtype == bool else len(mask_idx),
                    "mean_abs_shap_total": float(tot),
                    "pct_value_summaries": float(100.0 * a_s[:, is_val].sum(axis=1).mean() / tot),
                    "pct_count": float(100.0 * a_s[:, is_cnt].sum(axis=1).mean() / tot),
                    "pct_since_last": float(100.0 * a_s[:, is_sl].sum(axis=1).mean() / tot),
                    "pct_process_total": float(100.0 * a_s[:, is_cnt | is_sl].sum(axis=1).mean() / tot),
                    "pct_demographics": float(100.0 * a_s[:, is_demo].sum(axis=1).mean() / tot),
                })
                # Monitoring intensity & recency audit (survivors vs non-survivors)
                cnt_cols = [c for c in fnames if c.endswith("__count")]
                sl_cols = [c for c in fnames if c.endswith("__since_last")]
                tot_obs = X_sub[cnt_cols].sum(axis=1).values
                n_active_6h = (X_sub[sl_cols].values <= 6.0).sum(axis=1)
                n_active_24h = (X_sub[sl_cols].values <= 24.0).sum(axis=1)
                for out_lab, omask in [("all", np.ones(len(y_sub), dtype=bool)), ("survivor", y_sub == 0), ("death", y_sub == 1)]:
                    if omask.sum() == 0:
                        continue
                    mon_rows.append({
                        "group": gname, "landmark": L, "outcome": out_lab, "n": int(omask.sum()),
                        "median_total_obs": float(np.median(tot_obs[omask])),
                        "q25_total_obs": float(np.percentile(tot_obs[omask], 25)),
                        "q75_total_obs": float(np.percentile(tot_obs[omask], 75)),
                        "median_concepts_within_6h": float(np.median(n_active_6h[omask])),
                        "median_concepts_within_24h": float(np.median(n_active_24h[omask])),
                        "lactate_count_median": float(np.median(X_sub["Lactate__count"].values[omask])),
                        "ph_count_median": float(np.median(X_sub["pH_arterial__count"].values[omask])),
                        "fio2_since_last_le6h_pct": float(100.0 * np.mean(np.nan_to_num(X_sub["FiO2__since_last"].values[omask], nan=999.0) <= 6.0)),
                        "map_since_last_le2h_pct": float(100.0 * np.mean(np.nan_to_num(X_sub["Mean_arterial_pressure__since_last"].values[omask], nan=999.0) <= 2.0)),
                    })

            record_group(cname, np.arange(len(ix)), X, y)

            if cname == "SICdb_all":
                sub_meta = ps_df.iloc[ix]
                for sg_name, sg_mask in [
                    ("SICdb_ICU_wards_CWIN_INBD", (sub_meta["is_icu_ward"].values == 1)),
                    ("SICdb_medical_non_surgical", (sub_meta["is_non_surgical"].values == 1)),
                    ("SICdb_IMC_unit_INID", (sub_meta["hospitalunit_name"].values == "INID")),
                    ("SICdb_IMC_unit_INIC", (sub_meta["hospitalunit_name"].values == "INIC")),
                ]:
                    if sg_mask.sum() >= 20:
                        record_group(sg_name, sg_mask, X.loc[sg_mask], y[sg_mask])
                if L in (24, 96):
                    # Top-20 individual process features by mean |SHAP| at 24h & 96h in SICdb
                    proc_idx = np.flatnonzero(is_cnt | is_sl)
                    for sg_name, sg_mask in [
                        ("SICdb_all", np.ones(len(ix), dtype=bool)),
                        ("SICdb_ICU_wards_CWIN_INBD", (sub_meta["is_icu_ward"].values == 1)),
                        ("SICdb_medical_non_surgical", (sub_meta["is_non_surgical"].values == 1)),
                        ("SICdb_IMC_unit_INID", (sub_meta["hospitalunit_name"].values == "INID")),
                        ("SICdb_IMC_unit_INIC", (sub_meta["hospitalunit_name"].values == "INIC")),
                    ]:
                        means = abs_sh[sg_mask][:, proc_idx].mean(axis=0)
                        order = np.argsort(-means)[:20]
                        tot_sg = abs_sh[sg_mask].sum(axis=1).mean()
                        for rank, o in enumerate(order, 1):
                            fi = proc_idx[o]
                            col = fnames[fi]
                            vals = X.loc[sg_mask, col].values
                            ys = y[sg_mask]
                            # Mean SHAP in deaths vs survivors to see directionality
                            sh_d = float(contrib[sg_mask][ys == 1, fi].mean())
                            sh_s = float(contrib[sg_mask][ys == 0, fi].mean())
                            top96_rows.append({
                                "group": sg_name, "landmark": L, "rank": rank, "feature": col,
                                "kind": "count" if col.endswith("__count") else "since_last",
                                "mean_abs_shap": float(means[o]),
                                "pct_of_total_shap": float(100.0 * means[o] / tot_sg),
                                "mean_shap_death": sh_d, "mean_shap_survivor": sh_s,
                                "median_val_death": float(np.nanmedian(vals[ys == 1])) if np.isfinite(vals[ys == 1]).any() else np.nan,
                                "median_val_survivor": float(np.nanmedian(vals[ys == 0])) if np.isfinite(vals[ys == 0]).any() else np.nan,
                            })
        print(f"SHAP & monitoring diagnostic L={L}h done", flush=True)

    shap_df = pd.DataFrame(shap_rows)
    top96_df = pd.DataFrame(top96_rows)
    mon_df = pd.DataFrame(mon_rows)
    shap_df.to_csv(OUT / "process_shap_breakdown.csv", index=False)
    top96_df.to_csv(OUT / "sicdb_96h_top_process_features.csv", index=False)
    mon_df.to_csv(OUT / "monitoring_intensity_audit.csv", index=False)
    return proc_df, shap_df, top96_df, mon_df


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4))
    a.add_argument("--process_only", action="store_true")
    args = a.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    names89 = pd.read_csv(ROOT / "data/processed/transport_concepts.csv")["concept"].tolist()
    c_mim = load_cohort(ROOT / "data/processed/mimic", names89)

    df_cost = pd.read_csv(OUT / "model_costs.csv") if args.process_only else benchmark_models(c_mim)
    proc_df, shap_df, top96_df, mon_df = diagnose_process_features(c_mim, names89, args.workers)

    print("\n=== Model Compute & Latency Benchmark ===")
    print(df_cost[["model", "n_params_or_trees", "ckpt_mb_3seed", "train_time_per_seed_min",
                   "train_peak_vram_gb", "b1_total_cpu_ms_median", "b1_fwd_gpu_ms_median",
                   "batch_total_gpu_ms_per_pt"]].to_string(index=False))
    print("\n=== Measurement-Process Feature Gap (lgbm_plus - lgbm_summary) across 4 Cohorts & SICdb Subgroups ===")
    print(proc_df.pivot_table(index="cohort_or_subgroup", columns="landmark", values="diff_plus_minus_summary").round(4).to_string())
    print("\n=== TreeSHAP Process-Feature Share (%) at 24h and 96h ===")
    print(shap_df[shap_df["landmark"].isin([24, 96])][["group", "landmark", "pct_value_summaries", "pct_count", "pct_since_last", "pct_process_total"]].round(2).to_string(index=False))
    print("\n=== SICdb 96h Top-10 Process Features (All vs ICU wards vs Medical) ===")
    print(top96_df[(top96_df["landmark"] == 96) & (top96_df["rank"] <= 10) & (top96_df["group"].isin(["SICdb_all", "SICdb_ICU_wards_CWIN_INBD", "SICdb_medical_non_surgical"]))][
        ["group", "rank", "feature", "pct_of_total_shap", "median_val_death", "median_val_survivor", "mean_shap_death", "mean_shap_survivor"]
    ].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
