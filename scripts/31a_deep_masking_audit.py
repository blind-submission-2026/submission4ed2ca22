"""Phase 3A: Cross-architecture MIMIC-IV counterfactual masking audit (4 model families x 3 seeds).

Evaluates all 4 trained 89-concept 3-seed model families on the MIMIC-IV test set under:
  - full            : all 89 transport concepts
  - masked_nwicu16  : 16 concepts unrecorded in NWICU removed before graph/grid/triplet/feature construction
  - masked_sicdb6   : 6 concepts unrecorded in SICdb removed
  - masked_gcs3     : 3 GCS components (GCS eye, GCS motor, GCS verbal) removed
  - masked_non_gcs3 : 3 non-GCS SICdb-absent concepts (Cortisol, TIBC, PT) removed

Also quantifies each architecture's predicted drop vs actual observed drop on NWICU and SICdb (full and
ICU-ward matched-acuity CWIN/INBD), and tests cross-architecture vulnerability differences (drop_model - drop_lgbm).

Outputs (results/tables/phase3_deep_masking/):
  - preds.parquet, auroc.csv, drops_paired.csv, share_summary.csv
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import re
import sys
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
from hgnn.metrics import bootstrap_ci, paired_bootstrap_diff  # noqa: E402
from hgnn.models.gnn import ObsGraphNet  # noqa: E402
from hgnn.sequence import GRUD, N_BINS, OFFSET, SeqDataset, build_grid  # noqa: E402
from hgnn.sicdb_map import UNRECORDED_CONCEPTS  # noqa: E402
from hgnn.strats import EvalSet, STraTS, collate, triplets  # noqa: E402
from train_gnn import predict as predict_gnn  # noqa: E402
from train_lgbm import eligible  # noqa: E402
from train_seq import predict as predict_seq  # noqa: E402
from train_strats import predict as predict_strats  # noqa: E402

KEY = ["stay_id", "landmark"]
MIMIC = ROOT / "data/processed/mimic"
OUT = ROOT / "results/tables/phase3_deep_masking"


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


class MaskedGraphDataset(GraphDataset):
    drop = None

    def __getitem__(self, k):
        i = self.idx[k]
        cid, t, z = self.c.events(i)
        if self.drop is not None and len(self.drop) > 0:
            m = ~np.isin(cid, self.drop)
            cid, t, z = cid[m], t[m], z[m]
        g = build_graph(cid, t, z, self.n_states[k], self.age[i], self.male[i], self.lookback, self.elig[i],
                        self.event_k, self.hist_all, self.knn)
        return g, self.y[i], i


class MaskedSeqDataset(SeqDataset):
    drop = None

    def __getitem__(self, k):
        i = self.idx[k]
        cid, t, z = self.c.events(i)
        if self.drop is not None and len(self.drop) > 0:
            m = ~np.isin(cid, self.drop)
            cid, t, z = cid[m], t[m], z[m]
        x, m_arr, d, last = build_grid(cid, t, z, self.c.n_concepts)
        ev = np.full(N_BINS, -1, np.int64)
        for j, L in enumerate(LANDMARKS):
            if self.elig[i, j] and L <= self.n_states[k]:
                ev[L + OFFSET - 1] = j
        sup = np.zeros(N_BINS, np.float32)
        sup[OFFSET:OFFSET + self.n_states[k]] = 1.0
        return (torch.from_numpy(x), torch.from_numpy(m_arr), torch.from_numpy(d), torch.from_numpy(last),
                torch.from_numpy(self.static[i]), torch.tensor(self.y[i]), torch.from_numpy(sup),
                torch.from_numpy(ev), torch.tensor(i))


class MaskedStratsEvalSet(EvalSet):
    drop = None

    def __getitem__(self, k):
        i, j = self.items[k]
        h = float(LANDMARKS[j])
        cid, t, z = self.c.events(i)
        if self.drop is not None and len(self.drop) > 0:
            m = ~np.isin(cid, self.drop)
            cid, t, z = cid[m], t[m], z[m]
        return (*triplets(cid, t, z, h), h, self.static[i], self.y[i], i, j)


def mask_lgbm_cols(X, concepts):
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


def run_lgbm_all(c89, mask_sets):
    out = {k: [] for k in ["full", *mask_sets.keys()]}
    for L in LANDMARKS:
        ix = eligible(c89, "test", L)
        X = landmark_features(c89, ix, L, "plus")
        boosters = [lgb.Booster(model_file=str(ROOT / f"results/runs/tr_lgbm72_s{s}/models/lgbm_{L}h.txt"))
                    for s in range(3)]
        y = c89.patients["y"].values[ix]
        sid = c89.patients["stay_id"].values[ix]
        X_full = X.copy()
        X_full.columns = [re.sub(r"[^0-9A-Za-z_]", "_", c) for c in X_full.columns]
        out["full"].append(pd.DataFrame({
            "stay_id": sid, "landmark": L, "y": y,
            "prob": expit(np.mean([lg(b.predict(X_full)) for b in boosters], axis=0)),
        }))
        for name, cpts in mask_sets.items():
            Xm = mask_lgbm_cols(X, cpts)
            out[name].append(pd.DataFrame({
                "stay_id": sid, "landmark": L, "y": y,
                "prob": expit(np.mean([lg(b.predict(Xm)) for b in boosters], axis=0)),
            }))
    return {k: pd.concat(v, ignore_index=True) for k, v in out.items()}


def run_gnn_all(c89, mask_idx_sets, workers):
    full_c = pd.read_csv(MIMIC / "concepts.csv")
    keep = full_c.set_index("concept").loc[c89.concepts["concept"], "cid"].values
    emb_all = torch.load(MIMIC / "concept_bert.pt")
    device = torch.device("cuda")
    models, ds, batch = [], None, None
    for s in range(3):
        run = ROOT / "results/runs" / f"tr_s1_s{s}"
        cfg = json.loads((run / "args.json").read_text())
        m = ObsGraphNet(c89.n_concepts, emb_all[keep], cfg["hidden"], cfg["heads"], cfg["var_layers"], cfg["layers"],
                        cfg["dropout"], jk=cfg["jk"], dropedge=cfg["dropedge"]).to(device)
        m.load_state_dict(torch.load(run / "model.pt", map_location=device))
        models.append(m)
        if ds is None:
            knn = np.load(MIMIC / cfg["knn_file"])
            new = -np.ones(len(full_c), dtype=np.int64)
            new[keep] = np.arange(len(keep))
            knn = np.where(knn >= 0, new[np.maximum(knn, 0)], -1)[keep]
            ds = MaskedGraphDataset(c89, c89.index_of("test"), lookback=cfg["lookback"], event_k=cfg["event_k"], knn=knn)
            batch = cfg["batch"]
    out = {}
    for name, drop_idx in [("full", None), *mask_idx_sets.items()]:
        ds.drop = None if drop_idx is None else np.asarray(drop_idx, dtype=np.int64)
        dl = make_loader(ds, batch, False, workers)
        out[name] = ens([predict_gnn(m, dl, device, c89) for m in models])
        torch.cuda.empty_cache()
        print(f"ObsGNN masking [{name}] done", flush=True)
    return out


def run_grud_all(c89, mask_idx_sets, workers):
    device = torch.device("cuda")
    models, batch = [], None
    for s in range(3):
        run = ROOT / "results/runs" / f"tr_grud_tuned_s{s}"
        cfg = json.loads((run / "args.json").read_text())
        m = GRUD(c89.n_concepts, cfg["hidden"], cfg["dropout"]).to(device)
        m.load_state_dict(torch.load(run / "model.pt", map_location=device))
        models.append(m)
        batch = cfg["batch"] * 2
    ds = MaskedSeqDataset(c89, c89.index_of("test"))
    out = {}
    for name, drop_idx in [("full", None), *mask_idx_sets.items()]:
        ds.drop = None if drop_idx is None else np.asarray(drop_idx, dtype=np.int64)
        dl = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers)
        out[name] = ens([predict_seq(m, dl, device, c89) for m in models])
        torch.cuda.empty_cache()
        print(f"GRU-D masking [{name}] done", flush=True)
    return out


def run_strats_all(c89, mask_idx_sets, workers):
    device = torch.device("cuda")
    models, batch = [], None
    for s in range(3):
        run = ROOT / "results/runs" / f"tr_strats_tuned_s{s}"
        cfg = json.loads((run / "args.json").read_text())
        m = STraTS(c89.n_concepts, cfg["d"], cfg["layers"], dropout=cfg["dropout"]).to(device)
        m.load_state_dict(torch.load(run / "model.pt", map_location=device))
        models.append(m)
        batch = cfg["batch"] * 2
    ds = MaskedStratsEvalSet(c89, c89.index_of("test"))
    out = {}
    for name, drop_idx in [("full", None), *mask_idx_sets.items()]:
        ds.drop = None if drop_idx is None else np.asarray(drop_idx, dtype=np.int64)
        dl = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=False, collate_fn=collate, num_workers=workers)
        out[name] = ens([predict_strats(m, dl, device, c89) for m in models])
        torch.cuda.empty_cache()
        print(f"STraTS masking [{name}] done", flush=True)
    return out


def _boot_auroc(task):
    model, scenario, L, y, p, n_boot = task
    lo, hi = bootstrap_ci(y, p, roc_auc_score, n_boot)
    return {"model": model, "scenario": scenario, "landmark": int(L), "n": int(len(y)),
            "events": int(y.sum()), "auroc": float(roc_auc_score(y, p)), "lo": lo, "hi": hi}


def _boot_drop(task):
    comp, model, scenario, L, y, pf, pm, n_boot = task
    pt, lo, hi, p = paired_bootstrap_diff(y, pf, pm, roc_auc_score, n_boot)
    return {"comparison": comp, "model": model, "scenario": scenario, "landmark": int(L),
            "n": int(len(y)), "drop": pt, "lo": lo, "hi": hi, "p": p}


def _boot_drop_diff(task):
    model, ref, scenario, L, y, af, am, bf, bm, n_boot = task
    rng = np.random.default_rng(0)
    f = roc_auc_score
    pt = (f(y, af) - f(y, am)) - (f(y, bf) - f(y, bm))
    ds = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        ds.append((f(y[i], af[i]) - f(y[i], am[i])) - (f(y[i], bf[i]) - f(y[i], bm[i])))
    ds = np.asarray(ds)
    lo, hi = np.percentile(ds, [2.5, 97.5])
    pv = min(1.0, 2.0 * min(float(np.mean(ds <= 0)), float(np.mean(ds >= 0))))
    return {"comparison": f"drop({model}) - drop({ref})", "model": model, "scenario": scenario,
            "landmark": int(L), "n": int(len(y)), "drop": float(pt), "lo": float(lo), "hi": float(hi), "p": pv}


def _boot_share(task):
    model, target, scenario, L, ym, pf, pm, yt, pt_arr, n_boot = task
    rng = np.random.default_rng(0)
    af = float(roc_auc_score(ym, pf))
    am = float(roc_auc_score(ym, pm))
    at = float(roc_auc_score(yt, pt_arr))
    loss_pred = af - am
    loss_obs = af - at
    share = loss_pred / loss_obs if loss_obs > 1e-4 else np.nan
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(ym), len(ym))
        k = rng.integers(0, len(yt), len(yt))
        if ym[i].min() == ym[i].max() or yt[k].min() == yt[k].max():
            continue
        bf = roc_auc_score(ym[i], pf[i])
        bo = bf - roc_auc_score(yt[k], pt_arr[k])
        if bo > 1e-4:
            bs.append((bf - roc_auc_score(ym[i], pm[i])) / bo)
    lo, hi = (np.percentile(bs, [2.5, 97.5]) if len(bs) >= 20 else (np.nan, np.nan))
    return {"model": model, "target": target, "mask_scenario": scenario, "landmark": int(L),
            "mimic_full": af, "mimic_masked": am, "target_89": at,
            "pred_drop": loss_pred, "obs_drop": loss_obs, "share": share, "share_lo": float(lo), "share_hi": float(hi)}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--n_boot", type=int, default=2000)
    a.add_argument("--workers", type=int, default=6)
    a.add_argument("--boot_workers", type=int, default=min(12, os.cpu_count() or 4))
    a.add_argument("--reuse_preds", action="store_true")
    args = a.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    names89 = pd.read_csv(ROOT / "data/processed/transport_concepts.csv")["concept"].tolist()
    names73 = pd.read_csv(ROOT / "data/processed/transport_concepts_nwicu.csv")["concept"].tolist()
    names83 = pd.read_csv(ROOT / "data/processed/transport_concepts_sicdb.csv")["concept"].tolist()
    nwicu16 = sorted(set(names89) - set(names73))
    sicdb6 = sorted(set(names89) - set(names83))
    gcs3 = ["GCS eye", "GCS motor", "GCS verbal"]
    non_gcs3 = sorted(set(sicdb6) - set(gcs3))
    assert set(sicdb6) == set(UNRECORDED_CONCEPTS.keys())
    assert len(nwicu16) == 16 and len(sicdb6) == 6
    print(f"Mask sets: nwicu16={len(nwicu16)}, sicdb6={len(sicdb6)}, gcs3={len(gcs3)}, non_gcs3={len(non_gcs3)}", flush=True)

    mask_sets = {
        "masked_nwicu16": nwicu16,
        "masked_sicdb6": sicdb6,
        "masked_gcs3": gcs3,
        "masked_non_gcs3": non_gcs3,
    }

    if args.reuse_preds and (OUT / "preds.parquet").exists():
        all_p = pd.read_parquet(OUT / "preds.parquet")
        results = {}
        for (m, sc), g in all_p.groupby(["model", "scenario"]):
            results.setdefault(m, {})[sc] = g.drop(columns=["model", "scenario"]).reset_index(drop=True)
        print(f"Reused {OUT / 'preds.parquet'}", flush=True)
    else:
        c89 = load_cohort(MIMIC, names89)
        c2id = c89.concepts.set_index("concept")["cid"]
        mask_idx_sets = {k: c2id.loc[v].values for k, v in mask_sets.items()}

        results = {
            "lgbm_plus": run_lgbm_all(c89, mask_sets),
            "gnn": run_gnn_all(c89, mask_idx_sets, args.workers),
            "grud": run_grud_all(c89, mask_idx_sets, args.workers),
            "strats": run_strats_all(c89, mask_idx_sets, args.workers),
        }

        # Exact sanity verification against stored MIMIC-IV test predictions for all 4 architectures
        ref_pats = {
            "lgbm_plus": "tr_lgbm72_s{s}",
            "gnn": "tr_s1_s{s}",
            "grud": "tr_grud_tuned_s{s}",
            "strats": "tr_strats_tuned_s{s}",
        }
        for m, pat in ref_pats.items():
            ref = read_runs(pat, "test").merge(results[m]["full"], on=KEY, suffixes=("_ref", ""))
            err = float(np.abs(ref["prob"] - ref["prob_ref"]).max())
            print(f"Sanity check {m} full vs stored: max |diff| = {err:.2e} (n={len(ref)})", flush=True)
            assert err < 1e-4, f"Mismatch for {m}: {err}"

        frames = []
        for m, sc_dict in results.items():
            for sc, df in sc_dict.items():
                frames.append(df.assign(model=m, scenario=sc))
        pd.concat(frames, ignore_index=True).to_parquet(OUT / "preds.parquet", index=False)

    # 1. AUROC table
    auroc_tasks = []
    for m, sc_dict in results.items():
        for sc, df in sc_dict.items():
            for L, g in df.groupby("landmark"):
                auroc_tasks.append((m, sc, int(L), g["y"].values, g["prob"].values, 1000))
    with ProcessPoolExecutor(max_workers=args.boot_workers) as ex:
        auroc_df = pd.DataFrame(list(ex.map(_boot_auroc, auroc_tasks)))
    auroc_df.to_csv(OUT / "auroc.csv", index=False)

    # 2. Paired drops & cross-architecture drop differences
    drop_tasks = []
    diff_tasks = []
    scenarios = ["masked_nwicu16", "masked_sicdb6", "masked_gcs3", "masked_non_gcs3"]
    for m in ["lgbm_plus", "gnn", "grud", "strats"]:
        for sc in scenarios:
            j = results[m]["full"].merge(results[m][sc][KEY + ["prob"]], on=KEY, suffixes=("_f", "_m"))
            for L, g in j.groupby("landmark"):
                drop_tasks.append((f"{m}: full - {sc}", m, sc, int(L), g["y"].values,
                                   g["prob_f"].values, g["prob_m"].values, args.n_boot))
    for m in ["gnn", "grud", "strats"]:
        for sc in ["masked_nwicu16", "masked_sicdb6", "masked_gcs3"]:
            j = (results[m]["full"].rename(columns={"prob": "af"})
                 .merge(results[m][sc][KEY + ["prob"]].rename(columns={"prob": "am"}), on=KEY)
                 .merge(results["lgbm_plus"]["full"][KEY + ["prob"]].rename(columns={"prob": "bf"}), on=KEY)
                 .merge(results["lgbm_plus"][sc][KEY + ["prob"]].rename(columns={"prob": "bm"}), on=KEY))
            for L, g in j.groupby("landmark"):
                diff_tasks.append((m, "lgbm_plus", sc, int(L), g["y"].values,
                                   g["af"].values, g["am"].values, g["bf"].values, g["bm"].values, args.n_boot))
    with ProcessPoolExecutor(max_workers=args.boot_workers) as ex:
        drops_df = pd.DataFrame(list(ex.map(_boot_drop, drop_tasks)) + list(ex.map(_boot_drop_diff, diff_tasks)))
    drops_df.to_csv(OUT / "drops_paired.csv", index=False)

    # 3. Share of actual drop explained across all 4 architectures on NWICU and SICdb (All + ICU wards)
    nw_pats = {
        "lgbm_plus": "nw_lgbm72_s{s}",
        "gnn": "nw_s1_s{s}",
        "grud": "nw_grud_tuned_s{s}",
        "strats": "nw_strats_tuned_s{s}",
    }
    sic_ens = pd.read_parquet(ROOT / "results/tables/sicdb/preds_ens.parquet")
    sic_pts = pd.read_parquet(ROOT / "data/processed/sicdb/patients.parquet")[["stay_id", "is_icu_ward", "is_non_surgical"]]
    sic_ens = sic_ens.merge(sic_pts, on="stay_id")

    share_tasks = []
    for m in ["lgbm_plus", "gnn", "grud", "strats"]:
        nw_df = read_runs(nw_pats[m], "ext")
        sic_df = sic_ens[sic_ens["model"] == m]
        sic_icu = sic_df[sic_df["is_icu_ward"] == 1]
        sic_med = sic_df[sic_df["is_non_surgical"] == 1]
        for L in LANDMARKS:
            mf = results[m]["full"][results[m]["full"]["landmark"] == L].sort_values("stay_id")
            # NWICU
            mm_nw = results[m]["masked_nwicu16"][results[m]["masked_nwicu16"]["landmark"] == L].sort_values("stay_id")
            tnw = nw_df[nw_df["landmark"] == L]
            share_tasks.append((m, "NWICU", "masked_nwicu16", int(L), mf["y"].values, mf["prob"].values,
                                mm_nw["prob"].values, tnw["y"].values, tnw["prob"].values, args.n_boot))
            # SICdb all, ICU wards, medical
            mm_sic = results[m]["masked_sicdb6"][results[m]["masked_sicdb6"]["landmark"] == L].sort_values("stay_id")
            for tname, tdf in [("SICdb_all", sic_df), ("SICdb_ICU_wards", sic_icu), ("SICdb_medical", sic_med)]:
                tl = tdf[tdf["landmark"] == L]
                share_tasks.append((m, tname, "masked_sicdb6", int(L), mf["y"].values, mf["prob"].values,
                                    mm_sic["prob"].values, tl["y"].values, tl["prob"].values, args.n_boot))

    with ProcessPoolExecutor(max_workers=args.boot_workers) as ex:
        share_df = pd.DataFrame(list(ex.map(_boot_share, share_tasks)))
    share_df.to_csv(OUT / "share_summary.csv", index=False)

    print("\n=== Counterfactual Masking Drops (full - masked) across 4 architectures ===")
    dsub = drops_df[~drops_df["comparison"].str.startswith("drop(")]
    print(dsub.pivot_table(index=["scenario", "model"], columns="landmark", values="drop").round(4).to_string())
    print("\n=== Explained Share Summary (NWICU & SICdb_ICU_wards) at 3h, 24h, 96h ===")
    ssub = share_df[share_df["target"].isin(["NWICU", "SICdb_ICU_wards"]) & share_df["landmark"].isin([3, 24, 96])]
    print(ssub[["target", "model", "landmark", "pred_drop", "obs_drop", "share", "share_lo", "share_hi"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
