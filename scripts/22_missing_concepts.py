"""Step 22: concepts that NWICU never records, and transport to NWICU.

A. Masking. The transport-schema models (LightGBM-plus tr_lgbm72_s0-2 and ObsGNN tr_s1_s0-2, 89 concepts) predict the
   MIMIC-IV test patients again with every observation of the 16 concepts that NWICU never records removed
   (results/tables/coverage_concepts.csv). This measures how much of the loss in NWICU the absence of these
   concepts can explain, with everything else (patients, hospital, definitions) unchanged.
B. Schema-matched models. LightGBM-plus trained in MIMIC-IV on the 73 concepts that NWICU records
   (tr73_lgbm72_s0-2, scripts/run_schema_lgbm.sh), evaluated in the MIMIC-IV test set and in NWICU.
All models are three-seed ensembles (mean logit). Paired patient bootstrap (2,000 samples) for: full minus masked
(each model), the difference in this drop between LightGBM-plus and ObsGNN, and schema-matched minus full model.
Outputs: results/tables/missing/{auroc,paired}.csv, results/tables/missing/preds.parquet

  python scripts/22_missing_concepts.py [--n_boot 2000] [--workers 8]
"""
import argparse
import json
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
from train_gnn import predict  # noqa: E402
from train_lgbm import eligible  # noqa: E402

KEY = ["stay_id", "landmark"]
MIMIC = ROOT / "data/processed/mimic"


def lg(p):
    return logit(np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6))


def ens(frames):
    """Mean-logit ensemble of prediction frames with columns stay_id, landmark, y, prob."""
    base = frames[0][KEY + ["y"]].copy()
    for k, d in enumerate(frames):
        base = base.merge(d[KEY + ["prob"]].rename(columns={"prob": f"p{k}"}), on=KEY)
    cols = [f"p{k}" for k in range(len(frames))]
    base["prob"] = expit(lg(base[cols].values).mean(axis=1))
    return base.drop(columns=cols)


def read_runs(pattern, split):
    return ens([pd.read_parquet(ROOT / "results/runs" / pattern.format(s=s) / f"pred_{split}.parquet") for s in range(3)])


class MaskedDataset(GraphDataset):
    drop = None  # array of concept indices whose observations are removed

    def __getitem__(self, k):
        i = self.idx[k]
        cid, t, z = self.c.events(i)
        if self.drop is not None:
            m = ~np.isin(cid, self.drop)
            cid, t, z = cid[m], t[m], z[m]
        g = build_graph(cid, t, z, self.n_states[k], self.age[i], self.male[i], self.lookback, self.elig[i],
                        self.event_k, self.hist_all, self.knn)
        return g, self.y[i], i


def lgbm_masked(c89, absent):
    """Full and masked predictions of the transport-schema LightGBM-plus (three seeds) in the MIMIC-IV test set."""
    full, masked = [], []
    for L in LANDMARKS:
        ix = eligible(c89, "test", L)
        X = landmark_features(c89, ix, L, "plus")
        Xm = X.copy()
        for c in absent:
            for s in ["mean", "min", "max", "std", "last", "since_last"]:
                Xm[f"{c}__{s}"] = np.nan
            Xm[f"{c}__count"] = 0.0
        for d in (X, Xm):
            d.columns = [re.sub(r"[^0-9A-Za-z_]", "_", c) for c in d.columns]
        boosters = [lgb.Booster(model_file=str(ROOT / f"results/runs/tr_lgbm72_s{s}/models/lgbm_{L}h.txt"))
                    for s in range(3)]
        y = c89.patients["y"].values[ix]
        sid = c89.patients["stay_id"].values[ix]
        for out, data in ((full, X), (masked, Xm)):
            p = expit(np.mean([lg(b.predict(data)) for b in boosters], axis=0))
            out.append(pd.DataFrame({"stay_id": sid, "landmark": L, "y": y, "prob": p}))
        print(f"LightGBM L={L}h n={len(ix)}", flush=True)
    return pd.concat(full), pd.concat(masked)


def gnn_masked(c89, absent_idx, workers):
    """Full and masked predictions of the transport-schema ObsGNN (three seeds) in the MIMIC-IV test set."""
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
        m.load_state_dict(torch.load(run / "model.pt"))
        models.append(m)
        if ds is None:  # relation graph re-indexed to the 89 transport concepts, as in scripts/train_gnn.py
            knn = np.load(MIMIC / cfg["knn_file"])
            new = -np.ones(len(full_c), dtype=np.int64)
            new[keep] = np.arange(len(keep))
            knn = np.where(knn >= 0, new[np.maximum(knn, 0)], -1)[keep]
            ds = MaskedDataset(c89, c89.index_of("test"), lookback=cfg["lookback"], event_k=cfg["event_k"], knn=knn)
            batch = cfg["batch"]
    out = []
    for drop in (None, np.asarray(absent_idx)):
        ds.drop = drop
        dl = make_loader(ds, batch, False, workers)
        out.append(ens([predict(m, dl, device, c89) for m in models]))
        torch.cuda.empty_cache()
        print(f"ObsGNN pass done (masked={drop is not None})", flush=True)
    return out[0], out[1]


def drop_diff(y, a_full, a_mask, b_full, b_mask, n_boot=2000, seed=0):
    """(AUROC drop of model a) minus (AUROC drop of model b) on the same patients; point, 95% CI, bootstrap p."""
    rng = np.random.default_rng(seed)
    f = roc_auc_score
    point = (f(y, a_full) - f(y, a_mask)) - (f(y, b_full) - f(y, b_mask))
    d = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        d.append((f(y[i], a_full[i]) - f(y[i], a_mask[i])) - (f(y[i], b_full[i]) - f(y[i], b_mask[i])))
    d = np.asarray(d)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return point, lo, hi, min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0)))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--n_boot", type=int, default=2000)
    a.add_argument("--workers", type=int, default=8)
    args = a.parse_args()
    out = ROOT / "results/tables/missing"
    out.mkdir(parents=True, exist_ok=True)
    names89 = pd.read_csv(ROOT / "data/processed/transport_concepts.csv")["concept"].tolist()
    cov = pd.read_csv(ROOT / "results/tables/coverage_concepts.csv").set_index("concept")
    absent = sorted(set(cov.index[cov["NWICU"] == 0]) & set(names89))
    c89 = load_cohort(MIMIC, names89)
    absent_idx = c89.concepts.set_index("concept").loc[absent, "cid"].values
    print(f"{len(absent)} absent concepts: {', '.join(absent)}", flush=True)

    preds = {}
    preds["mimic_lgbm_full"], preds["mimic_lgbm_masked"] = lgbm_masked(c89, absent)
    preds["mimic_gnn_full"], preds["mimic_gnn_masked"] = gnn_masked(c89, absent_idx, args.workers)
    preds["mimic_lgbm73"] = read_runs("tr73_lgbm72_s{s}", "test")
    preds["nwicu_lgbm89"] = read_runs("nw_lgbm72_s{s}", "ext")
    preds["nwicu_lgbm73"] = read_runs("tr73_lgbm72_s{s}", "ext")
    preds["nwicu_gnn89"] = read_runs("nw_s1_s{s}", "ext")
    # sanity check: the unmasked passes reproduce the stored test predictions of the transport-schema models
    for name, pat in (("mimic_lgbm_full", "tr_lgbm72_s{s}"), ("mimic_gnn_full", "tr_s1_s{s}")):
        ref = read_runs(pat, "test").merge(preds[name], on=KEY, suffixes=("_ref", ""))
        print(f"{name}: max |prob - stored| = {np.abs(ref['prob'] - ref['prob_ref']).max():.2e} (n={len(ref)})",
              flush=True)

    allp = pd.concat([d.assign(setting=k) for k, d in preds.items()], ignore_index=True)
    allp.to_parquet(out / "preds.parquet", index=False)
    rows = []
    for k, d in preds.items():
        for L, g in d.groupby("landmark"):
            lo, hi = bootstrap_ci(g["y"], g["prob"], roc_auc_score, 1000)
            rows.append({"setting": k, "landmark": L, "n": len(g), "events": int(g["y"].sum()),
                         "auroc": roc_auc_score(g["y"], g["prob"]), "lo": lo, "hi": hi})
    pd.DataFrame(rows).to_csv(out / "auroc.csv", index=False)

    paired = []

    def add(name, a_key, b_key):
        j = preds[a_key].merge(preds[b_key][KEY + ["prob"]], on=KEY, suffixes=("", "_b"))
        for L, g in j.groupby("landmark"):
            pt, lo, hi, p = paired_bootstrap_diff(g["y"].values, g["prob"].values, g["prob_b"].values, roc_auc_score,
                                                  args.n_boot)
            paired.append({"comparison": name, "landmark": L, "n": len(g), "diff": pt, "lo": lo, "hi": hi, "p": p})

    add("lgbm: full - masked (MIMIC-IV)", "mimic_lgbm_full", "mimic_lgbm_masked")
    add("gnn: full - masked (MIMIC-IV)", "mimic_gnn_full", "mimic_gnn_masked")
    add("lgbm: 73 - 89 concepts (MIMIC-IV)", "mimic_lgbm73", "mimic_lgbm_full")
    add("lgbm: 73 - 89 concepts (NWICU)", "nwicu_lgbm73", "nwicu_lgbm89")
    add("lgbm 73 concepts - gnn 89 (NWICU)", "nwicu_lgbm73", "nwicu_gnn89")
    j = preds["mimic_lgbm_full"].rename(columns={"prob": "lf"})
    for k, c in (("mimic_lgbm_masked", "lm"), ("mimic_gnn_full", "gf"), ("mimic_gnn_masked", "gm")):
        j = j.merge(preds[k][KEY + ["prob"]].rename(columns={"prob": c}), on=KEY)
    for L, g in j.groupby("landmark"):
        pt, lo, hi, p = drop_diff(g["y"].values, g["lf"].values, g["lm"].values, g["gf"].values, g["gm"].values,
                                  args.n_boot)
        paired.append({"comparison": "drop lgbm - drop gnn (MIMIC-IV masking)", "landmark": L, "n": len(g),
                       "diff": pt, "lo": lo, "hi": hi, "p": p})
    pd.DataFrame(paired).to_csv(out / "paired.csv", index=False)
    print(pd.DataFrame(rows).pivot(index="landmark", columns="setting", values="auroc").round(3).to_string())
    print(pd.DataFrame(paired).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
