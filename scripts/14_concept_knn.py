"""Step 14: concept relation graphs for the observation-node graph model (training patients only).

Methods
  corr      Pearson correlation of per-patient mean standardized values over the first 24 h after onset
            (pairs observed together in at least MIN_PAIR training patients); the K largest |r| per concept
  comeasure Jaccard index of the sets of training patients in whom both concepts were measured in the first 24 h
  random    K random partners per concept (fixed seed); control for the effect of the relation structure itself
Outputs: data/processed/mimic/concept_knn_<method>_k<K>.npy (int [n_concepts, K], -1 = no partner)
         data/processed/mimic/concept_knn.npy (= corr, K = 8; used by the pilot runs)

  python scripts/14_concept_knn.py                 # all methods for K in 4, 8, 16
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MIN_PAIR = 500
KS = [4, 8, 16]


def top_k(score, k):
    a = np.nan_to_num(score.copy(), nan=-1.0)
    np.fill_diagonal(a, -1.0)
    knn = np.argsort(-a, axis=1)[:, :k]
    return np.where(np.take_along_axis(a, knn, axis=1) > 0, knn, -1)


def main(proc=ROOT / "data/processed/mimic"):
    p = pd.read_parquet(proc / "patients.parquet")
    ev = pd.read_parquet(proc / "events.parquet", columns=["stay_id", "cid", "t_h", "z"])
    ev = ev[ev["stay_id"].isin(p.loc[p["split"] == "train", "stay_id"]) & (ev["t_h"] <= 24)]
    n_c = len(pd.read_csv(proc / "concepts.csv"))
    wide = ev.groupby(["stay_id", "cid"])["z"].mean().unstack().reindex(columns=range(n_c))
    corr = wide.corr(min_periods=MIN_PAIR).abs().values
    m = wide.notna().values.astype(np.float32)
    inter = m.T @ m
    union = m.sum(0)[:, None] + m.sum(0)[None, :] - inter
    jacc = np.where(union > 0, inter / np.maximum(union, 1), np.nan)
    jacc[inter < MIN_PAIR] = np.nan
    rng = np.random.default_rng(2026)
    rand = rng.random((n_c, n_c))
    for k in KS:
        for name, score in [("corr", corr), ("comeasure", jacc), ("random", rand)]:
            knn = top_k(score, k)
            np.save(proc / f"concept_knn_{name}_k{k}.npy", knn)
            print(f"{name} k={k}: concepts with < k partners: {int((knn < 0).any(axis=1).sum())}")
    np.save(proc / "concept_knn.npy", top_k(corr, 8))
    names = pd.read_csv(proc / "concepts.csv").set_index("cid")["concept"]
    lac = names[names == "Lactate"].index[0]
    for name in ["corr", "comeasure", "random"]:
        knn = np.load(proc / f"concept_knn_{name}_k8.npy")
        print(name, "Lactate ->", [names[j] for j in knn[lac] if j >= 0])


if __name__ == "__main__":
    main(*[Path(x) for x in sys.argv[1:]])
