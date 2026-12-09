"""SOFA reference: latest 24-h SOFA at or before t0 + L (anchored to sepsis onset), mapped to a probability by a
per-landmark logistic model fitted on training patients (monotone, so AUROC equals that of the raw score).

  python scripts/train_sofa.py --run sofa
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hgnn.data import LANDMARKS  # noqa: E402


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--run", default="sofa")
    a.add_argument("--data", default=str(ROOT / "data/processed/mimic"))
    a.add_argument("--sofa", default=str(ROOT / "data/interim/mimic_sofa_hourly.parquet"))
    args = a.parse_args()
    out = ROOT / "results/runs" / args.run
    out.mkdir(parents=True, exist_ok=True)
    p = pd.read_parquet(Path(args.data) / "patients.parquet")
    s = pd.read_parquet(args.sofa).merge(p[["stay_id", "t0_from_intime_h"]], on="stay_id")
    s["t_h"] = s["end_min"] / 60.0 - s["t0_from_intime_h"]
    s = s.sort_values(["stay_id", "t_h"])
    preds = {"val": [], "test": []}
    for L in LANDMARKS:
        latest = s[s["t_h"] <= L].groupby("stay_id")["sofa_24h"].last()
        e = p[p[f"elig_{L}"] == 1].copy()
        e["sofa"] = e["stay_id"].map(latest).fillna(0.0)
        tr = e[e["split"] == "train"]
        lr = LogisticRegression().fit(tr[["sofa"]], tr["y"])
        for sp in preds:
            g = e[e["split"] == sp]
            preds[sp].append(pd.DataFrame({"stay_id": g["stay_id"], "landmark": L, "y": g["y"],
                                           "prob": lr.predict_proba(g[["sofa"]])[:, 1], "sofa": g["sofa"]}))
    for sp in preds:
        pd.concat(preds[sp]).to_parquet(out / f"pred_{sp}.parquet", index=False)
    print("done")


if __name__ == "__main__":
    main()
