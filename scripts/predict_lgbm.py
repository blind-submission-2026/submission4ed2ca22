"""Predict in-hospital death after sepsis onset with the released landmark LightGBM-plus models.

The models are distributed separately (release asset lgbm_plus_models.tar.gz; layout <models>/<schema>/s<seed>/
lgbm_<L>h.txt). Input is a processed cohort in the MIMIC-IV concept space, built as in scripts/08_build_eicu_dataset.py
or 13_build_nwicu_dataset.py: patients.parquet (stay_id, age, male, elig_<L>) and events.parquet (stay_id, cid, t_h, z),
with values standardised by the MIMIC-IV training statistics in model_assets/concepts.csv.
Use --schema transport for data from other hospitals (89 concepts that can be mapped across databases).
Output: CSV with stay_id, landmark and the predicted probability (average of the three seed models on the logit scale).

  python scripts/predict_lgbm.py --models <dir>/lgbm_plus --schema transport --data data/processed/<site> --out pred.csv
"""
import argparse
import re
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hgnn.data import LANDMARKS, load_cohort  # noqa: E402
from hgnn.features import landmark_features  # noqa: E402


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--models", required=True, help="directory with internal/ and transport/ model sets")
    a.add_argument("--schema", choices=["internal", "transport"], default="transport")
    a.add_argument("--data", required=True, help="processed cohort directory")
    a.add_argument("--out", required=True)
    args = a.parse_args()
    subset = (pd.read_csv(ROOT / "model_assets/transport_concepts.csv")["concept"].tolist()
              if args.schema == "transport" else None)
    cohort = load_cohort(args.data, subset)
    p = cohort.patients
    seeds = sorted((Path(args.models) / args.schema).glob("s*"))
    rows = []
    for L in LANDMARKS:
        ix = np.flatnonzero(p[f"elig_{L}"].values == 1)
        X = landmark_features(cohort, ix, L, "plus")
        X.columns = [re.sub(r"[^0-9A-Za-z_]", "_", c) for c in X.columns]
        z = np.mean([logit(np.clip(lgb.Booster(model_file=str(s / f"lgbm_{L}h.txt")).predict(X), 1e-6, 1 - 1e-6))
                     for s in seeds], axis=0)
        rows.append(pd.DataFrame({"stay_id": p["stay_id"].values[ix], "landmark": L, "prob": expit(z)}))
        print(f"L={L}h: {len(ix)} eligible patients", flush=True)
    pd.concat(rows).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
