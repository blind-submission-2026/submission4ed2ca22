"""Predict in-hospital death after sepsis onset with the released landmark LightGBM-plus models (v2.0.0).

The trained models are distributed as release asset `lgbm_plus_models_v2.tar.gz` with layout:
    <models>/<schema>/s<seed>/lgbm_<L>h.txt
where <schema> is one of:
    - internal  : 178 MIMIC-IV concepts (single-site reference)
    - transport :  89 harmonized cross-database concepts (eICU-CRD, general zero-shot)
    - nwicu_73  :  73 concepts recorded in NWICU (zero-target-data schema-matched retraining)
    - sicdb_83  :  83 concepts recorded in European SICdb (zero-target-data schema-matched retraining)

Input is a processed cohort in the MIMIC-IV concept space (see scripts/08_build_eicu_dataset.py,
13_build_nwicu_dataset.py, or 29_build_sicdb_dataset.py):
    patients.parquet (stay_id, age, male, elig_<L>)
    events.parquet   (stay_id, cid, t_h, z)
with values standardized by the MIMIC-IV training statistics in model_assets/concepts.csv.

Output: CSV with stay_id, landmark, and predicted probability (3-seed logit-scale ensemble).

Example:
    python scripts/predict_lgbm.py \
        --models lgbm_plus \
        --schema sicdb_83 \
        --data data/processed/sicdb \
        --out predictions_sicdb.csv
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

SCHEMA_FILES = {
    "internal": None,
    "transport": "model_assets/transport_concepts.csv",
    "nwicu_73": "model_assets/transport_concepts_nwicu.csv",
    "sicdb_83": "model_assets/transport_concepts_sicdb.csv",
}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--models", required=True, help="Extracted lgbm_plus/ model directory")
    a.add_argument("--schema", choices=list(SCHEMA_FILES.keys()), default="transport")
    a.add_argument("--data", required=True, help="Processed cohort directory")
    a.add_argument("--out", required=True, help="Output CSV path")
    args = a.parse_args()

    sfile = SCHEMA_FILES[args.schema]
    subset = pd.read_csv(ROOT / sfile)["concept"].tolist() if sfile else None
    cohort = load_cohort(args.data, subset)
    p = cohort.patients
    seeds = sorted((Path(args.models) / args.schema).glob("s*"))
    if not seeds:
        raise FileNotFoundError(f"No seed directories found under {Path(args.models) / args.schema}")

    rows = []
    for L in LANDMARKS:
        ix = np.flatnonzero(p[f"elig_{L}"].values == 1)
        X = landmark_features(cohort, ix, L, "plus")
        X.columns = [re.sub(r"[^0-9A-Za-z_]", "_", c) for c in X.columns]
        z = np.mean(
            [
                logit(np.clip(lgb.Booster(model_file=str(s / f"lgbm_{L}h.txt")).predict(X), 1e-6, 1 - 1e-6))
                for s in seeds
            ],
            axis=0,
        )
        rows.append(pd.DataFrame({"stay_id": p["stay_id"].values[ix], "landmark": L, "prob": expit(z)}))
        print(f"schema={args.schema} L={L}h: {len(ix)} eligible patients ({len(seeds)} seeds)", flush=True)
    pd.concat(rows, ignore_index=True).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
