"""LightGBM landmark models (one per landmark), early stopping on the validation patients.

  python scripts/train_lgbm.py --run lgbm_summary --kind summary
  python scripts/train_lgbm.py --run lgbm_plus --kind plus
"""
import argparse
import json
import re
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hgnn.data import LANDMARKS, load_cohort  # noqa: E402
from hgnn.features import landmark_features  # noqa: E402

PARAMS = dict(objective="binary", num_threads=16, learning_rate=0.03, num_leaves=31, min_child_samples=50,
              feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1)


def eligible(cohort, split, L):
    p = cohort.patients
    return np.flatnonzero((p["split"].values == split) & (p[f"elig_{L}"].values == 1))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--run", required=True)
    a.add_argument("--kind", default="summary", choices=["summary", "plus"])
    a.add_argument("--data", default=str(ROOT / "data/processed/mimic"))
    a.add_argument("--concept_subset", default=None)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--eval_data", default=None, help="also predict every eligible patient of this cohort")
    a.add_argument("--init_from", default=None, help="run whose landmark models are continued (boosting)")
    a.add_argument("--eval_only", action="store_true")
    a.add_argument("--num_leaves", type=int, default=31)
    a.add_argument("--learning_rate", type=float, default=0.03)
    a.add_argument("--min_child_samples", type=int, default=50)
    a.add_argument("--feature_fraction", type=float, default=0.5)
    a.add_argument("--lambda_l2", type=float, default=1.0)
    a.add_argument("--bagging_fraction", type=float, default=0.8)
    a.add_argument("--window_start", type=float, default=-24.0,
                   help="input window start (hours from onset); 0 reproduces the original post-onset-only design")
    args = a.parse_args()
    out = ROOT / "results/runs" / args.run
    (out / "models").mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))
    subset = pd.read_csv(args.concept_subset)["concept"].tolist() if args.concept_subset else None
    cohort = load_cohort(args.data, subset)
    p = cohort.patients
    ext = load_cohort(args.eval_data, subset) if args.eval_data else None
    preds = {"val": [], "test": []}
    for L in LANDMARKS:
        sets = {s: eligible(cohort, s, L) for s in ["train", "val", "test"]}
        X = {s: landmark_features(cohort, ix, L, args.kind, args.window_start) for s, ix in sets.items()}
        for s in X:
            X[s].columns = [re.sub(r"[^0-9A-Za-z_]", "_", c) for c in X[s].columns]
        y = {s: p["y"].values[ix] for s, ix in sets.items()}
        params = dict(PARAMS, seed=args.seed, num_leaves=args.num_leaves, learning_rate=args.learning_rate,
                      min_child_samples=args.min_child_samples, feature_fraction=args.feature_fraction,
                      lambda_l2=args.lambda_l2, bagging_fraction=args.bagging_fraction)
        init = str(ROOT / "results/runs" / args.init_from / "models" / f"lgbm_{L}h.txt") if args.init_from else None
        if args.eval_only:
            bst = lgb.Booster(model_file=init)
            bst.best_iteration = bst.current_iteration()
        else:
            dtr = lgb.Dataset(X["train"], y["train"])
            dva = lgb.Dataset(X["val"], y["val"], reference=dtr)
            bst = lgb.train(params, dtr, num_boost_round=3000, valid_sets=[dva], init_model=init,
                            callbacks=[lgb.early_stopping(100, verbose=False)])
        bst.save_model(str(out / "models" / f"lgbm_{L}h.txt"))
        for s in ["val", "test"]:
            preds[s].append(pd.DataFrame({"stay_id": p["stay_id"].values[sets[s]], "landmark": L, "y": y[s],
                                          "prob": bst.predict(X[s], num_iteration=bst.best_iteration)}))
        print(f"L={L}h trees={bst.best_iteration} n_train={len(sets['train'])}", flush=True)
        if args.eval_data:
            pe = ext.patients
            ix = np.flatnonzero(pe[f"elig_{L}"].values == 1)
            Xe = landmark_features(ext, ix, L, args.kind, args.window_start)
            Xe.columns = [re.sub(r"[^0-9A-Za-z_]", "_", c) for c in Xe.columns]
            preds.setdefault("ext", []).append(pd.DataFrame({
                "stay_id": pe["stay_id"].values[ix], "landmark": L, "y": pe["y"].values[ix],
                "prob": bst.predict(Xe, num_iteration=bst.best_iteration)}))
    for s in preds:
        pd.concat(preds[s]).to_parquet(out / f"pred_{s}.parquet", index=False)


if __name__ == "__main__":
    main()
