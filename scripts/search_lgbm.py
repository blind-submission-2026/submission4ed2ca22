"""Hyperparameter search for LightGBM-plus with the same budget as the graph-model search (72 Optuna TPE trials).

Landmark features are built once and reused by every trial. A trial trains the six landmark models with early stopping
on the validation patients (as scripts/train_lgbm.py does); the objective is the mean validation AUROC over landmarks.
Selection uses validation data only. Resumable: the study is stored in results/search/<study>.journal and --total
counts finished trials of the whole study.

  python scripts/search_lgbm.py --study lgbm72 --total 72
  python scripts/search_lgbm.py --study lgbm72 --summary     # writes <study>_trials.csv and <study>_best.json
"""
import argparse
import json
import re
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from optuna.trial import TrialState
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from hgnn.data import LANDMARKS, load_cohort  # noqa: E402
from hgnn.features import landmark_features  # noqa: E402
from train_lgbm import PARAMS, eligible  # noqa: E402

STUDY_DIR = ROOT / "results/search"


def suggest(trial):
    return {
        "num_leaves": trial.suggest_int("num_leaves", 7, 127, log=True),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 300, log=True),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.2, 1.0),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
        "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 20.0, log=True),
    }


def build_features(kind="plus"):
    cohort = load_cohort(ROOT / "data/processed/mimic")
    p = cohort.patients
    data = {}
    for L in LANDMARKS:
        sets = {s: eligible(cohort, s, L) for s in ["train", "val"]}
        X = {s: landmark_features(cohort, ix, L, kind) for s, ix in sets.items()}
        for s in X:
            X[s].columns = [re.sub(r"[^0-9A-Za-z_]", "_", c) for c in X[s].columns]
        data[L] = (X["train"], p["y"].values[sets["train"]], X["val"], p["y"].values[sets["val"]])
        print(f"features L={L}h: train {X['train'].shape}, val {X['val'].shape}", flush=True)
    return data


def objective(trial, data, threads):
    params = dict(PARAMS, seed=0, num_threads=threads, **suggest(trial))
    aucs = []
    for L, (xt, yt, xv, yv) in data.items():
        dtr = lgb.Dataset(xt, yt)
        dva = lgb.Dataset(xv, yv, reference=dtr)
        bst = lgb.train(params, dtr, num_boost_round=3000, valid_sets=[dva],
                        callbacks=[lgb.early_stopping(100, verbose=False)])
        aucs.append(roc_auc_score(yv, bst.predict(xv, num_iteration=bst.best_iteration)))
        trial.set_user_attr(f"trees_{L}h", int(bst.best_iteration))
    return float(np.mean(aucs))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--study", default="lgbm72")
    a.add_argument("--total", type=int, default=72)
    a.add_argument("--threads", type=int, default=28)
    a.add_argument("--summary", action="store_true")
    args = a.parse_args()
    STUDY_DIR.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(study_name=args.study, direction="maximize", load_if_exists=True,
                                storage=JournalStorage(JournalFileBackend(str(STUDY_DIR / f"{args.study}.journal"))),
                                sampler=optuna.samplers.TPESampler(seed=0))
    done = (TrialState.COMPLETE, TrialState.PRUNED)
    if args.summary:
        df = study.trials_dataframe()
        df = df[df["state"] == "COMPLETE"].sort_values("value", ascending=False)
        df.to_csv(STUDY_DIR / f"{args.study}_trials.csv", index=False)
        print(df.head(10).to_string(index=False))
        (STUDY_DIR / f"{args.study}_best.json").write_text(json.dumps(
            {"value": study.best_value, "params": study.best_params, "n_complete": len(df)}, indent=2))
        return
    for t in study.get_trials(deepcopy=False, states=(TrialState.RUNNING,)):  # single worker: left by an interruption
        study._storage.set_trial_state_values(t._trial_id, TrialState.FAIL)
    n = len(study.get_trials(deepcopy=False, states=done))
    if n >= args.total:
        print(f"study {args.study} already has {n} finished trials")
        return
    data = build_features()
    study.optimize(lambda t: objective(t, data, args.threads), n_trials=args.total - n,
                   callbacks=[optuna.study.MaxTrialsCallback(args.total, states=done)])
    print("best", study.best_value, study.best_params)


if __name__ == "__main__":
    main()
