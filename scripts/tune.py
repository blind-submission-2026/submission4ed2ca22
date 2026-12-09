"""Equal-budget hyperparameter search for every learned model.

Each model gets 8 configurations: the default configuration (its existing seed-0 run) plus 7 configurations drawn at
random (fixed seed) from the grid below. All runs use seed 0. The configuration with the highest mean validation AUROC
over landmarks is selected; it is then retrained with seeds 1 and 2 and the test set is evaluated as a 3-seed ensemble.

  python scripts/tune.py make      # append search runs to logs/{gpu,cpu}_queue.txt
  python scripts/tune.py select    # write results/tables/tuning.csv and append final seed runs to the queues
  python scripts/tune.py transport # for models whose selected configuration is not the default, append transport-
                                   # schema runs (3 seeds, eICU zero-shot), eICU adaptation runs and NWICU evaluations
"""
import itertools
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
N_CONFIGS = 8

SPACES = {
    "gnn": {"script": "train_gnn.py", "queue": "gpu", "default_run": "gnn_main_s0", "extra": "",
            "grid": {"hidden": [64, 128, 256], "layers": [1, 2, 3], "dropout": [0.1, 0.2, 0.3],
                     "lr": [3e-4, 1e-3, 2e-3], "wd": [1e-5, 1e-4, 1e-3], "conv": ["transformer", "gat"]},
            "default": {"hidden": 128, "layers": 2, "dropout": 0.2, "lr": 1e-3, "wd": 1e-4, "conv": "transformer"}},
    "grud": {"script": "train_seq.py", "queue": "gpu", "default_run": "grud_s0", "extra": "--model grud",
             "grid": {"hidden": [64, 128, 256], "dropout": [0.1, 0.2, 0.3], "lr": [3e-4, 1e-3, 2e-3],
                      "wd": [1e-5, 1e-4, 1e-3]},
             "default": {"hidden": 128, "dropout": 0.2, "lr": 1e-3, "wd": 1e-4}},
    "lstm": {"script": "train_seq.py", "queue": "gpu", "default_run": "lstm_s0", "extra": "--model lstm",
             "grid": {"hidden": [64, 128, 256], "dropout": [0.1, 0.2, 0.3], "lr": [3e-4, 1e-3, 2e-3],
                      "wd": [1e-5, 1e-4, 1e-3]},
             "default": {"hidden": 128, "dropout": 0.2, "lr": 1e-3, "wd": 1e-4}},
    "strats": {"script": "train_strats.py", "queue": "gpu", "default_run": "strats_s0", "extra": "",
               "grid": {"d": [32, 64, 128], "layers": [1, 2, 3], "dropout": [0.1, 0.2, 0.3],
                        "lr": [2e-4, 5e-4, 1e-3], "wd": [1e-5, 1e-4, 1e-3]},
               "default": {"d": 64, "layers": 2, "dropout": 0.2, "lr": 5e-4, "wd": 1e-4}},
    "lgbm_plus": {"script": "train_lgbm.py", "queue": "cpu", "default_run": "lgbm_plus_s0", "extra": "--kind plus",
                  "grid": {"num_leaves": [15, 31, 63], "learning_rate": [0.02, 0.03, 0.05],
                           "min_child_samples": [20, 50, 100], "feature_fraction": [0.3, 0.5, 0.8],
                           "lambda_l2": [0.0, 1.0, 5.0]},
                  "default": {"num_leaves": 31, "learning_rate": 0.03, "min_child_samples": 50,
                              "feature_fraction": 0.5, "lambda_l2": 1.0}},
}


def configs(name):
    sp = SPACES[name]
    keys = list(sp["grid"])
    allc = [dict(zip(keys, v)) for v in itertools.product(*sp["grid"].values())]
    allc = [c for c in allc if c != sp["default"]]
    random.Random(2026).shuffle(allc)
    return [sp["default"]] + allc[:N_CONFIGS - 1]


def run_name(name, k, seed=0):
    return SPACES[name]["default_run"] if (k == 0 and seed == 0) else f"hp_{name}_c{k}_s{seed}"


def command(name, k, cfg, seed=0):
    sp = SPACES[name]
    args = " ".join(f"--{a} {v}" for a, v in cfg.items())
    return f"python -u scripts/{sp['script']} --run {run_name(name, k, seed)} --seed {seed} {sp['extra']} {args}"


def val_score(run):
    f = ROOT / "results/runs" / run / "pred_val.parquet"
    if not f.exists():
        return np.nan
    d = pd.read_parquet(f)
    return float(np.mean([roc_auc_score(g["y"], g["prob"]) for _, g in d.groupby("landmark")]))


def main(mode):
    queues = {"gpu": [], "cpu": []}
    if mode == "make":
        for name, sp in SPACES.items():
            for k, cfg in enumerate(configs(name)):
                if k > 0:
                    queues[sp["queue"]].append(command(name, k, cfg))
    elif mode == "select":
        rows = []
        for name, sp in SPACES.items():
            for k, cfg in enumerate(configs(name)):
                rows.append({"model": name, "config": k, "run": run_name(name, k), "val_mean_auroc":
                             val_score(run_name(name, k)), **{f"hp_{a}": v for a, v in cfg.items()}})
        t = pd.DataFrame(rows)
        t.to_csv(ROOT / "results/tables/tuning.csv", index=False)
        best = t.loc[t.groupby("model")["val_mean_auroc"].idxmax()]
        print(t[["model", "config", "val_mean_auroc"]].round(4).to_string(index=False))
        sel = {}
        for _, r in best.iterrows():
            k = int(r["config"])
            cfg = configs(r["model"])[k]
            sel[r["model"]] = {"config": k, "params": cfg, "val_mean_auroc": r["val_mean_auroc"]}
            for seed in (1, 2):
                if k == 0:  # default configuration already has seeds 1 and 2
                    continue
                queues[SPACES[r["model"]]["queue"]].append(command(r["model"], k, cfg, seed))
        (ROOT / "results/tables/tuning_selected.json").write_text(json.dumps(sel, indent=2, default=str))
        print(json.dumps(sel, indent=2, default=str))
    elif mode == "transport":
        sel = json.loads((ROOT / "results/tables/tuning_selected.json").read_text())
        T = "--concept_subset data/processed/transport_concepts.csv"
        E, N = "data/processed/eicu", "data/processed/nwicu"
        for name, info in sel.items():
            if name == "lstm" or info["config"] == 0:
                continue  # LSTM is not used for transport; default configurations already have these runs
            sp = SPACES[name]
            hp = " ".join(f"--{a} {v}" for a, v in info["params"].items())
            base = f"python -u scripts/{sp['script']} {sp['extra']}"
            q = queues[sp["queue"]]
            for seed in (0, 1, 2):
                q.append(f"{base} --run tr_{name}_tuned_s{seed} --seed {seed} {hp} {T} --eval_data {E}")
            q.append(f"{base} --run ad_ft_{name}_tuned_s0 --seed 0 {hp} --data {E} {T} "
                     f"--init_from tr_{name}_tuned_s0" + ("" if name == "lgbm_plus" else " --lr 3e-4 --epochs 15"))
            q.append(f"{base} --run ad_scratch_{name}_tuned_s0 --seed 0 {hp} --data {E} {T}")
            for seed in (0, 1, 2):
                q.append(f"{base} --run nw_{name}_tuned_s{seed} --seed {seed} {hp} {T} "
                         f"--init_from tr_{name}_tuned_s{seed} --eval_only --eval_data {N}")
    for q, lines in queues.items():
        if lines:
            with open(ROOT / f"logs/{q}_queue.txt", "a") as f:
                f.write("\n".join(lines) + "\n")
            print(f"appended {len(lines)} runs to {q} queue")


if __name__ == "__main__":
    main(sys.argv[1])
