"""Hyperparameter search for the observation-node graph model (S1) with Optuna.

Several worker processes can share one study (journal file storage), so the same command scales from one GPU to
several GPUs and several trials per GPU (see scripts/server/launch_search.sh). Trials report the mean validation
AUROC after every epoch and are pruned when clearly below the median of earlier trials at the same epoch.
Selection uses validation data only; test predictions are not computed during the search.

Resumable: the trial budget (--total) counts finished trials of the whole study, so starting the workers again after
an interruption runs only the remaining trials. --recover (run while no worker is alive) marks trials left RUNNING
by an interrupted worker as failed and queues their parameters again; because the run directory is named after the
parameters, the repeated trial continues the interrupted training from its last epoch checkpoint.

  python scripts/search_gnn.py --study s1 --total 72 --workers 8
  python scripts/search_gnn.py --study s1 --recover          # after an interruption, before restarting workers
  python scripts/search_gnn.py --study s1 --summary          # print the best trials
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from optuna.trial import TrialState

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import train_gnn  # noqa: E402

STUDY_DIR = ROOT / "results/search"


def suggest(trial, max_batch):
    hidden = trial.suggest_categorical("hidden", [96, 128, 192, 256])
    heads = trial.suggest_categorical("heads", [2, 4, 8])
    graph = trial.suggest_categorical("graph", ["corr", "comeasure"])
    event_k = trial.suggest_categorical("event_k", [1, 2])
    batches = [b for b in (16, 32, 64) if b <= max_batch]
    if event_k == 1:
        k = trial.suggest_categorical("k", [4, 8, 16])
        batch = trial.suggest_categorical("batch", batches)
    else:  # two values per concept double the observation nodes: k = 16 or batch 64 exceed 32 GB of GPU memory
        k = trial.suggest_categorical("k_ek2", [4, 8])
        batch = trial.suggest_categorical("batch_ek2", [b for b in batches if b <= 32])
    return {
        "hidden": hidden, "heads": heads,
        "var_layers": trial.suggest_int("var_layers", 1, 3),
        "layers": trial.suggest_int("layers", 1, 3),
        "dropout": trial.suggest_float("dropout", 0.1, 0.4),
        "lr": trial.suggest_float("lr", 1e-4, 2e-3, log=True),
        "wd": trial.suggest_float("wd", 1e-5, 1e-2, log=True),
        "batch": batch,
        "jk": trial.suggest_categorical("jk", [False, True]),
        "dropedge": trial.suggest_categorical("dropedge", [0.0, 0.1, 0.2]),
        "event_k": event_k,
        "knn_file": f"concept_knn_{graph}_k{k}.npy",
    }


def make_args(params, run, seed=0, workers=8, max_train=0, epochs=30, no_test=True, precision="fp32"):
    argv = ["--run", run, "--model", "obs", "--seed", str(seed), "--workers", str(workers),
            "--epochs", str(epochs), "--max_train", str(max_train), "--precision", precision]
    for key, v in params.items():
        if isinstance(v, bool):
            if v:
                argv.append(f"--{key}")
        else:
            argv += [f"--{key}", str(v)]
    if no_test:
        argv.append("--no_test")
    return train_gnn.parser().parse_args(argv)


def run_name(study, params, max_train, epochs):
    """Run directory named after the parameters, so a repeated trial finds the checkpoint of the interrupted one."""
    key = json.dumps({"p": params, "max_train": max_train, "epochs": epochs}, sort_keys=True)
    return f"search_{study}_{hashlib.sha1(key.encode()).hexdigest()[:10]}"


def recover(study):
    """Mark trials left RUNNING by interrupted workers as failed and queue the same parameters again."""
    stale = study.get_trials(deepcopy=False, states=(TrialState.RUNNING,))
    for t in stale:
        study._storage.set_trial_state_values(t._trial_id, TrialState.FAIL)
        study.enqueue_trial(t.params)
    print(f"recovered {len(stale)} interrupted trial(s): " + ", ".join(str(t.number) for t in stale))


def n_finished(study):
    return len(study.get_trials(deepcopy=False, states=(TrialState.COMPLETE, TrialState.PRUNED)))


def storage(study):
    STUDY_DIR.mkdir(parents=True, exist_ok=True)
    return JournalStorage(JournalFileBackend(str(STUDY_DIR / f"{study}.journal")))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--study", default="s1")
    a.add_argument("--total", type=int, default=72, help="finished (complete or pruned) trials of the whole study")
    a.add_argument("--workers", type=int, default=8, help="data-loading processes per trial")
    a.add_argument("--max_batch", type=int, default=64, help="largest batch the GPU memory allows")
    a.add_argument("--max_train", type=int, default=0, help="smoke test: limit training patients")
    a.add_argument("--epochs", type=int, default=30)
    a.add_argument("--precision", default="fp32", choices=["fp32", "tf32", "bf16"],
                   help="fixed for the whole study (stored with it and reused by the final runs)")
    a.add_argument("--summary", action="store_true")
    a.add_argument("--recover", action="store_true", help="requeue trials of interrupted workers (no worker alive)")
    args = a.parse_args()
    study = optuna.create_study(study_name=args.study, storage=storage(args.study), direction="maximize",
                                load_if_exists=True, sampler=optuna.samplers.TPESampler(seed=None),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=4))
    if not args.summary and not args.recover:
        fixed = study.user_attrs.get("precision")
        if fixed is None:
            study.set_user_attr("precision", args.precision)
        elif fixed != args.precision:
            sys.exit(f"study {args.study} uses --precision {fixed}")
    if args.recover:
        recover(study)
        print(f"finished trials: {n_finished(study)}")
        return
    if args.summary:
        df = study.trials_dataframe()
        df = df[df["state"] == "COMPLETE"].sort_values("value", ascending=False)
        out = STUDY_DIR / f"{args.study}_trials.csv"
        df.to_csv(out, index=False)
        print(df.head(10).to_string(index=False))
        print("states:", study.trials_dataframe()["state"].value_counts().to_dict())
        if len(df):
            (STUDY_DIR / f"{args.study}_best.json").write_text(json.dumps(
                {"value": study.best_value, "params": study.best_params,
                 "precision": study.user_attrs.get("precision", "fp32"),
                 "args": {k: v for k, v in suggest(optuna.trial.FixedTrial(study.best_params), 64).items()}},
                indent=2))
        return

    def objective(trial):
        params = suggest(trial, args.max_batch)
        run = run_name(args.study, trial.params, args.max_train, args.epochs)
        trial.set_user_attr("run", run)

        def report(ep, auc):
            trial.report(auc, ep)
            if trial.should_prune():
                raise optuna.TrialPruned()

        targs = make_args(params, run, workers=args.workers, max_train=args.max_train, epochs=args.epochs,
                          precision=args.precision)
        try:
            return train_gnn.run(targs, report)
        except optuna.TrialPruned:
            (ROOT / "results/runs" / run / "ckpt.pt").unlink(missing_ok=True)  # never resumed; free the disk
            raise

    if n_finished(study) >= args.total:
        print(f"study {args.study} already has {n_finished(study)} finished trials (budget {args.total})")
        return
    stop = optuna.study.MaxTrialsCallback(args.total, states=(TrialState.COMPLETE, TrialState.PRUNED))
    # n_trials caps this worker in case trials keep failing (failed trials do not count towards the budget)
    study.optimize(objective, n_trials=args.total, callbacks=[stop], catch=(RuntimeError,))


if __name__ == "__main__":
    main()
