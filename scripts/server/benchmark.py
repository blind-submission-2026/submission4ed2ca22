"""Server benchmark before the search (about 30-40 min on 4 GPUs): time per epoch, peak GPU memory and GPU sharing.

Phase solo   12 configurations, one epoch each on the full training set, one job per GPU at a time (all GPUs busy):
             4 corner configurations of the search space and 8 drawn at random from it (representative of the
             search), plus the median configuration in fp32 to measure the bf16 speed-up.
Phase share  n copies of the median configuration on every GPU at the same time (n = 2, then 3 if memory allows),
             to measure the throughput gain of running several trials per GPU.
Results: results/bench/bench.jsonl, GPU utilisation in results/bench/nvsmi.csv, summary and run-time estimate
printed at the end (also: python scripts/server/benchmark.py --summary).

  python scripts/server/benchmark.py [--precision bf16] [--phases solo,share]
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/server"))
from search_gnn import suggest  # noqa: E402
from cpus import effective_cpus  # noqa: E402

OUT = ROOT / "results/bench"
BASE = {"dropout": 0.2, "lr": 1e-3, "wd": 1e-4, "jk": False, "dropedge": 0.0}
CORNERS = {
    "small": dict(BASE, hidden=96, heads=2, var_layers=1, layers=1, batch=64, event_k=1,
                  knn_file="concept_knn_corr_k4.npy"),
    "median": dict(BASE, hidden=128, heads=4, var_layers=2, layers=2, batch=32, event_k=1,
                   knn_file="concept_knn_corr_k8.npy"),
    "median_ek2": dict(BASE, hidden=128, heads=4, var_layers=2, layers=2, batch=32, event_k=2,
                       knn_file="concept_knn_corr_k8.npy"),
    "large": dict(BASE, hidden=256, heads=8, var_layers=3, layers=3, batch=64, event_k=2,
                  knn_file="concept_knn_corr_k16.npy"),
}


def random_configs(n, seed=0):
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=seed))
    return {f"random{i}": suggest(study.ask(), 64) for i in range(n)}


MAX_TRAIN = 0  # smoke test only


def command(params, run, workers, precision):
    argv = ["python", "-u", "scripts/train_gnn.py", "--run", run, "--model", "obs", "--epochs", "1", "--no_test",
            "--restart", "--workers", str(workers), "--precision", precision, "--max_train", str(MAX_TRAIN)]
    for k, v in params.items():
        if isinstance(v, bool):
            if v:
                argv.append(f"--{k}")
        else:
            argv += [f"--{k}", str(v)]
    return argv


def run_job(phase, name, params, gpu, workers, precision, n_share, copy=0):
    run = f"bench_{phase}_{name}_{precision}_g{gpu}_c{copy}"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    t = time.time()
    with open(OUT / "logs" / f"{run}.log", "w") as f:
        rc = subprocess.call(command(params, run, workers, precision), cwd=ROOT, env=env, stdout=f, stderr=f)
    rec = {"phase": phase, "name": name, "precision": precision, "gpu": gpu, "copy": copy, "n_share": n_share,
           "workers": workers, "rc": rc, "wall": time.time() - t, "start": t, "params": params}
    log = ROOT / "results/runs" / run / "log.csv"
    if rc == 0 and log.exists():
        r = pd.read_csv(log).iloc[0]
        # capacity planning uses the memory reserved by PyTorch plus about 0.6 GB of CUDA context per process
        rec.update(sec=float(r["sec"]), val_sec=float(r["val_sec"]), gpu_gb=float(r["gpu_reserved_gb"]) + 0.6)
    with open(OUT / "bench.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"[{phase}] gpu {gpu} {name} {precision} x{n_share}: rc={rc} epoch={rec.get('sec', float('nan')):.0f}s "
          f"peak={rec.get('gpu_gb', float('nan')):.1f}GB", flush=True)
    return rec


def parallel(jobs_per_gpu):
    """jobs_per_gpu: {gpu: [list of job-lists]}; each inner list runs sequentially in its own thread."""
    threads = [threading.Thread(target=lambda js=js: [run_job(*j) for j in js])
               for lists in jobs_per_gpu.values() for js in lists]
    for th in threads:
        th.start()
    for th in threads:
        th.join()


def gpu_memory():
    q = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"])
    return [float(x) / 1024 for x in q.decode().split()]


def summary(n_trials=72):
    df = pd.read_json(OUT / "bench.jsonl", lines=True)
    ok = df[df["rc"] == 0]
    if (df["rc"] != 0).any():
        print("FAILED jobs:\n", df[df["rc"] != 0][["phase", "name", "gpu", "n_share", "rc"]].to_string(index=False))
    solo = ok[ok["phase"] == "solo"]
    print("\nsolo (one job per GPU):")
    print(solo[["name", "precision", "sec", "val_sec", "gpu_gb", "wall"]].round(1).to_string(index=False))
    gpus = df["gpu"].nunique()
    mem = gpu_memory()[0]
    rnd = solo[solo["name"].str.startswith("random") & (solo["precision"] != "fp32")]
    med = solo[(solo["name"] == "median") & (solo["precision"] != "fp32")]["sec"].mean()
    fp = solo[(solo["name"] == "median") & (solo["precision"] == "fp32")]["sec"].mean()
    if fp == fp:
        print(f"\nmedian configuration: fp32 {fp:.0f}s vs bf16 {med:.0f}s per epoch (x{fp / med:.2f})")
    gain = {1: 1.0}
    for n, g in ok[ok["phase"] == "share"].groupby("n_share"):
        gain[n] = n * med / g["sec"].mean()
        print(f"{n} jobs per GPU: {g['sec'].mean():.0f}s per epoch each, peak {g['gpu_gb'].max():.1f} GB, "
              f"throughput x{gain[n]:.2f} of one job")
    batch = solo["params"].map(lambda p: p["batch"])
    peak = solo["gpu_gb"].max()
    for maxb in (64, 32):
        pk = solo[batch <= maxb]["gpu_gb"].max()
        fit = [n for n in sorted(gain) if n * pk < 0.85 * mem]
        print(f"max batch {maxb}: peak {pk:.1f} GB per trial, fits {max(fit) if fit else 0} trial(s) per GPU")
    slots = 1  # more trials per GPU only if the largest configuration fits and throughput rises by 10% or more
    for n in sorted(gain):
        if n > 1 and n * peak < 0.85 * mem and gain[n] >= 1.1 * gain[slots]:
            slots = n
    # epochs per trial: the first 8 trials run to the end (~28 epochs of 30); afterwards about half of the trials
    # are pruned (median pruner, after epoch 5-10) and half run ~28 epochs
    epochs = 8 * 28 + (n_trials - 8) * (0.5 * 28 + 0.5 * 8)
    mean_sec = rnd["sec"].mean() + 30 / 28  # + start-up spread over a trial
    search_h = epochs * mean_sec / (gpus * gain[slots]) / 3600
    # final runs: 12 full trainings + 2 eICU runs + 3 evaluations of the selected configuration (assume the
    # 75th percentile of the random configurations), spread over all slots, longest chain 4 jobs
    q75 = rnd["sec"].quantile(0.75)
    final_h = max(14 * 28 * q75 / (gpus * gain[slots]), 3 * 28 * q75 * slots / gain[slots]) / 3600
    print(f"\nrandom search configurations: mean {rnd['sec'].mean():.0f}s per epoch "
          f"(range {rnd['sec'].min():.0f}-{rnd['sec'].max():.0f}), peak memory up to {peak:.1f} of {mem:.0f} GB")
    print(f"suggested trials per GPU: {slots}")
    print(f"estimate: search {n_trials} trials ~{search_h:.1f} h, final runs ~{final_h:.1f} h, "
          f"total ~{search_h + final_h:.1f} h on {gpus} GPU(s)")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--precision", default="bf16", choices=["fp32", "tf32", "bf16"])
    a.add_argument("--phases", default="solo,share")
    a.add_argument("--summary", action="store_true")
    a.add_argument("--max_train", type=int, default=0, help="smoke test: limit training patients")
    args = a.parse_args()
    global MAX_TRAIN
    MAX_TRAIN = args.max_train
    if args.summary:
        summary()
        return
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    if "solo" in args.phases and (OUT / "bench.jsonl").exists():  # keep an earlier benchmark, start a fresh one
        (OUT / "bench.jsonl").rename(OUT / f"bench_{time.strftime('%Y%m%d_%H%M%S')}.jsonl")
    mem = gpu_memory()
    gpus = list(range(len(mem)))
    cpus = effective_cpus()
    print(f"GPUs: {len(gpus)} x {mem[0]:.0f} GB | usable CPUs: {cpus}", flush=True)
    smi = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,index,utilization.gpu,memory.used",
                            "--format=csv,noheader,nounits", "-l", "2"],
                           stdout=open(OUT / "nvsmi.csv", "a"), stderr=subprocess.DEVNULL)
    try:
        if "solo" in args.phases:
            configs = dict(CORNERS, **random_configs(8))
            jobs = [(n, p, args.precision) for n, p in configs.items()]
            if args.precision != "fp32":
                jobs.append(("median", CORNERS["median"], "fp32"))
            w = max(2, min(12, (cpus - 2) // len(gpus)))
            per = {g: [[]] for g in gpus}
            for i, (n, p, prec) in enumerate(jobs):
                g = gpus[i % len(gpus)]
                per[g][0].append(("solo", n, p, g, w, prec, 1))
            parallel(per)
        if "share" in args.phases:
            done = pd.read_json(OUT / "bench.jsonl", lines=True)
            peak = done[(done["phase"] == "solo") & (done["rc"] == 0) & (done["name"] == "median")]["gpu_gb"].max()
            for n in (2, 3):
                if n * peak > 0.85 * mem[0]:
                    print(f"skip {n} jobs per GPU: median configuration {peak:.1f} GB x {n} exceeds 85% of memory")
                    continue
                w = max(2, min(12, (cpus - 2) // (n * len(gpus))))
                parallel({g: [[("share", "median", CORNERS["median"], g, w, args.precision, n, c)]
                               for c in range(n)] for g in gpus})
    finally:
        smi.terminate()
    for d in (ROOT / "results/runs").glob("bench_*"):
        subprocess.call(["rm", "-rf", str(d)])
    summary()


if __name__ == "__main__":
    main()
