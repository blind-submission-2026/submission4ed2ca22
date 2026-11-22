"""After the search: queue the final S1 runs, controls, transport, adaptation and NWICU evaluation on all GPU slots.

Chains (jobs that depend on each other stay in one chain, in order):
  final seed k             internal model with test predictions (seeds 0, 1, 2)
  transport seed k         transport-schema model with eICU predictions, then NWICU evaluation of that model;
                           seed 0 also fine-tunes and trains de novo on the eICU adaptation hospitals
  control random graph     same configuration with a random relation graph of the same size (seeds 0, 1, 2)
  control no interaction   same configuration without variable-interaction layers (seeds 0, 1, 2)
Writes logs/final<slot>_queue.txt and prints the commands that start them (scripts/server/launch_finalize.sh).

  python scripts/server/finalize.py [--study s1] [--slots N]
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
T = "--concept_subset data/processed/transport_concepts.csv"
E, N = "data/processed/eicu", "data/processed/nwicu"


def flags(params):
    out = []
    for k, v in params.items():
        if isinstance(v, bool):
            if v:
                out.append(f"--{k}")
        else:
            out.append(f"--{k} {v}")
    return " ".join(out)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--study", default="s1")
    a.add_argument("--slots", type=int, required=True, help="number of parallel queues (GPU trial slots)")
    a.add_argument("--workers", type=int, default=8)
    args = a.parse_args()
    info = json.loads((ROOT / f"results/search/{args.study}_best.json").read_text())
    best = dict(info["args"], precision=info.get("precision", "fp32"))
    base = f"python -u scripts/train_gnn.py --model obs --workers {args.workers} {flags(best)}"
    rand = dict(best, knn_file=best["knn_file"].replace("_corr_", "_random_").replace("_comeasure_", "_random_"))
    novar = dict(best, var_layers=0)
    chains = []
    for s in range(3):
        chains.append([f"{base} --run final_s1_s{s} --seed {s}"])
    for s in range(3):
        c = [f"{base} --run tr_s1_s{s} --seed {s} {T} --eval_data {E}",
             f"{base} --run nw_s1_s{s} --seed {s} {T} --init_from tr_s1_s{s} --eval_only --eval_data {N}"]
        if s == 0:
            c += [f"{base} --run ad_ft_s1_s0 --seed 0 --data {E} {T} --init_from tr_s1_s0 --lr 3e-4 --epochs 15",
                  f"{base} --run ad_scratch_s1_s0 --seed 0 --data {E} {T}"]
        chains.append(c)
    rbase = f"python -u scripts/train_gnn.py --model obs --workers {args.workers} {flags(rand)}"
    nbase = f"python -u scripts/train_gnn.py --model obs --workers {args.workers} {flags(novar)}"
    for s in range(3):
        chains.append([f"{rbase} --run ctrl_random_s1_s{s} --seed {s}"])
        chains.append([f"{nbase} --run ctrl_novar_s1_s{s} --seed {s}"])
    queues = [[] for _ in range(args.slots)]
    load = [0] * args.slots
    for c in sorted(chains, key=len, reverse=True):  # longest chains first, to the least-loaded queue
        q = load.index(min(load))
        queues[q] += c
        load[q] += len(c)
    for i, q in enumerate(queues):
        (ROOT / f"logs/final{i}_queue.txt").write_text("\n".join(q) + "\n")
        print(f"queue final{i}: {len(q)} jobs")
    print("best configuration:", json.dumps(best))


if __name__ == "__main__":
    main()
