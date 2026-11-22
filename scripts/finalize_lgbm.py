"""Queue the runs of the LightGBM configuration selected by scripts/search_lgbm.py (equal budget with the graph model):
internal model (3 seeds), transport-schema model with eICU predictions (3 seeds), eICU fine-tuning and training from
scratch (seed 0), and NWICU evaluation (3 seeds). Same run layout as scripts/tune.py transport.

  python scripts/finalize_lgbm.py [--study lgbm72]     # appends to logs/cpu_queue.txt; run: bash scripts/dev/queue.sh cpu
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
T = "--concept_subset data/processed/transport_concepts.csv"
E, N = "data/processed/eicu", "data/processed/nwicu"


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--study", default="lgbm72")
    args = a.parse_args()
    best = json.loads((ROOT / f"results/search/{args.study}_best.json").read_text())["params"]
    hp = " ".join(f"--{k} {v}" for k, v in best.items())
    base = "python -u scripts/train_lgbm.py --kind plus"
    name = args.study
    q = [f"{base} --run {name}_s{s} --seed {s} {hp}" for s in (0, 1, 2)]
    q += [f"{base} --run tr_{name}_s{s} --seed {s} {hp} {T} --eval_data {E}" for s in (0, 1, 2)]
    q += [f"{base} --run ad_ft_{name}_s0 --seed 0 {hp} --data {E} {T} --init_from tr_{name}_s0",
          f"{base} --run ad_scratch_{name}_s0 --seed 0 {hp} --data {E} {T}"]
    q += [f"{base} --run nw_{name}_s{s} --seed {s} {hp} {T} --init_from tr_{name}_s{s} --eval_only --eval_data {N}"
          for s in (0, 1, 2)]
    with open(ROOT / "logs/cpu_queue.txt", "a") as f:
        f.write("\n".join(q) + "\n")
    print(f"queued {len(q)} runs with", best)


if __name__ == "__main__":
    main()
