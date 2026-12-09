#!/usr/bin/env bash
# Local GPU (RTX 5060 8GB): symmetric 3-seed GRU-D retraining for NWICU (73 concepts) and SICdb (83 concepts).
# Uses exact locked hyperparameters of tr_grud_tuned_s{0,1,2}.
set -e
cd "$(dirname "$0")/.."
PY="$HOME/miniforge3/envs/hgnn/bin/python"

for s in 0 1 2; do
  if [ -f "results/runs/tr73_grud_s${s}/pred_ext.parquet" ]; then
    echo "tr73_grud_s${s} already done; skipping"
  else
    echo "=== Training tr73_grud_s${s} (NWICU 73 concepts) ==="
    "$PY" scripts/train_seq.py --run "tr73_grud_s${s}" --model grud \
      --concept_subset data/processed/transport_concepts_nwicu.csv \
      --eval_data data/processed/nwicu \
      --seed "$s" --hidden 128 --dropout 0.1 --lr 0.0003 --wd 1e-5 \
      --batch 128 --epochs 30 --patience 5 --workers 6
  fi
done

for s in 0 1 2; do
  if [ -f "results/runs/tr83_grud_s${s}/pred_ext.parquet" ]; then
    echo "tr83_grud_s${s} already done; skipping"
  else
    echo "=== Training tr83_grud_s${s} (SICdb 83 concepts) ==="
    "$PY" scripts/train_seq.py --run "tr83_grud_s${s}" --model grud \
      --concept_subset data/processed/transport_concepts_sicdb.csv \
      --eval_data data/processed/sicdb \
      --seed "$s" --hidden 128 --dropout 0.1 --lr 0.0003 --wd 1e-5 \
      --batch 128 --epochs 30 --patience 5 --workers 6
  fi
done

echo "ALL_LOCAL_GRUD_DONE"
