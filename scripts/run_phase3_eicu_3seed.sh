#!/usr/bin/env bash
# Complete eICU-CRD 40-hospital adaptation runs (fine_tuned & scratch) for seeds 1 and 2 across all 4 model families.
# Seed 0 runs already exist; uses exact locked hyperparameters of seed 0.
# For ObsGNN on local 8GB GPU, uses --precision bf16 (avoiding 8GB shared-RAM spill while matching model architecture).
set -e
cd "$(dirname "$0")/.."
PY="$HOME/miniforge3/envs/hgnn/bin/python"

# 1. LightGBM-plus (CPU, ~2 min total)
for s in 1 2; do
  HP="--num_leaves 56 --learning_rate 0.01205951697282163 --min_child_samples 38 --feature_fraction 0.9890198491159758 --lambda_l2 0.001798946889672438 --bagging_fraction 0.5789745551857257"
  if [ ! -f "results/runs/ad_ft_lgbm72_s${s}/pred_test.parquet" ]; then
    echo "=== ad_ft_lgbm72_s${s} ==="
    "$PY" scripts/train_lgbm.py --run "ad_ft_lgbm72_s${s}" --kind plus --data data/processed/eicu \
      --concept_subset data/processed/transport_concepts.csv --seed "$s" --init_from "tr_lgbm72_s${s}" $HP
  fi
  if [ ! -f "results/runs/ad_scratch_lgbm72_s${s}/pred_test.parquet" ]; then
    echo "=== ad_scratch_lgbm72_s${s} ==="
    "$PY" scripts/train_lgbm.py --run "ad_scratch_lgbm72_s${s}" --kind plus --data data/processed/eicu \
      --concept_subset data/processed/transport_concepts.csv --seed "$s" $HP
  fi
done

# 2. GRU-D (GPU, ~3 min total)
for s in 1 2; do
  if [ ! -f "results/runs/ad_ft_grud_tuned_s${s}/pred_test.parquet" ]; then
    echo "=== ad_ft_grud_tuned_s${s} ==="
    "$PY" scripts/train_seq.py --run "ad_ft_grud_tuned_s${s}" --model grud --data data/processed/eicu \
      --concept_subset data/processed/transport_concepts.csv --seed "$s" --hidden 128 --dropout 0.1 \
      --lr 0.0003 --wd 1e-5 --batch 128 --epochs 15 --patience 5 --workers 6 --init_from "tr_grud_tuned_s${s}"
  fi
  if [ ! -f "results/runs/ad_scratch_grud_tuned_s${s}/pred_test.parquet" ]; then
    echo "=== ad_scratch_grud_tuned_s${s} ==="
    "$PY" scripts/train_seq.py --run "ad_scratch_grud_tuned_s${s}" --model grud --data data/processed/eicu \
      --concept_subset data/processed/transport_concepts.csv --seed "$s" --hidden 128 --dropout 0.1 \
      --lr 0.0003 --wd 1e-5 --batch 128 --epochs 30 --patience 5 --workers 6
  fi
done

# 3. ObsGNN (GPU bf16 on 40 adaptation hospitals, ~20 min total)
for s in 1 2; do
  if [ ! -f "results/runs/ad_ft_s1_s${s}/pred_test.parquet" ]; then
    echo "=== ad_ft_s1_s${s} ==="
    "$PY" scripts/train_gnn.py --run "ad_ft_s1_s${s}" --model obs --data data/processed/eicu \
      --concept_subset data/processed/transport_concepts.csv --seed "$s" --hidden 128 --heads 8 --layers 3 \
      --dropout 0.2058178543229754 --lr 0.0003 --wd 1.7046440645175553e-5 --batch 32 --epochs 15 --patience 5 \
      --lookback 24.0 --init_mode bert_frozen --event_k 2 --var_layers 1 --jk --dropedge 0.1 --lm_weight 1.0 \
      --knn_file concept_knn_corr_k8.npy --workers 6 --precision bf16 --init_from "tr_s1_s${s}"
  fi
  if [ ! -f "results/runs/ad_scratch_s1_s${s}/pred_test.parquet" ]; then
    echo "=== ad_scratch_s1_s${s} ==="
    "$PY" scripts/train_gnn.py --run "ad_scratch_s1_s${s}" --model obs --data data/processed/eicu \
      --concept_subset data/processed/transport_concepts.csv --seed "$s" --hidden 128 --heads 8 --layers 3 \
      --dropout 0.2058178543229754 --lr 0.0002929986195450002 --wd 1.7046440645175553e-5 --batch 32 --epochs 30 --patience 5 \
      --lookback 24.0 --init_mode bert_frozen --event_k 2 --var_layers 1 --jk --dropedge 0.1 --lm_weight 1.0 \
      --knn_file concept_knn_corr_k8.npy --workers 6 --precision bf16
  fi
done

# 4. STraTS (GPU on 40 adaptation hospitals, ~25 min total)
for s in 1 2; do
  if [ ! -f "results/runs/ad_ft_strats_tuned_s${s}/pred_test.parquet" ]; then
    echo "=== ad_ft_strats_tuned_s${s} ==="
    "$PY" scripts/train_strats.py --run "ad_ft_strats_tuned_s${s}" --data data/processed/eicu \
      --concept_subset data/processed/transport_concepts.csv --seed "$s" --d 128 --lr 0.0003 --layers 3 \
      --dropout 0.1 --wd 0.001 --batch 64 --epochs 15 --patience 8 --workers 6 --init_from "tr_strats_tuned_s${s}"
  fi
  if [ ! -f "results/runs/ad_scratch_strats_tuned_s${s}/pred_test.parquet" ]; then
    echo "=== ad_scratch_strats_tuned_s${s} ==="
    "$PY" scripts/train_strats.py --run "ad_scratch_strats_tuned_s${s}" --data data/processed/eicu \
      --concept_subset data/processed/transport_concepts.csv --seed "$s" --d 128 --lr 0.0002 --layers 3 \
      --dropout 0.1 --wd 0.001 --batch 64 --epochs 60 --patience 8 --workers 6
  fi
done

echo "ALL_EICU_3SEED_ADAPT_DONE"
