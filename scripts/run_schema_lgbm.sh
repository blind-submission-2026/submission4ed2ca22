#!/usr/bin/env bash
# Schema-matched transport model: LightGBM-plus trained in MIMIC-IV on the 73 transport concepts that NWICU records
# (data/processed/transport_concepts_nwicu.csv), same hyperparameters as tr_lgbm72, three seeds, predicting NWICU.
set -e
cd "$(dirname "$0")/.."
source "$HOME/miniforge3/bin/activate" hgnn
for s in 0 1 2; do
  HP=$(python -c "import json;a=json.load(open('results/runs/tr_lgbm72_s$s/args.json'));print(' '.join(f'--{k} {a[k]}' for k in ['num_leaves','learning_rate','min_child_samples','feature_fraction','lambda_l2','bagging_fraction']))")
  python scripts/train_lgbm.py --run tr73_lgbm72_s$s --kind plus --seed $s \
      --concept_subset data/processed/transport_concepts_nwicu.csv --eval_data data/processed/nwicu $HP
done
echo "schema-matched runs done"
