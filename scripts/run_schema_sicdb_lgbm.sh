#!/usr/bin/env bash
# Schema-matched transport model for SICdb: LightGBM-plus trained in MIMIC-IV on the 83 transport concepts
# recorded in SICdb (data/processed/transport_concepts_sicdb.csv), exact locked hyperparameters of tr_lgbm72,
# three seeds, predicting MIMIC-IV test and SICdb (zero SICdb training/tuning data).
set -e
cd "$(dirname "$0")/.."
source "$HOME/miniforge3/bin/activate" hgnn
for s in 0 1 2; do
  HP=$(python -c "import json;a=json.load(open('results/runs/tr_lgbm72_s$s/args.json'));print(' '.join(f'--{k} {a[k]}' for k in ['num_leaves','learning_rate','min_child_samples','feature_fraction','lambda_l2','bagging_fraction']))")
  python scripts/train_lgbm.py --run tr83_lgbm72_s$s --kind plus --seed $s \
      --concept_subset data/processed/transport_concepts_sicdb.csv --eval_data data/processed/sicdb $HP
done
echo "SICdb 83-concept schema-matched LightGBM-plus runs done"
