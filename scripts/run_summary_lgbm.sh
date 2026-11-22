#!/usr/bin/env bash
# LightGBM-summary with the hyperparameters of the searched LightGBM-plus models, so that the two differ only in the
# measurement-process features (number of measurements, time since the last one). Three seeds each.
#   sum_lgbm72_s*     all 178 concepts (internal test set)
#   tr_sum_lgbm72_s*  89 transport concepts, predicting eICU-CRD; nw_sum_lgbm72_s* predicts NWICU with the same models
set -e
cd "$(dirname "$0")/.."
source "$HOME/miniforge3/bin/activate" hgnn
hp() { python -c "import json;a=json.load(open('results/runs/$1/args.json'));print(' '.join(f'--{k} {a[k]}' for k in ['num_leaves','learning_rate','min_child_samples','feature_fraction','lambda_l2','bagging_fraction']))"; }
for s in 0 1 2; do
  python scripts/train_lgbm.py --run tr_sum_lgbm72_s$s --kind summary --seed $s \
      --concept_subset data/processed/transport_concepts.csv --eval_data data/processed/eicu $(hp tr_lgbm72_s$s)
  python scripts/train_lgbm.py --run nw_sum_lgbm72_s$s --kind summary --seed $s --eval_only --init_from tr_sum_lgbm72_s$s \
      --concept_subset data/processed/transport_concepts.csv --eval_data data/processed/nwicu $(hp tr_lgbm72_s$s)
  python scripts/train_lgbm.py --run sum_lgbm72_s$s --kind summary --seed $s $(hp lgbm72_s$s)
done
echo "summary runs done"
