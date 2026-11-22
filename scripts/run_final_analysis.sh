#!/usr/bin/env bash
# Rebuild every table and figure of the manuscript (JAMIA version, v6).
# ObsGNN and LightGBM-plus were each selected by a 72-trial search; STraTS, GRU-D, LSTM and the state-node GNN by the
# 8-configuration search. LightGBM-summary uses the hyperparameters of LightGBM-plus (scripts/run_summary_lgbm.sh), so
# the two differ only in the measurement-process features. Run aliases *_v5_* point to the selected runs
# (results/runs, symbolic links created by scripts/make_aliases.sh).
# The tables of an earlier draft
# (LightGBM-summary with default hyperparameters, DerSimonian-Laird meta-analysis) are not part of this repository.
set -e
cd "$(dirname "$0")/.."
source "$HOME/miniforge3/bin/activate" hgnn
GNN="gnn_v5_s?"; LGBM="lgbm_plus_v5_s?"; GNNST="hp_gnn_c5_s?"; GRUD="hp_grud_c1_s?"; LSTM="hp_lstm_c7_s?"
STRATS="hp_strats_c2_s?"; SUMMARY="sum_lgbm72_s?"
# --- internal test set, sensitivity analyses, transport
python scripts/evaluate.py --models "gnn=$GNN" "lgbm_plus=$LGBM" "lgbm_summary=$SUMMARY" "strats=$STRATS" \
    "grud=$GRUD" "lstm=$LSTM" "gnn_state=$GNNST" sofa=sofa --ref lgbm_plus --out results/tables/main --n_boot 1000
python scripts/evaluate.py --models "gnn=$GNN" "ctrl_random=ctrl_random_s1_s?" "ctrl_novar=ctrl_novar_s1_s?" \
    "gnn_state=$GNNST" "strats=$STRATS" "grud=$GRUD" --ref gnn --out results/tables/controls --n_boot 1000
python scripts/eval_secondary.py --models "gnn=$GNN" "lgbm_plus=$LGBM" "strats=$STRATS" "grud=$GRUD" "lstm=$LSTM" \
    sofa=sofa --gnn gnn_v5_s0 --n_boot 1000 --parity_asym sum_lgbm72_postonset_s0 --parity_same sum_lgbm72_s0
python scripts/eval_transport.py --models gnn_v5_s0 lgbm_plus_v5_s0 grud_v5_s0 strats_v5_s0 --n_boot 500
python scripts/25_meta_reml.py
python scripts/eval_nwicu.py _v5
python scripts/eval_dca.py --internal "$LGBM" --transport "tr_lgbm_plus_v5_s?" --nwicu "nw_lgbm_plus_v5_s?"
# --- descriptive and supplementary tables
python scripts/16_search_tables.py
python scripts/15_coverage.py > /dev/null
python scripts/09_sparsity.py > /dev/null
python scripts/10_table1.py > /dev/null
python scripts/11_supplementary_tables.py
# --- variables that NWICU does not record, COVID-19, severity scores, measurement-process features
#     (needs scripts/run_schema_lgbm.sh and scripts/run_summary_lgbm.sh; 22 needs a GPU for ObsGNN)
python scripts/22_missing_concepts.py
python scripts/23_covid_nwicu.py
python scripts/24_icu_scores.py
python scripts/26_missing_generalise.py
python scripts/27_process_features.py
# --- figures: native PowerPoint slides, rendered with PowerPoint (Windows); supplementary figures with matplotlib
python scripts/fig_pptx.py
python scripts/export_pptx.py figures/pptx/Figure*.pptx --out figures/pptx/export
echo "final analysis done"
