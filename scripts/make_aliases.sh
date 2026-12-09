#!/usr/bin/env bash
# Create the run aliases used by scripts/run_final_analysis.sh (symbolic links in results/runs).
# *_v5_* names point to the selected runs so that every model family has the same naming pattern:
#   gnn_v5_s<k>       -> final_s1_s<k>   (ObsGNN, 72-trial search, study s1)
#   lgbm_plus_v5_s<k> -> lgbm72_s<k>     (LightGBM-plus, 72-trial search, study lgbm72)
#   strats/grud_v5    -> *_tuned_s<k>    (eight-configuration search, scripts/tune.py)
# with the matching transport (tr_), NWICU (nw_) and eICU adaptation (ad_ft_, ad_scratch_) runs.
set -e
cd "$(dirname "$0")/../results/runs"
mk() { if [ -e "$2" ]; then ln -sfn "$2" "$1"; else echo "missing run: $2" >&2; fi; }
for s in 0 1 2; do
  mk gnn_v5_s$s final_s1_s$s; mk tr_gnn_v5_s$s tr_s1_s$s; mk nw_gnn_v5_s$s nw_s1_s$s
  mk lgbm_plus_v5_s$s lgbm72_s$s; mk tr_lgbm_plus_v5_s$s tr_lgbm72_s$s; mk nw_lgbm_plus_v5_s$s nw_lgbm72_s$s
  for m in strats grud; do mk tr_${m}_v5_s$s tr_${m}_tuned_s$s; mk nw_${m}_v5_s$s nw_${m}_tuned_s$s; done
done
mk ad_ft_gnn_v5_s0 ad_ft_s1_s0; mk ad_scratch_gnn_v5_s0 ad_scratch_s1_s0
mk ad_ft_lgbm_plus_v5_s0 ad_ft_lgbm72_s0; mk ad_scratch_lgbm_plus_v5_s0 ad_scratch_lgbm72_s0
for m in strats grud; do mk ad_ft_${m}_v5_s0 ad_ft_${m}_tuned_s0; mk ad_scratch_${m}_v5_s0 ad_scratch_${m}_tuned_s0; done
echo "aliases created"
