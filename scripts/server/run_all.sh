#!/usr/bin/env bash
# Unattended: hyperparameter search, then (when every search worker has exited) the final runs.
#   SLOTS_PER_GPU=2 MAX_BATCH=64 PRECISION=fp32 nohup bash scripts/server/run_all.sh 72 s1 > logs/run_all.log 2>&1 &
# Resumable: after an interruption start the same command again (finished trials and runs are skipped).
cd "$(dirname "$0")/../.."
TOTAL=${1:-72}
STUDY=${2:-s1}
echo "$(date '+%F %T') search start"
bash scripts/server/launch_search.sh "$TOTAL" "$STUDY" || exit 1
sleep 120
while pgrep -f "search_gnn.py --study $STUDY " > /dev/null; do sleep 60; done
echo "$(date '+%F %T') search finished"
source "$HOME/miniforge3/bin/activate" hgnn
python scripts/search_gnn.py --study "$STUDY" --summary
bash scripts/server/launch_finalize.sh "$STUDY" || exit 1
sleep 60
while pgrep -f "queue.sh final" > /dev/null; do sleep 60; done
echo "$(date '+%F %T') final runs finished"
