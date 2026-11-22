#!/usr/bin/env bash
# Queue and start the final S1 runs after the search (one queue per GPU trial slot).
#   bash scripts/server/launch_finalize.sh [STUDY=s1]
# Also used to continue after an interruption: all queues are rebuilt, completed runs (DONE) are skipped in seconds
# and interrupted runs continue from their last epoch.
set -e
cd "$(dirname "$0")/../.."
source "$HOME/miniforge3/bin/activate" hgnn
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # less memory fragmentation with several trials per GPU
STUDY=${1:-s1}
if pgrep -f "queue.sh final" > /dev/null; then
  echo "final queues are still running; stop them first (pkill -f 'queue.sh final'; pkill -f train_gnn.py)"
  exit 1
fi
rm -f logs/final*_queue.current   # the rebuilt queues contain every job again
python scripts/search_gnn.py --study "$STUDY" --summary > /dev/null
mapfile -t MEMS < <(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits)
SLOT_GPU=()
for g in "${!MEMS[@]}"; do s=${SLOTS_PER_GPU:-$(( ${MEMS[$g]} / 30000 ))}; [ "$s" -lt 1 ] && s=1; for _ in $(seq 1 "$s"); do SLOT_GPU+=("$g"); done; done
NS=${#SLOT_GPU[@]}
PER_GPU=$(( NS / ${#MEMS[@]} ))
[ "$PER_GPU" -gt 1 ] && export HGNN_GPU_MEM_FRACTION=$(python -c "print(round(0.97 / $PER_GPU, 3))")
WORKERS=$(( ($(python scripts/server/cpus.py) - 2) / NS )); [ "$WORKERS" -gt 12 ] && WORKERS=12; [ "$WORKERS" -lt 2 ] && WORKERS=2
python scripts/server/finalize.py --study "$STUDY" --slots "$NS" --workers "$WORKERS"
for i in $(seq 0 $((NS - 1))); do
  CUDA_VISIBLE_DEVICES=${SLOT_GPU[$i]} nohup bash scripts/dev/queue.sh "final$i" > /dev/null 2>&1 &
  echo "queue final$i on GPU ${SLOT_GPU[$i]}"
  sleep 10
done
