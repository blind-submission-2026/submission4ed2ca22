#!/usr/bin/env bash
# Start the S1 hyperparameter search on all GPUs of this machine.
#   bash scripts/server/launch_search.sh [TOTAL_TRIALS=72] [STUDY=s1]
# Also used to continue after an interruption (reboot, killed processes): the same command requeues interrupted
# trials, which continue from their last epoch, and runs only the trials still missing from the budget.
# Trials per GPU = SLOTS_PER_GPU if set (from scripts/server/benchmark.py), else floor(memory / 30 GB), at least 1;
# data-loading processes per trial = usable CPUs / trials. PRECISION (fp32 / bf16) is fixed at the first start.
# MAX_BATCH overrides the largest batch size searched.
#   e.g.  SLOTS_PER_GPU=2 MAX_BATCH=64 PRECISION=bf16 bash scripts/server/launch_search.sh 72 s1
# Progress:  python scripts/search_gnn.py --study s1 --summary      Logs: logs/search_<study>_gpu<g>_<slot>.log
set -e
cd "$(dirname "$0")/../.."
source "$HOME/miniforge3/bin/activate" hgnn
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # less memory fragmentation with several trials per GPU
TOTAL=${1:-72}
STUDY=${2:-s1}
mkdir -p logs
if pgrep -f "search_gnn.py --study $STUDY " > /dev/null; then
  echo "search workers for study $STUDY are still running; stop them first (pkill -f 'search_gnn.py --study $STUDY ')"
  exit 1
fi
python scripts/search_gnn.py --study "$STUDY" --recover
mapfile -t MEMS < <(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits)
NGPU=${#MEMS[@]}
SLOTS=()
TOT_SLOTS=0
for m in "${MEMS[@]}"; do s=${SLOTS_PER_GPU:-$(( m / 30000 ))}; [ "$s" -lt 1 ] && s=1; SLOTS+=("$s"); TOT_SLOTS=$(( TOT_SLOTS + s )); done
NCPU=$(python scripts/server/cpus.py)
WORKERS=$(( (NCPU - 2) / TOT_SLOTS )); [ "$WORKERS" -gt 12 ] && WORKERS=12; [ "$WORKERS" -lt 2 ] && WORKERS=2
[ "${SLOTS[0]}" -gt 1 ] && export HGNN_GPU_MEM_FRACTION=$(python -c "print(round(0.97 / ${SLOTS[0]}, 3))")
echo "GPU memory fraction per trial: ${HGNN_GPU_MEM_FRACTION:-1}"
echo "GPUs: $NGPU | trial slots: $TOT_SLOTS | data workers per trial: $WORKERS | trial budget: $TOTAL"
for g in $(seq 0 $((NGPU - 1))); do
  mem=${MEMS[$g]}; slots=${SLOTS[$g]}
  per_slot_mem=$(( mem / slots ))
  if [ "$per_slot_mem" -ge 24000 ]; then MAXB=64; else MAXB=32; fi; MAXB=${MAX_BATCH:-$MAXB}
  for s in $(seq 1 "$slots"); do
    CUDA_VISIBLE_DEVICES=$g nohup python -u scripts/search_gnn.py --study "$STUDY" --total "$TOTAL" --precision "${PRECISION:-fp32}" \
      --workers "$WORKERS" --max_batch "$MAXB" >> "logs/search_${STUDY}_gpu${g}_${s}.log" 2>&1 &
    echo "  started GPU $g slot $s (max batch $MAXB)"
    sleep 20   # stagger start-up so the first trials do not all load data at once
  done
done
echo "search running; check with: python scripts/search_gnn.py --study $STUDY --summary"
