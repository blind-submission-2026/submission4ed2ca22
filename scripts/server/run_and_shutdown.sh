#!/usr/bin/env bash
# Unattended run with automatic shutdown:
#   1. search + final runs (scripts/server/run_all.sh), stopped after MAX_H hours (default 30; resumable)
#   2. results/ and logs/ packed to the data disk with a SHA-256 file, marker BACKUP_READY
#   3. wait until the local machine has copied and verified the backup (marker PULLED, written by
#      scripts/server/local_watch.sh), at most 3 hours, then shut the instance down
#   SLOTS_PER_GPU=2 MAX_BATCH=64 PRECISION=fp32 setsid nohup bash scripts/server/run_and_shutdown.sh 72 s1 \
#       > logs/run_and_shutdown.log 2>&1 < /dev/null &
cd "$(dirname "$0")/../.."
MAX_H=${MAX_H:-30}
BK=${BACKUP_DIR:-/root/rivermind-data/backup}
mkdir -p "$BK" logs
rm -f "$BK/BACKUP_READY" "$BK/PULLED"
echo "$(date '+%F %T') start (time limit ${MAX_H} h)"
timeout "${MAX_H}h" bash scripts/server/run_all.sh "$@"
rc=$?
echo "$(date '+%F %T') run_all exit code $rc"
if [ "$rc" -eq 124 ]; then
  echo "time limit reached: stopping all jobs (start again later to resume from the checkpoints)"
  pkill -f "search_gnn.py --study"; pkill -f "queue.sh final"; pkill -f "scripts/train_gnn.py"
  sleep 60
fi
TS=$(date +%Y%m%d_%H%M)
tar -czf "$BK/hgnn_results_$TS.tar.gz" results logs
(cd "$BK" && sha256sum "hgnn_results_$TS.tar.gz" > "hgnn_results_$TS.sha256")
echo "hgnn_results_$TS" > "$BK/BACKUP_READY"
echo "$(date '+%F %T') backup written: $BK/hgnn_results_$TS.tar.gz ($(du -h "$BK/hgnn_results_$TS.tar.gz" | cut -f1))"
for _ in $(seq 1 180); do [ -f "$BK/PULLED" ] && break; sleep 60; done
if [ -f "$BK/PULLED" ]; then echo "$(date '+%F %T') local copy confirmed"; else echo "$(date '+%F %T') local copy NOT confirmed after 3 h; the backup stays on the data disk"; fi
sync
echo "$(date '+%F %T') shutting down"
shutdown
