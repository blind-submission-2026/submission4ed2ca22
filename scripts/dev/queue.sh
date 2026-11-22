#!/usr/bin/env bash
# Run jobs one at a time from logs/<name>_queue.txt (default name: gpu) (one command per line; the first line is popped and run).
# Append lines to the queue file at any time. Stops when the file is empty.
# Resumable: the running job is kept in logs/<name>_queue.current until it ends. If the queue was interrupted
# (reboot, kill), starting it again first re-runs that job, and train_gnn.py continues it from its last epoch.
cd "$(dirname "$0")/../.."
source "$HOME/miniforge3/bin/activate" hgnn
NAME=${1:-gpu}
Q=logs/${NAME}_queue.txt
CUR=logs/${NAME}_queue.current
while [ -s "$CUR" ] || [ -s "$Q" ]; do
  if [ -s "$CUR" ]; then
    cmd=$(cat "$CUR"); mode=RESUME
  else
    cmd=$(head -n 1 "$Q"); echo "$cmd" > "$CUR"; sed -i '1d' "$Q"; mode=START
  fi
  name=$(echo "$cmd" | grep -oP '(?<=--run )\S+')
  echo "$(date '+%F %T') $mode $name" >> logs/${NAME}_queue.log
  if [ "$mode" = RESUME ]; then
    bash -c "$cmd" >> "logs/${name}.log" 2>&1
  else
    bash -c "$cmd" > "logs/${name}.log" 2>&1
  fi
  rc=$?
  rm -f "$CUR"
  echo "$(date '+%F %T') END $name rc=$rc" >> logs/${NAME}_queue.log
done
echo "$(date '+%F %T') QUEUE EMPTY" >> logs/${NAME}_queue.log
