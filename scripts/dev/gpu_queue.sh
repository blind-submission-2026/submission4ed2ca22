#!/usr/bin/env bash
# Run GPU jobs one at a time from logs/gpu_queue.txt (one command per line; the first line is popped and run).
# Append lines to the queue file at any time. Stops when the file is empty.
cd "$(dirname "$0")/../.."
source "$HOME/miniforge3/bin/activate" hgnn
Q=logs/gpu_queue.txt
while [ -s "$Q" ]; do
  cmd=$(head -n 1 "$Q"); sed -i '1d' "$Q"
  name=$(echo "$cmd" | grep -oP '(?<=--run )\S+')
  echo "$(date '+%F %T') START $name" >> logs/gpu_queue.log
  bash -c "$cmd" > "logs/${name}.log" 2>&1
  echo "$(date '+%F %T') END $name rc=$?" >> logs/gpu_queue.log
done
echo "$(date '+%F %T') QUEUE EMPTY" >> logs/gpu_queue.log
