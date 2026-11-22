#!/usr/bin/env bash
# Local machine: mirror the server's results/ and logs/ to server_s1/ every 10 minutes. When the server has written its
# final backup (BACKUP_READY), copy it, verify the SHA-256, mirror once more and write PULLED so the server shuts down.
#   setsid nohup bash scripts/server/local_watch.sh > server_s1/watch.log 2>&1 < /dev/null &
cd "$(dirname "$0")/../.."
DEST=server_s1
BK=/root/rivermind-data/backup
mkdir -p "$DEST"
while true; do
  if ssh -o ConnectTimeout=20 -o BatchMode=yes hgnn true 2> /dev/null; then
    rsync -a --timeout=600 hgnn:/root/hgnn/results hgnn:/root/hgnn/logs "$DEST/" && echo "$(date '+%F %T') mirrored"
    name=$(ssh -o BatchMode=yes hgnn "cat $BK/BACKUP_READY 2> /dev/null")
    if [ -n "$name" ]; then
      if scp -q "hgnn:$BK/$name.tar.gz" "hgnn:$BK/$name.sha256" "$DEST/" && (cd "$DEST" && sha256sum -c "$name.sha256"); then
        rsync -a --timeout=600 hgnn:/root/hgnn/results hgnn:/root/hgnn/logs "$DEST/"
        ssh -o BatchMode=yes hgnn "touch $BK/PULLED" && echo "$(date '+%F %T') backup $name copied and verified; server notified"
        exit 0
      fi
      echo "$(date '+%F %T') backup copy failed; retrying"
    fi
  else
    echo "$(date '+%F %T') server unreachable"
  fi
  sleep 600
done
