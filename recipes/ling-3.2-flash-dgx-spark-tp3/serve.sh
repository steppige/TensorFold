#!/usr/bin/env bash
# Foreground launcher for a process supervisor (systemd, a web panel, tmux): starts the three ranks with run.sh, then
# follows rank 0's log. SIGTERM/SIGINT stop all three ranks. MAX_LEN, if set, becomes CONTEXT (capped at 430080, the
# largest context measured with this kit on three nodes).
# Licensed under the Apache License, Version 2.0 (see LICENSE at the repository root).
set -uo pipefail
DIR="$(dirname "$(readlink -f "$0")")"
cd "$DIR" || exit 1
SETTINGS=${SETTINGS:-$DIR/settings.env}
[[ -f $SETTINGS ]] && { set -a; . "$SETTINGS"; set +a; }
if [[ "${MAX_LEN:-}" =~ ^[1-9][0-9]*$ ]]; then (( MAX_LEN > 430080 )) && MAX_LEN=430080; export CONTEXT="$MAX_LEN"; fi
mkdir -p "$DIR/logs"

stopping=0
on_term() {
  [[ $stopping == 1 ]] && return
  stopping=1
  echo "[ling-tf-tp3] stop requested: stopping the three ranks"
  setsid -f bash -c "cd '$DIR' && ./run.sh stop" >> "$DIR/logs/stop.log" 2>&1 < /dev/null
  exit 0
}
trap on_term TERM INT HUP

echo "[ling-tf-tp3] starting TP=3, context ${CONTEXT:-262144} x ${PARALLEL:-auto}"
./run.sh start || { echo "[ling-tf-tp3] start failed"; ./run.sh stop; exit 1; }

docker logs -f --since 1s "${CONTAINER_NAME:-ling-tf-tp3}" 2>&1 &
wait $!
echo "[ling-tf-tp3] rank 0 is no longer running"
