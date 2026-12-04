#!/usr/bin/env bash
# Start or stop the server.
#   scripts/serve.sh start [extra tensorfold-native serve flags]
#   scripts/serve.sh stop
# Serves with the DFlash2 drafter, 65,536-token context, port 8055, prompt cache off (the configuration that was measured).
# One engine setting is on unless the caller's environment already sets it:
#   TF_FLASHNEXT_CHUNK_SOLO=16384       a lone prompt in passes of 16,384 rows (3072 restores the engine's default)
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
MODELS="${MODELS:-$HERE/models}"
PORT="${PORT:-8055}"
CONTEXT="${CONTEXT:-65536}"
PIDFILE="$HERE/serve.pid"
LOG="$HERE/serve.log"
BIN="$HERE/bin/tensorfold-native"
if [ "${1:-}" = stop ]; then
  if [ -f "$PIDFILE" ]; then
    p=$(cat "$PIDFILE"); kill "$p" 2>/dev/null || true
    while kill -0 "$p" 2>/dev/null; do sleep 0.5; done
    rm -f "$PIDFILE"
  fi
  echo stopped; exit 0
fi
[ "${1:-}" = start ] || { sed -n 2,5p "$0"; exit 1; }
shift
[ -x "$BIN" ] || { echo "no $BIN: run ./oneshot.sh (prebuilt) or scripts/build.sh"; exit 1; }
[ -f "$MODELS/serve/config.json" ] || { echo "no $MODELS/serve: run ./oneshot.sh first"; exit 1; }
[ -f "$MODELS/Qwen4-35B-A3B-Dflash2/config.json" ] || { echo "no $MODELS/Qwen4-35B-A3B-Dflash2: run ./oneshot.sh first"; exit 1; }
avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
[ "$avail" -ge 60 ] || { echo "only $avail GB of memory available; the model needs about 30 GB plus headroom. Not loading."; exit 1; }
if ss -ltn | grep -q ":$PORT "; then echo "port $PORT is in use"; exit 1; fi
if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then echo "already running"; exit 1; fi
ARGS=(serve "$MODELS/serve" --port "$PORT" --context "$CONTEXT" --prompt-cache-gib 0 --drafter "$MODELS/Qwen4-35B-A3B-Dflash2")
export TF_FLASHNEXT_CHUNK_SOLO="${TF_FLASHNEXT_CHUNK_SOLO-16384}"
setsid "$BIN" "${ARGS[@]}" "$@" > "$LOG" 2>&1 < /dev/null &
echo $! > "$PIDFILE"
p=$(cat "$PIDFILE")
for _ in $(seq 1 300); do
  if curl -fsS "http://127.0.0.1:$PORT/v1/models" > /dev/null 2>&1; then
    echo "serving (DFlash2) on http://127.0.0.1:$PORT/v1  (log: $LOG)"; exit 0
  fi
  kill -0 "$p" 2>/dev/null || { echo "server exited:"; tail -15 "$LOG"; rm -f "$PIDFILE"; exit 1; }
  sleep 1
done
echo "server did not come up in 300 s; see $LOG"; exit 1
