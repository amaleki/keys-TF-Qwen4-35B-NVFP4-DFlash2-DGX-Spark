#!/usr/bin/env bash
# Start or stop the server.
#   scripts/serve.sh start [--mtp | --plain] [extra tensorfold-native serve flags]
#   scripts/serve.sh stop
# Defaults: DFlash2 drafter, 65,536-token context, port 8055, prompt cache off (the configuration that was measured).
# Two engine settings are on unless the caller's environment already sets them:
#   TF_FLASHNEXT_CHUNK_SOLO=16384       a lone prompt in passes of 16,384 rows (3072 restores the engine's default)
#   TF_FLASHNEXT_PREFILL_MTP_LEAN=1     with --mtp only: the draft head keeps its caches alone during a prompt (0: off)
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
[ "${1:-}" = start ] || { sed -n 2,6p "$0"; exit 1; }
shift
MODE=dflash2
case "${1:-}" in --mtp) MODE=mtp; shift ;; --plain) MODE=plain; shift ;; esac
[ -x "$BIN" ] || { echo "no $BIN: run ./oneshot.sh (prebuilt) or scripts/build.sh"; exit 1; }
[ -f "$MODELS/serve/config.json" ] || { echo "no $MODELS/serve: run ./oneshot.sh first"; exit 1; }
avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
[ "$avail" -ge 60 ] || { echo "only $avail GB of memory available; the model needs about 30 GB plus headroom. Not loading."; exit 1; }
if ss -ltn | grep -q ":$PORT "; then echo "port $PORT is in use"; exit 1; fi
if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then echo "already running"; exit 1; fi
ARGS=(serve "$MODELS/serve" --port "$PORT" --context "$CONTEXT" --prompt-cache-gib 0)
export TF_FLASHNEXT_CHUNK_SOLO="${TF_FLASHNEXT_CHUNK_SOLO-16384}"
# the draft head reads prompts only when it drafts: the setting does nothing with the drafter or with --plain
[ "$MODE" = mtp ] && export TF_FLASHNEXT_PREFILL_MTP_LEAN="${TF_FLASHNEXT_PREFILL_MTP_LEAN-1}"
case "$MODE" in
  dflash2) ARGS+=(--drafter "$MODELS/Qwen4-35B-A3B-Dflash2") ;;
  plain)   ARGS+=(--no-drafts) ;;
esac
setsid "$BIN" "${ARGS[@]}" "$@" > "$LOG" 2>&1 < /dev/null &
echo $! > "$PIDFILE"
p=$(cat "$PIDFILE")
for _ in $(seq 1 300); do
  if curl -fsS "http://127.0.0.1:$PORT/v1/models" > /dev/null 2>&1; then
    echo "serving ($MODE) on http://127.0.0.1:$PORT/v1  (log: $LOG)"; exit 0
  fi
  kill -0 "$p" 2>/dev/null || { echo "server exited:"; tail -15 "$LOG"; rm -f "$PIDFILE"; exit 1; }
  sleep 1
done
echo "server did not come up in 300 s; see $LOG"; exit 1
