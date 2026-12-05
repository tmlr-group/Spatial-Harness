#!/usr/bin/env bash
# The five vision services of the Perceiver. locate3b runs on GPU_BIG (it peaked at about
# 33 GiB on MMSI-Bench); orient, moge2, object_reranker and reloc3r share GPU_SMALL. Idempotent; `stop` stops only the services this script started (pid files in
# LOG_DIR), never another process that happens to hold one of the ports.
#
# Usage:  bash serve_lean.sh [stop]
#   env: PYTHON, PYTHON_LA3B, LOG_DIR, GPU_BIG (locate3b, default 1), GPU_SMALL (rest, default 2),
#        MOGE_REPO / UTILS3D_REPO / RELOC3R_REPO (local checkouts when not installed),
#        SPATIAL_HARNESS_LOCATE3B_MODEL, SPATIAL_HARNESS_MOGE2_MODEL (HF IDs or local directories),
#        SPATIAL_HARNESS_ORIENT_SOURCE, SPATIAL_HARNESS_ORIENT_CKPT (Orient-Anything V2 code and checkpoint)
# Ports are the entries' default tool endpoints (http://127.0.0.1:<port>/mcp).
set -u

PYTHON="${PYTHON:-python3}"
# locate3b needs its own env (transformers 4.x — the 5.x in alphaapollo breaks its remote code)
PYTHON_LA3B="${PYTHON_LA3B:-$PYTHON}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# moge2_server imports a mask decoder from alphaapollo; no training framework is needed.
export PYTHONPATH="$(cd "$HERE/../.." && pwd)${PYTHONPATH:+:$PYTHONPATH}" SPATIAL_HARNESS_INFERENCE_ONLY=1
LOG_DIR="${LOG_DIR:-$HERE/logs}"
GPU_BIG="${GPU_BIG:-1}"
GPU_SMALL="${GPU_SMALL:-2}"
SERVICES="locate3b orient moge2 reloc3r object_reranker"   # <name>_server.py, <name>.pid

if [ "${1:-}" = "stop" ]; then
  for name in $SERVICES; do
    pidfile="$LOG_DIR/$name.pid"
    [ -f "$pidfile" ] || continue
    pid=$(sed -n 1p "$pidfile"); started=$(sed -n 2p "$pidfile")
    # Only the process this script started: same pid AND same start time (a reused pid has
    # another), running this script's server file as its program argument.
    if [ -n "$pid" ] && [ -n "$started" ] && [ "$(ps -p "$pid" -o lstart= 2>/dev/null)" = "$started" ]; then
      read -r _ script _ <<< "$(ps -p "$pid" -o args= 2>/dev/null)"
      if [ "$script" = "$HERE/${name}_server.py" ]; then
        kill "$pid" && echo "stopped $name (pid $pid)"
      fi
    fi
    rm -f "$pidfile"
  done
  exit 0
fi

mkdir -p "$LOG_DIR"
for repo in "${MOGE_REPO:-}" "${UTILS3D_REPO:-}"; do
  [ -n "$repo" ] && export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
done
export RELOC3R_REPO="${RELOC3R_REPO:-}"

# Up = the endpoint answered with any HTTP response (curl exit 0); a refused connection or a
# timeout is not up.
port_up() { curl -s -o /dev/null -m 2 "http://127.0.0.1:$1/mcp"; }

launch() { # name port gpu script [python]
  local name="$1" port="$2" gpu="$3" script="$4" py="${5:-$PYTHON}"
  if port_up "$port"; then
    echo "[$name] already serving on :$port — skipped"
    return 0
  fi
  CUDA_VISIBLE_DEVICES="$gpu" nohup "$py" "$HERE/$script" --port "$port" --device cuda:0 \
    > "$LOG_DIR/$name.log" 2>&1 &
  local pid=$!
  printf '%s\n%s\n' "$pid" "$(ps -p "$pid" -o lstart= 2>/dev/null)" > "$LOG_DIR/$name.pid"
  echo "[$name] launched on :$port (gpu $gpu, pid $pid) — log $LOG_DIR/$name.log"
}

launch locate3b        19200 "$GPU_BIG"   locate3b_server.py "$PYTHON_LA3B"
launch orient          19201 "$GPU_SMALL" orient_server.py
launch moge2           19202 "$GPU_SMALL" moge2_server.py
launch reloc3r         19203 "$GPU_SMALL" reloc3r_server.py
launch object_reranker 19204 "$GPU_SMALL" object_reranker_server.py

echo "waiting for health..."
deadline=$((SECONDS + 600))
down=""
for entry in locate3b:19200 orient:19201 moge2:19202 reloc3r:19203 object_reranker:19204; do
  name="${entry%%:*}"; port="${entry##*:}"
  until port_up "$port"; do
    if [ "$SECONDS" -ge "$deadline" ]; then
      echo "[$name] NOT up on :$port after timeout — tail $LOG_DIR/$name.log:"
      tail -5 "$LOG_DIR/$name.log" 2>/dev/null
      break
    fi
    sleep 5
  done
  if port_up "$port"; then echo "[$name] healthy on :$port"; else down="$down $name"; fi
done
if [ -n "$down" ]; then
  echo "NOT ready:$down" >&2
  exit 1
fi
echo "all five services ready"
