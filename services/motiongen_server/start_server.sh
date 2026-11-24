#!/usr/bin/env bash
#
# Start the API-1 generation service (issue 047.2) on ONE GPU in the trajgen env, in the background.
#
# Usage:   services/motiongen_server/start_server.sh <gpu> [port] [extra app.py args...]
# Example: services/motiongen_server/start_server.sh 3 8765
#          -> log logs/api1_server_8765.log (+ JSON lines logs/api1_server_8765.jsonl),
#             ready file runs/motiongen/server/ready_8765.json once the port is bound,
#             curl -s http://127.0.0.1:8765/healthz   -> {"ready": false ...} while the models load, then true.
# Stop:    services/motiongen_server/stop_server.sh [port]
#
# Launched through run_gpu.sh -> the repo's GPU job runner, which refuses a busy GPU, pins the one GPU, sets
# XLA_PYTHON_CLIENT_PREALLOCATE=false and headless variables, and appends "[run_job] EXIT_CODE=<n>" to the log when
# the server exits.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"
GPU="${1:?usage: start_server.sh <gpu> [port] [app.py args...]}"
shift
PORT="${1:-8765}"
[[ $# -gt 0 ]] && shift
export PYTHONDONTWRITEBYTECODE=1
READY="runs/motiongen/server/ready_${PORT}.json"
rm -f "${READY}"
services/motiongen_server/run_gpu.sh "${GPU}" "logs/api1_server_${PORT}.log" \
  .envs/trajgen/bin/python services/motiongen_server/app.py --port "${PORT}" \
  --log "logs/api1_server_${PORT}.jsonl" --ready-file "${READY}" "$@"
for _ in $(seq 1 60); do
  [[ -s "${READY}" ]] && { echo "ready file: ${READY}"; cat "${READY}"; echo; exit 0; }
  sleep 1
done
echo "server did not bind within 60 s; see logs/api1_server_${PORT}.log" >&2
exit 1
