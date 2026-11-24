#!/usr/bin/env bash
#
# Stop the API-1 service started by start_server.sh (SIGTERM: queued/running jobs end CANCELLED, port released).
#
# Usage:   services/motiongen_server/stop_server.sh [port]      (default 8765)
# Example: services/motiongen_server/stop_server.sh 8765  -> "stopped pid <pid>"
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"
PORT="${1:-8765}"
READY="runs/motiongen/server/ready_${PORT}.json"
[[ -s "${READY}" ]] || { echo "no ready file ${READY}: server not started by start_server.sh?" >&2; exit 1; }
PID="$(sed -n 's/.*"pid": *\([0-9]*\).*/\1/p' "${READY}")"
if kill -0 "${PID}" 2>/dev/null; then
  kill -TERM "${PID}"
  for _ in $(seq 1 30); do kill -0 "${PID}" 2>/dev/null || break; sleep 1; done
  kill -0 "${PID}" 2>/dev/null && { echo "pid ${PID} still alive after 30 s; sending SIGKILL" >&2; kill -KILL "${PID}"; }
  echo "stopped pid ${PID}"
else
  echo "pid ${PID} not running"
fi
rm -f "${READY}"
