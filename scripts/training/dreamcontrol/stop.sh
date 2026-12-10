#!/usr/bin/env bash
#
# Stops one job started by launch.sh: sends SIGTERM to its process group (the job runs in its
# own session), and SIGKILL to whatever of the group is left after 15 s (Isaac Sim does not
# exit on SIGTERM). Touches nothing else.
#
# Usage (on the training host):
#   DC_TRAIN_ROOT=/abs/dir scripts/training/dreamcontrol/stop.sh <run>
#
# Example:
#   stop.sh cube   # -> "[dc-train] stopped cube (pid 12345)"

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/training/dreamcontrol/env.sh
source "${SCRIPT_DIR}/env.sh"

main() {
  if [[ $# -ne 1 ]]; then
    sed -n '3,/^$/p' "$0" >&2
    exit 2
  fi
  local run="$1" pid_file="${DC_LOGS}/$1.pid" pid waited=0
  [[ -f "${pid_file}" ]] || { dc_log "no pid file for run '${run}'"; exit 2; }
  pid="$(cat "${pid_file}")" # the session leader, so also the process-group id
  if ! kill -0 -- "-${pid}" 2>/dev/null; then
    echo "[dc-train] ${run} (pid ${pid}) is not running"
    return 0
  fi
  kill -TERM -- "-${pid}"
  while kill -0 -- "-${pid}" 2>/dev/null && ((waited < 15)); do
    sleep 1
    waited=$((waited + 1))
  done
  if kill -0 -- "-${pid}" 2>/dev/null; then
    kill -KILL -- "-${pid}"
  fi
  echo "[dc-train] STOPPED by stop.sh $(date +'%Y-%m-%dT%H:%M:%S%z')" >>"${DC_LOGS}/${run}.log"
  echo "[dc-train] stopped ${run} (pid ${pid})"
}

main "$@"
