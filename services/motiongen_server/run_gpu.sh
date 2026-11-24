#!/usr/bin/env bash
#
# Host-neutral entry to the repo's GPU job runner (run_job.sh under scripts/remote/<host>/) for API-1 GPU jobs.
#
# Usage:   services/motiongen_server/run_gpu.sh <gpu> <logfile> <command...>
# Example: services/motiongen_server/run_gpu.sh 3 logs/api1_gpu_inproc_test.log \
#            .envs/trajgen/bin/python -m pytest -m gpu tests/gpu/test_motiongen_api_live.py -k inprocess
#          -> the runner prints the PID and the log path; the log ends with "[run_job] EXIT_CODE=<n>".
#
# The runner refuses a busy GPU, pins the one GPU and sets the headless variables. Which runner: $AH_JOB_RUNNER if set
# (repo-relative or absolute), else the single scripts/remote/*/run_job.sh in this checkout (error if none or several).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"
if [[ -n "${AH_JOB_RUNNER:-}" ]]; then
  RUNNER="${AH_JOB_RUNNER}"
else
  shopt -s nullglob
  found=(scripts/remote/*/run_job.sh)
  shopt -u nullglob
  if [[ ${#found[@]} -ne 1 ]]; then
    echo "run_gpu.sh: expected exactly one scripts/remote/*/run_job.sh, found ${#found[@]}; set AH_JOB_RUNNER" >&2
    exit 2
  fi
  RUNNER="${found[0]}"
fi
[[ -x "${RUNNER}" ]] || { echo "run_gpu.sh: runner ${RUNNER} is not executable" >&2; exit 2; }
exec "${RUNNER}" "$@"
