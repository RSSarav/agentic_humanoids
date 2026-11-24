#!/usr/bin/env bash
# Run several validate_tracking.py stages one after another in ONE GPU job (Isaac launches once per stage).
# Each stage logs to logs/tracking_validate_<stage>[_<tag>].log; results in runs/tracking/validation/.
#
# Usage (from the repo root, through the GPU wrapper so the GPU is pinned and checked idle):
#   scripts/remote/clifford/run_job.sh 1 logs/tracking_stages.log scripts/tracking/run_remaining_stages.sh guards dc14 chain3
#   (a stage may carry a tag: g2d:B)
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
rc_all=0
for spec in "$@"; do
  stage="${spec%%:*}"; tag=""
  [[ "${spec}" == *:* ]] && tag="${spec#*:}"
  name="${stage}${tag:+_${tag}}"
  echo "[stages] ${name} start $(date +%H:%M:%S)"
  .envs/sonic/bin/python scripts/tracking/validate_tracking.py --stage "${stage}" ${tag:+--tag "${tag}"} \
    > "logs/tracking_validate_${name}.log" 2>&1
  rc=$?
  echo "[stages] ${name} exit=${rc} $(date +%H:%M:%S)"
  [[ ${rc} -ne 0 ]] && rc_all=${rc}
done
exit ${rc_all}
