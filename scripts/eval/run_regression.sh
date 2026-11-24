#!/usr/bin/env bash
#
# Benchmark regression suite (issue 100). Writes runs/regression/<UTC stamp>/report.{json,md}; exit 0 pass / 1 fail.
# Usage: scripts/eval/run_regression.sh [--quick] [--only check1,check2] [--mutate no_height_fix]
#   --quick skips the 30 s offline recording check; output goes to logs/eval_regression.log (one summary line printed).
set -euo pipefail
ROOT="${AH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "${ROOT}"
PY="${AH_PYTHON:-.envs/sonic/bin/python}"
mkdir -p logs
set +e
"${PY}" -m agentic_humanoids.eval.regression "$@" >logs/eval_regression.log 2>&1
rc=$?
set -e
tail -n 1 logs/eval_regression.log
exit "${rc}"
