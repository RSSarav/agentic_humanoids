#!/usr/bin/env bash
#
# Start (or resume) an experiment sweep in the background (issue 094). The launcher itself runs on the CPU; it fans the
# runs out one GPU per worker process through scripts/remote/clifford/run_job.sh (refuses busy GPUs). Nothing per-run is
# printed to the terminal: progress is in runs/<exp>_<profile>/status.json and the logs below.
#
# Usage:
#   scripts/eval/run_sweep.sh <EXP> <PROFILE> [extra sweep args...]
#   e.g. scripts/eval/run_sweep.sh E1 smoke
#        scripts/eval/run_sweep.sh E1 tiny --backend stub --gpus 8,2      # infrastructure dry run (synthetic outcomes)
# Output:
#   launcher log logs/eval_sweep_<EXP>_<PROFILE>.log, worker logs logs/eval_<EXP>_<PROFILE>_L<launch>_jNNN.log,
#   runs/<EXP>_<PROFILE>/{status.json,index.jsonl,<run_id>/...}
# Then:
#   .envs/sonic/bin/python -m agentic_humanoids.eval.analysis runs/<EXP>_<PROFILE>
#   scripts/eval/make_figures.sh runs/<EXP>_<PROFILE>
set -euo pipefail
ROOT="${AH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "${ROOT}"
if [[ $# -lt 2 ]]; then sed -n '3,18p' "$0" >&2; exit 2; fi
EXP="$1"; PROFILE="$2"; shift 2
PY="${AH_PYTHON:-.envs/sonic/bin/python}"
mkdir -p logs
LOG="logs/eval_sweep_${EXP}_${PROFILE}.log"
nohup setsid "${PY}" -m agentic_humanoids.eval.sweep run "${EXP}" --profile "${PROFILE}" "$@" >>"${LOG}" 2>&1 </dev/null &
echo "sweep ${EXP}/${PROFILE} started (pid $!); log ${LOG}; status runs/${EXP}_${PROFILE}/status.json"
