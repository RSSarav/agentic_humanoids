#!/usr/bin/env bash
#
# End-to-end dry run of the M4 experiment infrastructure (issues 084/094/097/098/099/100) with the STUB backend:
# every experiment's "tiny" profile is expanded, its jobs are fanned out through scripts/remote/clifford/run_job.sh (one
# GPU per worker process; busy GPUs refused), then analysed, plotted and regression-checked. Outcomes are SYNTHETIC: this
# proves the plumbing, not any hypothesis. Also writes the smoke/full expansion (counts) of every experiment.
#
# Usage:  scripts/eval/dryrun_m4.sh [GPU_LIST]        (default "8"; spare GPUs come from configs/experiments/sweep.yaml)
#         run it in the background: nohup scripts/eval/dryrun_m4.sh > logs/eval_dryrun_m4.log 2>&1 &
# Output: runs/eval/dryrun_tiny/<EXP>/{status.json,_analysis/,_figures/}, runs/eval/protocol_dryrun/expansion_{smoke,full}.json,
#         logs/eval_dryrun_<EXP>_L<launch>_j*.log (worker logs, each ending with "[run_job] EXIT_CODE=<n>")
set -euo pipefail
ROOT="${AH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "${ROOT}"
GPUS="${1:-8}"
PY="${AH_PYTHON:-.envs/sonic/bin/python}"
OUT=runs/eval/dryrun_tiny
mkdir -p "${OUT}" runs/eval/protocol_dryrun logs
echo "[dryrun] protocol expansion (no execution)"
for prof in smoke full; do
  "${PY}" -m agentic_humanoids.eval.sweep plan all --profile "${prof}" --strict --out "runs/eval/protocol_dryrun/expansion_${prof}.json"
done
"${PY}" -m agentic_humanoids.eval.sweep plan all --profile smoke --all-features --strict --out runs/eval/protocol_dryrun/expansion_smoke_all_features.json
for exp in E1 E2 E3 E4 E6 R153 ABL; do
  echo "[dryrun] sweep ${exp}/tiny via run_job.sh on GPUs ${GPUS}"
  "${PY}" -m agentic_humanoids.eval.sweep run "${exp}" --profile tiny --backend stub --launcher runjob --gpus "${GPUS}" \
    --exp-dir "${OUT}/${exp}" --set poll_s=3 --set busy_retry_s=30 --set log_prefix="eval_dryrun_"
  "${PY}" -m agentic_humanoids.eval.analysis "${OUT}/${exp}"
done
for exp in E1 E2 E4; do
  "${PY}" -m agentic_humanoids.eval.figures "${OUT}/${exp}" --dr all
done
echo "[dryrun] regression suite"
"${PY}" -m agentic_humanoids.eval.regression --out runs/eval/dryrun_tiny/_regression || true
echo "[dryrun] done"
