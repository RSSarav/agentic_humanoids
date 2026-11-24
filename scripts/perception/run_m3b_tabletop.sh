#!/usr/bin/env bash
#
# 071 tabletop localization + 068 waist-yaw calibration + C3p pelvis estimator, end to end on ONE idle GPU
# (re-run command of internal/results/phase3_M3B_tabletop.md):
#   1. Isaac RTX tabletop capture, 20 seeded layouts during a SONIC stand (bwrap)               -> runs/perception/tabletop/rtx
#   2. Isaac RTX button-wall capture of the sets calib_stand (s), press_stance (q), calib_yaw (y)  -> runs/perception/c3p/rtx
#   3. 071 evaluation of gt / oracle / hybrid / hybrid_gdino / oracle_mask+mono_depth / learned  -> runs/perception/tabletop/results
#   4. 068 + C3p evaluation (oracle / hybrid / learned) on the new frames + the M3B frames (if present)
#   5. markdown tables                                                                          -> runs/perception/tabletop_c3p_numbers.md
#
# Usage (repo root):  scripts/perception/run_m3b_tabletop.sh <gpu>
# Logs: logs/perception/tabletop_*.log, logs/perception/c3p_*.log.
set -euo pipefail

GPU="${1:?usage: run_m3b_tabletop.sh <gpu>}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"
PY=.envs/sonic/bin/python
JOB=scripts/remote/clifford/run_job.sh
mkdir -p logs/perception runs/perception

run() {  # run <log> <cmd...>: start on $GPU via run_job (retry while the GPU is still releasing), wait, check exit
  local log="$1"; shift
  rm -f "${log}" "${log}.pid"
  local n=0
  until "${JOB}" "${GPU}" "${log}" "$@" > /dev/null; do
    n=$((n + 1)); [[ ${n} -lt 24 ]] || { echo "GPU ${GPU} stayed busy"; exit 3; }; sleep 5
  done
  until grep -q "\[run_job\] EXIT_CODE=" "${log}" 2>/dev/null; do sleep 5; done
  grep -q "\[run_job\] EXIT_CODE=0" "${log}" || { echo "FAILED: ${log}"; tail -5 "${log}"; exit 1; }
  echo "ok: ${log}"
}

AH_ISOLATE=bwrap run logs/perception/tabletop_capture.log "${PY}" scripts/perception/capture_tabletop_frames.py \
    --out runs/perception/tabletop/rtx
AH_ISOLATE=bwrap run logs/perception/c3p_capture.log "${PY}" scripts/perception/capture_rtx_frames.py \
    --out runs/perception/c3p/rtx --sets calib_stand press_stance calib_yaw
run logs/perception/tabletop_eval.log "${PY}" scripts/perception/eval_tabletop.py \
    --frames runs/perception/tabletop/rtx/frames --out runs/perception/tabletop/results
FRAMES=(runs/perception/c3p/rtx/frames)
[[ -d runs/perception/m3b/rtx/frames ]] && FRAMES+=(runs/perception/m3b/rtx/frames)
run logs/perception/c3p_eval.log "${PY}" scripts/perception/eval_calib_pelvis.py \
    --frames "${FRAMES[@]}" --out runs/perception/c3p/results

"${PY}" scripts/perception/make_tabletop_report.py > runs/perception/tabletop_c3p_numbers.md
echo "TABLETOP_C3P_DONE numbers=runs/perception/tabletop_c3p_numbers.md"
