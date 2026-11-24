#!/usr/bin/env bash
#
# M3B perception spike, end to end, on ONE idle GPU (re-run command of internal/results/phase3_M3B_completed.md):
#   1. Isaac RTX torso-camera capture of the button grid during a SONIC stand (bwrap)            -> <run>/rtx
#   2. MuJoCo EGL twin of every frame + depth agreement with RTX (018.2) + third-person views      -> <run>/twin
#   3. backend comparison (gt, oracle, hybrid*, learned, oracle_mask+mono_depth) on RTX + twin    -> <run>/results
#   4. numbers (json/md) + clip                                                                  -> internal/results
#
# Usage (repo root):  scripts/perception/run_m3b.sh <gpu> [run_dir]
# Logs: logs/perception/m3b_*.log. Default run_dir: runs/perception/m3b.
set -euo pipefail

GPU="${1:?usage: run_m3b.sh <gpu> [run_dir]}"
RUN="${2:-runs/perception/m3b}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"
PY=.envs/sonic/bin/python
JOB=scripts/remote/clifford/run_job.sh
mkdir -p logs/perception "${RUN}"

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

AH_ISOLATE=bwrap run logs/perception/m3b_capture.log "${PY}" scripts/perception/capture_rtx_frames.py --out "${RUN}/rtx"
run logs/perception/m3b_twin.log "${PY}" scripts/perception/render_twin_frames.py --frames "${RUN}/rtx/frames" --out "${RUN}/twin" --overview
run logs/perception/m3b_compare_rtx.log "${PY}" -m agentic_humanoids.perception --compare --frames "${RUN}/rtx/frames" --out "${RUN}/results/rtx"
run logs/perception/m3b_compare_twin.log "${PY}" -m agentic_humanoids.perception --compare --frames "${RUN}/twin/frames" --out "${RUN}/results/twin"

"${PY}" scripts/perception/make_m3b_report.py --run "${RUN}" > logs/perception/m3b_report.log
"${PY}" scripts/perception/make_m3b_clip.py --run "${RUN}" --out internal/results/phase3_M3B_completed.mp4 >> logs/perception/m3b_report.log
tail -1 logs/perception/m3b_report.log
echo "M3B_DONE numbers=${RUN}/m3b_numbers.md"
