#!/usr/bin/env bash
# GPU checks of the orchestrator on ONE GPU (launch via scripts/remote/clifford/run_job.sh):
#   scripts/remote/clifford/run_job.sh 6 logs/orch_checks_gpu.log scripts/orchestrator/run_checks_gpu.sh [M2E_OPEN M2E_CLOSED M3D_RUN]
# 1) sim tests (CLI stdout = one JSON line on the simulator path, API-2 status semantics, API-3 one seed)
# 2) demo clips (MuJoCo EGL replay of recorded runs)
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
PY=.envs/sonic/bin/python
M2E_OPEN="${1:-runs/integration/closed_loop_button/walkup_v4/open_bp_10_s0}"
M2E_CLOSED="${2:-runs/integration/closed_loop_button/walkup_v4/closed_bp_10_s0}"
M3D_RUN="${3:-runs/orchestrator/m3d/nl_button_v4/seed4/step0_press_button}"
echo "== sim tests"; $PY -m pytest tests/sim/test_orchestrator_sim.py -m sim -q -p no:cacheprovider; echo "SIM_TESTS_EXIT=$?"
echo "== clips"
MUJOCO_GL=egl $PY scripts/orchestrator/render_press_clip.py --around 9 3 --runs "$M2E_OPEN":"open loop (C1)" "$M2E_CLOSED":"closed loop (C3)" \
    --out internal/results/phase2_M2E_completed.mp4; echo "CLIP_M2E_EXIT=$?"
if [ -d "$M3D_RUN" ]; then
  MUJOCO_GL=egl $PY scripts/orchestrator/render_press_clip.py --around 12 3 --runs "$M3D_RUN":"Press the elevator button" \
      --out internal/results/phase3_M3D_completed.mp4; echo "CLIP_M3D_EXIT=$?"
fi
