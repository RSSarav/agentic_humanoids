#!/usr/bin/env bash
# Full M2D validation on the final code in ONE GPU job: every sim stage fresh through pytest (no reuse; each stage
# launches Isaac once in its own subprocess), the analytic-velocity stage, then the G2D and chain clips.
# Usage (repo root, through the GPU wrapper):
#   scripts/remote/clifford/run_job.sh <gpu> logs/tracking_final.log scripts/tracking/run_final_validation.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
echo "[final] pytest sim start $(date +%H:%M:%S)"
.envs/sonic/bin/python -m pytest tests/sim/test_tracking_sim.py -m sim -q -p no:cacheprovider > logs/tracking_pytest_sim.log 2>&1
rc=$?
echo "[final] pytest sim exit=${rc} $(date +%H:%M:%S)"
tail -3 logs/tracking_pytest_sim.log
scripts/tracking/run_remaining_stages.sh analytic   # not covered by a pytest test (velocity_source=analytic)
echo "[final] analytic exit=$? $(date +%H:%M:%S)"
export MUJOCO_GL=egl
.envs/sonic/bin/python scripts/tracking/make_clips.py runs/tracking/g2d/A/telemetry.npz \
  internal/results/phase2_M2D_completed.mp4 "M2D: stand > kick > press (no reset)" > logs/tracking_clip_g2d.log 2>&1
echo "[final] clip g2d exit=$? $(date +%H:%M:%S)"
.envs/sonic/bin/python scripts/tracking/make_clips.py runs/tracking/chain_squat_kick.npz \
  internal/results/phase2_M2D_chain_completed.mp4 "M2D: stand > squat > kick (no reset)" > logs/tracking_clip_chain.log 2>&1
echo "[final] clip chain exit=$? $(date +%H:%M:%S)"
exit ${rc}
