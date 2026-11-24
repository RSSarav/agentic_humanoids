#!/usr/bin/env bash
# Re-render the two press clips of demo v1 at 640x480 per panel from EXISTING telemetry (kinematic MuJoCo EGL replay of
# the recorded Isaac Lab states; no new robot simulation). Launch on ONE idle GPU:
#
#   scripts/remote/clifford/run_job.sh 2 logs/demo/rerender_v1.log scripts/demo/rerender_v1.sh
#
# Output (gitignored run dir): runs/demo/v1/rerender/{m2e_open_vs_closed,m3d_nl_press}.mp4
# The log prints one JSON line per clip ({"out": ..., "frames": [...], "fps": ..., "bytes": ...}) and RERENDER_EXIT=<code>.
# scripts/demo/build_demo.py uses these files when they exist and falls back to the internal/results clips otherwise.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MUJOCO_GL=egl
PY=.envs/sonic/bin/python
OUT=runs/demo/v1/rerender
mkdir -p "$OUT"
rc=0
# M2E: same target (bp_10) and seed (0), open loop C1 vs closed loop C3 (walk-up grid of phase2_M2E_completed.md).
$PY scripts/orchestrator/render_press_clip.py --around 9 3 --size 640 480 \
    --runs runs/integration/closed_loop_button/walkup_v4/open_bp_10_s0:"open loop (C1)" \
           runs/integration/closed_loop_button/walkup_v4/closed_bp_10_s0:"closed loop (C3)" \
    --out "$OUT/m2e_open_vs_closed.mp4" || rc=1
# M3D: natural-language press, stream-1 re-run with the API default C3+S2 (9/10), seed 9 (button z 1.20 m).
$PY scripts/orchestrator/render_press_clip.py --around 12 3 --size 640 480 \
    --runs runs/orchestrator/m3d/nl_button_s1b/seed9/step0_press_button:"Press the elevator button" \
    --out "$OUT/m3d_nl_press.mp4" || rc=1
echo "RERENDER_EXIT=$rc"
exit $rc
