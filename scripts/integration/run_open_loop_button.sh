#!/usr/bin/env bash
# Issue 060.1 (provisional): open-loop DreamControl -> pretrained SONIC -> button wall, success measured.
#
# Usage: scripts/integration/run_open_loop_button.sh [RUN_ID] [CLIP_IDS...]
#   RUN_ID   default open_loop_v1; outputs under runs/sim/<RUN_ID>/ (telemetry per clip) and summary.md
#   CLIP_IDS default "0 10 11 12 7 15" (Button_Press_sim2 clip numbers)
# Steps: (1) trajgen env: DC pkl -> SONIC motion-lib (+0.035 m) + per-clip button target via FK
#        (2) sonic env: SONIC eval with the button wall at each clip's own target + telemetry
#        (3) numpy: detector replay + metrics table.   No hardware, headless; GPU from SONIC_GPU or AH_GPU (default 0).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
RUN="${1:-open_loop_v1}"; shift || true
IDS=("${@:-0 10 11 12 7 15}"); read -ra IDS <<< "${IDS[*]}"
CLIPS="runs/sim/clips_${RUN}"
JAX_PLATFORMS=cpu .envs/trajgen/bin/python -I scripts/sim/prepare_open_loop_clips.py --out "${CLIPS}" --ids "${IDS[@]}"
cat > "runs/sim/${RUN}_cfg.json" <<EOF
{"mode":"clips","out_dir":"$PWD/runs/sim/${RUN}","targets":"$PWD/${CLIPS}/targets.json","scene":{}}
EOF
scripts/sim/run_sim_eval.sh "runs/sim/${RUN}_cfg.json" "${CLIPS}/motions.pkl" "runs/sim/${RUN}/eval" "${#IDS[@]}"
.envs/sonic/bin/python -I scripts/sim/summarize_open_loop.py "runs/sim/${RUN}" "${CLIPS}/targets.json"
