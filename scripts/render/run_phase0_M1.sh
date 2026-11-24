#!/usr/bin/env bash
# Re-run the phase0/M1 demo clip (render module): DreamControl Button_Press vs pretrained-SONIC tracking.
# Usage: bash scripts/render/run_phase0_M1.sh [dc_pkl_index=0]
set -euo pipefail
cd "$(dirname "$0")/../.."
I=${1:-0}
mkdir -p runs/render logs internal/results
JAX_PLATFORMS=cpu .envs/trajgen/bin/python -I scripts/render/export_dc_motion.py \
  runs/trajgen/baseline/TrajGen/sample/Button_Press_sim2/${I}_n.pkl runs/render/dc_button${I}.npz > logs/render_export.log 2>&1
JAX_PLATFORMS=cpu .envs/trajgen/bin/python -I scripts/render/export_dc_motion.py \
  submodules/DreamControl/TrajGen/sample/Button_Press_sim2/${I}_n.pkl runs/render/dc_button${I}_sample.npz >> logs/render_export.log 2>&1
CUDA_VISIBLE_DEVICES=8 CUDA_DEVICE_ORDER=PCI_BUS_ID MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 \
  .envs/sonic/bin/python scripts/render/make_phase0_M1.py runs/render/dc_button${I}.npz runs/render/dc_button${I}_sample.npz \
  runs/compat_investigation/experiment/run4_raw_fixheight/traj.npz dc_Button_Press_${I}_n \
  internal/results/phase0_M1_completed.mp4 runs/render/phase0_M1_numbers.json > logs/render_phase0_M1.log 2>&1
tail -25 logs/render_phase0_M1.log
