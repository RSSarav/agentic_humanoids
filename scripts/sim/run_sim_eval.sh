#!/usr/bin/env bash
# Run pretrained SONIC (unmodified submodule) headless in Isaac Lab with the button-wall scene and
# telemetry recorder (src/agentic_humanoids/sim/sonic_runner.py). Same flags/GPU pinning/lock handling
# as scripts/sonic/run_sonic_eval.sh.
#
# Usage: scripts/sim/run_sim_eval.sh RUN_CFG_JSON MOTION_PKL OUT_DIR NUM_ENVS [EXTRA HYDRA OVERRIDES...]
#   RUN_CFG_JSON  sonic_runner config (mode clips|probe, out_dir, targets, scene, probe)
#   MOTION_PKL    SONIC motion-lib PKL (absolute); env i runs the i-th motion
#   OUT_DIR       eval metrics / logs dir;  NUM_ENVS = number of motions
# Env: SONIC_GPU = the only visible GPU (set by scripts/remote/clifford/run_job.sh; fallback 8).
# Run configs may use repo-relative paths; mode "scene" = task scenes (src/agentic_humanoids/sim/scene_runner.py).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../env/common.sh"
readonly PYTHON="${ENVS_DIR}/sonic/bin/python"
# Legitimate absolute path: hard-coded by upstream SONIC/Isaac Lab (eval_agent_trl.py); kept mode 0666 for other users.
readonly LOCK="/tmp/isaaclab_app_launcher.lock"
cfg="$(realpath "$1")"; motion="$(realpath "$2")"; out="$(realpath -m "$3")"; n="$4"; shift 4
mkdir -p "${out}" "${AH_ROOT}/.tmp"
touch "${LOCK}" 2>/dev/null || true
trap 'chmod 666 "${LOCK}" 2>/dev/null || true' EXIT
# GPU: $SONIC_GPU, else $AH_GPU, else the caller's CUDA_VISIBLE_DEVICES, else 0 (pass a single index).
export CUDA_VISIBLE_DEVICES="${SONIC_GPU:-${AH_GPU:-${CUDA_VISIBLE_DEVICES:-0}}}" CUDA_DEVICE_ORDER=PCI_BUS_ID OMNI_KIT_ACCEPT_EULA=YES
TMPDIR="$(ah_job_tmpdir "${AH_ROOT}")"  # <repo>/.tmp, symlinks resolved (scripts/env/tmpdir.sh)
export WANDB_MODE=disabled TMPDIR AH_SIM_RUN_CFG="${cfg}" MUJOCO_GL=egl
export PYTHONPATH="${AH_ROOT}/src:${PYTHONPATH:-}"
cd "${SONIC_DIR}"
"${PYTHON}" -m agentic_humanoids.sim.sonic_runner \
  +checkpoint=sonic_release/last.pt +headless=True ++eval_callbacks=im_eval ++run_eval_loop=False \
  "++num_envs=${n}" \
  ++manager_env.observations.policy.enable_corruption=False \
  ++manager_env.observations.tokenizer.enable_corruption=False \
  "+manager_env/terminations=tracking/eval" \
  "++manager_env.commands.motion.motion_lib_cfg.motion_file=${motion}" \
  "++manager_env.commands.motion.motion_lib_cfg.smpl_motion_file=dummy" "++use_encoder=g1" \
  "++eval_output_dir=${out}" "hydra.run.dir=${out}/hydra" \
  "$@" > "${out}/eval.log" 2>&1
