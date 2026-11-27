#!/usr/bin/env bash
#
# Same as scripts/sonic/run_sonic_eval.sh (same flags, GPU pinning, lock-file handling), but launches SONIC's
# eval_agent_trl.py through scripts/sonic/sonic_eval_record.py so per-step joint and body trajectories are written to
# OUTPUT_DIR/traj.npz next to metrics_eval.json. Nothing under submodules/ is modified.
#
# Usage:
#   scripts/sonic/run_sonic_eval_record.sh MOTION_PKL OUTPUT_DIR NUM_ENVS [EXTRA HYDRA OVERRIDES...]
#
#   MOTION_PKL  SONIC motion-library pickle (absolute path, or relative to the SONIC repo root).
#   OUTPUT_DIR  metrics, traj.npz, Hydra logs and the console log (eval.log).
#   NUM_ENVS    parallel envs; use the number of motions.
#
# Environment: SONIC_GPU (else AH_GPU, else the caller's CUDA_VISIBLE_DEVICES, else 0) is the ONLY visible GPU.
# Usually launched through scripts/remote/clifford/run_job.sh, which checks the GPU is idle and sets CUDA_VISIBLE_DEVICES.

set -euo pipefail

# shellcheck source=scripts/env/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/../env/common.sh"

readonly PYTHON="${ENVS_DIR}/sonic/bin/python"
readonly HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# eval_agent_trl.py hardcodes this lock path; restore 0666 on exit so it never blocks other users' Isaac Lab runs.
readonly APP_LAUNCHER_LOCK="/tmp/isaaclab_app_launcher.lock"

main() {
  if [[ $# -lt 3 ]]; then
    sed -n '3,16p' "$0" >&2
    exit 2
  fi
  local motion="$1"
  local output_dir
  output_dir="$(realpath -m "$2")"
  local num_envs="$3"
  shift 3

  mkdir -p "${output_dir}" "${AH_ROOT}/.tmp"
  touch "${APP_LAUNCHER_LOCK}" 2>/dev/null || true
  trap 'chmod 666 "${APP_LAUNCHER_LOCK}" 2>/dev/null || true' EXIT

  export CUDA_VISIBLE_DEVICES="${SONIC_GPU:-${AH_GPU:-${CUDA_VISIBLE_DEVICES:-0}}}"
  export CUDA_DEVICE_ORDER=PCI_BUS_ID OMNI_KIT_ACCEPT_EULA=YES WANDB_MODE=disabled
  TMPDIR="$(ah_job_tmpdir "${AH_ROOT}")"
  export TMPDIR
  export AH_ROOT
  export SONIC_EVAL_RECORD="${output_dir}/traj.npz"

  log "SONIC eval (recording): motions=${motion} envs=${num_envs} out=${output_dir}"
  "${PYTHON}" "${HERE}/sonic_eval_record.py" \
    +checkpoint=sonic_release/last.pt \
    +headless=True \
    ++eval_callbacks=im_eval \
    ++run_eval_loop=False \
    "++num_envs=${num_envs}" \
    ++manager_env.observations.policy.enable_corruption=False \
    ++manager_env.observations.tokenizer.enable_corruption=False \
    "+manager_env/terminations=tracking/eval" \
    "++manager_env.commands.motion.motion_lib_cfg.motion_file=${motion}" \
    "++eval_output_dir=${output_dir}" \
    "hydra.run.dir=${output_dir}/hydra" \
    "$@" > "${output_dir}/eval.log" 2>&1
}

main "$@"
