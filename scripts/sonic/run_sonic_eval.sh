#!/usr/bin/env bash
#
# Runs the pretrained SONIC controller headless in Isaac Lab (Isaac Sim 5.1)
# and reports motion-tracking metrics for a motion_lib directory.
#
# Usage:
#   scripts/sonic/run_sonic_eval.sh MOTION_DIR OUTPUT_DIR [NUM_ENVS] [EXTRA...]
#
#   MOTION_DIR  motion_lib directory (relative to the SONIC repo root or
#               absolute), e.g. sample_data/robot_filtered.
#   OUTPUT_DIR  where metrics, Hydra logs and the console log are written.
#   NUM_ENVS    parallel envs; use the number of motions (default 2).
#   EXTRA       further Hydra overrides, passed through verbatim.
#
# Environment:
#   SONIC_GPU   physical GPU index to run on (default 8, the free GPU on this
#               shared host). It is the ONLY GPU made visible to the process.
#
# Rendering is not available on this host (Isaac Sim's RTX renderer segfaults
# on driver 595.91), so this runs physics-only; see
# internal/03_sonic_isaacsim_deployment.md.

set -euo pipefail

# shellcheck source=scripts/env/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/../env/common.sh"

readonly PYTHON="${ENVS_DIR}/sonic/bin/python"
# eval_agent_trl.py hardcodes this lock path, and filelock re-chmods it to 0644
# on every acquire. Restore 0666 on exit so the file we own never blocks other
# users' Isaac Lab runs.
readonly APP_LAUNCHER_LOCK="/tmp/isaaclab_app_launcher.lock"

main() {
  if [[ $# -lt 2 ]]; then
    sed -n '3,21p' "$0" >&2
    exit 2
  fi
  local motion_dir="$1"
  local output_dir
  output_dir="$(realpath -m "$2")"
  local num_envs="${3:-2}"
  shift $(( $# >= 3 ? 3 : 2 ))

  mkdir -p "${output_dir}" "${AH_ROOT}/.tmp"
  touch "${APP_LAUNCHER_LOCK}" 2>/dev/null || true
  trap 'chmod 666 "${APP_LAUNCHER_LOCK}" 2>/dev/null || true' EXIT

  # One visible GPU only: with >1 visible, Kit opens a CUDA context on each
  # (and with >8, hits cudaErrorTooManyPeers).
  # GPU: $SONIC_GPU, else $AH_GPU, else the caller's CUDA_VISIBLE_DEVICES, else 0 (pass a single index).
  export CUDA_VISIBLE_DEVICES="${SONIC_GPU:-${AH_GPU:-${CUDA_VISIBLE_DEVICES:-0}}}"
  export CUDA_DEVICE_ORDER=PCI_BUS_ID
  export OMNI_KIT_ACCEPT_EULA=YES
  export WANDB_MODE=disabled
  # URDF->USD cache, kept out of shared /tmp: <repo>/.tmp, symlinks resolved (scripts/env/tmpdir.sh).
  TMPDIR="$(ah_job_tmpdir "${AH_ROOT}")"
  export TMPDIR

  log "SONIC eval: motions=${motion_dir} envs=${num_envs} out=${output_dir}"
  cd "${SONIC_DIR}"  # eval_agent_trl.py requires the repo root as cwd.
  "${PYTHON}" gear_sonic/eval_agent_trl.py \
    +checkpoint=sonic_release/last.pt \
    +headless=True \
    ++eval_callbacks=im_eval \
    ++run_eval_loop=False \
    "++num_envs=${num_envs}" \
    ++manager_env.observations.policy.enable_corruption=False \
    ++manager_env.observations.tokenizer.enable_corruption=False \
    "+manager_env/terminations=tracking/eval" \
    "++manager_env.commands.motion.motion_lib_cfg.motion_file=${motion_dir}" \
    "++eval_output_dir=${output_dir}" \
    "hydra.run.dir=${output_dir}/hydra" \
    "$@" 2>&1 | tee "${output_dir}/eval.log"
}

main "$@"
