#!/usr/bin/env bash
#
# Smoke-tests DreamControl's default G1 tasks in Isaac Sim 4.5 (one process per
# task) and writes a per-task log plus a summary.
#
# Usage:
#   scripts/dreamcontrol/smoke_test_tasks.sh OUTPUT_DIR [TRAJ_ROOT]
#
#   OUTPUT_DIR  where logs and summary.txt are written.
#   TRAJ_ROOT   optional TrajGen/sample directory whose <Task>_sim2 folders
#               replace the shipped trajectories (e.g. a regenerated run).
#
# Environment:
#   DC_GPU      physical GPU index (default 8). It is the only visible GPU.
#   NUM_ENVS    envs per task (default 8).

set -euo pipefail

# shellcheck source=scripts/env/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/../env/common.sh"

readonly PYTHON="${ENVS_DIR}/dreamcontrol/bin/python"
readonly SMOKE_PY="${AH_ROOT}/scripts/dreamcontrol/smoke_test_task.py"
# Gym task id -> TrajGen sample folder prefix.
readonly -A TASKS=(
  [Isaac-Motion-Tracking-Pick-v0]=Pick
  [Isaac-Motion-Tracking-Button-Press-v0]=Button_Press
  [Isaac-Motion-Tracking-Kick-v0]=Kick
  [Isaac-Motion-Tracking-Sit-v0]=Sit
)

main() {
  if [[ $# -lt 1 ]]; then
    sed -n '3,15p' "$0" >&2
    exit 2
  fi
  local out_dir
  out_dir="$(realpath -m "$1")"
  local traj_root="${2:-}"
  if [[ -n "${traj_root}" ]]; then
    traj_root="$(realpath -e "${traj_root}")"
  fi
  mkdir -p "${out_dir}"

  # Physics-only: with one visible GPU Kit creates no Vulkan device (the RTX
  # renderer segfaults on this host's driver anyway); PhysX runs on CUDA.
  export CUDA_VISIBLE_DEVICES="${DC_GPU:-${AH_GPU:-${CUDA_VISIBLE_DEVICES:-0}}}"  # one GPU index
  export CUDA_DEVICE_ORDER=PCI_BUS_ID
  export OMNI_KIT_ACCEPT_EULA=YES
  export JAX_PLATFORMS=cpu  # Trajectory pickles hold jax arrays.

  cd "${DREAMCONTROL_DIR}/Training"
  local summary="${out_dir}/summary.txt"
  : > "${summary}"
  local failures=0
  local task
  for task in Isaac-Motion-Tracking-Pick-v0 Isaac-Motion-Tracking-Button-Press-v0 \
      Isaac-Motion-Tracking-Kick-v0 Isaac-Motion-Tracking-Sit-v0; do
    local log_file="${out_dir}/${task}.log"
    local extra=()
    if [[ -n "${traj_root}" ]]; then
      extra=(--ref-motions-path "${traj_root}/${TASKS[${task}]}_sim2")
    fi
    log "Smoke-testing ${task}"
    local rc=0
    timeout 1200 "${PYTHON}" "${SMOKE_PY}" --task "${task}" \
      --num_envs "${NUM_ENVS:-8}" --headless --device cuda:0 "${extra[@]}" \
      > "${log_file}" 2>&1 || rc=$?
    if grep -q "TASK_SMOKE_OK" "${log_file}"; then
      grep "TASK_SMOKE_OK" "${log_file}" | tee -a "${summary}"
    else
      failures=$((failures + 1))
      echo "TASK_SMOKE_FAIL task=${task} rc=${rc} log=${log_file}" | tee -a "${summary}"
    fi
  done
  log "Done: ${failures} failure(s). Summary: ${summary}"
  return "${failures}"
}

main "$@"
