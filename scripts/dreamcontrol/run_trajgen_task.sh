#!/usr/bin/env bash
#
# Runs the DreamControl reference-trajectory pipeline for one task inside a
# staged TrajGen working copy (see stage_trajgen_workspace.sh).
#
# Usage:
#   scripts/dreamcontrol/run_trajgen_task.sh RUN_DIR TASK
#
#   RUN_DIR  staged run directory, e.g. runs/trajgen/baseline.
#   TASK     one of: Pick Button_Press Kick Sit.
#
# Environment:
#   TRAJGEN_GPU  physical GPU index (default 8). It is the only visible GPU.
#
# Stages (mirrors upstream TrajGen/collect_<TASK>.sh, with its bugs fixed):
#   1. OmniControl guided diffusion -> sample/<TASK>_sim/results.npy
#      (human SMPL-joint motions). Skipped for Sit: upstream has no Sit
#      generator, so Sit retargets the shipped Sit_sim/results.npy.
#   2. PyRoki retargeting to the 27-DoF G1 -> sample/<TASK>_sim1/<i>.pkl
#   3. Refinement (smoothing / contact fixes) -> sample/<TASK>_sim2/<i>_n.pkl
#
# Fixes relative to collect_<TASK>.sh: no `conda activate` (silently fails in
# non-interactive shells), Button_Press uses the correctly-cased folder (the
# upstream script writes to sample/button_press_sim, which nothing reads),
# `set -e` stops on the first failing stage, and only the working copy is
# modified.

set -euo pipefail

# shellcheck source=scripts/env/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/../env/common.sh"

readonly PYTHON="${ENVS_DIR}/trajgen/bin/python"
readonly LAUNCHER="${AH_ROOT}/scripts/dreamcontrol/omnicontrol_launcher.py"
readonly CHECKPOINT="./save/omnicontrol_ckpt/model_humanml3d.pt"

#######################################
# Maps a task folder name to sample.generate's --task value.
# Arguments:
#   Task folder name.
# Outputs:
#   Writes the generator task name to stdout (empty if none).
#######################################
generator_task() {
  case "$1" in
    Pick) echo "pick" ;;
    Button_Press) echo "button_press" ;;
    Kick) echo "kick" ;;
    Sit) echo "" ;;
    *) log "ERROR: unknown task '$1'"; exit 2 ;;
  esac
}

#######################################
# Runs a command and logs its wall time to stderr.
# Arguments:
#   Stage name, then the command.
#######################################
run_stage() {
  local name="$1"
  shift
  log "Stage ${name}: $*"
  local start="${SECONDS}"
  "$@"
  log "Stage ${name} finished in $((SECONDS - start)) s"
}

main() {
  if [[ $# -ne 2 ]]; then
    sed -n '3,13p' "$0" >&2
    exit 2
  fi
  local run_dir
  run_dir="$(realpath "$1")"
  local task="$2"
  local trajgen="${run_dir}/TrajGen"
  local gen_task
  gen_task="$(generator_task "${task}")"

  [[ -d "${trajgen}/sample/${task}_sim" ]] || {
    log "ERROR: ${trajgen} is not a staged TrajGen working copy."
    exit 1
  }

  export CUDA_VISIBLE_DEVICES="${TRAJGEN_GPU:-${AH_GPU:-${CUDA_VISIBLE_DEVICES:-0}}}"  # one GPU index
  export CUDA_DEVICE_ORDER=PCI_BUS_ID
  export XLA_PYTHON_CLIENT_PREALLOCATE=false  # JAX would grab 75% of the GPU.
  export PYTHONPATH="${trajgen}${PYTHONPATH:+:${PYTHONPATH}}"

  cd "${trajgen}"
  if [[ -n "${gen_task}" ]]; then
    run_stage generate "${PYTHON}" "${LAUNCHER}" \
      --model_path "${CHECKPOINT}" --num_repetitions 1 --task "${gen_task}" \
      --output_dir "sample/${task}_sim" --batch_size 128 --device 0
  fi

  # Clear previous outputs (working copy only) so counts reflect this run.
  find "sample/${task}_sim1" "sample/${task}_sim2" -maxdepth 1 -name '*.pkl' \
    -delete

  (cd "sample/${task}_sim" && run_stage retarget "${PYTHON}" retarget.py)
  (cd "sample/${task}_sim1" && run_stage refine "${PYTHON}" refine_motions.py)

  local n_sim1 n_sim2
  n_sim1="$(find "sample/${task}_sim1" -maxdepth 1 -name '*.pkl' | wc -l)"
  n_sim2="$(find "sample/${task}_sim2" -maxdepth 1 -name '*_n.pkl' | wc -l)"
  log "TRAJGEN_DONE task=${task} retargeted=${n_sim1} refined=${n_sim2}" \
    "out=${trajgen}/sample/${task}_sim2"
}

main "$@"
