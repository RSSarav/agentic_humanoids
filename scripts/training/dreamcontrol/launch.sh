#!/usr/bin/env bash
#
# Starts ONE detached DreamControl job (training by default) on ONE idle GPU.
#
# Usage (on the training host):
#   DC_TRAIN_ROOT=/abs/dir scripts/training/dreamcontrol/launch.sh <run> <gpu> <task> [args...]
#   DC_TRAIN_ROOT=/abs/dir DC_SCRIPT=ah_eval.py scripts/training/dreamcontrol/launch.sh ...
#
#   run    name of the job: logs go to DC_TRAIN_ROOT/logs/<run>.{log,pid,meta}
#   gpu    GPU index as nvidia-smi shows it; must be idle and not reserved
#   task   gym task id, e.g. Isaac-Motion-Tracking-AH-Cube-Top-Pick-UB-Real-v0
#   args   passed on to the script (e.g. --max_iterations 20 --num_envs 64)
#
# Environment:
#   DC_SCRIPT         script under Training/scripts/reinforcement_learning/rsl_rl/ (default
#                     train.py, DreamControl's own; its default is 5000 iterations)
#   DC_RESERVED_GPUS  space-separated GPU indices never to use (default: none)
#   DC_MAX_JOBS       most jobs of ours that may run at once (default 4)
#   DC_ISOLATE        bwrap (default when bwrap is installed) | none
#   DC_CPUS_PER_JOB   CPU cores the job is confined to (default 8; 0 = no limit)
#
# The job runs `python <script> --task <task> --headless <args>` from DreamControl/Training
# under nohup + setsid. The log ends with "[dc-train] EXIT_CODE=<n>".
#
# CPU limit: the reference-trajectory loader (jax and torch on the CPU) starts one thread per
# core; four jobs loading at once drove a 104-core host to a load of 150 and slowed loading
# from seconds to minutes. Each job is therefore confined with taskset to DC_CPUS_PER_JOB
# cores, chosen from the GPU index so that jobs on different GPUs do not share cores.
#
# GPU pinning: CUDA_VISIBLE_DEVICES alone is not enough for Isaac Sim. Kit also opens a small
# graphics context on the first GPU of the machine (measured: 6 MiB on GPU 0 for a job pinned
# to GPU 2). With DC_ISOLATE=bwrap the job runs in a mount namespace whose /dev holds only
# this GPU's device node, so no other GPU can be touched (same technique as
# scripts/remote/clifford/run_job.sh). The README's `--device cuda:1` is not needed either way.
#
# Example:
#   launch.sh cube 4 Isaac-Motion-Tracking-AH-Cube-Top-Pick-UB-Real-v0
#   -> "[dc-train] started cube pid=12345 gpu=4 log=<DC_TRAIN_ROOT>/logs/cube.log"
#
# Exit codes: 0 started, 2 usage, 3 GPU refused or too many jobs.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/training/dreamcontrol/env.sh
source "${SCRIPT_DIR}/env.sh"

running_jobs() {
  local pid_file count=0
  for pid_file in "${DC_LOGS}"/*.pid; do
    [[ -f "${pid_file}" ]] || continue
    if kill -0 -- "-$(cat "${pid_file}")" 2>/dev/null; then
      count=$((count + 1))
    fi
  done
  echo "${count}"
}

#######################################
# Prints the /dev/nvidia<N> minor number of a GPU index. nvidia-smi indices follow PCI bus
# order; the device minor can differ, so it is read from /proc/driver/nvidia.
#######################################
gpu_minor() {
  local bus info minor=""
  bus="$(nvidia-smi -i "$1" --query-gpu=pci.bus_id --format=csv,noheader | tr -d '[:space:]')"
  bus="${bus,,}"
  info="/proc/driver/nvidia/gpus/${bus:4}/information" # 00000000:53:00.0 -> 0000:53:00.0
  if [[ -r "${info}" ]]; then
    minor="$(awk -F: '/Device Minor/ {gsub(/[ \t]/, "", $2); print $2}' "${info}")"
  fi
  echo "${minor:-$1}"
}

main() {
  if [[ $# -lt 3 ]]; then
    sed -n '3,/^$/p' "$0" >&2
    exit 2
  fi
  local run="$1" gpu="$2" task="$3"
  shift 3
  local script="${DC_SCRIPT:-train.py}"
  local log="${DC_LOGS}/${run}.log"

  if [[ -e "${log}" ]]; then
    dc_log "REFUSING: ${log} exists; pick another run name"
    exit 2
  fi
  if [[ " ${DC_RESERVED_GPUS:-} " == *" ${gpu} "* ]]; then
    dc_log "REFUSING: GPU ${gpu} is reserved (DC_RESERVED_GPUS='${DC_RESERVED_GPUS}')"
    exit 3
  fi
  if (($(running_jobs) >= ${DC_MAX_JOBS:-4})); then
    dc_log "REFUSING: ${DC_MAX_JOBS:-4} of our jobs are already running"
    exit 3
  fi
  dc_gpu_is_idle "${gpu}" || exit 3

  local isolate="${DC_ISOLATE:-$(command -v bwrap >/dev/null && echo bwrap || echo none)}"
  local -a cmd=()
  if [[ "${isolate}" == "bwrap" ]]; then
    local minor node
    minor="$(gpu_minor "${gpu}")"
    cmd=(bwrap --bind / / --dev /dev --dev-bind /dev/shm /dev/shm)
    for node in nvidiactl "nvidia${minor}" nvidia-uvm nvidia-uvm-tools nvidia-modeset; do
      [[ -e "/dev/${node}" ]] && cmd+=(--dev-bind "/dev/${node}" "/dev/${node}")
    done
    unset CUDA_VISIBLE_DEVICES # the one visible GPU is ordinal 0
  else
    export CUDA_VISIBLE_DEVICES="${gpu}"
  fi
  local cpus="${DC_CPUS_PER_JOB:-8}" cores="all"
  if ((cpus > 0)) && command -v taskset >/dev/null; then
    local first=$(((gpu * cpus) % $(nproc --all)))
    cores="${first}-$((first + cpus - 1))"
    if ((first + cpus > $(nproc --all))); then
      cores="0-$((cpus - 1))"
    fi
    cmd=(taskset -c "${cores}" "${cmd[@]}")
    export OMP_NUM_THREADS="${cpus}" MKL_NUM_THREADS="${cpus}" OPENBLAS_NUM_THREADS="${cpus}"
  fi
  cmd+=("${DC_VENV}/bin/python" "scripts/reinforcement_learning/rsl_rl/${script}"
    --task "${task}" --headless "$@")
  {
    echo "run=${run}"
    echo "gpu=${gpu}"
    echo "task=${task}"
    echo "script=${script}"
    echo "isolate=${isolate}"
    echo "cores=${cores}"
    echo "started=$(date +'%Y-%m-%dT%H:%M:%S%z')"
    echo "started_epoch=$(date +%s)"
    echo "cmd=${cmd[*]}"
  } >"${DC_LOGS}/${run}.meta"

  cd "${DC_SRC}/Training"
  # shellcheck disable=SC2016  # expands in the child shell
  nohup setsid bash -c '
    "$@"
    rc=$?
    echo "[dc-train] EXIT_CODE=${rc} $(date +"%Y-%m-%dT%H:%M:%S%z")"
    exit "${rc}"
  ' _ "${cmd[@]}" >"${log}" 2>&1 </dev/null &
  local pid=$!
  echo "${pid}" >"${DC_LOGS}/${run}.pid"
  echo "[dc-train] started ${run} pid=${pid} gpu=${gpu} log=${log}"
}

main "$@"
