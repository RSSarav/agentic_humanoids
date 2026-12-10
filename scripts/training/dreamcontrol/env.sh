#!/usr/bin/env bash
#
# Paths and environment of the DreamControl training stack. Source it; do not run it.
#
# Everything lives under ONE directory, DC_TRAIN_ROOT (required, absolute), so the stack never
# writes outside it: the virtualenv, the DreamControl working copy, every cache, HOME and TMPDIR.
#
#   DC_TRAIN_ROOT/venv            Python 3.10 virtualenv (Isaac Sim 4.5.0, Isaac Lab fork, rsl_rl)
#   DC_TRAIN_ROOT/DreamControl    working COPY of DreamControl (our task overlay is synced into it)
#   DC_TRAIN_ROOT/repo            copy of this repository's training files (sync.sh)
#   DC_TRAIN_ROOT/logs            <run>.log, <run>.pid, <run>.meta of detached jobs
#   DC_TRAIN_ROOT/{cache,home,tmp,python}   caches, Kit's HOME, TMPDIR, uv-managed interpreters
#
# Example:
#   export DC_TRAIN_ROOT=/data/me/dc-train
#   source scripts/training/dreamcontrol/env.sh
#   echo "${DC_VENV}"          # -> /data/me/dc-train/venv

if [[ -z "${DC_TRAIN_ROOT:-}" || "${DC_TRAIN_ROOT}" != /* ]]; then
  echo "env.sh: set DC_TRAIN_ROOT to an absolute directory (the training stack's root)" >&2
  return 2 2>/dev/null || exit 2
fi

export DC_VENV="${DC_TRAIN_ROOT}/venv"
export DC_SRC="${DC_TRAIN_ROOT}/DreamControl"
export DC_LOGS="${DC_TRAIN_ROOT}/logs"
export DC_REPO="${DC_TRAIN_ROOT}/repo"

# Caches: nothing may land in the account's real home (it is shared).
export XDG_CACHE_HOME="${DC_TRAIN_ROOT}/cache/xdg"
export XDG_DATA_HOME="${DC_TRAIN_ROOT}/cache/xdg-data"
export XDG_CONFIG_HOME="${DC_TRAIN_ROOT}/cache/xdg-config"
export UV_CACHE_DIR="${DC_TRAIN_ROOT}/cache/uv"
export PIP_CACHE_DIR="${DC_TRAIN_ROOT}/cache/pip"
export HF_HOME="${DC_TRAIN_ROOT}/cache/hf"
export UV_PYTHON_INSTALL_DIR="${DC_TRAIN_ROOT}/python"
export UV_PYTHON_PREFERENCE=only-managed # managed interpreters ship the C headers
export TMPDIR="${DC_TRAIN_ROOT}/tmp"
# Kit (Isaac Sim) derives its cache, data, log and documents folders from HOME; the NVIDIA
# driver's shader cache follows HOME as well.
export HOME="${DC_TRAIN_ROOT}/home"
mkdir -p "${DC_LOGS}" "${XDG_CACHE_HOME}" "${XDG_DATA_HOME}" "${XDG_CONFIG_HOME}" \
  "${UV_CACHE_DIR}" "${PIP_CACHE_DIR}" "${HF_HOME}" "${UV_PYTHON_INSTALL_DIR}" "${TMPDIR}" "${HOME}"

export OMNI_KIT_ACCEPT_EULA=YES
export WANDB_MODE=disabled
export JAX_PLATFORMS=cpu           # the reference-trajectory pickles hold jax arrays
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TERM="${TERM:-xterm}"
if [[ "${TERM}" == "dumb" ]]; then
  export TERM=xterm # isaaclab.sh runs `tabs 4` under `set -e`
fi

#######################################
# Prints a timestamped message to stderr.
#######################################
dc_log() {
  echo "[$(date +'%Y-%m-%dT%H:%M:%S%z')] $*" >&2
}

#######################################
# Succeeds if GPU <idx> is idle: no compute process, <= 100 MiB used, <= 5 % utilisation.
# Arguments: GPU index (as nvidia-smi shows it).
#######################################
dc_gpu_is_idle() {
  local gpu="$1" used util procs
  IFS=', ' read -r used util < <(nvidia-smi -i "${gpu}" \
    --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits) || return 1
  procs="$(nvidia-smi -i "${gpu}" --query-compute-apps=pid --format=csv,noheader | wc -l)"
  if ((procs > 0 || used > 100 || util > 5)); then
    dc_log "GPU ${gpu} is not idle: ${procs} compute process(es), ${used} MiB used, ${util} % util"
    return 1
  fi
}
