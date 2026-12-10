#!/usr/bin/env bash
#
# Shared constants and helpers for the environment install scripts.
#
# Source this file; do not execute it directly.

AH_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
readonly AH_ROOT
readonly ENVS_DIR="${AH_ROOT}/.envs"
readonly LOGS_DIR="${AH_ROOT}/logs"
readonly DREAMCONTROL_DIR="${AH_ROOT}/submodules/DreamControl"
readonly SONIC_DIR="${AH_ROOT}/submodules/GR00T-WholeBodyControl"
readonly CONSTRAINTS_DIR="${AH_ROOT}/scripts/env/constraints"
# ah_job_tmpdir (the job TMPDIR, short enough for multiprocessing's AF_UNIX sockets).
# shellcheck source=scripts/env/tmpdir.sh
source "$(dirname "${BASH_SOURCE[0]}")/tmpdir.sh"

# uv: $UV if set, else the one on PATH, else the default uv installer location.
readonly UV="${UV:-$(command -v uv 2>/dev/null || echo "${HOME}/.local/bin/uv")}"
readonly NVIDIA_INDEX="https://pypi.nvidia.com"
readonly TORCH_CU121_INDEX="https://download.pytorch.org/whl/cu121"
readonly TORCH_CU126_INDEX="https://download.pytorch.org/whl/cu126"
# Optional CUDA build of torch for `sonic` and `trajgen`, e.g. AH_TORCH_CUDA=cu128 for Blackwell GPUs
# (RTX 50xx, sm_120), which the cu126 builds have no kernels for. Empty keeps each installer's default.
readonly AH_TORCH_CUDA="${AH_TORCH_CUDA:-}"
if [[ -n "${AH_TORCH_CUDA}" && ! "${AH_TORCH_CUDA}" =~ ^cu[0-9]+$ ]]; then
  echo "AH_TORCH_CUDA must look like cu128 (got '${AH_TORCH_CUDA}')" >&2
  exit 1
fi

#######################################
# Prints a timestamped message to stderr.
# Arguments:
#   Message to print.
#######################################
log() {
  echo "[$(date +'%Y-%m-%dT%H:%M:%S%z')] $*" >&2
}

#######################################
# Creates a uv virtual environment if it does not already exist.
# Arguments:
#   Environment name (directory under ENVS_DIR).
#   Python version, e.g. 3.10.
#   Optional extra flags for `uv venv` (e.g. --seed).
#######################################
make_venv() {
  local name="$1"
  local python_version="$2"
  shift 2
  if [[ -x "${ENVS_DIR}/${name}/bin/python" ]]; then
    log "Reusing existing venv ${ENVS_DIR}/${name}"
    return 0
  fi
  log "Creating venv ${name} (Python ${python_version})"
  "${UV}" venv "${ENVS_DIR}/${name}" --python "${python_version}" \
    --prompt "${name}" "$@"
}
