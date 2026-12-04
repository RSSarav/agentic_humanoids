#!/usr/bin/env bash
#
# One-time setup of SONIC's deployment stack on an Ubuntu machine with an NVIDIA GPU, up to a built binary and
# downloaded checkpoint. Safe to re-run: finished steps are skipped, so after a failure fix the cause and run
# it again. Needs internet, and sudo for upstream's install_deps.sh (apt packages, just, ONNX Runtime, CUDA).
#
#   scripts/deploy/setup_sonic.sh [--no-sim] [--tensorrt-tar <TensorRT-10.*.tar.gz>]
#
#   --no-sim          skip the MuJoCo simulator environment (robot only)
#   --tensorrt-tar F  NVIDIA's TensorRT TAR package to unpack to TensorRT_ROOT; without it the newest
#                     TensorRT-10.*.tar.gz in ~/Downloads or the current directory is used
#
# Environment (default): SONIC_DIR (submodules/GR00T-WholeBodyControl), TensorRT_ROOT (~/TensorRT),
# PYTHON (.envs/deploy/bin/python). Output is also written to logs/deploy_setup.log.
# To repeat upstream's install_deps.sh, delete .tmp/deploy_setup/deps_done.

set -euo pipefail

# shellcheck source=scripts/deploy/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

WITH_SIM=1
TRT_TAR=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-sim) WITH_SIM=0; shift ;;
    --tensorrt-tar) TRT_TAR="${2:?--tensorrt-tar needs a file}"; shift 2 ;;
    *) sed -n '3,16p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2; exit 2 ;;
  esac
done

STATE_DIR="${AH_ROOT}/.tmp/deploy_setup"
mkdir -p "${STATE_DIR}" "${AH_ROOT}/logs"
exec > >(tee -a "${AH_ROOT}/logs/deploy_setup.log") 2>&1

STEP="start"
step() { STEP="$*"; echo; echo "=== ${STEP}"; }
die() { echo "SETUP FAILED at \"${STEP}\": $*" >&2; exit 1; }
trap 'echo "SETUP FAILED at \"${STEP}\" (line ${LINENO}). Fix the cause above and run this script again; finished steps are skipped." >&2' ERR

step "1/9 machine"
[[ "$(uname -s)" == Linux ]] || die "this is $(uname -s); the deployment binary needs Linux with an NVIDIA GPU"
gpu="$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2> /dev/null | head -1 || true)"
[[ -n "${gpu}" ]] || die "nvidia-smi found no GPU. Install the NVIDIA driver (sudo ubuntu-drivers autoinstall, reboot) and re-run."
echo "GPU: ${gpu}"
missing=""
for tool in git curl; do command -v "${tool}" > /dev/null || missing+=" ${tool}"; done
if [[ -n "${missing}" ]]; then
  echo "installing${missing} (sudo)"
  sudo apt-get update && sudo apt-get install -y ${missing}
fi
curl -fsSI --max-time 15 https://github.com > /dev/null || die "no internet (github.com unreachable); setup downloads code and models"
free_gb="$(df -Pk "${AH_ROOT}" | awk 'NR == 2 {print int($4 / 1048576)}')"
echo "free disk under the repository: ${free_gb} GB (the TensorRT archive alone is about 10 GB)"

step "2/9 TensorRT $(trt_want) at ${TRT}"
have="$(trt_version "${TRT}")"
if [[ -z "${have}" ]]; then
  [[ -e "${TRT}" ]] && die "${TRT} exists but holds no TensorRT; move it away or set TensorRT_ROOT"
  if [[ -z "${TRT_TAR}" ]]; then
    TRT_TAR="$(ls -t "${HOME}"/Downloads/TensorRT-10.*.tar.gz ./TensorRT-10.*.tar.gz 2> /dev/null | head -1 || true)"
  fi
  [[ -n "${TRT_TAR}" && -f "${TRT_TAR}" ]] || die "TensorRT is not installed and no archive was found.
  Download the TAR package (not DEB) of TensorRT $(trt_want) for Linux $(uname -m), matching this machine's CUDA
  major version, from https://developer.nvidia.com/tensorrt/download/10x (NVIDIA account needed), then re-run
  with --tensorrt-tar <file> or leave it in ~/Downloads."
  echo "unpacking ${TRT_TAR}"
  unpack="$(dirname "${TRT}")/.tensorrt_unpack.$$"
  mkdir -p "${unpack}"
  tar -xzf "${TRT_TAR}" -C "${unpack}" || { rm -rf "${unpack}"; die "could not unpack ${TRT_TAR} (incomplete download?)"; }
  top="$(find "${unpack}" -mindepth 1 -maxdepth 1 -type d -print -quit)"
  [[ -n "${top}" ]] || { rm -rf "${unpack}"; die "${TRT_TAR} holds no directory"; }
  mv "${top}" "${TRT}"
  rm -rf "${unpack}"
  have="$(trt_version "${TRT}")"
fi
trt_version_ok "${have}" || die "TensorRT at ${TRT} is version ${have:-unknown}; upstream requires $(trt_want). Move it away and re-run with the right archive."
export TensorRT_ROOT="${TRT}"
echo "TensorRT ${have}"

step "3/9 SONIC checkout at the pinned commit"
pin="$(sonic_pin)"
[[ -n "${pin}" ]] || die "no GR00T-WholeBodyControl line in ${PINS}"
if [[ ! -d "${SONIC_DIR}/.git" ]]; then
  [[ -e "${SONIC_DIR}" ]] && die "${SONIC_DIR} exists but is not a git checkout; move it away"
  mkdir -p "$(dirname "${SONIC_DIR}")"
  GIT_LFS_SKIP_SMUDGE=1 git clone "$(sonic_url)" "${SONIC_DIR}"
fi
if [[ "$(git -C "${SONIC_DIR}" rev-parse HEAD)" != "${pin}" ]]; then
  [[ -z "$(git -C "${SONIC_DIR}" status --porcelain --untracked-files=no)" ]] || die "${SONIC_DIR} has local changes and is not at the pin"
  git -C "${SONIC_DIR}" fetch origin
  GIT_LFS_SKIP_SMUDGE=1 git -C "${SONIC_DIR}" checkout -q "${pin}"
fi
echo "at ${pin:0:10}"

step "4/9 system packages (upstream install_deps.sh, sudo)"
if [[ -f "${STATE_DIR}/deps_done" ]]; then
  echo "already done"
else
  (cd "${DEPLOY_DIR}" && bash scripts/install_deps.sh) || echo "install_deps.sh exited with $?; checking what it left"
  missing=""
  for tool in just cmake clang git-lfs; do command -v "${tool}" > /dev/null || missing+=" ${tool}"; done
  [[ -z "${missing}" ]] || die "after install_deps.sh these are still not on PATH:${missing}. Read its output above."
  touch "${STATE_DIR}/deps_done"
fi

step "5/9 Git LFS files (example motions, meshes)"
if [[ "$(example_motions_state)" == ok ]]; then
  echo "already present"
else
  git -C "${SONIC_DIR}" lfs install --local
  git -C "${SONIC_DIR}" lfs pull
  [[ "$(example_motions_state)" == ok ]] || die "reference/example is still $(example_motions_state) after git lfs pull"
fi

step "6/9 build the deployment binary"
(
  cd "${DEPLOY_DIR}" || exit 1
  set +eu   # upstream's setup_env.sh reads unset variables and tolerates failing commands
  source scripts/setup_env.sh
  set -e
  just build
) || die "the build failed. The first error above the last lines is the cause; a missing TensorRT or CUDA shows up at the CMake stage."
[[ -x "${BINARY}" ]] || die "the build finished but ${BINARY} does not exist"
echo "built ${BINARY#"${AH_ROOT}"/}"

step "7/9 Python environment for the model download and the stream publisher"
ENV_DIR="$(dirname "$(dirname "${PYTHON}")")"
if [[ ! -x "${PYTHON}" ]]; then
  if command -v uv > /dev/null; then
    uv venv "${ENV_DIR}" --python 3.11
  elif python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2> /dev/null; then
    python3 -m venv "${ENV_DIR}" || die "python3 -m venv failed: sudo apt-get install -y python3-venv, then re-run"
  else
    die "no uv and python3 is older than 3.10. Install uv (https://docs.astral.sh/uv/) and re-run."
  fi
fi
pip_install() {
  if command -v uv > /dev/null; then uv pip install --python "${PYTHON}" "$@"; else "${PYTHON}" -m pip install "$@"; fi
}
"${PYTHON}" -c 'import huggingface_hub' 2> /dev/null || pip_install huggingface_hub
if ! "${PYTHON}" -c 'import numpy, scipy, zmq, agentic_humanoids.deploy' 2> /dev/null; then
  pip_install -e "${AH_ROOT}[deploy]" \
    || echo "WARNING: the stream publisher is not installed. The released checkpoint does not need it."
fi

step "8/9 released checkpoint from Hugging Face"
if [[ -z "$(model_problems)" ]]; then
  echo "already present"
else
  (cd "${SONIC_DIR}" && "${PYTHON}" download_from_hf.py)
  problems="$(model_problems)"
  [[ -z "${problems}" ]] || die "after download_from_hf.py: ${problems//$'\n'/; }"
fi

step "9/9 MuJoCo simulator environment"
if [[ "${WITH_SIM}" -eq 0 ]]; then
  echo "skipped (--no-sim)"
elif [[ -x "${SONIC_DIR}/.venv_sim/bin/python" ]]; then
  echo "already present"
else
  (cd "${SONIC_DIR}" && bash install_scripts/install_mujoco_sim.sh) \
    || echo "WARNING: the simulator environment failed to install. The robot run does not need it."
fi

step "check"
trap - ERR
if "$(dirname "${BASH_SOURCE[0]}")/preflight.sh" build; then
  echo
  echo "SETUP DONE. Next, at the desk and with nothing connected: scripts/deploy/run_sonic.sh warmup"
else
  die "the install is incomplete; see the FAIL lines above"
fi
