#!/usr/bin/env bash
#
# Builds the `sonic` environment: Python 3.11, Isaac Sim 5.1, Isaac Lab 2.3.2
# and gear_sonic[training], then downloads the pretrained SONIC checkpoint and
# the sample reference motions from Hugging Face.
#
# Usage: [AH_TORCH_CUDA=cu128] scripts/env/install_sonic_env.sh   (cu128: Blackwell GPUs; see common.sh)
#
# This environment is deliberately separate from `dreamcontrol` (Python 3.10,
# Isaac Sim 4.5, forked Isaac Lab 2.1): the Isaac Sim wheels are tied to
# different Python versions and both stacks install a package named
# `isaaclab`. See internal/01_environment_setup.md.

set -euo pipefail

# shellcheck source=scripts/env/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

readonly ENV_NAME="sonic"
readonly PYTHON="${ENVS_DIR}/${ENV_NAME}/bin/python"

main() {
  make_venv "${ENV_NAME}" 3.11

  log "Installing Isaac Lab 2.3.2 + Isaac Sim 5.1 wheels"
  "${UV}" pip install --python "${PYTHON}" \
    "isaaclab[isaacsim,all]==2.3.2.post1" \
    --extra-index-url "${NVIDIA_INDEX}" --index-strategy unsafe-best-match

  log "Installing gear_sonic[training]"
  "${UV}" pip install --python "${PYTHON}" \
    -e "${SONIC_DIR}/gear_sonic[training]" huggingface_hub \
    "imageio[ffmpeg]" opencv-python-headless

  # gear_sonic pins numpy 1.26.4; the newest pyarrow (via `datasets`) needs
  # numpy 2. The newest warp-lang is a CUDA 13.x build. Re-pin torch to the
  # Isaac Sim 5.1 version in case a dependency moved it.
  # vector_quantize_pytorch>=1.32 rejects SONIC's FSQ codebook size at
  # construction time (see constraints/sonic.txt).
  log "Re-pinning numpy / pyarrow / warp-lang / torch / vector_quantize_pytorch"
  "${UV}" pip install --python "${PYTHON}" \
    --constraint "${CONSTRAINTS_DIR}/sonic.txt" \
    "numpy==1.26.4" "pyarrow==21.0.0" "warp-lang==1.8.1" \
    "torch==2.7.0" "torchvision==0.22.0" "vector_quantize_pytorch==1.31.6"

  # Optional: swap in another CUDA build of the same torch 2.7.0 / torchvision 0.22.0 (AH_TORCH_CUDA, see
  # common.sh), e.g. cu128 for Blackwell GPUs. The PyPI default build is kept when it is unset. The
  # constraint file still applies (torch==2.7.0 matches 2.7.0+cu128).
  if [[ -n "${AH_TORCH_CUDA}" ]]; then
    log "Installing torch 2.7.0 / torchvision 0.22.0 (${AH_TORCH_CUDA})"
    "${UV}" pip install --python "${PYTHON}" \
      --constraint "${CONSTRAINTS_DIR}/sonic.txt" \
      --index-url "https://download.pytorch.org/whl/${AH_TORCH_CUDA}" \
      "torch==2.7.0+${AH_TORCH_CUDA}" "torchvision==0.22.0+${AH_TORCH_CUDA}"
  fi

  # Agent UI server (src/agentic_humanoids/ui, ticket M8). Isaac Sim already brings these in; pinned to the versions
  # found in the existing env so a rebuild keeps them and nothing else moves.
  log "Installing the UI server dependencies (fastapi / uvicorn / httpx)"
  "${UV}" pip install --python "${PYTHON}" \
    "fastapi==0.115.7" "uvicorn==0.29.0" "httpx==0.28.1"

  log "Downloading SONIC checkpoint (no SMPL archive) and sample motions"
  (
    cd "${SONIC_DIR}"
    "${PYTHON}" download_from_hf.py --training --no-smpl
    "${PYTHON}" download_from_hf.py --sample
  )

  "${PYTHON}" - <<'EOF'
import importlib.metadata as md
for pkg in ("isaacsim", "isaaclab", "torch", "numpy", "warp-lang", "gear_sonic"):
    print(f"{pkg:12s} {md.version(pkg)}")
EOF
  log "SONIC_ENV_DONE"
}

main "$@"
