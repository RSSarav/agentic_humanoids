#!/usr/bin/env bash
#
# Builds the `trajgen` environment for DreamControl reference-trajectory
# generation (OmniControl diffusion + PyRoki retargeting + refinement).
#
# Usage: [AH_TORCH_CUDA=cu128] scripts/env/install_trajgen_env.sh   (default cu126; see common.sh)
#
# Replaces upstream TrajGen/environment.yml (Python 3.7, torch 1.7.1 CUDA 11.0),
# which has no kernels for the RTX 6000 Ada (sm_89). torch 2.8 (cuDNN 9.10) is
# chosen because it satisfies the cuDNN requirement of jax[cuda12] 0.6, so the
# diffusion (torch) and retargeting (JAX) stages can share one process/venv.

set -euo pipefail

# shellcheck source=scripts/env/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

readonly ENV_NAME="trajgen"
readonly PYTHON="${ENVS_DIR}/${ENV_NAME}/bin/python"
readonly PYROKI="pyroki @ git+https://github.com/chungmin99/pyroki.git"
# CUDA build of torch 2.8.0: cu126 by default; AH_TORCH_CUDA (common.sh) overrides it, e.g. cu128 for
# Blackwell GPUs (torch 2.8.0 ships cu126 / cu128 / cu129 wheels).
readonly TORCH_CUDA="${AH_TORCH_CUDA:-cu126}"
readonly TORCH_INDEX="https://download.pytorch.org/whl/${TORCH_CUDA}"

main() {
  make_venv "${ENV_NAME}" 3.10

  log "Installing torch 2.8.0 (${TORCH_CUDA})"
  "${UV}" pip install --python "${PYTHON}" \
    "torch==2.8.0+${TORCH_CUDA}" "torchvision==0.23.0+${TORCH_CUDA}" --index-url "${TORCH_INDEX}"

  log "Installing OmniControl + PyRoki dependencies"
  "${UV}" pip install --python "${PYTHON}" \
    --constraint "${CONSTRAINTS_DIR}/trajgen.txt" \
    --extra-index-url "${TORCH_INDEX}" \
    --index-strategy unsafe-best-match \
    "torch==2.8.0+${TORCH_CUDA}" "torchvision==0.23.0+${TORCH_CUDA}" \
    "jax[cuda12]>=0.6,<0.7" jaxlie "${PYROKI}" pytorch_kinematics \
    viser yourdfpy trimesh easydict loguru rich numba scipy matplotlib tqdm \
    blobfile ftfy regex smplx spacy clip-anytorch h5py pyyaml joblib gdown \
    "imageio[ffmpeg]" \
    -e "${DREAMCONTROL_DIR}/Training/isaac_utils"

  "${PYTHON}" - <<'EOF'
import importlib.metadata as md
for pkg in ("torch", "jax", "jaxlie", "pyroki", "numpy", "clip-anytorch"):
    print(f"{pkg:14s} {md.version(pkg)}")
EOF
  log "TRAJGEN_ENV_DONE"
}

main "$@"
