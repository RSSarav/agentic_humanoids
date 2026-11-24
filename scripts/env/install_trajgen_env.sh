#!/usr/bin/env bash
#
# Builds the `trajgen` environment for DreamControl reference-trajectory
# generation (OmniControl diffusion + PyRoki retargeting + refinement).
#
# Usage: scripts/env/install_trajgen_env.sh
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

main() {
  make_venv "${ENV_NAME}" 3.10

  log "Installing torch 2.8.0 (cu126)"
  "${UV}" pip install --python "${PYTHON}" \
    "torch==2.8.0" "torchvision==0.23.0" --index-url "${TORCH_CU126_INDEX}"

  log "Installing OmniControl + PyRoki dependencies"
  "${UV}" pip install --python "${PYTHON}" \
    --constraint "${CONSTRAINTS_DIR}/trajgen.txt" \
    --extra-index-url "${TORCH_CU126_INDEX}" \
    --index-strategy unsafe-best-match \
    "torch==2.8.0+cu126" "torchvision==0.23.0+cu126" \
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
