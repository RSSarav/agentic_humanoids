#!/usr/bin/env bash
#
# Builds the `dreamcontrol` environment: Python 3.10, Isaac Sim 4.5.0 and
# DreamControl's forked Isaac Lab 2.1 (Training/), with rsl_rl.
#
# Usage: scripts/env/install_dreamcontrol_env.sh
#
# Deviations from upstream DreamControl/README.md, and why:
#   * uv venv (with --seed, so isaaclab.sh finds pip) instead of conda.
#   * torch 2.5.1 instead of 2.7.0: the isaaclab, isaaclab_rl and
#     isaaclab_tasks setup.py files pin torch==2.5.1, so isaaclab.sh would
#     downgrade torch anyway and leave
#     torchvision 0.22 mismatched.
#   * A constraints file keeps numpy<2: DreamControl/requirements.txt is
#     unpinned and otherwise pulls numpy 2.x, breaking isaacsim-core 4.5.
#   * flatdict 4.0.1 is built without build isolation against setuptools<70;
#     its setup.py imports pkg_resources, which new setuptools removed.
#   * Only the rsl_rl framework is installed (`--install rsl_rl`), not "all".

set -euo pipefail

# shellcheck source=scripts/env/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

readonly ENV_NAME="dreamcontrol"
readonly VENV="${ENVS_DIR}/${ENV_NAME}"

main() {
  make_venv "${ENV_NAME}" 3.10 --seed
  # shellcheck disable=SC1091
  source "${VENV}/bin/activate"
  export PIP_CONSTRAINT="${CONSTRAINTS_DIR}/dreamcontrol.txt"

  log "Installing torch 2.5.1 (cu121)"
  pip install "torch==2.5.1" "torchvision==0.20.1" \
    --index-url "${TORCH_CU121_INDEX}"

  log "Installing Isaac Sim 4.5.0"
  pip install "isaacsim[all,extscache]==4.5.0" \
    --extra-index-url "${NVIDIA_INDEX}"

  log "Pre-building flatdict without build isolation"
  pip install "setuptools<70" wheel
  pip install --no-build-isolation "flatdict==4.0.1"

  log "Installing DreamControl's Isaac Lab fork (rsl_rl only)"
  # isaaclab.sh runs `tabs 4` under `set -e`, which aborts when TERM is unset
  # or "dumb" (non-interactive shells), so force a real terminal type.
  (cd "${DREAMCONTROL_DIR}/Training" \
    && TERM=xterm ./isaaclab.sh --install rsl_rl)

  log "Installing DreamControl requirements"
  pip install -r "${DREAMCONTROL_DIR}/requirements.txt" "jax<0.7" requests

  python - <<'EOF'
import importlib.metadata as md
for pkg in ("isaacsim", "isaaclab", "isaaclab_tasks", "rsl-rl-lib", "torch",
            "numpy", "jax", "jaxlie"):
    print(f"{pkg:15s} {md.version(pkg)}")
EOF
  pip check || log "WARNING: pip check reported conflicts (see above)."
  log "DREAMCONTROL_ENV_DONE"
}

main "$@"
