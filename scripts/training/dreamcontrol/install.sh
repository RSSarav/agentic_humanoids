#!/usr/bin/env bash
#
# Installs DreamControl's RL training stack (Isaac Sim 4.5.0 + DreamControl's Isaac Lab fork +
# rsl_rl) under DC_TRAIN_ROOT, without sudo. Safe to re-run: finished steps are skipped.
#
# Usage (on the training host):
#   DC_TRAIN_ROOT=/abs/dir DC_SOURCE=/abs/DreamControl scripts/training/dreamcontrol/install.sh
#
# Environment:
#   DC_TRAIN_ROOT  required; everything is created below it (see env.sh).
#   DC_SOURCE      a DreamControl checkout to COPY (never modified). Its git-lfs files must be
#                  real files, not pointers. Either this or DC_GIT_URL.
#   DC_GIT_URL     public https URL to clone instead (git-lfs must be installed); DC_GIT_REF
#                  (default ec28b50) is checked out.
#   UV             uv binary (default: the one on PATH).
#
# Output: prints the installed versions and ends with DC_TRAIN_INSTALL_DONE.
#
# Deviations from DreamControl/README.md (reasons in docs/dc_training.md):
#   uv venv instead of conda; torch 2.5.1+cu121 instead of 2.7.0+cu128; numpy<2 and
#   setuptools<70 constraints; flatdict built without build isolation; `--install rsl_rl`
#   instead of all RL frameworks; no `sudo apt` (cmake, gcc and git-lfs must already exist);
#   the install runs on a copy of DreamControl without its .git directory.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly SCRIPT_DIR
# shellcheck source=scripts/training/dreamcontrol/env.sh
source "${SCRIPT_DIR}/env.sh"

readonly UV="${UV:-$(command -v uv || true)}"
readonly CONSTRAINTS="${SCRIPT_DIR}/../../env/constraints/dreamcontrol.txt"
readonly TORCH_INDEX="https://download.pytorch.org/whl/cu121"
readonly NVIDIA_INDEX="https://pypi.nvidia.com"
readonly DC_GIT_REF="${DC_GIT_REF:-ec28b50}"

require_tools() {
  local tool
  for tool in cmake gcc g++ git git-lfs rsync; do
    command -v "${tool}" >/dev/null || { dc_log "ERROR: '${tool}' not found (README: sudo apt install)"; exit 1; }
  done
  [[ -x "${UV}" ]] || { dc_log "ERROR: uv not found; set UV=/path/to/uv"; exit 1; }
  [[ -f "${CONSTRAINTS}" ]] || { dc_log "ERROR: missing ${CONSTRAINTS}"; exit 1; }
}

copy_dreamcontrol() {
  if [[ -f "${DC_SRC}/Training/isaaclab.sh" ]]; then
    dc_log "Reusing ${DC_SRC}"
    return 0
  fi
  if [[ -n "${DC_SOURCE:-}" ]]; then
    dc_log "Copying DreamControl from ${DC_SOURCE}"
    local pointers
    pointers="$(cd "${DC_SOURCE}" && git lfs ls-files | awk '$2 == "-"' | wc -l)"
    if ((pointers > 0)); then
      dc_log "ERROR: ${pointers} git-lfs files in ${DC_SOURCE} are pointers; run 'git lfs pull' there"
      exit 1
    fi
    rsync -a --exclude .git --exclude '*.egg-info' --exclude __pycache__ \
      --exclude 'Training/logs' "${DC_SOURCE}/" "${DC_SRC}/"
    (cd "${DC_SOURCE}" && git rev-parse HEAD) >"${DC_SRC}/SOURCE_COMMIT"
  elif [[ -n "${DC_GIT_URL:-}" ]]; then
    dc_log "Cloning ${DC_GIT_URL} at ${DC_GIT_REF}"
    git clone "${DC_GIT_URL}" "${DC_SRC}"
    (cd "${DC_SRC}" && git checkout "${DC_GIT_REF}" && git lfs install --local && git lfs pull \
      && git rev-parse HEAD >SOURCE_COMMIT)
  else
    dc_log "ERROR: set DC_SOURCE (a checkout to copy) or DC_GIT_URL"
    exit 1
  fi
}

main() {
  require_tools
  copy_dreamcontrol

  if [[ ! -x "${DC_VENV}/bin/python" ]]; then
    dc_log "Creating venv (Python 3.10, uv-managed)"
    "${UV}" venv "${DC_VENV}" --python 3.10 --seed --prompt dc-train
  fi
  # shellcheck disable=SC1091
  source "${DC_VENV}/bin/activate"
  export PIP_CONSTRAINT="${CONSTRAINTS}"

  dc_log "Installing torch 2.5.1 (cu121)"
  pip install "torch==2.5.1" "torchvision==0.20.1" --index-url "${TORCH_INDEX}"

  dc_log "Installing Isaac Sim 4.5.0"
  pip install "isaacsim[all,extscache]==4.5.0" --extra-index-url "${NVIDIA_INDEX}"

  dc_log "Pre-building flatdict without build isolation"
  pip install "setuptools<70" wheel
  pip install --no-build-isolation "flatdict==4.0.1"

  dc_log "Installing DreamControl's Isaac Lab fork (rsl_rl only)"
  (cd "${DC_SRC}/Training" && ./isaaclab.sh --install rsl_rl)

  dc_log "Installing DreamControl requirements"
  pip install -r "${DC_SRC}/requirements.txt" "jax<0.7" requests

  python - <<'PYEOF'
import importlib.metadata as md
for pkg in ("isaacsim", "isaaclab", "isaaclab_tasks", "isaaclab_rl", "rsl-rl-lib", "torch",
            "torchvision", "numpy", "jax", "pytorch_kinematics"):
    print(f"{pkg:20s} {md.version(pkg)}")
PYEOF
  pip check || dc_log "WARNING: pip check reported conflicts (see above)."
  pip freeze --exclude-editable >"${DC_TRAIN_ROOT}/pip-freeze.txt"
  dc_log "DC_TRAIN_INSTALL_DONE"
}

main "$@"
