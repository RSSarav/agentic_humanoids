#!/usr/bin/env bash
#
# Moves this repository's DreamControl-training files to the training host and adds our task
# overlay to the host's DreamControl working copy. The overlay only ADDS files: `apply` refuses
# to overwrite a file that upstream DreamControl ships.
#
# Usage:
#   scripts/training/dreamcontrol/sync.sh push    # on the development machine
#   scripts/training/dreamcontrol/sync.sh apply   # on the training host (push runs it for you)
#
# Environment for `push`:
#   DC_TRAIN_SSH          user@host of the training host
#   DC_TRAIN_SSH_KEY      private key file for it
#   DC_TRAIN_REMOTE_ROOT  absolute DC_TRAIN_ROOT on that host
# Environment for `apply`:
#   DC_TRAIN_ROOT         see env.sh
#
# Example:
#   DC_TRAIN_SSH=me@gpu-host DC_TRAIN_SSH_KEY=~/.ssh/id_gpu DC_TRAIN_REMOTE_ROOT=/data/me/dc-train \
#     scripts/training/dreamcontrol/sync.sh push
#   -> "[sync] overlay applied: 9 file(s)" (the count is the number of overlay files)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly SCRIPT_DIR
readonly REPO_ROOT="${SCRIPT_DIR}/../../.."
# The object-variety numbers are read by the task package from a file next to it.
readonly VARIETY_YAML_SRC="configs/training/dc_object_variety.yaml"
readonly VARIETY_YAML_DST="Training/source/isaaclab_tasks/isaaclab_tasks/manager_based/interactive_motion_tracking/ah_object_variety/object_variety.yaml"

push() {
  : "${DC_TRAIN_SSH:?set DC_TRAIN_SSH=user@host}"
  : "${DC_TRAIN_SSH_KEY:?set DC_TRAIN_SSH_KEY=/path/to/private/key}"
  : "${DC_TRAIN_REMOTE_ROOT:?set DC_TRAIN_REMOTE_ROOT=/abs/path/on/host}"
  local -a ssh_cmd=(ssh -i "${DC_TRAIN_SSH_KEY}" -o IdentitiesOnly=yes -o ForwardAgent=no
    -o BatchMode=yes -o ConnectTimeout=10)
  cd "${REPO_ROOT}"
  "${ssh_cmd[@]}" "${DC_TRAIN_SSH}" "mkdir -p '${DC_TRAIN_REMOTE_ROOT}/repo'"
  # --relative keeps the repository layout below repo/; --delete only inside the listed dirs.
  rsync -a --delete --relative -e "${ssh_cmd[*]}" \
    --exclude __pycache__ --exclude '*.pyc' --exclude '*.log' --exclude '*.pid' \
    scripts/training/dreamcontrol configs/training scripts/env/constraints/dreamcontrol.txt \
    "${DC_TRAIN_SSH}:${DC_TRAIN_REMOTE_ROOT}/repo/"
  "${ssh_cmd[@]}" "${DC_TRAIN_SSH}" \
    "DC_TRAIN_ROOT='${DC_TRAIN_REMOTE_ROOT}' '${DC_TRAIN_REMOTE_ROOT}/repo/scripts/training/dreamcontrol/sync.sh' apply"
}

apply() {
  # shellcheck source=scripts/training/dreamcontrol/env.sh
  source "${SCRIPT_DIR}/env.sh"
  local overlay="${SCRIPT_DIR}/overlay" manifest="${DC_SRC}/.ah_overlay_manifest"
  if [[ ! -d "${overlay}" ]]; then
    echo "[sync] no overlay directory; nothing to apply"
    return 0
  fi
  if [[ ! -f "${DC_SRC}/Training/isaaclab.sh" ]]; then
    echo "[sync] ${DC_SRC} is not installed yet; overlay not applied" >&2
    return 0
  fi
  touch "${manifest}"
  local rel count=0
  local -a files=()
  while IFS= read -r rel; do files+=("${rel}"); done < <(cd "${overlay}" && find . -type f \
    ! -name '*.pyc' ! -path '*/__pycache__/*' | sed 's|^\./||' | sort)
  for rel in "${files[@]}" "${VARIETY_YAML_DST}"; do
    if [[ -e "${DC_SRC}/${rel}" ]] && ! grep -qxF "${rel}" "${manifest}"; then
      echo "[sync] REFUSING: ${rel} exists in DreamControl and is not ours" >&2
      return 1
    fi
  done
  for rel in "${files[@]}"; do
    mkdir -p "$(dirname "${DC_SRC}/${rel}")"
    cp "${overlay}/${rel}" "${DC_SRC}/${rel}"
    grep -qxF "${rel}" "${manifest}" || echo "${rel}" >>"${manifest}"
    count=$((count + 1))
  done
  if [[ -f "${REPO_ROOT}/${VARIETY_YAML_SRC}" ]]; then
    mkdir -p "$(dirname "${DC_SRC}/${VARIETY_YAML_DST}")"
    cp "${REPO_ROOT}/${VARIETY_YAML_SRC}" "${DC_SRC}/${VARIETY_YAML_DST}"
    grep -qxF "${VARIETY_YAML_DST}" "${manifest}" || echo "${VARIETY_YAML_DST}" >>"${manifest}"
    count=$((count + 1))
  fi
  echo "[sync] overlay applied: ${count} file(s)"
}

case "${1:-}" in
  push) push ;;
  apply) apply ;;
  *)
    sed -n '3,/^$/p' "$0" >&2
    exit 2
    ;;
esac
