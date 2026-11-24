#!/usr/bin/env bash
#
# Stages an isolated working copy of DreamControl/TrajGen for a generation run.
#
# Usage: scripts/dreamcontrol/stage_trajgen_workspace.sh [RUN_NAME]
#
# Why: the upstream collect_<Task>.sh pipeline writes into, and runs
# `rm -r *.pkl` on, the shipped sample/<Task>_sim{,1,2} folders, which
# Training/ consumes. Running inside the submodule would destroy the authors'
# reference data. The working copy keeps the layout the scripts expect:
#
#   runs/trajgen/<RUN_NAME>/TrajGen/...            (copied, writable)
#   runs/trajgen/<RUN_NAME>/Training/HumanoidVerse (symlink, read-only use)
#
# Model assets (OmniControl checkpoint, GloVe) are linked from assets/.

set -euo pipefail

# shellcheck source=scripts/env/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/../env/common.sh"

readonly ASSETS_DIR="${AH_ROOT}/assets/dreamcontrol"
readonly OMNICONTROL_CKPT_GDRIVE_ID="1oTkBtArc3xjqkYD6Id7LksrTOn3e1Zud"
readonly GLOVE_GDRIVE_ID="1cmXKUT31pqd7_XpJAiWEo1K81TMYHA5n"

#######################################
# Downloads the OmniControl checkpoint and GloVe vectors if missing.
#######################################
ensure_assets() {
  local gdown="${ENVS_DIR}/trajgen/bin/gdown"
  mkdir -p "${ASSETS_DIR}"
  if [[ ! -f "${ASSETS_DIR}/omnicontrol_ckpt/model_humanml3d.pt" ]]; then
    log "Downloading OmniControl checkpoint"
    "${gdown}" "${OMNICONTROL_CKPT_GDRIVE_ID}" -O "${ASSETS_DIR}/ckpt.zip"
    (cd "${ASSETS_DIR}" && python3 -m zipfile -e ckpt.zip . && rm ckpt.zip)
  fi
  if [[ ! -f "${ASSETS_DIR}/glove/our_vab_data.npy" ]]; then
    log "Downloading GloVe vectors"
    "${gdown}" "${GLOVE_GDRIVE_ID}" -O "${ASSETS_DIR}/glove.zip"
    (cd "${ASSETS_DIR}" && python3 -m zipfile -e glove.zip . && rm glove.zip)
  fi
}

main() {
  local run_name="${1:-baseline}"
  local run_dir="${AH_ROOT}/runs/trajgen/${run_name}"

  if [[ -e "${run_dir}" ]]; then
    log "ERROR: ${run_dir} already exists; choose another RUN_NAME."
    exit 1
  fi
  ensure_assets

  log "Staging ${run_dir}"
  mkdir -p "${run_dir}/Training" "${run_dir}/TrajGen"
  cp -a "${DREAMCONTROL_DIR}/TrajGen/." "${run_dir}/TrajGen/"
  ln -s "${DREAMCONTROL_DIR}/Training/HumanoidVerse" \
    "${run_dir}/Training/HumanoidVerse"
  mkdir -p "${run_dir}/TrajGen/save"
  ln -s "${ASSETS_DIR}/omnicontrol_ckpt" \
    "${run_dir}/TrajGen/save/omnicontrol_ckpt"
  ln -s "${ASSETS_DIR}/glove" "${run_dir}/TrajGen/glove"
  log "Staged: ${run_dir}"
}

main "$@"
