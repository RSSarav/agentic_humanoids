#!/usr/bin/env bash
#
# Builds the `trajgen` (py3.10) and `sonic` (py3.11) environments on the GPU host by
# running the repo's own installers, after fetching what they need.
#
# installers it calls are the ones that built the another host envs.
#
# Usage (on the GPU host, inside tmux or under nohup; takes 30-60 min):
#   scripts/remote/clifford/02_setup_envs.sh [trajgen|sonic|all]      (default: all)
#   FORCE=1 scripts/remote/clifford/02_setup_envs.sh sonic            re-run even if done
#
# Idempotent: finished envs carry a marker file (.envs/<name>/.clifford_install_done)
# and are skipped; the installers themselves reuse an existing venv; submodules that
# are already present are not touched. Safe to re-run after a dropped connection.
# It uses no GPU.
#
# Needs network (these are the only steps that do; 00_check_host.sh reports each):
#   astral.sh       uv installer (only if ~/.local/bin/uv is missing)
#   github.com      uv's managed Python 3.10/3.11 builds (if the system lacks them),
#                   the two submodule clones, and PyRoki (pip git+https)
#   pypi.org, pypi.nvidia.com, download.pytorch.org    Python packages / torch
#   huggingface.co  SONIC checkpoint (896 MB, --no-smpl) + sample motions
#   drive.google.com  NOT used here; OmniControl ckpt + GloVe are fetched later by
#                   scripts/dreamcontrol/stage_trajgen_workspace.sh (or copy assets/)
#
# Not installed: the `dreamcontrol` env (Isaac Sim 4.5, 17 GB; agents avoid it).
# Do not copy .envs/ from another host: venvs hold absolute paths.

set -euo pipefail

AH_ROOT="${AH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
export AH_ROOT
readonly AH_ROOT
readonly DREAMCONTROL_URL="https://github.com/GenRobo/DreamControl.git"
readonly DREAMCONTROL_SHA="ec28b508313d6837de52c68247fbc8cf81fe4935"
readonly SONIC_URL="https://github.com/NVlabs/GR00T-WholeBodyControl.git"
readonly SONIC_SHA="1e1ec4f5f27e6c3e03048f693bd7c60cce04afda"
readonly MIN_FREE_GB=45
export PATH="${HOME}/.local/bin:${PATH}"
export UV="${UV:-$(command -v uv 2>/dev/null || echo "${HOME}/.local/bin/uv")}"  # PATH first, else the uv installer default

#######################################
# Prints a timestamped message to stderr.
#######################################
log() {
  echo "[$(date +'%Y-%m-%dT%H:%M:%S%z')] $*" >&2
}

#######################################
# Prints an error and exits.
#######################################
die() {
  log "ERROR: $*"
  exit 1
}

#######################################
# Checks the repo copy, required tools and free disk space.
#######################################
preflight() {
  [[ -f "${AH_ROOT}/pyproject.toml" && -f "${AH_ROOT}/scripts/env/common.sh" ]] \
    || die "${AH_ROOT} does not look like the repo copy (see 01_sync_repo.md)"
  local tool
  for tool in git curl tar; do
    command -v "${tool}" >/dev/null 2>&1 || die "'${tool}' is missing; ask the admin or install it in ~/.local/bin"
  done
  local free_kb
  free_kb="$(df -Pk "${AH_ROOT}" | awk 'NR==2 {print $4}')"
  if (( free_kb / 1024 / 1024 < MIN_FREE_GB )); then
    die "less than ${MIN_FREE_GB} GB free under ${AH_ROOT}"
  fi
  mkdir -p "${AH_ROOT}/logs" "${AH_ROOT}/.tmp" "${AH_ROOT}/.envs"
  log "repo ${AH_ROOT}; free disk $((free_kb / 1024 / 1024)) GB"
}

#######################################
# Installs uv into ~/.local/bin if it is missing.
#######################################
ensure_uv() {
  if [[ -x "${UV}" ]]; then
    log "uv present: $("${UV}" --version)"
    return 0
  fi
  log "Installing uv (needs astral.sh)"
  if ! curl -LsSf https://astral.sh/uv/install.sh | sh; then
    die "uv install failed. Fallback: on your laptop download the uv release tarball for linux x86_64 from https://github.com/astral-sh/uv/releases, scp uv and uvx into ~/.local/bin on the GPU host, chmod +x them, re-run."
  fi
  [[ -x "${UV}" ]] || die "uv still not at ${UV} after install"
  log "uv installed: $("${UV}" --version)"
}

#######################################
# Fetches one submodule at its pinned commit unless it is already present.
# Arguments:
#   dir name under submodules/, git url, commit sha.
#######################################
ensure_submodule() {
  local name="$1" url="$2" sha="$3"
  local dir="${AH_ROOT}/submodules/${name}"
  # Present = a finished fetch by this script, or files copied from another host
  # (a non-empty folder without .git). A half-finished fetch is resumed.
  if [[ -f "${dir}/.git/clifford_fetch_done" ]]; then
    log "submodule ${name}: already fetched"
    return 0
  fi
  if [[ ! -e "${dir}/.git" && -n "$(ls -A "${dir}" 2>/dev/null)" ]]; then
    log "submodule ${name}: files already in place (copied), leaving them alone"
    return 0
  fi
  git lfs version >/dev/null 2>&1 \
    || die "git-lfs is missing (needed for ${name}). Fallback: copy the submodules from another host (01_sync_repo.md section 3)."
  log "submodule ${name}: fetching ${sha:0:10} from ${url} (needs github.com)"
  mkdir -p "${dir}"
  git -C "${dir}" init -q
  git -C "${dir}" remote add origin "${url}" 2>/dev/null \
    || git -C "${dir}" remote set-url origin "${url}"
  if ! git -C "${dir}" fetch -q --depth 1 origin "${sha}"; then
    log "shallow fetch of the commit failed; fetching full history"
    git -C "${dir}" fetch -q origin
  fi
  git -C "${dir}" -c advice.detachedHead=false checkout -q -f "${sha}"
  git -C "${dir}" lfs install --local >/dev/null
  git -C "${dir}" lfs pull
  touch "${dir}/.git/clifford_fetch_done"
  log "submodule ${name}: at $(git -C "${dir}" rev-parse --short HEAD)"
}

#######################################
# Runs one repo installer unless its done-marker exists.
# Arguments:
#   env name (trajgen|sonic).
#######################################
build_env() {
  local name="$1"
  local marker="${AH_ROOT}/.envs/${name}/.clifford_install_done"
  local installer="${AH_ROOT}/scripts/env/install_${name}_env.sh"
  local logfile="${AH_ROOT}/logs/install_${name}_env_clifford.log"
  if [[ -f "${marker}" && "${FORCE:-0}" != "1" ]]; then
    log "env ${name}: already done (${marker}); FORCE=1 to redo"
    return 0
  fi
  log "env ${name}: installing; log ${logfile} (watch: tail -f ${logfile})"
  chmod +x "${installer}"
  if ! "${installer}" >"${logfile}" 2>&1; then
    tail -n 25 "${logfile}" >&2
    die "installer for ${name} failed; full log: ${logfile}"
  fi
  "${UV}" pip install --python "${AH_ROOT}/.envs/${name}/bin/python" --no-deps -e "${AH_ROOT}" \
    >>"${logfile}" 2>&1 || die "editable install of agentic_humanoids into ${name} failed (see ${logfile})"
  "${AH_ROOT}/.envs/${name}/bin/python" -c \
    "import agentic_humanoids, sys; print('agentic_humanoids ok in', sys.version.split()[0])" \
    || die "cannot import agentic_humanoids in ${name}"
  touch "${marker}"
  grep -E "_ENV_DONE|^(torch|jax|isaacsim|isaaclab|gear_sonic|numpy|pyroki) " "${logfile}" | tail -n 8 >&2 || true
  log "env ${name}: DONE"
}

main() {
  local which="${1:-all}"
  case "${which}" in
    trajgen | sonic | all) ;;
    *) die "usage: $0 [trajgen|sonic|all]" ;;
  esac
  preflight
  ensure_uv
  ensure_submodule DreamControl "${DREAMCONTROL_URL}" "${DREAMCONTROL_SHA}"
  ensure_submodule GR00T-WholeBodyControl "${SONIC_URL}" "${SONIC_SHA}"
  if [[ "${which}" == "trajgen" || "${which}" == "all" ]]; then build_env trajgen; fi
  if [[ "${which}" == "sonic" || "${which}" == "all" ]]; then build_env sonic; fi
  log "SETUP_ENVS_DONE (${which}). Next: run_job.sh <gpu> logs/x.log ... (README step 5)"
}

main "$@"
