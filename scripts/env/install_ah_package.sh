#!/usr/bin/env bash
#
# Editable install of the project package (`agentic_humanoids`) into one or more envs, with --no-deps so no other
# package changes. Records `uv pip freeze` before and after into logs/install_ah_package_<env>.log and FAILS if any line
# other than agentic-humanoids itself changed (torch / numpy / isaaclab must never move).
#
# Usage (repo root):
#   scripts/env/install_ah_package.sh [--check] [ENV ...]     # ENV: trajgen sonic dreamcontrol (default: those present)
#   --check   read-only: only verify the package imports from this repo in each env (changes nothing)
# Do not run the install (without --check) while jobs that import the package are running in that env.

set -euo pipefail
# shellcheck source=scripts/env/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

CHECK=0
ENVS=()
for a in "$@"; do
  case "$a" in
    --check) CHECK=1 ;;
    -h|--help) sed -n '3,12p' "$0"; exit 0 ;;
    *) ENVS+=("$a") ;;
  esac
done
if [[ ${#ENVS[@]} -eq 0 ]]; then
  for e in trajgen sonic dreamcontrol; do [[ -x "${ENVS_DIR}/${e}/bin/python" ]] && ENVS+=("$e"); done
fi

mkdir -p "${LOGS_DIR}"
rc=0
for e in "${ENVS[@]}"; do
  py="${ENVS_DIR}/${e}/bin/python"
  [[ -x "${py}" ]] || { echo "SKIP ${e}: no ${py}"; continue; }
  if [[ "${CHECK}" == "1" ]]; then
    if out="$("${py}" -I -c 'import agentic_humanoids, agentic_humanoids.schemas, os; print(os.path.relpath(agentic_humanoids.__file__))' 2>&1)"; then
      case "${out}" in src/agentic_humanoids/*) echo "OK    ${e}: imports from ${out}" ;; *) echo "FAIL  ${e}: imports from ${out} (not this repo)"; rc=1 ;; esac
    else
      echo "FAIL  ${e}: ${out}" | head -3; rc=1
    fi
    continue
  fi
  log="${LOGS_DIR}/install_ah_package_${e}.log"
  before="$("${UV}" pip freeze --python "${py}" 2>/dev/null | sort)"
  "${UV}" pip install --python "${py}" --no-deps -e "${AH_ROOT}" > "${log}" 2>&1
  after="$("${UV}" pip freeze --python "${py}" 2>/dev/null | sort)"
  changes="$(diff <(echo "${before}") <(echo "${after}") | grep -E '^[<>]' | grep -v -i 'agentic.humanoids' || true)"
  { echo "== freeze diff (excluding agentic-humanoids)"; echo "${changes:-<none>}"; } >> "${log}"
  if [[ -n "${changes}" ]]; then echo "FAIL  ${e}: other packages changed (see ${log})"; rc=1; else echo "OK    ${e}: installed, no other package changed (${log})"; fi
done
exit "${rc}"
