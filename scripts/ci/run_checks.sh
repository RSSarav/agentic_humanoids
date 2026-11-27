#!/usr/bin/env bash
#
# Local quality gate (no hosted CI). Runs: lint (ruff if present, else compileall) and
# `pytest -m "not sim and not gpu and not llm"` in each env, with no GPU visible. Details go to logs/ci_<timestamp>.log; stderr gets one
# PASS/FAIL line per stage. Exit code 0 only if every stage passes.
#
# Usage:
#   scripts/ci/run_checks.sh                      # lint + tests in trajgen and sonic
#   scripts/ci/run_checks.sh -e sonic             # one env
#   scripts/ci/run_checks.sh -p "tests/unit/test_frames.py tests/unit/test_schemas.py"   # restrict test paths
#   scripts/ci/run_checks.sh --gpu                # also run `-m "gpu and not sim"` tests (needs an idle GPU in CUDA_VISIBLE_DEVICES)
#   scripts/ci/run_checks.sh --sim                # also run `-m sim` tests (needs GPU; use with care)
#   SKIP_LINT=1 scripts/ci/run_checks.sh          # tests only
set -uo pipefail

AH_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENVS="trajgen sonic"
TEST_PATHS="tests"
LINT_PATHS="src tests scripts"
RUN_SIM=0
RUN_GPU=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    -e) ENVS="${2//,/ }"; shift 2 ;;
    -p) TEST_PATHS="$2"; shift 2 ;;
    -l) LINT_PATHS="$2"; shift 2 ;;
    --sim) RUN_SIM=1; shift ;;
    --gpu) RUN_GPU=1; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "${AH_ROOT}/logs"
LOG="${AH_ROOT}/logs/ci_$(date -u +%Y%m%dT%H%M%SZ).log"
FAIL=0
cd "${AH_ROOT}" || exit 2

stage() {  # stage <name> <command...>; output to the log, summary to stderr
  local name="$1"; shift
  echo "=== ${name}: $*" >> "${LOG}"
  if "$@" >> "${LOG}" 2>&1; then
    echo "PASS  ${name}" >&2
  else
    echo "FAIL  ${name}  (see ${LOG})" >&2
    FAIL=1
  fi
}

RUFF="$(command -v ruff || true)"
[[ -z "${RUFF}" && -x "${HOME}/.local/bin/ruff" ]] && RUFF="${HOME}/.local/bin/ruff"
if [[ "${SKIP_LINT:-0}" != "1" ]]; then
  if [[ -n "${RUFF}" ]]; then
    # shellcheck disable=SC2086
    stage "lint(ruff)" "${RUFF}" check ${LINT_PATHS}
  else
    # shellcheck disable=SC2086
    stage "lint(compileall)" "${AH_ROOT}/.envs/sonic/bin/python" -m compileall -q ${LINT_PATHS}
  fi
fi

for e in ${ENVS}; do
  PY="${AH_ROOT}/.envs/${e}/bin/python"
  # shellcheck disable=SC2086
  # CPU stage: GPU-marked tests deselected and no GPU visible, so a busy or absent GPU cannot fail or hang it.
  stage "pytest[${e}] cpu (not sim/gpu/llm)" env CUDA_VISIBLE_DEVICES= "${PY}" -m pytest -m "not sim and not gpu and not llm" ${TEST_PATHS}
  if [[ "${RUN_GPU}" == "1" ]]; then
    # shellcheck disable=SC2086
    stage "pytest[${e}] gpu" "${PY}" -m pytest -m "gpu and not sim and not llm" ${TEST_PATHS}
  fi
  if [[ "${RUN_SIM}" == "1" && "${e}" == "sonic" ]]; then
    # shellcheck disable=SC2086
    stage "pytest[${e}] sim" "${PY}" -m pytest -m "sim" ${TEST_PATHS}
  fi
done

[[ "${FAIL}" == "0" ]] && echo "ALL PASS (log: ${LOG})" >&2 || echo "SOME STAGES FAILED (log: ${LOG})" >&2
exit "${FAIL}"
