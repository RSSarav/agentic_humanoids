#!/usr/bin/env bash
#
# Clean-setup check (issue 013): verifies an existing setup end to end WITHOUT installing, downloading or
# rebuilding anything. Read-only except for its own logs (logs/check_setup*.log).
#
# Checks, in order (one line each: [OK  ] / [WARN] / [FAIL] <section>: <detail>):
#   tools      uv, git, git-lfs, nvidia-smi (FAIL if missing); bwrap, tmux (WARN)
#   repo       pyproject.toml, src/agentic_humanoids, the GPU job runner, configs/versions.yaml
#   disk       free space under the repo (WARN below 45 GB, the 02_setup_envs.sh threshold)
#   upstream   submodules/<name> at the commit pinned in scripts/remote/clifford/submodules.pins, all used LFS objects
#              pulled (unused motionbricks/ checkpoints only WARN)
#   env        trajgen + sonic (required), dreamcontrol (optional): Python version and imports (no GPU: CUDA hidden)
#   manifest   scripts/tools/versions_manifest.py --check --fast (env versions, pins, checkpoint + HF model sizes;
#              --hash also recomputes every SHA-256, about 3 GB of reads)
#   gpu        nvidia-smi only (no CUDA context): driver, GPU count, idle GPUs. --gpu N additionally runs a tiny
#              torch CUDA probe on GPU N through scripts/remote/clifford/run_job.sh (refuses a busy GPU)
#   tests      one CPU test subset (foundation + manifest tests) in trajgen and sonic; logs/check_setup_pytest_<env>.log
#
# Usage (repo root):
#   scripts/setup/check_setup.sh                 # everything above except the GPU probe (~1 min)
#   scripts/setup/check_setup.sh --no-tests      # skip the CPU tests (~20 s)
#   scripts/setup/check_setup.sh --hash          # also verify SHA-256 of checkpoints / models
#   scripts/setup/check_setup.sh --gpu 5         # also run the torch probe on idle GPU 5 (waits <= 5 min)
#
# Exit code: 0 when no line is FAIL, 1 otherwise. Last line: "SETUP_CHECK: PASS (ok=N warn=M fail=0)".
# Example (the GPU host, this repo):
#   [OK  ] tools: uv 0.13.9 (x86_64-unknown-linux-gnu)
#   [OK  ] upstream: DreamControl at ec28b50831 (pin), 0 LFS objects missing
#   [OK  ] env trajgen: python 3.10.22; imports ok: agentic_humanoids numpy torch jax pyroki clip
#   ...
#   SETUP_CHECK: PASS (ok=24 warn=1 fail=0)

set -uo pipefail

AH_ROOT="${AH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export PATH="${HOME}/.local/bin:${PATH}"   # user-local uv / git-lfs, as in scripts/remote/clifford/02_setup_envs.sh
RUN_TESTS=1
HASH=0
GPU_PROBE=""
MIN_FREE_GB=45
# LFS files the project never reads (GR00T-WholeBodyControl motionbricks checkpoints): not pulled -> WARN, not FAIL.
LFS_UNUSED_RE='^motionbricks/'
TEST_SUBSET="tests/unit/test_errors.py tests/unit/test_motion.py tests/unit/test_frames.py tests/unit/test_schemas.py tests/unit/test_common_infra.py tests/unit/test_versions_manifest.py"

usage() { sed -n '3,/^set -uo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-tests) RUN_TESTS=0; shift ;;
    --hash) HASH=1; shift ;;
    --gpu) GPU_PROBE="${2:-}"; [[ "${GPU_PROBE}" =~ ^[0-9]+$ ]] || { echo "--gpu needs an index" >&2; exit 2; }; shift 2 ;;
    -h | --help) usage; exit 0 ;;
    *) echo "unknown argument: $1 (see --help)" >&2; exit 2 ;;
  esac
done

N_OK=0; N_WARN=0; N_FAIL=0
mkdir -p "${AH_ROOT}/logs" 2>/dev/null || true
LOG="${AH_ROOT}/logs/check_setup.log"
: > "${LOG}" 2>/dev/null || LOG=/dev/null

# report <OK|WARN|FAIL> <section> <detail...>
report() {
  local st="$1" sec="$2"; shift 2
  case "${st}" in OK) N_OK=$((N_OK + 1)) ;; WARN) N_WARN=$((N_WARN + 1)) ;; *) N_FAIL=$((N_FAIL + 1)) ;; esac
  printf '[%-4s] %s: %s\n' "${st}" "${sec}" "$*" | tee -a "${LOG}"
}

check_tools() {
  local uv
  uv="$(command -v uv 2>/dev/null || echo "${HOME}/.local/bin/uv")"
  if [[ -x "${uv}" ]]; then report OK tools "$("${uv}" --version 2>/dev/null)"; else report FAIL tools "uv not found (PATH or ~/.local/bin)"; fi
  if command -v git >/dev/null 2>&1; then report OK tools "$(git --version)"; else report FAIL tools "git missing"; fi
  if git lfs version >/dev/null 2>&1; then report OK tools "$(git lfs version | cut -d' ' -f1)"
  else report FAIL tools "git-lfs missing (user-local install: see internal/Docs/REPRODUCE.md section 1)"; fi
  if command -v nvidia-smi >/dev/null 2>&1; then report OK tools "nvidia-smi present"; else report FAIL tools "nvidia-smi missing"; fi
  local t
  for t in bwrap tmux; do
    if command -v "${t}" >/dev/null 2>&1; then report OK tools "${t} present"; else report WARN tools "${t} missing (optional)"; fi
  done
}

check_repo() {
  local f missing=""
  for f in pyproject.toml src/agentic_humanoids/__init__.py scripts/remote/clifford/run_job.sh scripts/remote/clifford/submodules.pins; do
    [[ -e "${AH_ROOT}/${f}" ]] || missing+=" ${f}"
  done
  if [[ -z "${missing}" ]]; then report OK repo "layout ok"; else report FAIL repo "missing:${missing}"; fi
  if [[ -f "${AH_ROOT}/configs/versions.yaml" ]]; then report OK repo "configs/versions.yaml present"
  else report WARN repo "configs/versions.yaml missing (python3 scripts/tools/versions_manifest.py --write)"; fi
  local free_gb
  free_gb="$(df -Pk "${AH_ROOT}" 2>/dev/null | awk 'NR==2 {print int($4/1024/1024)}')"
  if [[ -n "${free_gb}" && "${free_gb}" -ge "${MIN_FREE_GB}" ]]; then report OK disk "${free_gb} GB free under the repo"
  else report WARN disk "${free_gb:-?} GB free (< ${MIN_FREE_GB} GB)"; fi
}

check_upstream() {
  local pins="${AH_ROOT}/scripts/remote/clifford/submodules.pins" name url sha dir head missing_list lfs_missing lfs_unused
  [[ -f "${pins}" ]] || { report FAIL upstream "no pins file"; return; }
  while read -r name url sha; do
    [[ -z "${name}" || "${name}" == \#* ]] && continue
    dir="${AH_ROOT}/submodules/${name}"
    if [[ ! -d "${dir}/.git" ]]; then report FAIL upstream "${name}: not cloned (scripts/remote/clifford/02_setup_envs.sh)"; continue; fi
    head="$(git -C "${dir}" rev-parse HEAD 2>/dev/null)"
    if ! git lfs version >/dev/null 2>&1; then
      if [[ "${head}" == "${sha}" ]]; then report WARN upstream "${name} at ${head:0:10} (pin); LFS state unknown (git-lfs missing)"
      else report FAIL upstream "${name} at ${head:0:10} (pin ${sha:0:10}); LFS state unknown (git-lfs missing)"; fi
      continue
    fi
    missing_list="$(git -C "${dir}" lfs ls-files 2>/dev/null | awk '$2 == "-" {print $3}')"
    lfs_missing="$(printf '%s\n' "${missing_list}" | grep -cvE "${LFS_UNUSED_RE}|^$")"
    lfs_unused="$(printf '%s\n' "${missing_list}" | grep -cE "${LFS_UNUSED_RE}")"
    if [[ "${head}" != "${sha}" || "${lfs_missing}" -gt 0 ]]; then
      report FAIL upstream "${name} at ${head:0:10} (pin ${sha:0:10}), ${lfs_missing} used LFS objects missing (git -C submodules/${name} lfs pull)"
    elif [[ "${lfs_unused}" -gt 0 ]]; then
      report WARN upstream "${name} at ${head:0:10} (pin); ${lfs_unused} LFS objects not pulled, all under paths the project does not use (${LFS_UNUSED_RE})"
    else
      report OK upstream "${name} at ${head:0:10} (pin), 0 LFS objects missing"
    fi
  done < "${pins}"
}

# check_env <name> <required 0|1> <imports> <find_spec-only modules>
check_env() {
  local name="$1" required="$2" imports="$3" specs="$4"
  local py="${AH_ROOT}/.envs/${name}/bin/python" out
  if [[ ! -x "${py}" ]]; then
    if [[ "${required}" == 1 ]]; then report FAIL "env ${name}" "missing .envs/${name} (scripts/remote/clifford/02_setup_envs.sh ${name})"
    else report WARN "env ${name}" "not built (optional; agents avoid it)"; fi
    return
  fi
  out="$(cd "${AH_ROOT}" && CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=2 timeout 300 "${py}" - "${imports}" "${specs}" 2>&1 <<'EOF'
import importlib, importlib.util, sys
bad = []
for m in sys.argv[1].split():
    try:
        importlib.import_module(m)
    except Exception as e:  # report every failure, keep going
        bad.append(f"{m} ({type(e).__name__}: {str(e)[:80]})")
for m in sys.argv[2].split():
    if importlib.util.find_spec(m) is None:
        bad.append(f"{m} (not installed)")
print(("FAIL " + "; ".join(bad)) if bad else "OK", "python", sys.version.split()[0])
EOF
)"
  out="$(printf '%s\n' "${out}" | tail -n 1)"
  if [[ "${out}" == OK* ]]; then
    report OK "env ${name}" "${out#OK }; imports ok: ${imports}${specs:+; found: ${specs}}"
  else
    report FAIL "env ${name}" "${out}"
  fi
}

check_manifest() {
  local py="${AH_ROOT}/.envs/sonic/bin/python" args=(--check --quiet) out rc
  [[ -x "${py}" ]] || py="python3"
  [[ "${HASH}" == 1 ]] || args+=(--fast)
  out="$(cd "${AH_ROOT}" && "${py}" scripts/tools/versions_manifest.py "${args[@]}" 2>&1)"; rc=$?
  printf '%s\n' "${out}" >> "${LOG}"
  if [[ ${rc} -eq 0 ]]; then
    report OK manifest "$(printf '%s\n' "${out}" | tail -n 1)"
  else
    report FAIL manifest "$(printf '%s\n' "${out}" | grep -E '^(MISMATCH|MISSING)' | head -n 3 | tr '\n' ' ')$(printf '%s\n' "${out}" | tail -n 1)"
  fi
}

check_gpu() {
  local rows n idle driver
  rows="$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits 2>/dev/null)" \
    || { report FAIL gpu "nvidia-smi query failed"; return; }
  driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n 1)"
  n="$(printf '%s\n' "${rows}" | grep -c .)"
  idle="$(printf '%s\n' "${rows}" | awk -F', *' '$2 < 100 && $3 <= 5 {printf "%s ", $1}')"
  if [[ "${n}" -gt 0 ]]; then report OK gpu "driver ${driver}, ${n} GPUs visible to nvidia-smi"; else report FAIL gpu "no GPU visible"; fi
  if [[ -n "${idle}" ]]; then report OK gpu "idle now (memory < 100 MiB, util <= 5%): ${idle% }"
  else report WARN gpu "no idle GPU right now (GPU jobs must wait; run_job.sh refuses busy GPUs)"; fi
  [[ -z "${GPU_PROBE}" ]] && return
  local glog="logs/check_setup_gpu${GPU_PROBE}.log" i
  rm -f "${AH_ROOT}/${glog}"
  if ! (cd "${AH_ROOT}" && scripts/remote/clifford/run_job.sh "${GPU_PROBE}" "${glog}" .envs/sonic/bin/python -c \
      "import torch; print('GPU_PROBE', torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))") >/dev/null 2>&1; then
    report FAIL gpu "probe refused on GPU ${GPU_PROBE} (busy or invalid; see run_job.sh)"; return
  fi
  for i in $(seq 1 150); do grep -q EXIT_CODE "${AH_ROOT}/${glog}" 2>/dev/null && break; sleep 2; done
  if grep -q "GPU_PROBE .* True" "${AH_ROOT}/${glog}" 2>/dev/null && grep -q "EXIT_CODE=0" "${AH_ROOT}/${glog}"; then
    report OK gpu "probe on GPU ${GPU_PROBE}: $(grep -m1 GPU_PROBE "${AH_ROOT}/${glog}" | cut -d' ' -f2-)"
  else
    report FAIL gpu "probe on GPU ${GPU_PROBE} failed or timed out (see ${glog})"
  fi
}

check_tests() {
  local e py tlog last
  for e in trajgen sonic; do
    py="${AH_ROOT}/.envs/${e}/bin/python"
    [[ -x "${py}" ]] || { report FAIL "tests ${e}" "env missing"; continue; }
    tlog="logs/check_setup_pytest_${e}.log"
    # shellcheck disable=SC2086
    (cd "${AH_ROOT}" && CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
      timeout 900 "${py}" -m pytest -p no:cacheprovider -o addopts="" -q ${TEST_SUBSET} > "${tlog}" 2>&1)
    local rc=$?
    last="$(tail -n 1 "${AH_ROOT}/${tlog}")"
    if [[ ${rc} -eq 0 ]]; then report OK "tests ${e}" "${last}"; else report FAIL "tests ${e}" "${last} (see ${tlog})"; fi
  done
}

main() {
  echo "check_setup: repo $(basename "${AH_ROOT}"), read-only; details in logs/check_setup.log" | tee -a "${LOG}"
  check_tools
  check_repo
  check_upstream
  check_env trajgen 1 "agentic_humanoids numpy yaml torch jax pyroki clip" ""
  check_env sonic 1 "agentic_humanoids numpy yaml torch mujoco transformers" "isaacsim isaaclab gear_sonic"
  check_env dreamcontrol 0 "agentic_humanoids" "isaacsim isaaclab"
  check_manifest
  check_gpu
  [[ "${RUN_TESTS}" == 1 ]] && check_tests
  local verdict=PASS
  [[ ${N_FAIL} -gt 0 ]] && verdict=FAIL
  echo "SETUP_CHECK: ${verdict} (ok=${N_OK} warn=${N_WARN} fail=${N_FAIL})" | tee -a "${LOG}"
  [[ ${N_FAIL} -eq 0 ]]
}

main
