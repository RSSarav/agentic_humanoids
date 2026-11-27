#!/usr/bin/env bash
#
# Isaac Sim 5.1 RTX render probe on ONE idle GPU of the GPU host.
#
# namespace technique and smoke test are the ones that isolated the crash on
# another host (internal/Docs/research/R6_isaac_rtx_rendering.md); there the
# probe FAILED with a segfault in librtx.scenedb.plugin.so on driver 595.91.
# The question here is whether driver 570.133.07 + RTX 3090 renders.
#
# Usage (on the GPU host, after 02_setup_envs.sh sonic):
#   scripts/remote/clifford/03_rtx_probe.sh <gpu>
#   e.g.  scripts/remote/clifford/03_rtx_probe.sh 1
#
# What it does:
#   1. Refuses (exit 3, "RTX_PROBE_RESULT: REFUSED") unless GPU <gpu> is idle:
#      no compute processes, <=100 MiB used, <=5% utilisation. No override.
#   2. Starts Isaac Sim inside a bubblewrap mount namespace that exposes ONLY
#      /dev/nvidia<minor of that GPU> (+ ctl/uvm nodes). Nothing else on the
#      machine can be touched and Kit sees exactly one GPU. It aborts if the
#      namespace shows more than one GPU.
#   3. Runs scripts/sim/smoke_test_isaacsim.py --render with the headless
#      rendering experience, Vulkan GPU 0 (= the only visible GPU).
#   4. Prints ONE result line, also appended to the log:
#        RTX_PROBE_RESULT: PASS ...   both "render: frame shape=" and "SMOKE_OK" seen
#        RTX_PROBE_RESULT: FAIL ...   with the reason (segfault, timeout, ...)
#        RTX_PROBE_RESULT: REFUSED .. GPU not idle / setup problem
#   Exit status: 0 PASS, 1 FAIL, 3 REFUSED.
#
# Log: logs/rtx_probe_gpu<gpu>_<timestamp>.log (full Kit output; do not paste it
# whole, paste the summary this script prints). A first run compiles shaders and
# can take 10+ minutes; hard limit 40 minutes. Run it in tmux or with nohup:
#   nohup scripts/remote/clifford/03_rtx_probe.sh 1 >/dev/null 2>&1 &
#   tail -n 5 logs/rtx_probe_gpu1_*.log
#
# Expected PASS tail of the log:
#   render: frame shape=(240, 320, 4)
#   SMOKE_OK torch=2.7.0+cu126 gpu=NVIDIA GeForce RTX 3090 render=True
#   RTX_PROBE_RESULT: PASS gpu=1 driver=570.133.07 ...

set -uo pipefail

# shellcheck source=scripts/remote/clifford/lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

readonly PYTHON="${AH_ROOT}/.envs/sonic/bin/python"
readonly SMOKE="${AH_ROOT}/scripts/sim/smoke_test_isaacsim.py"
readonly KIT="${AH_ROOT}/.envs/sonic/lib/python3.11/site-packages/isaaclab/apps/isaaclab.python.headless.rendering.kit"
readonly TIME_LIMIT_S=2400

LOGFILE=""

#######################################
# Prints the result line to stdout and the log, then exits.
# Arguments:
#   PASS|FAIL|REFUSED, detail text, exit status.
#######################################
finish() {
  local verdict="$1" detail="$2" status="$3"
  local line
  line="RTX_PROBE_RESULT: ${verdict} gpu=${GPU:-?} driver=${DRIVER:-?} ${detail}"
  echo "${line}"
  if [[ -n "${LOGFILE}" ]]; then
    echo "${line}" >>"${LOGFILE}"
  fi
  exit "${status}"
}

#######################################
# Explains a failed run from the log signature.
# Arguments:
#   Exit code of the run.
# Outputs:
#   Short reason on stdout.
#######################################
classify() {
  local rc="$1"
  if (( rc == 124 )); then
    echo "timeout after ${TIME_LIMIT_S}s"
  elif grep -q "librtx.scenedb" "${LOGFILE}"; then
    echo "segfault in librtx.scenedb (same signature as another host driver 595.91), exit=${rc}"
  elif grep -q "CUDA being in bad state" "${LOGFILE}"; then
    echo "Kit reports CUDA in bad state, exit=${rc}"
  elif (( rc == 139 )); then
    echo "segmentation fault, exit=139"
  elif grep -q "SMOKE_OK" "${LOGFILE}"; then
    echo "physics ran but no rendered frame was reported, exit=${rc}"
  else
    echo "no SMOKE_OK marker, exit=${rc}"
  fi
}

main() {
  if [[ $# -ne 1 ]]; then
    sed -n '3,36p' "$0" >&2
    exit 2
  fi
  GPU="$1"
  DRIVER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n 1 | tr -d ' ')"

  [[ -x "${PYTHON}" ]] || finish REFUSED "sonic env missing (${PYTHON}); run 02_setup_envs.sh sonic" 3
  [[ -f "${SMOKE}" && -f "${KIT}" ]] || finish REFUSED "smoke test or Kit experience file missing" 3
  command -v bwrap >/dev/null 2>&1 || finish REFUSED "bwrap not installed; cannot isolate one GPU" 3
  ah_gpu_assert_idle "${GPU}" || finish REFUSED "GPU not idle or invalid (see messages above)" 3

  local minor stamp
  minor="$(ah_gpu_minor "${GPU}")"
  ah_bwrap_prefix "${minor}"
  stamp="$(date +%Y%m%d_%H%M%S)"
  mkdir -p "${AH_ROOT}/logs" "${AH_ROOT}/.tmp"
  LOGFILE="${AH_ROOT}/logs/rtx_probe_gpu${GPU}_${stamp}.log"

  {
    echo "# rtx probe $(date +'%Y-%m-%dT%H:%M:%S%z') host=$(hostname) user=$(id -un)"
    echo "# gpu=${GPU} minor=${minor} driver=${DRIVER}"
    nvidia-smi -i "${GPU}" --query-gpu=name,memory.used,memory.total,pci.bus_id --format=csv,noheader
    echo "# bwrap: ${AH_BWRAP[*]}"
  } >"${LOGFILE}" 2>&1
  ah_log "log: ${LOGFILE}"

  # Namespace must show exactly one GPU, otherwise abort before starting Kit.
  local visible
  visible="$("${AH_BWRAP[@]}" nvidia-smi -L 2>>"${LOGFILE}" | grep -c '^GPU ')"
  echo "# gpus visible inside namespace: ${visible}" >>"${LOGFILE}"
  if [[ "${visible}" != "1" ]]; then
    finish REFUSED "namespace shows ${visible} GPUs instead of 1; not starting Isaac (log ${LOGFILE})" 3
  fi

  # Same variables as scripts/env/common.sh; no CUDA_VISIBLE_DEVICES because the
  # one visible GPU is ordinal 0 in both CUDA and Vulkan (R6). If the job TMPDIR
  # cannot be prepared (ah_job_tmpdir in scripts/env/tmpdir.sh), refuse before
  # starting Kit (run_job.sh stops there too); the reason goes to the log.
  ah_export_job_env "${GPU}" 2>>"${LOGFILE}" \
    || finish REFUSED "cannot prepare the job environment (TMPDIR); not starting Isaac (log ${LOGFILE})" 3
  unset CUDA_VISIBLE_DEVICES
  ah_log "starting Isaac Sim 5.1 render smoke test on GPU ${GPU} (limit ${TIME_LIMIT_S}s)"
  cd "${AH_ROOT}" || finish REFUSED "cannot cd to ${AH_ROOT}" 3
  timeout --kill-after=30 "${TIME_LIMIT_S}" "${AH_BWRAP[@]}" "${PYTHON}" "${SMOKE}" \
    --render --experience "${KIT}" --vulkan-gpu 0 >>"${LOGFILE}" 2>&1 </dev/null
  local rc=$?
  # Legitimate absolute path: hard-coded by upstream SONIC/Isaac Lab (eval_agent_trl.py); kept mode 0666 for other users.
  chmod 666 /tmp/isaaclab_app_launcher.lock 2>/dev/null || true

  echo "---- summary (grep of ${LOGFILE})"
  grep -E "Active GPU|render: frame shape|SMOKE_OK|Segmentation|librtx\.scenedb|bad state|\[Error\]" \
    "${LOGFILE}" | sort -u | head -n 12
  if grep -q "render: frame shape=" "${LOGFILE}" && grep -q "SMOKE_OK" "${LOGFILE}"; then
    finish PASS "exit=${rc} log=${LOGFILE}" 0
  fi
  finish FAIL "$(classify "${rc}") log=${LOGFILE}" 1
}

main "$@"
