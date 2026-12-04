#!/usr/bin/env bash
#
# Runs a command in the background on exactly ONE idle GPU and logs to a file.
#
#
# Usage:
#   scripts/remote/clifford/run_job.sh <gpu> <logfile> <command...>
#
#   gpu      GPU index as shown by nvidia-smi (the GPU host: 1..9; GPU 0 was busy).
#   logfile  Log path; relative paths are relative to the repo root.
#   command  Anything; it runs with the repo root as working directory.
#
# Example (the real input/output is in README.md step 5):
#   scripts/remote/clifford/run_job.sh 1 logs/torch_check.log \
#     .envs/trajgen/bin/python -c "import torch; print(torch.cuda.get_device_name(0))"
#   -> prints the PID, the log path and "tail -f <log>"; the log ends with
#      "[run_job] EXIT_CODE=0".
#
# What it does:
#   * Refuses to start if the GPU is not idle (compute processes, >100 MiB
#     used, or >5% utilisation). There is no override.
#   * Exports the same variables as scripts/env/common.sh / host_env.sh /
#     agentic_humanoids.common.gpu (CUDA_VISIBLE_DEVICES, CUDA_DEVICE_ORDER=
#     PCI_BUS_ID, OMNI_KIT_ACCEPT_EULA, WANDB_MODE, XLA_PYTHON_CLIENT_PREALLOCATE,
#     MUJOCO_GL, TMPDIR=<repo>/.tmp resolved, see scripts/env/tmpdir.sh) and AH_GPU/SONIC_GPU/TRAJGEN_GPU/DC_GPU so
#     the repo wrappers do not fall back to their another host default GPU.
#   * Starts the job with nohup+setsid, so it survives the ssh session closing.
#
# Optional: AH_ISOLATE=bwrap runs the job inside a mount namespace that exposes
# only this GPU's /dev node (the R6 technique; CUDA_VISIBLE_DEVICES is then not
# set because the one visible GPU is ordinal 0). Needed only for Isaac RTX.
# With AH_PRIVATE_TMP=<dir> that namespace also mounts <dir> as /tmp (shared
# hosts where another user's /tmp/isaaclab_app_launcher.lock blocks Isaac Lab).
#
# Optional, OFF unless set: AH_GPU_SHARE=<max_jobs> packs several of OUR jobs
# on one GPU. Instead of the idle check, the GPU is accepted if every compute
# process on it belongs to THIS repo checkout (cwd under the repo root, or under
# a dir one of its top-level links points to, e.g. a code snapshot's runs/ or
# submodules/, AND AH_ROOT=<repo root> in its environment; uid is not enough:
# AH_ROOT keeps a snapshot's jobs and the repository's jobs apart), fewer than
# <max_jobs> of our jobs are on it or still starting, and at least
# AH_GPU_MIN_FREE_MIB (default 6000) MiB stay free. Any other process -> exit 3.
#   AH_GPU_SHARE=2 scripts/remote/clifford/run_job.sh 4 logs/a.log <cmd...>
#   AH_GPU_SHARE=2 scripts/remote/clifford/run_job.sh 4 logs/b.log <cmd...>
#   -> both start on GPU 4; a third launch there exits 3 ("already has 2 of
#      our jobs"). AH_GPU_SHARE that is not a positive integer -> exit 2.
#
# Exit codes: 0 started, 2 usage / bad AH_GPU_SHARE / job environment not
# preparable (e.g. no usable TMPDIR, see scripts/env/tmpdir.sh), 3 GPU refused.
#
# Note: without AH_GPU_SHARE, two people starting a job on the same GPU in the
# same second can both pass the idle check. Pick different GPUs. (Shared
# launches take a per-GPU lock and count jobs that are still starting.)

set -euo pipefail

# shellcheck source=scripts/remote/clifford/lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

main() {
  if [[ $# -lt 3 ]]; then
    sed -n '3,/^$/p' "$0" >&2  # the whole header comment (up to the first blank line)
    exit 2
  fi
  local gpu="$1" logfile="$2"
  shift 2
  if [[ "${logfile}" != /* ]]; then
    logfile="${AH_ROOT}/${logfile}"
  fi
  mkdir -p "$(dirname "${logfile}")"

  local share="${AH_GPU_SHARE:-}"
  if [[ -z "${share}" ]]; then
    ah_gpu_assert_idle "${gpu}" || exit 3
  else
    if ! [[ "${share}" =~ ^[1-9][0-9]*$ ]]; then
      ah_log "ERROR: AH_GPU_SHARE='${share}' must be a positive integer (max jobs per GPU) or unset"
      exit 2
    fi
    if ! [[ "${AH_GPU_MIN_FREE_MIB:-6000}" =~ ^[0-9]+$ ]]; then
      ah_log "ERROR: AH_GPU_MIN_FREE_MIB='${AH_GPU_MIN_FREE_MIB}' must be a non-negative integer (MiB)"
      exit 2
    fi
    # Held until this script exits; the job is started with 9>&- below.
    ah_gpu_lock "${gpu}" || exit 3
    ah_gpu_check_share "${gpu}" "${share}" || exit 3
  fi
  ah_export_job_env "${gpu}" || { ah_log "cannot prepare the job environment (TMPDIR; see the message above)"; exit 2; }

  local -a prefix=()
  if [[ "${AH_ISOLATE:-}" == "bwrap" ]]; then
    local minor
    minor="$(ah_gpu_minor "${gpu}")"
    ah_bwrap_prefix "${minor}"
    prefix=("${AH_BWRAP[@]}")
    unset CUDA_VISIBLE_DEVICES
    ah_log "bwrap isolation on: GPU ${gpu} = /dev/nvidia${minor}"
  fi

  {
    echo "[run_job] start $(date +'%Y-%m-%dT%H:%M:%S%z') host=$(hostname) gpu=${gpu}"
    echo "[run_job] cwd=${AH_ROOT} isolate=${AH_ISOLATE:-none}"
    if [[ -n "${share}" ]]; then
      echo "[run_job] share=${share} min_free_mib=${AH_GPU_MIN_FREE_MIB:-6000}"
    fi
    echo "[run_job] cmd=$*"
  } >>"${logfile}"

  cd "${AH_ROOT}"
  # shellcheck disable=SC2016  # the script text is meant to expand in the child shell
  nohup setsid bash -c '
    "$@"
    rc=$?
    echo "[run_job] EXIT_CODE=${rc} $(date +"%Y-%m-%dT%H:%M:%S%z")"
    exit "${rc}"
  ' _ ${prefix[@]+"${prefix[@]}"} "$@" >>"${logfile}" 2>&1 </dev/null 9>&- &
  local pid=$!
  echo "${pid}" >"${logfile}.pid"
  ah_job_register "${gpu}" "${pid}" "${logfile}" \
    || ah_log "WARN: could not record job ${pid} under ${AH_ROOT}/.tmp/run_job (shared launches will not see it until it uses the GPU)"
  ah_log "started PID ${pid} on GPU ${gpu}"
  echo "log:  ${logfile}"
  echo "pid:  ${pid}   (kill with: kill -- -${pid})"
  echo "follow: tail -f ${logfile}"
}

main "$@"
