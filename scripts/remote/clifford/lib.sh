#!/usr/bin/env bash
#
# Shared helpers for the the GPU host script bundle (run_job.sh, 03_rtx_probe.sh).
# Source this file; do not execute it.
#
# Logic that only needs bash/awk was syntax-checked and exercised against
# stubbed nvidia-smi output; everything that touches the real GPUs is unverified.
#
# Safety rule enforced here: a job may only ever use ONE GPU, chosen by the
# user, and only if that GPU is idle (no compute processes, almost no memory,
# near-zero utilisation). There is deliberately no override flag.
#
# One opt-in exception, off unless AH_GPU_SHARE is set (see
# ah_gpu_check_share at the end): a job may join a GPU whose ONLY compute
# processes are jobs of THIS repository checkout, up to AH_GPU_SHARE jobs per
# GPU and only with AH_GPU_MIN_FREE_MIB (default 6000) MiB free. A GPU with any
# other process (another user, or the same unix user in another project, e.g.
# other_job) is still refused; uid is deliberately not used as the test.

# Repo root: two levels above scripts/remote/clifford, overridable via AH_ROOT.
AH_ROOT="${AH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
export AH_ROOT
# ah_job_tmpdir (the job TMPDIR, short enough for multiprocessing's AF_UNIX sockets).
# shellcheck source=scripts/env/tmpdir.sh
source "$(dirname "${BASH_SOURCE[0]}")/../../env/tmpdir.sh"

# A GPU counts as idle only below these limits.
readonly AH_IDLE_MAX_MIB=100
readonly AH_IDLE_MAX_UTIL=5

#######################################
# Prints a timestamped message to stderr.
# Arguments:
#   Message to print.
#######################################
ah_log() {
  echo "[$(date +'%Y-%m-%dT%H:%M:%S%z')] $*" >&2
}

#######################################
# Prints an error to stderr and exits the calling script with status 1.
# Arguments:
#   Message to print.
#######################################
ah_die() {
  ah_log "ERROR: $*"
  exit 1
}

#######################################
# Prints one nvidia-smi field of one GPU, e.g. `ah_gpu_field 3 memory.used`.
# Arguments:
#   GPU index (nvidia-smi / PCI_BUS_ID order), query field name.
# Outputs:
#   The value, trimmed, on stdout.
#######################################
ah_gpu_field() {
  nvidia-smi -i "$1" --query-gpu="$2" --format=csv,noheader,nounits 2>/dev/null \
    | head -n 1 | tr -d '[:space:]'
}

#######################################
# Prints the /dev/nvidiaN minor number of a GPU. nvidia-smi indices follow PCI
# bus order but the device-node minor can differ, so look it up through
# /proc/driver/nvidia/gpus/<bus-id>/information. Falls back to the index.
# Arguments:
#   GPU index.
# Outputs:
#   The minor number on stdout.
#######################################
ah_gpu_minor() {
  local idx="$1" bus info minor
  bus="$(ah_gpu_field "${idx}" pci.bus_id)"
  bus="${bus,,}"
  # nvidia-smi prints 00000000:3b:00.0 ; /proc uses 0000:3b:00.0.
  if [[ "${#bus}" -gt 12 ]]; then
    bus="${bus:4}"
  fi
  info="/proc/driver/nvidia/gpus/${bus}/information"
  minor=""
  if [[ -r "${info}" ]]; then
    minor="$(awk -F: '/Device Minor/ {gsub(/[ \t]/, "", $2); print $2}' "${info}")"
  fi
  if [[ -z "${minor}" ]]; then
    ah_log "WARN: could not read the device minor of GPU ${idx} from ${info}; assuming ${idx}"
    minor="${idx}"
  fi
  echo "${minor}"
}

#######################################
# Succeeds only if the given GPU index exists and is idle. On failure prints
# the reason to stderr and returns 1. No override exists on purpose.
# Arguments:
#   GPU index.
# Returns:
#   0 idle, 1 not idle / not found / bad argument.
#######################################
ah_gpu_assert_idle() {
  local idx="$1" count used util uuid apps
  if ! [[ "${idx}" =~ ^[0-9]+$ ]]; then
    ah_log "REFUSING: GPU argument '${idx}' is not a non-negative integer"
    return 1
  fi
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    ah_log "REFUSING: nvidia-smi not found"
    return 1
  fi
  count="$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l)"
  if (( idx >= count )); then
    ah_log "REFUSING: GPU ${idx} does not exist (host has ${count} GPUs, indices 0..$((count - 1)))"
    return 1
  fi
  used="$(ah_gpu_field "${idx}" memory.used)"
  util="$(ah_gpu_field "${idx}" utilization.gpu)"
  uuid="$(ah_gpu_field "${idx}" uuid)"
  apps="$(nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory,process_name \
    --format=csv,noheader 2>/dev/null | grep -F "${uuid}" || true)"
  if [[ -n "${apps}" ]]; then
    ah_log "REFUSING: GPU ${idx} has running compute processes:"
    echo "${apps}" >&2
    return 1
  fi
  if ! [[ "${used}" =~ ^[0-9]+$ ]] || (( used > AH_IDLE_MAX_MIB )); then
    ah_log "REFUSING: GPU ${idx} uses '${used}' MiB (idle limit ${AH_IDLE_MAX_MIB} MiB)"
    return 1
  fi
  if [[ "${util}" =~ ^[0-9]+$ ]] && (( util > AH_IDLE_MAX_UTIL )); then
    ah_log "REFUSING: GPU ${idx} utilisation ${util}% (idle limit ${AH_IDLE_MAX_UTIL}%)"
    return 1
  fi
  ah_log "GPU ${idx} is idle (${used} MiB used, ${util}% util, no compute processes)"
  return 0
}

#######################################
# Builds the bubblewrap command that exposes exactly ONE /dev/nvidiaN node.
# Technique and flags are the verified another host recipe from
# internal/Docs/research/R6_isaac_rtx_rendering.md. Keep the node name
# (/dev/nvidiaN -> /dev/nvidiaN): renaming it to nvidia0 makes the driver see
# no GPU.
# Arguments:
#   Device minor number of the GPU to expose.
# Globals:
#   AH_BWRAP  (output) array holding the command prefix.
#######################################
ah_bwrap_prefix() {
  local minor="$1" node
  AH_BWRAP=(bwrap --bind / / --dev /dev)
  for node in nvidiactl "nvidia${minor}" nvidia-uvm nvidia-uvm-tools nvidia-modeset; do
    if [[ -e "/dev/${node}" ]]; then
      AH_BWRAP+=(--dev-bind "/dev/${node}" "/dev/${node}")
    else
      ah_log "WARN: /dev/${node} does not exist; not binding it"
    fi
  done
  AH_BWRAP+=(--dev-bind /dev/shm /dev/shm)
  if [[ -n "${AH_PRIVATE_TMP:-}" ]]; then  # shared hosts: another user's /tmp/isaaclab_app_launcher.lock blocks Isaac Lab
    mkdir -p "${AH_PRIVATE_TMP}" && AH_BWRAP+=(--bind "${AH_PRIVATE_TMP}" /tmp)
  fi
}

#######################################
# Exports the same variables as scripts/env/common.sh + host_env.sh +
# agentic_humanoids.common.gpu (isaac_env + jax_env) for a job pinned to one GPU,
# and the per-script GPU variables the repo wrappers read.
# Arguments:
#   GPU index.
#######################################
ah_export_job_env() {
  local gpu="$1"
  export CUDA_VISIBLE_DEVICES="${gpu}"
  export CUDA_DEVICE_ORDER=PCI_BUS_ID
  export OMNI_KIT_ACCEPT_EULA=YES
  export WANDB_MODE=disabled
  export XLA_PYTHON_CLIENT_PREALLOCATE=false
  export MUJOCO_GL=egl
  # run_sonic_eval.sh / run_trajgen_task.sh / smoke tests read these and would
  # otherwise override CUDA_VISIBLE_DEVICES with their another host defaults (8/9).
  export AH_GPU="${gpu}" SONIC_GPU="${gpu}" TRAJGEN_GPU="${gpu}" DC_GPU="${gpu}"
  # <repo>/.tmp with symlinks resolved (a code snapshot's .tmp links back to it); see scripts/env/tmpdir.sh.
  TMPDIR="$(ah_job_tmpdir "${AH_ROOT}")" || return 1
  export TMPDIR
  touch /tmp/isaaclab_app_launcher.lock 2>/dev/null || true
  chmod 666 /tmp/isaaclab_app_launcher.lock 2>/dev/null || true
}

# ---------------------------------------------------------------------------
# Opt-in GPU sharing between jobs of THIS repository (AH_GPU_SHARE).
# Nothing below runs unless run_job.sh sees AH_GPU_SHARE set, except
# ah_job_register, which only writes a small file under <repo>/.tmp/run_job/.
# ---------------------------------------------------------------------------

# GPU memory that the listed compute processes may leave unexplained (driver
# reserve). Seen on the GPU host at write time: 2-3 MiB on idle GPUs, 10-24 MiB
# above the per-process sum on busy ones. More than this hints at a process
# nvidia-smi does not list (e.g. another container), so sharing refuses.
readonly AH_SHARE_MAX_UNACCOUNTED_MIB=512
# Seconds to wait for another run_job.sh that is launching on the same GPU.
readonly AH_SHARE_LOCK_WAIT_S=60

# procfs root. Only the unit tests change it (fake /proc trees); never set it
# for real jobs.
AH_PROC="${AH_TEST_PROC_ROOT:-/proc}"

#######################################
# Prints field <n> (numbering of proc(5), e.g. 6 = session id, 22 = start
# time in clock ticks) of ${AH_PROC}/<pid>/stat. Parses after the last ')' so
# process names with spaces or brackets do not shift the fields.
# Arguments:
#   pid, field number (>= 3).
# Outputs:
#   The field on stdout; returns 1 if the process or field does not exist.
# Example:
#   ah_proc_stat_field $$ 6     # -> the session id of this shell, e.g. 4711
#######################################
ah_proc_stat_field() {
  local pid="$1" n="$2" stat rest value
  local -a fields
  stat="$(cat "${AH_PROC}/${pid}/stat" 2>/dev/null)" || return 1
  [[ "${stat}" == *") "* ]] || return 1
  rest="${stat##*) }"
  read -r -a fields <<<"${rest}"
  value="${fields[$((n - 3))]:-}"
  [[ -n "${value}" ]] || return 1
  echo "${value}"
}

#######################################
# Succeeds only if process <pid> belongs to THIS repository checkout. Both
# must hold (the same unix user also runs other projects, so uid proves
# nothing):
#   1. its working directory (${AH_PROC}/<pid>/cwd) resolves to the repo root
#      or a directory below it (a sibling such as <root>2 does not count), or
#      to the resolved target of a symlink that sits directly in the root, or
#      a directory below that target. A code snapshot links runs/, submodules/,
#      .envs/, ... back to the repository (scripts/eval/snapshot_code.sh), and
#      its SONIC jobs boot with the cwd there (SONIC_DIR under submodules/,
#      Hydra's run dir under runs/). A link whose target is / or contains the
#      root is ignored, so no link widens this test to a parent of the root;
#   2. its environment has AH_ROOT resolving to the same repo root (run_job.sh
#      exports AH_ROOT into every job, so all its jobs carry it). This is what
#      keeps checkouts apart: a snapshot's jobs and the repository's jobs can
#      both work under the repository's runs/, but only one of them carries
#      this root, so each stays foreign to the other.
# A process that cannot be inspected (other user, other pid namespace, gone)
# is NOT ours.
# Arguments:
#   pid as printed by nvidia-smi.
# Globals:
#   AH_PID_REASON  (output) why it is not ours; empty on success.
# Returns:
#   0 ours, 1 not ours.
# Example (repo root R, a job started by run_job.sh with pid 1234):
#   ah_pid_is_ours 1234        # -> returns 0
#   ah_pid_is_ours 999         # other_job job: returns 1,
#                              # AH_PID_REASON="cwd '/x/other_job' is outside R"
#   AH_ROOT=R/.snapshots/m4_<hash> ah_pid_is_ours 1300
#                              # that snapshot's SONIC job booting in R/runs/...
#                              # (reached through its runs link): returns 0
#######################################
ah_pid_is_ours() {
  local pid="$1" root cwd env_root link target in_tree=""
  AH_PID_REASON=""
  if ! [[ "${pid}" =~ ^[0-9]+$ ]]; then
    AH_PID_REASON="pid '${pid}' is not a number"
    return 1
  fi
  root="$(readlink -f -- "${AH_ROOT}" 2>/dev/null || true)"
  if [[ -z "${root}" || "${root}" == "/" ]]; then
    AH_PID_REASON="cannot resolve the repo root '${AH_ROOT}'"
    return 1
  fi
  if [[ ! -d "${AH_PROC}/${pid}" ]]; then
    AH_PID_REASON="not visible in ${AH_PROC} (other pid namespace or exited)"
    return 1
  fi
  cwd="$(readlink -f -- "${AH_PROC}/${pid}/cwd" 2>/dev/null || true)"
  case "${cwd}" in
    "${root}" | "${root}"/*) in_tree="${root}" ;;
  esac
  if [[ -z "${in_tree}" && -n "${cwd}" ]]; then
    # Directories the root's own top-level links point to (a snapshot's data dirs); see rule 1 above.
    for link in "${root}"/* "${root}"/.[!.]* "${root}"/..?*; do
      [[ -L "${link}" && -d "${link}" ]] || continue
      target="$(readlink -e -- "${link}" 2>/dev/null || true)"
      [[ -n "${target}" && "${target}" != "/" ]] || continue
      case "${root}/" in "${target}"/*) continue ;; esac # the target is the root or a parent of it
      case "${cwd}" in
        "${target}" | "${target}"/*)
          in_tree="${target}"
          break
          ;;
      esac
    done
  fi
  if [[ -z "${in_tree}" ]]; then
    AH_PID_REASON="cwd '${cwd:-unreadable}' is outside ${root}"
    return 1
  fi
  env_root="$( (tr '\0' '\n' <"${AH_PROC}/${pid}/environ" | grep -m 1 '^AH_ROOT=') 2>/dev/null || true)"
  env_root="${env_root#AH_ROOT=}"
  if [[ -z "${env_root}" ]]; then
    AH_PID_REASON="no AH_ROOT in its environment (not started by run_job.sh)"
    return 1
  fi
  if [[ "$(readlink -f -- "${env_root}" 2>/dev/null || true)" != "${root}" ]]; then
    AH_PID_REASON="its AH_ROOT '${env_root}' is not ${root}"
    return 1
  fi
  return 0
}

#######################################
# Prints the registry folder of run_job.sh launches on one GPU.
# Arguments:
#   GPU index.
# Example:
#   ah_job_registry_dir 4      # -> <repo>/.tmp/run_job/gpu4
#######################################
ah_job_registry_dir() {
  echo "${AH_ROOT}/.tmp/run_job/gpu$1"
}

#######################################
# Prints the pids (= session ids, run_job.sh starts each job with setsid) of
# registered jobs on one GPU that are still alive, one per line, and deletes
# entries whose process is gone or whose pid was reused (start time differs).
# Arguments:
#   GPU index.
# Example:
#   ah_job_registry_alive 4    # -> 1234   (one job started there, still running)
#######################################
ah_job_registry_alive() {
  local dir f pid want have
  dir="$(ah_job_registry_dir "$1")"
  [[ -d "${dir}" ]] || return 0
  for f in "${dir}"/*; do
    [[ -f "${f}" ]] || continue
    pid="${f##*/}"
    [[ "${pid}" =~ ^[0-9]+$ ]] || continue
    want=""
    read -r want _ <"${f}" 2>/dev/null || true
    have="$(ah_proc_stat_field "${pid}" 22 || true)"
    if [[ -n "${want}" && "${have}" == "${want}" ]]; then
      echo "${pid}"
    else
      rm -f -- "${f}"
    fi
  done
  return 0
}

#######################################
# Records a job started by run_job.sh so that later shared launches on the
# same GPU count it even before it has created a CUDA context. The entry
# <repo>/.tmp/run_job/gpu<N>/<pid> holds "<start time> <logfile>" and is
# written atomically; stale entries of that GPU are pruned. A job that has
# already exited is not recorded.
# Arguments:
#   GPU index, pid (session leader), log file.
# Returns:
#   0 recorded or nothing to record, 1 the folder could not be written.
# Example:
#   ah_job_register 4 1234 logs/x.log
#   cat .tmp/run_job/gpu4/1234      # -> 8812345 logs/x.log
#######################################
ah_job_register() {
  local gpu="$1" pid="$2" logfile="$3" dir start
  start="$(ah_proc_stat_field "${pid}" 22)" || return 0
  dir="$(ah_job_registry_dir "${gpu}")"
  mkdir -p "${dir}" || return 1
  printf '%s %s\n' "${start}" "${logfile}" >"${dir}/.${pid}.tmp" || return 1
  mv -f -- "${dir}/.${pid}.tmp" "${dir}/${pid}" || return 1
  ah_job_registry_alive "${gpu}" >/dev/null
}

#######################################
# Serialises shared launches on one GPU: opens fd 9 on
# <repo>/.tmp/run_job/gpu<N>.lock and takes an exclusive flock, waiting up to
# AH_SHARE_LOCK_WAIT_S. The lock is released when run_job.sh exits; the job
# itself must be started with 9>&- so it does not inherit it.
# Arguments:
#   GPU index.
# Returns:
#   0 locked (or flock missing: warns, continues), 1 not locked.
# Example:
#   ah_gpu_lock 4   # -> returns 0; a second run_job.sh on GPU 4 now waits
#######################################
ah_gpu_lock() {
  local gpu="$1" dir="${AH_ROOT}/.tmp/run_job"
  if ! [[ "${gpu}" =~ ^[0-9]+$ ]]; then
    ah_log "REFUSING: GPU argument '${gpu}' is not a non-negative integer"
    return 1
  fi
  if ! command -v flock >/dev/null 2>&1; then
    ah_log "WARN: flock not found; shared launches on GPU ${gpu} are not serialised"
    return 0
  fi
  mkdir -p "${dir}" || return 1
  exec 9>"${dir}/gpu${gpu}.lock" || return 1
  if ! flock -w "${AH_SHARE_LOCK_WAIT_S}" 9; then
    ah_log "REFUSING: another launch held the GPU ${gpu} lock for ${AH_SHARE_LOCK_WAIT_S} s"
    return 1
  fi
  return 0
}

#######################################
# Succeeds if ONE MORE job of this repo may run on GPU <idx> (AH_GPU_SHARE
# mode). Refuses (returns 1, reason on stderr) if:
#   * any compute process on the GPU is not ours (ah_pid_is_ours), or its pid
#     is not a number / not visible;
#   * memory.used exceeds the listed processes' sum by more than
#     AH_SHARE_MAX_UNACCOUNTED_MIB (an unlisted process may be there);
#   * no process is listed but utilisation is above AH_IDLE_MAX_UTIL;
#   * our jobs on the GPU (distinct session ids of its processes, plus jobs
#     registered by run_job.sh for this GPU that are alive but not on it yet)
#     already number <max_jobs>;
#   * free memory minus <min_free> per not-yet-visible job is below
#     <min_free> (AH_GPU_MIN_FREE_MIB, default 6000).
# Utilisation of our own jobs is not checked: sharing means it is high.
# Arguments:
#   GPU index, max jobs per GPU (positive integer).
# Returns:
#   0 may share, 1 refused / bad argument / GPU not found.
# Example (GPU 4 runs one sweep job using 3398 MiB, 20725 MiB free):
#   AH_GPU_MIN_FREE_MIB=6000 ah_gpu_check_share 4 2   # -> returns 0, logs
#     "GPU 4 shareable: 1 of our jobs (max 2; 0 starting), 20725 MiB free (min 6000), no foreign process"
#   ah_gpu_check_share 8 2      # other_job on GPU 8 -> returns 1, logs
#     "REFUSING: GPU 8 has a process that is not ours: pid 1044025 ..."
#######################################
ah_gpu_check_share() {
  local idx="$1" max_jobs="$2" min_free="${AH_GPU_MIN_FREE_MIB:-6000}"
  local count uuid used free util apps_raw apps line app_uuid pid mem name
  local sid sum=0 n_apps=0 pending=0 unaccounted eff_free p
  local -A sessions=()
  if ! [[ "${idx}" =~ ^[0-9]+$ ]]; then
    ah_log "REFUSING: GPU argument '${idx}' is not a non-negative integer"
    return 1
  fi
  if ! [[ "${max_jobs}" =~ ^[1-9][0-9]*$ ]]; then
    ah_log "REFUSING: max jobs per GPU '${max_jobs}' is not a positive integer"
    return 1
  fi
  if ! [[ "${min_free}" =~ ^[0-9]+$ ]]; then
    ah_log "REFUSING: AH_GPU_MIN_FREE_MIB '${min_free}' is not a non-negative integer"
    return 1
  fi
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    ah_log "REFUSING: nvidia-smi not found"
    return 1
  fi
  count="$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l)"
  if (( idx >= count )); then
    ah_log "REFUSING: GPU ${idx} does not exist (host has ${count} GPUs, indices 0..$((count - 1)))"
    return 1
  fi
  uuid="$(ah_gpu_field "${idx}" uuid)"
  used="$(ah_gpu_field "${idx}" memory.used)"
  free="$(ah_gpu_field "${idx}" memory.free)"
  util="$(ah_gpu_field "${idx}" utilization.gpu)"
  if [[ -z "${uuid}" ]] || ! [[ "${used}" =~ ^[0-9]+$ && "${free}" =~ ^[0-9]+$ ]]; then
    ah_log "REFUSING: GPU ${idx}: cannot read uuid/memory (uuid='${uuid}' used='${used}' free='${free}')"
    return 1
  fi
  if ! apps_raw="$(nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory,process_name \
      --format=csv,noheader,nounits 2>/dev/null)"; then
    ah_log "REFUSING: GPU ${idx}: nvidia-smi could not list compute processes"
    return 1
  fi
  apps="$(grep -F "${uuid}" <<<"${apps_raw}" || true)"
  while IFS= read -r line; do
    [[ -n "${line}" ]] || continue
    IFS=, read -r app_uuid pid mem name <<<"${line}"
    pid="${pid//[[:space:]]/}"
    mem="${mem//[[:space:]]/}"
    name="${name# }"
    if ! ah_pid_is_ours "${pid}"; then
      ah_log "REFUSING: GPU ${idx} has a process that is not ours: pid ${pid} (${name}, ${mem} MiB): ${AH_PID_REASON}"
      return 1
    fi
    n_apps=$((n_apps + 1))
    [[ "${mem}" =~ ^[0-9]+$ ]] && sum=$((sum + mem))
    sid="$(ah_proc_stat_field "${pid}" 6 || echo "pid${pid}")"
    sessions["${sid}"]=1
  done <<<"${apps}"
  unaccounted=$((used - sum))
  if (( unaccounted > AH_SHARE_MAX_UNACCOUNTED_MIB )); then
    ah_log "REFUSING: GPU ${idx} uses ${used} MiB but its listed processes only ${sum} MiB (limit ${AH_SHARE_MAX_UNACCOUNTED_MIB} MiB unexplained); an unlisted process may be running"
    return 1
  fi
  if (( n_apps == 0 )) && [[ "${util}" =~ ^[0-9]+$ ]] && (( util > AH_IDLE_MAX_UTIL )); then
    ah_log "REFUSING: GPU ${idx} has ${util}% utilisation but no listed process (idle limit ${AH_IDLE_MAX_UTIL}%)"
    return 1
  fi
  for p in $(ah_job_registry_alive "${idx}"); do
    if [[ -z "${sessions[${p}]:-}" ]]; then
      pending=$((pending + 1))
    fi
  done
  if (( ${#sessions[@]} + pending >= max_jobs )); then
    ah_log "REFUSING: GPU ${idx} already has $(( ${#sessions[@]} + pending )) of our jobs (${#sessions[@]} on the GPU, ${pending} starting; AH_GPU_SHARE=${max_jobs})"
    return 1
  fi
  eff_free=$((free - pending * min_free))
  if (( eff_free < min_free )); then
    ah_log "REFUSING: GPU ${idx} has ${free} MiB free (${eff_free} after reserving ${min_free} MiB for each of ${pending} starting jobs); need ${min_free} MiB (AH_GPU_MIN_FREE_MIB)"
    return 1
  fi
  ah_log "GPU ${idx} shareable: ${#sessions[@]} of our jobs (max ${max_jobs}; ${pending} starting), ${free} MiB free (min ${min_free}), no foreign process"
  return 0
}
