#!/usr/bin/env bash
#
# Laptop-side cluster workflow: code is written locally, reaches the cluster ONLY through GitHub (commit, push, pull on
# the cluster), GPU jobs run there through scripts/remote/clifford/run_job.sh, and outputs come back into ./outputs/.
# Never copies the repository. Host names and paths live in configs/cluster.env (git-ignored; template
# configs/cluster.example.env).
#
# Usage (from anywhere in the local checkout):
#   scripts/cluster/ah_remote.sh sync                     # push the current branch, then `git pull --ff-only` on the cluster
#   scripts/cluster/ah_remote.sh gpus                     # idle GPUs on the cluster (nvidia-smi)
#   scripts/cluster/ah_remote.sh exec <cmd...>            # run a (CPU) command in the cluster checkout, output streamed back
#   scripts/cluster/ah_remote.sh run <name> [--gpu N|auto] -- <cmd...>
#                                                         # sync, then run_job.sh on one idle GPU -> logs/<name>.log there
#   scripts/cluster/ah_remote.sh status <name>            # last log lines and the EXIT_CODE once finished
#   scripts/cluster/ah_remote.sh wait <name> [timeout_s]  # block until the job's log has "[run_job] EXIT_CODE=", print it
#   scripts/cluster/ah_remote.sh fetch [path...]          # rsync paths (default: logs/ runs/ui/) into outputs/<host>/
#   scripts/cluster/ah_remote.sh help
#
# Options: AH_CLUSTER=<name> picks a second cluster block from cluster.env (AH_CLUSTER_<NAME>_HOST/_REPO), e.g.
#   AH_CLUSTER=clifford scripts/cluster/ah_remote.sh gpus
# fetch skips files over AH_FETCH_MAX_SIZE (default 500M); pass explicit paths to bring back a specific run.
#
# Exit codes: 0 ok, 1 command failed, 2 usage/config error, 3 sync refused (dirty tree, diverged cluster checkout).
set -uo pipefail

AH_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${AH_ROOT}" || exit 2
ENV_FILE="${AH_ROOT}/configs/cluster.env"

usage() { sed -n '3,24p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }
die() { echo "ah_remote: $*" >&2; exit "${2:-2}"; }

[[ -f "${ENV_FILE}" ]] || die "missing ${ENV_FILE#"${AH_ROOT}/"} (copy configs/cluster.example.env and fill it in)"
# shellcheck disable=SC1090
source "${ENV_FILE}"
if [[ -n "${AH_CLUSTER:-}" ]]; then
  up="$(echo "${AH_CLUSTER}" | tr '[:lower:]-' '[:upper:]_')"
  h="AH_CLUSTER_${up}_HOST"; r="AH_CLUSTER_${up}_REPO"
  [[ -n "${!h:-}" && -n "${!r:-}" ]] || die "cluster '${AH_CLUSTER}' needs ${h} and ${r} in cluster.env"
  AH_CLUSTER_HOST="${!h}"; AH_CLUSTER_REPO="${!r}"
fi
: "${AH_CLUSTER_HOST:?set AH_CLUSTER_HOST in configs/cluster.env}"
: "${AH_CLUSTER_REPO:?set AH_CLUSTER_REPO in configs/cluster.env}"
HOST_TAG="${AH_CLUSTER:-default}"
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=15 "${AH_CLUSTER_HOST}")

rsh() { "${SSH[@]}" "cd $(printf %q "${AH_CLUSTER_REPO}") && $*"; }

cmd_sync() {
  local branch; branch="$(git rev-parse --abbrev-ref HEAD)"
  [[ "${branch}" != HEAD ]] || die "detached HEAD: check out a branch first" 3
  if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
    die "uncommitted changes to tracked files: commit them first (the cluster only sees what is pushed)" 3
  fi
  git push -q origin "${branch}" || die "git push failed" 1
  local sha; sha="$(git rev-parse HEAD)"
  rsh "set -e
       if [ -n \"\$(git status --porcelain --untracked-files=no)\" ]; then echo 'cluster checkout has local edits:' >&2; git status --short --untracked-files=no >&2; exit 3; fi
       git fetch -q origin
       if [ \"\$(git rev-parse --abbrev-ref HEAD)\" != '${branch}' ]; then git checkout -q '${branch}'; fi
       git merge -q --ff-only 'origin/${branch}'
       test \"\$(git rev-parse HEAD)\" = '${sha}' || { echo \"cluster HEAD \$(git rev-parse --short HEAD) != local ${sha:0:7}\" >&2; exit 3; }
       echo \"synced ${branch} @ \$(git log -1 --format='%h %s')\"" || die "cluster sync failed" 3
}

cmd_gpus() {
  "${SSH[@]}" "nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits" |
    awk -F', ' '{s=($2<=100 && $3<=5)?"idle":"busy"; printf "gpu %s  %6s MiB  %3s%%  %s\n",$1,$2,$3,s}'
}

pick_gpu() {
  "${SSH[@]}" "nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits" |
    awk -F', ' '$2<=100 && $3<=5 {print $1}' | sort -n | tail -1
}

cmd_run() {
  local name="${1:-}"; shift || true
  [[ -n "${name}" && "${name}" != -* ]] || die "run needs a job name"
  local gpu=auto
  while [[ $# -gt 0 && "$1" != "--" ]]; do
    case "$1" in --gpu) gpu="$2"; shift 2 ;; *) die "unknown run option: $1" ;; esac
  done
  [[ "${1:-}" == "--" ]] && shift
  [[ $# -gt 0 ]] || die "run needs a command after --"
  cmd_sync
  if [[ "${gpu}" == auto ]]; then gpu="$(pick_gpu)"; [[ -n "${gpu}" ]] || die "no idle GPU on ${HOST_TAG}" 1; fi
  local q=""; for a in "$@"; do q+=" $(printf %q "$a")"; done
  rsh "mkdir -p logs && printf '%s\t%s\t%s\t%s\n' \"\$(date -u +%FT%TZ)\" '${name}' '${gpu}' \"\$(git rev-parse --short HEAD)\" >> logs/jobs.tsv &&
       scripts/remote/clifford/run_job.sh ${gpu} logs/${name}.log${q}" || die "run_job refused or failed" 1
  echo "job ${name} on gpu ${gpu}: scripts/cluster/ah_remote.sh wait ${name}"
}

cmd_status() {
  local name="${1:?status needs a job name}"
  rsh "tail -n ${AH_TAIL:-15} logs/${name}.log 2>/dev/null || echo 'no log logs/${name}.log'"
}

cmd_wait() {
  local name="${1:?wait needs a job name}" timeout="${2:-7200}" t=0 line
  while (( t < timeout )); do
    line="$(rsh "grep -a '\\[run_job\\] EXIT_CODE=' logs/${name}.log 2>/dev/null | tail -1")"
    if [[ -n "${line}" ]]; then echo "${line}"; [[ "${line}" == *"EXIT_CODE=0"* ]]; return; fi
    sleep 20; t=$((t + 20))
  done
  die "timed out after ${timeout}s waiting for ${name}" 1
}

cmd_fetch() {
  local dest="${AH_ROOT}/outputs/${HOST_TAG}" paths=("$@")
  [[ ${#paths[@]} -gt 0 ]] || paths=(logs/ runs/ui/)
  mkdir -p "${dest}"
  local p
  for p in "${paths[@]}"; do
    p="${p#./}"
    mkdir -p "${dest}/$(dirname "${p%/}")"
    rsync -az --max-size="${AH_FETCH_MAX_SIZE:-500M}" -e "ssh -o BatchMode=yes" \
      "${AH_CLUSTER_HOST}:${AH_CLUSTER_REPO}/${p}" "${dest}/$(dirname "${p%/}")/" ||
      echo "ah_remote: could not fetch ${p}" >&2
  done
  echo "outputs in ${dest#"${AH_ROOT}/"}"
}

sub="${1:-help}"; shift || true
case "${sub}" in
  sync) cmd_sync ;;
  gpus) cmd_gpus ;;
  exec) [[ $# -gt 0 ]] || die "exec needs a command"; q=""; for a in "$@"; do q+=" $(printf %q "$a")"; done; rsh "${q}" ;;
  run) cmd_run "$@" ;;
  status) cmd_status "$@" ;;
  wait) cmd_wait "$@" ;;
  fetch) cmd_fetch "$@" ;;
  help|-h|--help) usage ;;
  *) usage; exit 2 ;;
esac
