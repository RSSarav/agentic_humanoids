#!/usr/bin/env bash
#
# Prints one line per job started by launch.sh: state, GPU, pid, iteration, mean reward, mean
# episode length, the task's lift term, speed, elapsed and estimated remaining time, and the
# newest checkpoint. Reads only the jobs' own log, pid and meta files.
#
# Usage (on the training host):
#   DC_TRAIN_ROOT=/abs/dir scripts/training/dreamcontrol/status.sh [run...]
#
# Columns:
#   state      running | exit=<code> (finished) | dead (no exit line: killed or crashed hard)
#   iter       rsl_rl "Learning iteration <done>/<total>"
#   reward     rsl_rl "Mean reward" (mean return of the last 100 finished episodes)
#   ep_len     rsl_rl "Mean episode length" in steps (one step = 0.02 s)
#   lift       "Episode_Reward/object_above_threshold*": weight 0.1 x the fraction of the
#              episode the object was lifted with the hand closed; 0 = never lifted. This is the
#              only success signal in the training log (the success COUNT needs ah_eval.py).
#   steps/s    environment steps per second of the last iteration
#   remaining  rsl_rl's ETA, h:mm:ss (mean iteration time so far x iterations left)
#
# Example:
#   status.sh
#   run   state    gpu  pid     iter       reward  ep_len  lift    steps/s  elapsed  remaining  checkpoint
#   cube  running  4    12345   120/5000   18.42   512.3   0.0123  61000    0h14m    09:02:11   model_100.pt
#   (the values above show the format only)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/training/dreamcontrol/env.sh
source "${SCRIPT_DIR}/env.sh"

hm() { # seconds -> 1h02m
  local s="${1%.*}"
  [[ "${s}" =~ ^[0-9]+$ ]] || { echo "-"; return; }
  printf '%dh%02dm' $((s / 3600)) $(((s % 3600) / 60))
}

meta() { # file key
  sed -n "s/^$2=//p" "$1" | head -n 1
}

last_value() { # log, awk pattern on the label -> last value on such a line
  tail -n 400 "$1" | awk -v pat="$2" -F': *' '$0 ~ pat {v = $NF} END {print (v == "" ? "-" : v)}'
}

row() {
  local run="$1" log="${DC_LOGS}/$1.log" meta_file="${DC_LOGS}/$1.meta" pid_file="${DC_LOGS}/$1.pid"
  [[ -f "${log}" && -f "${meta_file}" ]] || { echo "${run} (no log/meta)"; return; }
  local pid state now elapsed
  pid="$(cat "${pid_file}" 2>/dev/null || echo -)"
  if kill -0 -- "-${pid}" 2>/dev/null; then
    state=running
    now="$(date +%s)"
  else
    state="$(sed -n 's/^\[dc-train\] EXIT_CODE=\([0-9]*\).*/exit=\1/p' "${log}" | tail -n 1)"
    state="${state:-dead}"
    now="$(stat -c %Y "${log}")"
  fi
  elapsed=$((now - $(meta "${meta_file}" started_epoch)))

  local iter reward ep_len lift speed eta run_dir ckpt=-
  iter="$(tail -n 400 "${log}" | sed -n 's/.*Learning iteration \([0-9]*\/[0-9]*\).*/\1/p' | tail -n 1)"
  reward="$(last_value "${log}" 'Mean reward:')"
  ep_len="$(last_value "${log}" 'Mean episode length:')"
  lift="$(last_value "${log}" 'Episode_Reward/object_above_threshold')"
  speed="$(tail -n 400 "${log}" | sed -n 's/.*Computation: \([0-9]*\) steps\/s.*/\1/p' | tail -n 1)"
  eta="$(tail -n 400 "${log}" | sed -n 's/.*ETA: *\([0-9:]*\).*/\1/p' | tail -n 1)"
  run_dir="$(sed -n 's/^Exact experiment name requested from command line: //p' "${log}" | head -n 1)"
  if [[ -n "${run_dir}" ]]; then
    ckpt="$(find "${DC_SRC}/Training/logs/rsl_rl" -path "*/${run_dir}/model_*.pt" -printf '%T@ %f\n' \
      2>/dev/null | sort -n | tail -n 1 | cut -d' ' -f2)"
  fi
  printf '%-22s %-8s %-3s %-8s %-10s %-9s %-7s %-7s %-8s %-8s %-9s %s\n' \
    "${run}" "${state}" "$(meta "${meta_file}" gpu)" "${pid}" "${iter:--}" "${reward}" "${ep_len}" \
    "${lift}" "${speed:--}" "$(hm "${elapsed}")" "${eta:--}" "${ckpt:--}"
}

main() {
  local -a runs=("$@")
  if [[ ${#runs[@]} -eq 0 ]]; then
    local f
    for f in "${DC_LOGS}"/*.meta; do
      [[ -f "${f}" ]] && runs+=("$(basename "${f}" .meta)")
    done
  fi
  printf '%-22s %-8s %-3s %-8s %-10s %-9s %-7s %-7s %-8s %-8s %-9s %s\n' \
    run state gpu pid iter reward ep_len lift steps/s elapsed remaining checkpoint
  local run
  for run in ${runs[@]+"${runs[@]}"}; do
    row "${run}"
  done
}

main "$@"
