#!/usr/bin/env bash
# M4 headline benchmarks (protocol v1 + amendments 1-3): CAND -> E1 -> E3 -> E2 -> E4 -> ABL, each sweep through the sweep
# runner, then analysis + figures. Worker jobs are packed: up to --share of THIS checkout's jobs per GPU (run_job.sh AH_GPU_SHARE);
# a GPU that runs any other process (another project of the same unix user included) is refused and retried later.
#
# Usage (backgrounds itself; progress in logs/eval_m4_driver.log, one "[m4] STAGE <name> DONE rc=<n>" line per stage):
#   scripts/eval/run_m4_benchmarks.sh [--variant all|right] [--seeds 3|5] [--gpus 4,5,6,7,9] [--share 2] [STAGE ...]
#   scripts/eval/run_m4_benchmarks.sh --plan --variant right --seeds 5       # print counts + wall-time estimate, launch nothing
#   scripts/eval/run_m4_benchmarks.sh --foreground E3                        # run in this shell
#
# Grid variant (amendment 2, grid v2 = cells API-2's own workspace query accepts; chosen at the code freeze):
#   all   = every grid-v2 cell (22: 14 right-hand + 8 left-hand; needs left-hand presses in API-2)   profiles m4a<seeds>, m4ha
#   right = right-hand cells only (14)                                                              profiles m4r<seeds>, m4hr
# Stages (exp dirs runs/<EXP>_<profile>; P = m4<a|r><3|5> (DR on + off), PH = m4h<a|r> (DR on, 5 seeds)):
#   CAND API-1 live K = 8 candidate sets of EVERY generated-motion arm below (amendment 3), one request per (cell, seed,
#        skill), shared by all arms (scripts/eval/precompute_candidates.py launch; trajgen env, idle GPUs only; must finish
#        before E1: a run without its stored set is refused at preflight). right: 104 requests (3 seeds) / 140 (5);
#        all: 128 / 180 (+ 24 / 40 left-hand stand units with no generated motion -> the all variant is refused at preflight
#        until API-2 serves left-hand API-1 clips). Alias: E2C.
#   E1   E1 P: arms A (C1 walk-up), Ab (C1b), B (C3), BS (C3+S2)       all: 528 runs (3 seeds) / 880 (5); right: 336 / 560
#   E3   E3 P: arm G (C5 IK-only); arm B copied from runs/E1_P (--reuse-from)
#   E2   E2 PH: arm H, every one of K = 8 stored candidates; 10 right-hand cells x 5 seeds x DR on = 400 runs
#   E4   E4 PH: arms A, B under isotropic target noise sigma {0,1,2,4,8} cm; 10 cells x 5 seeds x DR on = 500 runs
#        (motion bank, explicitly: E4.yaml motion_source_override, the stored sets are true-target)
#   ABL  ABL P: arm B copied from runs/E1_P + arm D (C3p, RTX torso camera under bwrap); 10 cells x seeds x DR on/off
# Estimate (measured per-run times, 5 GPUs x 2 jobs): .envs/sonic/bin/python -m agentic_humanoids.eval.m4_plan --matrix
# Example output: logs/eval_m4_driver.log ends with "[m4] ALL DONE"; runs/E1_m4a3/_analysis/report.md, runs/E1_m4a3/_figures/*.png
# Frozen code: run the copy of this script inside a code snapshot (scripts/eval/snapshot_code.sh): ROOT is then the snapshot
# root, and src/ + configs/ come from it (PYTHONPATH, AH_ROOT) while runs/, logs/, assets/, .envs/ are links to the repo's.
set -uo pipefail
SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"
export AH_ROOT="${ROOT}"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
PY="${AH_PYTHON:-.envs/sonic/bin/python}"
GPUS="4,5,6,7,9"
VARIANT="all"
SEEDS=3
SHARE=2
FG=0
PLAN=0
STAGES=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpus) GPUS="$2"; shift 2 ;;
    --variant) VARIANT="$2"; shift 2 ;;
    --seeds) SEEDS="$2"; shift 2 ;;
    --share) SHARE="$2"; shift 2 ;;
    --foreground) FG=1; shift ;;
    --plan) PLAN=1; shift ;;
    *) STAGES+=("$1"); shift ;;
  esac
done
[[ "${VARIANT}" == "all" || "${VARIANT}" == "right" ]] || { echo "--variant must be all or right" >&2; exit 2; }
[[ "${SEEDS}" == "3" || "${SEEDS}" == "5" ]] || { echo "--seeds must be 3 or 5" >&2; exit 2; }
[[ "${SHARE}" =~ ^[1-9][0-9]*$ ]] || { echo "--share must be a positive integer" >&2; exit 2; }
P="m4${VARIANT:0:1}${SEEDS}"   # E1 / E3 / ABL profile (same rule as agentic_humanoids.eval.m4_plan.profiles_for)
PH="m4h${VARIANT:0:1}"         # E2 / E4 profile
[[ ${#STAGES[@]} -eq 0 ]] && STAGES=(CAND E1 E3 E2 E4 ABL)
if [[ "${PLAN}" -eq 1 ]]; then
  exec "${PY}" -m agentic_humanoids.eval.m4_plan --variant "${VARIANT}" --seeds "${SEEDS}" --gpus "${GPUS}" --jobs-per-gpu "${SHARE}"
fi
LOG="logs/eval_m4_driver.log"
mkdir -p logs
if [[ "${FG}" -eq 0 ]]; then
  nohup setsid "${SELF}" --foreground --gpus "${GPUS}" --variant "${VARIANT}" --seeds "${SEEDS}" --share "${SHARE}" "${STAGES[@]}" \
    >>"${LOG}" 2>&1 </dev/null &
  echo "m4 driver started (pid $!): stages ${STAGES[*]}, profiles ${P}/${PH}, GPUs ${GPUS} x ${SHARE}; log ${LOG}"
  exit 0
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
NPROC=$(( $(awk -F, '{print NF}' <<<"${GPUS}") * SHARE ))
say() { echo "[m4] $(date +%H:%M:%S) $*"; }
sweep() {  # sweep EXP PROFILE [args...]
  local exp="$1" prof="$2"; shift 2
  say "sweep ${exp}/${prof} $*"
  "${PY}" -m agentic_humanoids.eval.sweep run "${exp}" --profile "${prof}" --gpus "${GPUS}" --max-procs "${NPROC}" \
    --set "jobs_per_gpu=${SHARE}" "$@"
}
post() {  # post EXP_DIR
  "${PY}" -m agentic_humanoids.eval.analysis "$1" && scripts/eval/make_figures.sh "$1" --dr all
}
say "variant ${VARIANT}, ${SEEDS} seeds: profiles ${P} (E1/E3/ABL), ${PH} (E2/E4); GPUs ${GPUS} x ${SHARE} jobs = ${NPROC} processes"
for st in "${STAGES[@]}"; do
  rc=0
  case "${st}" in
    E1)  sweep E1 "${P}" --arms A,Ab,B,BS || rc=$?; post "runs/E1_${P}" || rc=$? ;;
    E3)  sweep E3 "${P}" --reuse-from "runs/E1_${P}" || rc=$?; post "runs/E3_${P}" || rc=$? ;;
    CAND|E2C) "${PY}" scripts/eval/precompute_candidates.py launch --variant "${VARIANT}" --seeds "${SEEDS}" --gpus "${GPUS}" || rc=$? ;;
    E2)  sweep E2 "${PH}" || rc=$?; post "runs/E2_${PH}" || rc=$? ;;
    E4)  sweep E4 "${PH}" --arms A,B || rc=$?; post "runs/E4_${PH}" || rc=$? ;;
    ABL) sweep ABL "${P}" --arms B --reuse-from "runs/E1_${P}" || rc=$?
         AH_ISOLATE=bwrap sweep ABL "${P}" --arms B,D --set isolate=bwrap --set backends.execute_skill.runtime.perception_pose=true \
           --set backends.execute_skill.hard_exit=true || rc=$?
         post "runs/ABL_${P}" || rc=$? ;;
    *) say "unknown stage ${st}"; rc=2 ;;
  esac
  say "STAGE ${st} DONE rc=${rc}"
done
say "ALL DONE"
