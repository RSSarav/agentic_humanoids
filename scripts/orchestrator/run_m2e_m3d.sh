#!/usr/bin/env bash
# Orchestrator GPU experiments, sequential on ONE GPU (launch via scripts/remote/clifford/run_job.sh):
#   scripts/remote/clifford/run_job.sh 6 logs/orch_m2e_m3d.log scripts/orchestrator/run_m2e_m3d.sh [TAG] [STAGES...]
# STAGES:
#   walkup   issue 139 5x3 experiment, walk-up: the six 060.1 targets x seeds 0 1 2; C1 (open) vs C3 (closed) vs C3+S2 (closed_s2)
#   stand    issue 139 5x3 experiment, stand-in-place: 5 targets (z 0.90-1.25 m) x seeds 0 1 2; C1b vs C3 vs C3+S2
#   hold     issue 139 hold check: C3 with a 12 s generation hold, the 5 stand targets, seed 0
#   warp     issue 152: C2 drift warp (arm_reik, heading) on 3 stand + 3 walk-up targets, seed 0
#   nl       issue 081 API-3: 10 seeds, button z 1.00-1.30 m, retries off (benchmark mode), condition C3 (named)
#   nl_s2    same with the arm servo (C3+S2 = the API default since stream 1)
# Outputs: runs/integration/{closed_loop_button,drift_warp}/<stage>_<TAG>/, runs/orchestrator/m3d/nl_button_<TAG>/ (summary.json each).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
TAG="${1:-v4}"; shift || true
STAGES=("${@:-walkup stand hold warp nl}"); read -ra STAGES <<< "${STAGES[*]}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
PY=.envs/sonic/bin/python
EXP=scripts/orchestrator/run_button_experiment.py
CLB=runs/integration/closed_loop_button
STAND_PTS=(0.50 -0.25 0.90  0.50 -0.15 1.00  0.45 -0.20 1.10  0.50 -0.25 1.20  0.45 -0.15 1.25)
for s in "${STAGES[@]}"; do
  case "$s" in
    walkup) $PY $EXP --scenario walkup6 --conds open closed closed_s2 --seeds 0 1 2 --out "$CLB/walkup_${TAG}" ;;
    stand)  $PY $EXP --scenario stand --conds open closed closed_s2 --seeds 0 1 2 --points "${STAND_PTS[@]}" --out "$CLB/stand_${TAG}" ;;
    hold)   $PY $EXP --scenario stand --conds closed_hold12 --seeds 0 --points "${STAND_PTS[@]}" --out "$CLB/hold12_${TAG}" ;;
    warp)   $PY $EXP --scenario stand --conds warp_arm warp_heading --seeds 0 --points "${STAND_PTS[@]:0:9}" \
              --out "runs/integration/drift_warp/stand_${TAG}"
            $PY $EXP --scenario walkup6 --conds warp_arm warp_heading --seeds 0 --targets bp_0 bp_10 bp_11 \
              --out "runs/integration/drift_warp/walkup_${TAG}" ;;
    nl)     $PY scripts/orchestrator/run_nl_button.py --benchmark --condition C3 --out "runs/orchestrator/m3d/nl_button_${TAG}" ;;
    nl_s2)  $PY scripts/orchestrator/run_nl_button.py --benchmark --condition C3+S2 --out "runs/orchestrator/m3d/nl_button_${TAG}_s2" ;;
    *) echo "unknown stage $s" >&2; exit 2 ;;
  esac
done
