#!/usr/bin/env bash
# M3A scene smoke runs: one headless Isaac launch per run (SONIC robot + task scene + scripted probes), then the
# numpy analysis (scripts/sim/analyze_m3a.py). Launch it through the GPU wrapper, e.g.
#   scripts/remote/clifford/run_job.sh 7 logs/sim_m3a_smoke.log scripts/sim/run_m3a_smoke.sh [RUN_NAMES...]
# RUN_NAMES default: every run in configs/sim/m3a_smoke.yaml (tabletop ball_basket kick sit kick_demo sit_demo
# button_main button_stress). Per-run Isaac logs: runs/sim/scenes_m3a/<run>/eval/eval.log.
# Exit status: non-zero if any run exited non-zero or wrote fewer telemetry files than it has envs (after the analysis).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
PY=.envs/sonic/bin/python
mapfile -t RUNS < <("${PY}" scripts/sim/make_m3a_configs.py ${1:+--only "$@"})
FAILED=()
for line in "${RUNS[@]}"; do
  read -r name cfg motion n <<< "${line}"
  echo "[m3a] ${name}: ${n} envs, motion ${motion}"
  rm -rf "runs/sim/scenes_m3a/${name}/env"* "runs/sim/scenes_m3a/${name}/stand_env"* 2>/dev/null || true
  if ! scripts/sim/run_sim_eval.sh "${cfg}" "${motion}" "runs/sim/scenes_m3a/${name}/eval" "${n}"; then
    echo "[m3a] ${name}: FAILED, non-zero exit (see runs/sim/scenes_m3a/${name}/eval/eval.log)"
    FAILED+=("${name}")
    continue
  fi
  # Isaac can exit 0 without saving: count the telemetry files it wrote (scene runs env<e>/, probe runs stand_env<e>/)
  got=$(find "runs/sim/scenes_m3a/${name}" -mindepth 2 -maxdepth 2 -name telemetry.npz 2>/dev/null | wc -l)
  if [[ "${got}" -ne "${n}" ]]; then
    echo "[m3a] ${name}: FAILED, ${got}/${n} telemetry files written (see runs/sim/scenes_m3a/${name}/eval/eval.log)"
    FAILED+=("${name}")
  fi
done
"${PY}" scripts/sim/analyze_m3a.py --out runs/sim/scenes_m3a/summary.json
if (( ${#FAILED[@]} > 0 )); then
  echo "[m3a] ${#FAILED[@]}/${#RUNS[@]} runs FAILED: ${FAILED[*]}"
  exit 1
fi
echo "[m3a] all ${#RUNS[@]} runs wrote their telemetry"
