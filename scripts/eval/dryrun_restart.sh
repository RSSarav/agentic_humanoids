#!/usr/bin/env bash
#
# Restart-safety dry run of the sweep runner (issue 094) through the REAL scripts/remote/clifford/run_job.sh: a stub sweep
# (E3 tiny, 16 runs, 1 s each, one worker process) is started, its LAUNCHER is SIGKILLed after a few runs (the run_job.sh
# worker lives on: nohup setsid), then the sweep is restarted twice: with --orphans refuse (must exit 2 while the orphan
# runs) and with the default --orphans wait (waits for the orphan, then resumes). A trace file records every executed run;
# the check at the end requires 16 lines with 16 distinct run ids (each run executed exactly once). Outcomes are SYNTHETIC.
#
# Usage:  scripts/eval/dryrun_restart.sh [GPU]          (default 8)
#         nohup scripts/eval/dryrun_restart.sh 8 > logs/eval_dryrun_restart.log 2>&1 &
# Output: runs/eval/dryrun_restart/E3/{status.json,_jobs,_workers,...}, runs/eval/dryrun_restart/trace.txt,
#         worker log logs/eval_dryrun_restart_E3_L01_j000.log (ends with "[run_job] EXIT_CODE=0")
set -euo pipefail
ROOT="${AH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "${ROOT}"
GPU="${1:-8}"
PY="${AH_PYTHON:-.envs/sonic/bin/python}"
OUT=runs/eval/dryrun_restart
rm -rf "${OUT}"
mkdir -p "${OUT}" logs
ARGS=(run E3 --profile tiny --backend stub --exp-dir "${OUT}/E3" --gpus "${GPU}" --max-procs 1 --set poll_s=1
      --set runs_per_job=16 --set backends.stub.sleep_s=1.0 --set "backends.stub.trace_file=${OUT}/trace.txt"
      --set log_prefix=eval_dryrun_restart_)
echo "[restart] launch 1 (runjob launcher) on GPU ${GPU}"
"${PY}" -m agentic_humanoids.eval.sweep "${ARGS[@]}" --launcher runjob > logs/eval_dryrun_restart_launch1.log 2>&1 &
LPID=$!
for _ in $(seq 1 300); do
  n=$(grep -l '"status": "ok"' "${OUT}"/E3/*/manifest.json 2>/dev/null | wc -l || true)
  [[ "${n}" -ge 3 ]] && break
  sleep 0.5
done
kill -9 "${LPID}"
wait "${LPID}" 2>/dev/null || true
echo "[restart] launcher ${LPID} SIGKILLed after ${n} ok runs; live workers:"
"${PY}" -c "from agentic_humanoids.eval.rundir import live_workers; import sys; print(live_workers(sys.argv[1]))" "${OUT}/E3"
set +e
"${PY}" -m agentic_humanoids.eval.sweep "${ARGS[@]}" --launcher runjob --orphans refuse
echo "[restart] --orphans refuse exit code: $? (expected 2)"
t0=$(date +%s)
"${PY}" -m agentic_humanoids.eval.sweep "${ARGS[@]}" --launcher runjob
rc=$?
set -e
echo "[restart] --orphans wait exit code: ${rc}, $(( $(date +%s) - t0 )) s (waited for the orphan, then resumed)"
"${PY}" - "${OUT}" <<'EOF'
import json, sys
from collections import Counter
from pathlib import Path
out = Path(sys.argv[1])
ids = [ln.split()[0] for ln in (out / "trace.txt").read_text().splitlines()]
c = Counter(ids)
st = json.loads((out / "E3" / "status.json").read_text())
print(f"[restart] executions: {len(ids)}, distinct runs: {len(c)}, max executions per run: {max(c.values())}; final counts {st['counts']}")
print("[restart] PASS" if len(ids) == len(c) == 16 and st["counts"].get("ok") == 16 else "[restart] FAIL")
EOF
