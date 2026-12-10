#!/usr/bin/env bash
# M3 free_motion acceptance on ONE idle GPU: API-1 service (trajgen, live DreamControl text-only generation) + the Isaac
# run (sonic, RTX camera under bwrap) sharing that GPU, then the service is stopped. The launcher itself uses no GPU;
# run it in the background:
#
#   nohup scripts/orchestrator/run_free_motion.sh 2 8797 > logs/free_motion_launcher.log 2>&1 &
#   -> runs/orchestrator/free_motion/<stamp>/{rows.jsonl, summary.json, p*_s*/video/, agent/loop.json}
#      run log logs/free_motion_run_<stamp>.log; server log logs/api1_server_<port>.log
#   last launcher lines: "FM_DIR=<out>" and "FM_EXIT=<0 ok | n failed | 3 setup>"
#
# Steps: start the API-1 service -> one K=1 free_motion warm-up request (first-call JAX compile of the retargeter) ->
# scripts/orchestrator/free_motion_run.py under AH_GPU_SHARE=2 AH_ISOLATE=bwrap on the same GPU -> stop the service.
# Env: FM_OUT (default runs/orchestrator/free_motion/<UTC stamp>), FM_ARGS (extra free_motion_run.py args, default
# "--video --agent claude_cli"). The agent run calls the local `claude` CLI: put its directory on PATH before launching.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"
GPU="${1:?usage: run_free_motion.sh <gpu> [port]}"
PORT="${2:-8797}"
URL="http://127.0.0.1:${PORT}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="${FM_OUT:-runs/orchestrator/free_motion/${STAMP}}"
mkdir -p logs "${OUT}"
RUNLOG="logs/free_motion_run_$(basename "${OUT}").log"
# this checkout's code in both envs (their editable installs may point at another checkout); run_job's GPU sharing
# recognises our jobs by AH_ROOT
export AH_ROOT="${ROOT}" PYTHONPATH="${ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
echo "FM_DIR=${OUT}"
if curl -s --max-time 3 "${URL}/healthz" > /dev/null 2>&1; then
  echo "[fm] port ${PORT} already serves; pass a free port"; echo "FM_EXIT=3"; exit 3
fi
T0=$(date +%s)
services/motiongen_server/start_server.sh "${GPU}" "${PORT}" || { echo "[fm] server did not start"; echo "FM_EXIT=3"; exit 3; }
ok=0
for _ in $(seq 1 120); do
  if curl -s "${URL}/healthz" | grep -q '"ready": *true'; then ok=1; break; fi
  sleep 5
done
curl -s "${URL}/healthz"; echo
[[ ${ok} == 1 ]] || { echo "[fm] server not ready"; services/motiongen_server/stop_server.sh "${PORT}"; echo "FM_EXIT=3"; exit 3; }
echo "[fm] server ready after $(( $(date +%s) - T0 )) s; warm-up (K=1 free_motion, first JAX compile)"
CUDA_VISIBLE_DEVICES= .envs/sonic/bin/python - "${URL}" "${OUT}" <<'PY'
import json, sys, time
from agentic_humanoids.motiongen.service.client import MotionGenClient
url, out = sys.argv[1], sys.argv[2]
t = time.time()
r = MotionGenClient(url, timeout_s=1800).generate_motion({"request_id": "fm_warmup", "skill_id": "free_motion",
                                                          "text": "a person stands still", "num_candidates": 1, "seed": 0})
d = {"state": r.state.value, "error": None if r.error is None else r.error.model_dump(mode="json"), "wall_s": time.time() - t,
     "stage_timings": r.provenance.extra.get("stage_timings")}
open(f"{out}/api1_warmup.json", "w").write(json.dumps(d, indent=1, default=str))
print("[fm] warm-up", json.dumps(d, default=str)[:600], flush=True)
PY
echo "[fm] launch Isaac run (log ${RUNLOG})"
# shellcheck disable=SC2086
AH_GPU_SHARE=2 AH_ISOLATE=bwrap scripts/remote/clifford/run_job.sh "${GPU}" "${RUNLOG}" env PYTHONPATH="${ROOT}/src" \
    AH_ROOT="${ROOT}" .envs/sonic/bin/python scripts/orchestrator/free_motion_run.py --out "${OUT}" --api1-url "${URL}" \
    --hard-exit ${FM_ARGS:---video --agent claude_cli} \
  || { echo "[fm] run_job refused"; services/motiongen_server/stop_server.sh "${PORT}"; echo "FM_EXIT=3"; exit 3; }
while ! grep -q '\[run_job\] EXIT_CODE=' "${RUNLOG}" 2>/dev/null; do sleep 15; done
rc="$(grep -o 'EXIT_CODE=[0-9]*' "${RUNLOG}" | tail -1 | cut -d= -f2)"
services/motiongen_server/stop_server.sh "${PORT}" || true
cp "logs/api1_server_${PORT}.log" "${OUT}/api1_server.log" 2>/dev/null || true
echo "[fm] total $(( $(date +%s) - T0 )) s"
echo "FM_EXIT=${rc}"
exit "${rc}"
