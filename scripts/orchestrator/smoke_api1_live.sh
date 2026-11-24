#!/usr/bin/env bash
#
# Live API-1 check of the reach escalation path: start the API-1 service (trajgen env, live diffusion) and run the
# smoke group `api1` (one stand press at z 1.30 with motion_source=api1 over HTTP, best-of-K ranked by API-1) on the
# SAME GPU, then stop the service. Run it as ONE job on an idle GPU (the server is started first, while the GPU is idle):
#
#   OMP_NUM_THREADS=4 scripts/remote/clifford/run_job.sh 4 logs/orch_s1_smoke_api1.log scripts/orchestrator/smoke_api1_live.sh 4
#   -> runs/orchestrator/stream1/api1/{rows.jsonl,summary.json}; server log logs/api1_server_8799.log
#
# Expect minutes: model load + first-call JAX compile of the retargeter (~2-4 min) + one K=4 stand generation (~2 min).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"
GPU="${1:?usage: smoke_api1_live.sh <gpu> [port]}"
PORT="${2:-8799}"
URL="http://127.0.0.1:${PORT}"
services/motiongen_server/start_server.sh "${GPU}" "${PORT}" || { echo "[smoke_api1] server did not start"; exit 3; }
for _ in $(seq 1 120); do  # models load in the background (/healthz ready=true when done)
  if curl -s "${URL}/healthz" | grep -q '"ready": *true'; then break; fi
  sleep 5
done
curl -s "${URL}/healthz"; echo
.envs/sonic/bin/python scripts/orchestrator/smoke_stream1.py --group api1 --api1-url "${URL}" --out runs/orchestrator/stream1/api1
rc=$?
services/motiongen_server/stop_server.sh "${PORT}" || true
exit "${rc}"
