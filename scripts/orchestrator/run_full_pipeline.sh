#!/usr/bin/env bash
# The whole pipeline live on ONE idle GPU: Claude agent -> oracle perception on the live Isaac RTX torso camera ->
# grounding -> API-1 live generation (DreamControl diffusion, trajgen env, HTTP service) -> API-2 -> SONIC in Isaac Lab.
# Runs scripts/orchestrator/run_nl_demo.py with configs/pipeline_full.yaml under AH_GPU_SHARE=2 AH_ISOLATE=bwrap next to
# the API-1 service on the same GPU, then stops the service. This launcher itself uses no GPU; run it in the background:
#
#   nohup scripts/orchestrator/run_full_pipeline.sh 3 > logs/full_pipeline_launcher.log 2>&1 &
#   -> runs/orchestrator/full_pipeline/<stamp>/{rows.jsonl, summary.json, summary.md, <case>_s<seed>/...}
#   last launcher line: "FULL_EXIT=<run exit code | 3 setup>"
#
# Needs: the Anthropic API key in ANTHROPIC_API_KEY or in the file configs/pipeline_full.yaml names
# (agent.provider_kwargs.api_key_file), the anthropic package in the sonic env (pip install -e '.[llm]'), and the
# OmniControl checkpoint (scripts/dreamcontrol/stage_trajgen_workspace.sh). Env: FULL_OUT (output dir),
# FULL_ARGS (extra run_nl_demo.py args, e.g. "--cases play_010 direct_001"), FULL_PIPELINE (config, default
# configs/pipeline_full.yaml), AH_PRIVATE_TMP (see run_job.sh).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"
GPU="${1:?usage: run_full_pipeline.sh <gpu> [port]}"
PORT="${2:-8799}"
URL="http://127.0.0.1:${PORT}"
OUT="${FULL_OUT:-runs/orchestrator/full_pipeline/$(date -u +%Y%m%dT%H%M%SZ)}"
RUNLOG="logs/full_pipeline_$(basename "${OUT}").log"
mkdir -p logs "${OUT}"
if curl -s --max-time 3 "${URL}/healthz" > /dev/null 2>&1; then
  echo "[full] port ${PORT} already serves; pass a free port"; echo "FULL_EXIT=3"; exit 3
fi
echo "[full] out=${OUT} gpu=${GPU} port=${PORT}"
services/motiongen_server/start_server.sh "${GPU}" "${PORT}" || { echo "[full] server did not start"; echo "FULL_EXIT=3"; exit 3; }
ok=0
for _ in $(seq 1 120); do
  if curl -s "${URL}/healthz" | grep -q '"ready": *true'; then ok=1; break; fi
  sleep 5
done
[[ ${ok} == 1 ]] || { echo "[full] API-1 not ready"; services/motiongen_server/stop_server.sh "${PORT}"; echo "FULL_EXIT=3"; exit 3; }
echo "[full] warm-up: one live K=8 request (first-call JAX compile)"
CUDA_VISIBLE_DEVICES= .envs/sonic/bin/python scripts/demo_e2e/api1_request.py --transport http --url "${URL}" --mode live \
    --k 8 --target 0.30 -0.20 1.0 --json-out "${OUT}/api1_warmup.json"
# shellcheck disable=SC2086
AH_GPU_SHARE=2 AH_ISOLATE=bwrap scripts/remote/clifford/run_job.sh "${GPU}" "${RUNLOG}" env PYTHONPATH=src \
    .envs/sonic/bin/python scripts/orchestrator/run_nl_demo.py --pipeline "${FULL_PIPELINE:-configs/pipeline_full.yaml}" \
    --set "motion.api1_url=${URL}" --out "${OUT}" ${FULL_ARGS:-} \
  || { echo "[full] run_job refused"; services/motiongen_server/stop_server.sh "${PORT}"; echo "FULL_EXIT=3"; exit 3; }
while ! grep -q '\[run_job\] EXIT_CODE=' "${RUNLOG}" 2>/dev/null; do sleep 15; done
rc="$(grep -o 'EXIT_CODE=[0-9]*' "${RUNLOG}" | tail -1 | cut -d= -f2)"
services/motiongen_server/stop_server.sh "${PORT}" || true
cp "logs/api1_server_${PORT}.log" "${OUT}/api1_server.log" 2>/dev/null || true
echo "FULL_EXIT=${rc}"
exit "${rc}"
