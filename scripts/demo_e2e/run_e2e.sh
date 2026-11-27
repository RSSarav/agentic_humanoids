#!/usr/bin/env bash
# End-to-end demo run on ONE idle GPU: API-1 service (trajgen, live diffusion) + API-3 run in Isaac Lab (sonic, RTX camera,
# bwrap) sharing that GPU, then the service is stopped. This launcher itself uses no GPU; run it in the background:
#
#   nohup scripts/demo_e2e/run_e2e.sh 3 > logs/demo_e2e_launcher.log 2>&1 &
#   -> runs/demo/e2e/<stamp>/{summary.json, api1_warmup.json, attempt*/...}; logs/demo_e2e_run_<stamp>.log
#   last launcher lines: "E2E_DIR=runs/demo/e2e/<stamp>" and "E2E_EXIT=<0 succeeded | 1 failed | 3 setup>"
#
# Steps: start the API-1 service (models ~20 s) -> one K=8 live warm-up request (first-call JAX compile; also the "API-1
# live over HTTP" timing) -> scripts/demo_e2e/run_e2e.py under AH_GPU_SHARE=2 AH_ISOLATE=bwrap on the same GPU -> stop.
# Env: E2E_OUT (default runs/demo/e2e/<UTC stamp>), E2E_ARGS (extra run_e2e.py args), E2E_SKIP_WARMUP=1.
# Demo clips (perception method per clip, demo-only lens, perception step images for the clip inset):
#   E2E_ARGS="--perception hsv_ransac --camera-overlay configs/demo/camera_f420.yaml --save-steps" \
#     nohup scripts/demo_e2e/run_e2e.sh 4 8801 > logs/demo_e2e_clipA_launcher.log 2>&1 &
#   E2E_ARGS="--perception hybrid --camera-overlay configs/demo/camera_f420.yaml --save-steps" \
#     nohup scripts/demo_e2e/run_e2e.sh 5 8802 > logs/demo_e2e_clipB_launcher.log 2>&1 &
# Concurrent launches are safe: each claims its own output directory (<stamp>_2, _3, ... when two start in the same
# second) and its own run log (logs/demo_e2e_run_<output dir name>.log), and a port that already answers is refused,
# so give each concurrent launch its own port.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"
GPU="${1:?usage: run_e2e.sh <gpu> [port]}"
PORT="${2:-8799}"
URL="http://127.0.0.1:${PORT}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p logs runs/demo/e2e
if [[ -n "${E2E_OUT:-}" ]]; then
  OUT="${E2E_OUT}"; mkdir -p "${OUT}"
else  # mkdir is atomic: a second launch in the same second gets <stamp>_2
  OUT="runs/demo/e2e/${STAMP}"; n=1
  until mkdir "${OUT}" 2>/dev/null; do n=$((n + 1)); OUT="runs/demo/e2e/${STAMP}_${n}"; done
fi
# The run log (and run_job's <log>.pid) must be private to this launch: the wait below ends on its EXIT_CODE line.
RUNLOG_BASE="logs/demo_e2e_run_$(basename "${OUT}")"; RUNLOG="${RUNLOG_BASE}.log"; n=1
until (set -o noclobber; : > "${RUNLOG}") 2>/dev/null; do n=$((n + 1)); RUNLOG="${RUNLOG_BASE}_${n}.log"; done
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
ts() { date +%s; }
T0=$(ts)
echo "E2E_DIR=${OUT}"
if curl -s --max-time 3 "${URL}/healthz" > /dev/null 2>&1; then  # another launch's server: stopping it would break that run
  echo "[e2e] port ${PORT} already serves; pass a free port as the second argument"; echo "E2E_EXIT=3"; exit 3
fi
echo "[e2e] start server gpu=${GPU} port=${PORT}"
services/motiongen_server/start_server.sh "${GPU}" "${PORT}" || { echo "[e2e] server did not start"; echo "E2E_EXIT=3"; exit 3; }
ok=0
for _ in $(seq 1 120); do
  if curl -s "${URL}/healthz" | grep -q '"ready": *true'; then ok=1; break; fi
  sleep 5
done
T_READY=$(ts)
curl -s "${URL}/healthz"; echo
[[ ${ok} == 1 ]] || { echo "[e2e] server not ready"; services/motiongen_server/stop_server.sh "${PORT}"; echo "E2E_EXIT=3"; exit 3; }
echo "{\"server_ready_s\": $((T_READY - T0))}" > "${OUT}/server_ready.json"
if [[ "${E2E_SKIP_WARMUP:-0}" != 1 ]]; then
  echo "[e2e] warm-up: one live K=8 request"
  CUDA_VISIBLE_DEVICES= .envs/sonic/bin/python scripts/demo_e2e/api1_request.py --transport http --url "${URL}" --mode live \
      --k 8 --target 0.30 -0.20 1.0 --json-out "${OUT}/api1_warmup.json"
fi
echo "[e2e] launch API-3 run (log ${RUNLOG})"
# shellcheck disable=SC2086
AH_GPU_SHARE=2 AH_ISOLATE=bwrap scripts/remote/clifford/run_job.sh "${GPU}" "${RUNLOG}" .envs/sonic/bin/python \
    scripts/demo_e2e/run_e2e.py --out "${OUT}" --api1-url "${URL}" ${E2E_ARGS:-} \
  || { echo "[e2e] run_job refused"; services/motiongen_server/stop_server.sh "${PORT}"; echo "E2E_EXIT=3"; exit 3; }
while ! grep -q '\[run_job\] EXIT_CODE=' "${RUNLOG}" 2>/dev/null; do sleep 15; done
rc="$(grep -o 'EXIT_CODE=[0-9]*' "${RUNLOG}" | tail -1 | cut -d= -f2)"
grep '^{"event"' "${RUNLOG}" | cut -c1-400
services/motiongen_server/stop_server.sh "${PORT}" || true
cp "logs/api1_server_${PORT}.log" "${OUT}/api1_server.log" 2>/dev/null || true
echo "[e2e] total $(( $(ts) - T0 )) s"
echo "E2E_EXIT=${rc}"
exit "${rc}"
