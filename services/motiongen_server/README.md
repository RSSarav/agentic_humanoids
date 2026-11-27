# motiongen_server — API-1 localhost generation service (issue 047.2)

Long-lived process in `.envs/trajgen` that keeps the DreamControl generator warm (OmniControl checkpoint + JAX retargeter)
and exposes API-1 as asynchronous HTTP jobs on `127.0.0.1` (no auth, no TLS; localhost only). Code:
`src/agentic_humanoids/motiongen/service/` (its README has the full interface, error table and tests).

## Start / stop (repo root)

```bash
services/motiongen_server/start_server.sh 3 8765        # GPU 3, port 8765 (refuses a busy GPU)
#   log:        logs/api1_server_8765.log   (stdout/stderr + "[run_job] EXIT_CODE=<n>" at exit)
#   JSON lines: logs/api1_server_8765.jsonl (job queued / finished / errors, structured)
#   ready file: runs/motiongen/server/ready_8765.json  {"url", "port", "pid", "backend"}
curl -s http://127.0.0.1:8765/healthz                    # "ready": false while models load (~40 s), then true
services/motiongen_server/stop_server.sh 8765            # SIGTERM: queued/running jobs end CANCELLED
```

CPU fake backend (contract tests, no GPU, any env):
`.envs/sonic/bin/python services/motiongen_server/app.py --backend fake --port 0 --ready-file runs/motiongen/server/fake.json`

Options of `app.py`: `--host` (localhost only: `127.0.0.1`, `localhost` or `::1`; the same check applies to
`--set server.host=...` and the config file, anything else exits with code 2), `--port` (0 = free port), `--backend real|fake`, `--warmup` (one tiny request
after loading), `--deterministic` (byte-identical results, about 2x slower), `--set key=value` (config override, e.g. `--set server.max_queue=4`), `--log`, `--ready-file`.
Config: `configs/motiongen_service.yaml`. GPU: chosen by `start_server.sh` (`CUDA_VISIBLE_DEVICES`); JAX preallocation off.

## Endpoints

| method | path | success | errors |
|---|---|---|---|
| POST | `/v1/motions:generate` (`MotionRequest` JSON) | 202 `{job_id, request_id, state, links}` | 422 INVALID_REQUEST / UNKNOWN_SKILL / TARGET_UNREACHABLE, 413, 503 queue full |
| GET | `/v1/jobs/{id}` | 200 `{job_id, request_id, status, state, stage, submitted_at, started_at, finished_at, result}` | 404 |
| GET | `/v1/jobs/{id}/motion.npz` | 200 CanonicalMotion `.npz` | 404, 409 (not SUCCEEDED) |
| DELETE | `/v1/jobs/{id}` | 200 (cancel; no-op when finished) | 404 |
| GET | `/v1/skills` | 200 `{registry_version, skills}` | |
| GET | `/healthz` | 200 `{ready, models_loaded, load_s, gpu, queue_depth, running_job, running_stage, stopping, jobs, http_500, ...}` | |

Job states: `QUEUED RUNNING SUCCEEDED FAILED CANCELLED TIMED_OUT`. Error body: `{"error": ErrorInfo, "result": MotionResult}`.
The job body carries the state twice: `status` (the 047.2 spec's key) and `state` (same value; matches `MotionResult.state`,
read by the client). `stage` is the last stage boundary the job passed (`sample:start`, `sample:end`, `retarget:start`,
`refine:start` or `refine:<i>`, `generate:end`, `finish`).
Job files: `runs/motiongen/jobs/<job_id>/{request.json, job.json, <request_id>/motion.npz, <request_id>/result.json}`;
latency line per finished job in `runs/motiongen/jobs/latency.jsonl` (`queue_s`, `run_s`, `total_s` and `stages_s` = the
library's per-stage seconds: `sample_s`, `retarget_s`, `refine_s`, `import_s`, `ik_s`, `validate_s`, `save_s`, `total_s`, ...).

## Smoke (client side, sonic env)

```bash
.envs/sonic/bin/python services/motiongen_server/smoke.py --url http://127.0.0.1:8765 --target 0.30 -0.15 1.0 \
    --k 4 --respacing ddim50 > logs/api1_smoke.log 2>&1
# -> runs/motiongen/server_smoke/<run_id>/{summary.json, timing.md, smoke.log, sonic_*.pkl} (repo-relative paths only)
```

## GPU jobs

`run_gpu.sh <gpu> <log> <command...>` hands a command to the repo's GPU job runner (refuses a busy GPU, pins one GPU,
headless env; the log ends with `[run_job] EXIT_CODE=<n>`). It finds the runner as the single `scripts/remote/*/run_job.sh`
of the checkout, or uses `$AH_JOB_RUNNER`. `start_server.sh` uses it.

## Files

| file | purpose |
|---|---|
| `app.py` | launcher: config, logging, bind, background model load, clean SIGTERM |
| `start_server.sh` / `stop_server.sh` | start on one idle GPU in the background (logs under `logs/`) / stop via the ready file's pid |
| `run_gpu.sh` | host-neutral entry to the repo's GPU job runner |
| `smoke.py` | live client-side acceptance smoke (errors, two identical jobs, cancel at chosen stages, timeouts, walk-up), writes a timing table |
| `render_result.py` | MuJoCo EGL clip of returned motions (`--label` per motion), e.g. the M2C demo clip |

## Example

Start the server (above), then request one stand-in-place button motion with the smoke client:

```bash
.envs/sonic/bin/python services/motiongen_server/smoke.py --url http://127.0.0.1:8765 --target 0.30 -0.15 1.0 \
    --k 4 --respacing ddim50 > logs/api1_smoke.log 2>&1
```
The client posts a `MotionRequest`, polls the job until `SUCCEEDED`, and downloads the `CanonicalMotion` (.npz).

## Tests

```bash
.envs/sonic/bin/python -m pytest -q tests/contract/test_api1_contract.py     # request/response contract (no GPU)
```
The live end-to-end check is the smoke client above (GPU, `trajgen` env server).
