# motiongen/service and services/motiongen_server: API-1 over HTTP

> Interface as of this snapshot (part of motiongen, still being extended).

Code: `src/agentic_humanoids/motiongen/service/` (library), `services/motiongen_server/` (launcher and scripts).
**Env:** server and in-process real generation run in `.envs/trajgen` on one GPU. The client runs in any env
with `httpx` (trajgen and sonic both have it). The fake backend runs on CPU in any env.

## Purpose

Callers in the `sonic` env (orchestrator, eval) need `generate_motion(MotionRequest) -> MotionResult`, but the
generator only runs in `trajgen`. This package wraps the [motiongen](motiongen.md) library three ways:

* **In-process** (`service.api.generate_motion`): the library plus request validation, a per-request deadline,
  cooperative cancellation at stage boundaries, and a catch-all, so nothing is raised.
* **HTTP job service**: a standard-library `ThreadingHTTPServer` on loopback only (no auth, no TLS) with a FIFO
  queue (16) and one worker. It keeps the models warm.
* **Client** (`MotionGenClient`): the same call over HTTP, either blocking with polling or as `submit()` /
  `wait()`.

Data crosses envs only as JSON and the CanonicalMotion `.npz`.

## How it works

The client validates the request, then `POST /v1/motions:generate`. The server re-validates it and runs a
reachability pre-flight in milliseconds, so unreachable targets are refused at POST with 422. Accepted jobs are
queued. The worker runs the library with a stage hook and stops at the next boundary (`sample:start`,
`sample:end`, `retarget:start`, `refine:start` | `refine:<i>`, `generate:end`, `finish`). The client polls
`GET /v1/jobs/{id}` (0.2 s, x1.5, capped at 2 s), downloads `motion.npz`, and checks it with `load_npz`. A stop
request takes effect only at the next boundary, so the GPU stays busy until the current stage ends.

## Public interface

Signatures are in [apis.md](../apis.md#api-1-generate_motion). Client defaults: `base_url` = `$AH_MOTIONGEN_URL`
or `http://127.0.0.1:8765`. The client deadline is the `timeout_s` argument, else `request.timeout_s + 5 s`, else
1800 s. On expiry the result is `TIMED_OUT`/`TIMEOUT` and the client DELETEs the job. A successful
`res.motion_path` is the downloaded local copy (repo-relative when inside the repo), and
`provenance.extra["server_motion_path"]` keeps the server's path.

| method | path | success | errors |
|---|---|---|---|
| POST | `/v1/motions:generate` (body `MotionRequest`) | 202 `{job_id, request_id, state, links}` | 422 INVALID_REQUEST / UNKNOWN_SKILL / TARGET_UNREACHABLE, 413, 503 queue full |
| GET | `/v1/jobs/{id}` | 200 `{job_id, request_id, status, state, stage, submitted_at, started_at, finished_at, result}` | 404 |
| GET | `/v1/jobs/{id}/motion.npz` | 200 CanonicalMotion npz | 404, 409 not SUCCEEDED |
| DELETE | `/v1/jobs/{id}` | 200 (cancel; no-op when finished) | 404 |
| GET | `/v1/skills` | 200 `{registry_version, skills}` | |
| GET | `/healthz` | 200 `{ready, models_loaded, load_s, gpu, queue_depth, running_job, running_stage, stopping, ...}` | |

Error bodies are `{"error": ErrorInfo, "result": MotionResult(FAILED)}`. The job body carries the state twice:
`status`, and `state`, which the client reads.

```python
from agentic_humanoids.motiongen.service.client import MotionGenClient
with MotionGenClient("http://127.0.0.1:8765") as c:
    c.generate_motion({"skill_id": "press_button", "target": {"position": [3.0, 0.0, 1.2], "frame": "robot_base",
                       "frame_pose_world": {"pos": [0, 0, 0]}}})
    # -> MotionResult(state=FAILED, error.code=TARGET_UNREACHABLE, detail.reason="out_of_reach")   (HTTP 422, about 0.1 s)
```

## Running the server

```bash
services/motiongen_server/start_server.sh <gpu> 8765      # refuses a busy GPU; log logs/api1_server_8765.log,
                                                          # JSON lines logs/api1_server_8765.jsonl, ready file runs/motiongen/server/ready_8765.json
curl -s http://127.0.0.1:8765/healthz                     # "ready": false while models load, then true
services/motiongen_server/stop_server.sh 8765             # SIGTERM; queued/running jobs end CANCELLED
# CPU fake backend (contract tests, no GPU, any env):
.envs/sonic/bin/python services/motiongen_server/app.py --backend fake --port 0 --ready-file runs/motiongen/server/fake.json
```

`app.py` options: `--host` (loopback only: `127.0.0.1`, `localhost`, `::1`; anything else exits with code 2),
`--port` (0 = a free port), `--backend real|fake`, `--warmup`, `--deterministic` (byte-identical results at about
2x warm latency), `--set key=value`, `--log`, `--ready-file`. Job files go to
`runs/motiongen/jobs/<job_id>/`, and one latency line per job (queue, run and per-stage seconds) goes to
`runs/motiongen/jobs/latency.jsonl`.

`services/motiongen_server/run_gpu.sh <gpu> <log> <cmd...>` is a host-neutral entry to the repo's GPU job
runner. It uses `$AH_JOB_RUNNER`, or else the single `scripts/remote/*/run_job.sh`. `smoke.py` runs a live
client-side acceptance check (errors, two identical jobs, cancels, timeouts). `render_result.py` renders returned
motions with MuJoCo EGL.

## Configs read

`configs/motiongen_service.yaml` (`server.*`: host, port, backend, `load_models_at_startup`, warmup, `jobs_dir`, `max_queue`,
`watchdog_s`, `max_body_bytes`, `keep_finished_jobs`, `deterministic`; `api.*`: `default_timeout_s`,
`supported_end_effectors`, `allowed_options` (incl. `variant` for pick skills); `client.*`: `base_url`, timeouts, polling, `download_dir`), plus everything [motiongen](motiongen.md) reads.

## Tests

```bash
for e in trajgen sonic; do CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 .envs/$e/bin/python -m pytest \
  -p no:cacheprovider tests/unit/test_motiongen_api_validation.py tests/unit/test_motiongen_api_library.py \
  tests/unit/test_motiongen_api_jobs.py tests/unit/test_motiongen_api_http.py tests/contract/test_api1_contract.py \
  -m "not gpu" --doctest-modules src/agentic_humanoids/motiongen/service/ > logs/api1_tests_$e.log 2>&1; tail -1 logs/api1_tests_$e.log; done
services/motiongen_server/run_gpu.sh <gpu> logs/api1_gpu_inproc.log .envs/trajgen/bin/python -m pytest -p no:cacheprovider \
  -m gpu tests/gpu/test_motiongen_api_live.py -k inprocess -s
```

The contract test starts a fake server in the other env, which exercises the cross-env path.

## Limitations

* One request at a time per server process (one GPU). Stop latency is bounded by the longest stage: about 50 s
  for one diffusion batch (K=4, ddim50) under load, and 21-93 s for the batched stand refine (measured).
* Default mode is not byte-identical between identical requests (up to 0.135 rad measured). Use `--deterministic`
  for regression runs.
* Job records older than `server.keep_finished_jobs` (256) are dropped from memory; GET returns 404, but the files
  stay on disk.
* The server binds loopback only. It is not meant to be exposed on a network.
