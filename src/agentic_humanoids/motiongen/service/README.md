# motiongen/service — API-1: generation as a library call, a localhost HTTP job service and a client

Issues 047.1 (service-grade wrapper of the library), 047.2 (job service), 047.3 (client + cross-env contract tests),
048 (validation, structured errors, deadlines, cancellation) and the latency hooks of 049. Owner: WS-api1.
Contract: `docs/apis.md` (API-1) and `docs/modules/motiongen_service.md`. Results: `docs/results.md` (Generation).

## Purpose

Callers in the `sonic` env (orchestrator, eval) need `generate_motion(MotionRequest) -> MotionResult` although the
generator (OmniControl diffusion + PyRoki/JAX retarget) can only run in the `trajgen` env. This package provides:

* **in-process** (trajgen): `service.api.generate_motion(req)`: WS-motiongen's 047.1 library
  `motiongen.api.generate_motion` plus 048 request validation, a per-request deadline, cooperative cancellation at stage
  boundaries and a catch-all (nothing is raised across the boundary);
* **HTTP job service** (trajgen, one GPU, `127.0.0.1` only): async jobs with a FIFO queue and one worker, models kept warm;
* **client** (any env, only `httpx` + the pure-python schemas): the same call over HTTP, blocking with polling, or
  `submit()` / `wait()`.

Data crosses envs only as JSON (`MotionRequest` / `MotionResult`) and the CanonicalMotion `.npz` (ADR-04).

## How it works

```
client (sonic, py3.11)                      server process (trajgen, py3.10, one GPU)
MotionGenClient.generate_motion(req)
  parse_request (schema, 048) ──POST /v1/motions:generate──► parse_request + check_request (048) + preflight (037, ms)
                                   202 {job_id}  /  422 error   │ JobManager: FIFO queue, 1 worker, watchdog (deadline)
  poll GET /v1/jobs/{id} (0.2 s x1.5, cap 2 s) ◄──────────────  ▼
                                                 service.api.generate_motion(req, cancel=token)
                                                   └─ motiongen.api.generate_motion (WS-motiongen 047.1): registry, frames,
                                                      arm (left = mirrored), reachability, sample -> retarget -> refine,
                                                      import 27->29 + 0.035 m, IK 130, validate 043/044, rank 131, save
  GET /v1/jobs/{id}/motion.npz  ◄──────────── runs/motiongen/jobs/<job_id>/<request_id>/motion.npz
  load_npz (008) -> MotionResult(motion_path = local copy, repo-relative when inside the repo)
```

Stage boundaries where a deadline or a cancel takes effect: `start`, `generate:start`, `sample:start`, `sample:end`,
`retarget:start`, `refine:start` (stand variant: one batched refine) or `refine:<i>` (walk-up: per candidate),
`generate:end`, `finish`. The retarget / refine boundaries come from `ButtonEngine.run(stage_hook=...)` (added by
WS-motiongen); `HookedEngine` detects the keyword and passes the hook, and falls back to the coarse boundaries for an
engine without it. Consecutive repeats are reported once. The sampler is injected through `ButtonEngine(sampler=...)` and
the engine is wrapped; no private attribute of the library is touched. A stop request takes effect at the NEXT boundary,
so the GPU stays busy until the current stage ends: a whole diffusion batch, a whole retarget, or (stand) the whole
batched refine. The job watchdog marks a late job `TIMED_OUT` at the deadline even while the worker
is inside a long stage; the worker stops at its next boundary and the late result is discarded (`/healthz` `stopping`).

Backends: `real` (the warm GPU engine) and `fake` (the same library with `FakeEngine` replacing only diffusion + retarget;
CPU, any env; `options.fake` injects faults). The fake makes the HTTP/contract tests run the library's real
post-processing without a GPU.

## Public interface

```python
# trajgen (GPU) or any env with backend "fake"
from agentic_humanoids.motiongen.service.api import generate_motion, load_models, preflight
models = load_models("real", warmup=False, deterministic=False)   # once per process (~40 s cold, measured)
res = generate_motion(req, models=models, cancel=None, cfg=None, out_dir=None)   # MotionRequest | dict | JSON -> MotionResult

# any env (sonic): HTTP client
from agentic_humanoids.motiongen.service.client import MotionGenClient, generate_motion
with MotionGenClient("http://127.0.0.1:8765") as c:          # or AH_MOTIONGEN_URL
    res = c.generate_motion(req, timeout_s=None, download=True)   # blocking; never raises
    job = c.submit(req); res = c.wait(job, timeout_s=None)    # async style; c.download(job, res) fetches motion.npz
    c.health(); c.skills(); c.status(job); c.cancel(job)
res = generate_motion(req, base_url="http://127.0.0.1:8765")  # module-level (client=, base_url=, timeout_s=)
local_motion_path(res)                                        # Path of the downloaded npz or None
```

`MotionRequest` (schema 007): `skill_id` (generatable = `motiongen.api.generatable_skills()`: `press_button_stand` =
stand-in-place reach, main mode; `press_button` = walk-up; `pick_side_table`, `pick_top_table`, `pick_ground`, `free_motion`), `target{position, frame, frame_pose_world}` (optional
only for `free_motion`, which takes `text` instead; M3), `text`, `num_candidates` 1..32 (8), `seed` >= 0, `slow_down_factor`
[1, 3], `timeout_s`, `end_effector` (`right_rubber_hand` / `left_rubber_hand`), `options`: `mode`
(live|cache_first|bank_only), `sampling` (`SamplingParams` fields, e.g. `{"respacing": "ddim50"}`), `ik_postpass`,
`save_candidates`, `robot_base_pose_world` / `pelvis_pose_world` (needed for `world` / `camera` targets), `out_dir`
(in-process only), `variant` (pick skills: `stand` | `approach` | `auto`), `fake` (fault injection, fake backend only).
The allowed keys are `api.allowed_options` in `configs/motiongen_service.yaml`.

### Endpoints (047.2)

| method | path | success | errors |
|---|---|---|---|
| POST | `/v1/motions:generate` (body `MotionRequest`) | 202 `{job_id, request_id, state, links}` | 422 INVALID_REQUEST / UNKNOWN_SKILL / TARGET_UNREACHABLE, 413 body too large, 503 queue full |
| GET | `/v1/jobs/{id}` | 200 `{job_id, request_id, status, state, stage, submitted_at, started_at, finished_at, result}` | 404 |
| GET | `/v1/jobs/{id}/motion.npz` | 200 CanonicalMotion npz | 404, 409 not SUCCEEDED |
| DELETE | `/v1/jobs/{id}` | 200 `{..., state}` (cancel; no-op when finished) | 404 |
| GET | `/v1/skills` | 200 `{registry_version, skills: [{skill_id, variant, status, aliases, ...}]}` | |
| GET | `/healthz` | 200 `{ready, models_loaded, load_s, load_timings, gpu, queue_depth, running_job, running_stage, stopping, jobs, http_500, ...}` | |

Error bodies: `{"error": ErrorInfo, "result": MotionResult(FAILED)}`. Job states: `QUEUED RUNNING SUCCEEDED FAILED
CANCELLED TIMED_OUT`. The job body has `status` (the key the 047.2 spec names) and `state` (same value, consistent with
`MotionResult.state`; the client reads `state`); `stage` = last boundary passed. The server binds loopback only
(`127.0.0.1`, `localhost`, `::1`), checked for `--host`, `--set server.host=...` and the config file.

Latency hook (049): one JSON line per finished job in `runs/motiongen/jobs/latency.jsonl`: `job_id`, `request_id`,
`skill_id`, `num_candidates`, `state`, `error`, `queue_s`, `run_s`, `total_s`, `stages_s` (the library's
`provenance.extra.stage_timings`: `sample_s`, `retarget_s`, `refine_s`, `import_s`, `ik_s`, `validate_s`, `rank_ms`,
`generation_s`, `post_s`, `save_s`, `total_s`, ...; empty for a job that never reached the library).

### Error codes (048)

| code | when | where | retryable |
|---|---|---|---|
| INVALID_REQUEST | schema/field errors (`detail.errors[].loc` = field path), bad options, non-generatable skill, `world`/`camera` target without robot pose, `options.out_dir` over HTTP, malformed JSON | client (schema), server POST, library | no |
| UNKNOWN_SKILL | skill id / alias not in `configs/skills.yaml` | server POST, library | no |
| TARGET_UNREACHABLE | 037 reachability gate (stand: hand from the standing pelvis; walk-up: from one stance 1.0-1.7 m back) | server POST pre-flight (ms), library | no |
| GENERATION_FAILED | exception inside sample / retarget / refine (`detail.substage`), generator returned no candidates, downloaded npz fails the 008 loader | job | yes |
| NO_FEASIBLE_CANDIDATE | every candidate rejected (`detail.reasons` per candidate: pipeline filters, import, IK, validation) | job (library ranking 131) | yes |
| TIMEOUT | deadline passed (state `TIMED_OUT`; `detail.substage`, `elapsed_s`, `timeout_s`); client deadline (client also DELETEs the job) | job watchdog, client | yes |
| SERVICE_UNAVAILABLE | cannot connect (within `connect_timeout_s`, default 2 s), queue full, server stopping | client, server | yes |
| INTERNAL | anything unexpected (bug); the server survives it | job, handler | no |

## Example I/O (measured)

```python
c.generate_motion({"skill_id": "press_button", "target": {"position": [3.0, 0.0, 1.2], "frame": "robot_base",
                   "frame_pose_world": {"pos": [0, 0, 0]}}})
# -> MotionResult(state=FAILED, error=ErrorInfo(code=TARGET_UNREACHABLE, detail={"reason": "out_of_reach", ...}))  (HTTP 422)
c.generate_motion({"skill_id": "press_button_stand", "seed": 0, "num_candidates": 4,
                   "options": {"sampling": {"respacing": "ddim50"}},
                   "target": {"position": [0.30, -0.15, 1.0], "frame": "robot_base", "frame_pose_world": {"pos": [0, 0, 0]}}})
# -> MotionResult(state=SUCCEEDED, motion_path="runs/motiongen/client/<request_id>/motion.npz", selected_index=3,
#                 candidates=[4 x CandidateInfo(valid=True, ee_error_mm=0.001-0.008, ...)], timings.total_s=102.8)
#    measured on GPU 9: 105 s warm (281 s for the first job, JAX compile); FK hand-target error 0.0013 mm after IK.
```

Determinism: identical requests are byte-identical only when the server runs with `--deterministic`
(`server.deterministic`; torch deterministic algorithms + `CUBLAS_WORKSPACE_CONFIG` + XLA deterministic ops), at about 2x
warm latency (217.8 s vs 102.8 s measured). Default mode differed by up to 0.103 rad between two identical requests.

## Files

| file | purpose |
|---|---|
| `__init__.py` | lazy exports (the client never imports torch/jax) |
| `config.py` | `ServiceConfig` from `configs/motiongen_service.yaml` (server, api, client) |
| `errors.py` | 048: `CancelToken`, `StageAbort`, `validation_error_info`, `stage_error`, `failed_result`, HTTP status map |
| `validation.py` | 048: `parse_request`, `check_request` (field paths, options, skill), `skill_variant` |
| `api.py` | 047.1 service wrapper: `generate_motion`, `load_models`, `preflight`, `normalize_error` |
| `backends.py` | `LibraryBackend` (real engine), `HookedSampler` / `HookedEngine` stage hooks, `make_backend` |
| `fake.py` | `FakeEngine` (CPU stand-in for diffusion + retarget + refine, same `stage_hook` boundaries, fault injection), `FakeEngineNoStageHook`, `FakeBackend` |
| `jobs.py` | 047.2: `JobManager` (FIFO, one worker, watchdog, cancel, records, `latency.jsonl`) |
| `server.py` | 047.2: `ServiceApp` (routing, health, skills), `make_http_server` (stdlib `ThreadingHTTPServer`) |
| `client.py` | 047.3: `MotionGenClient`, `generate_motion`, `local_motion_path` |
| `services/motiongen_server/app.py` | launcher CLI (`--backend real|fake --port --ready-file --log`) |
| `services/motiongen_server/{start,stop}_server.sh` | start on one GPU (background, logs under `logs/`) / stop |
| `services/motiongen_server/run_gpu.sh` | host-neutral entry to the repo's GPU job runner |
| `services/motiongen_server/smoke.py` | live client-side smoke (sonic env) -> `runs/motiongen/server_smoke/<run_id>/` |
| `services/motiongen_server/render_result.py` | MuJoCo EGL clip of returned motions (sonic env, one GPU) |

## Configs
`configs/motiongen_service.yaml` (`ServiceConfig`): `server.{host, port, backend, load_models_at_startup, warmup,
jobs_dir, max_queue, watchdog_s, max_body_bytes, keep_finished_jobs, deterministic}`, `api.{default_timeout_s,
supported_end_effectors, allowed_options}`, `client.{base_url, connect_timeout_s, request_timeout_s, poll_initial_s,
poll_max_s, poll_factor, default_timeout_s, deadline_grace_s, download_dir}`. `app.py` also takes
`--set KEY=VALUE` (repeatable) overrides.

## Extending this module
- **New endpoint:** a branch in `ServiceApp._route` (`server.py`) returning a `Response`; errors as
  `{"error": ErrorInfo, ...}` with `errors.http_status_for`; a matching `MotionGenClient` method that never raises; tests in
  `tests/unit/test_motiongen_api_http.py` and the cross-env `tests/contract/test_api1_contract.py`; update the endpoint
  table here, in `docs/modules/motiongen_service.md` and `docs/apis.md`.
- **New request option:** add it to `api.allowed_options` in the config and its check in `validation.check_request`.
- **New generatable skill:** nothing here beyond tests; the service follows `motiongen.api.generatable_skills()` and
  the registry (`/v1/skills`).
- **New stage boundary:** call the stage hook from the library (`stage_hook`), so deadlines and cancels act there;
  the fake engine (`fake.py`) must emit the same boundaries.

## Environment

* Server + in-process real generation: `.envs/trajgen` on one GPU (`services/motiongen_server/start_server.sh <gpu>`
  sets `CUDA_VISIBLE_DEVICES`, `XLA_PYTHON_CLIENT_PREALLOCATE=false`, `PYTHONDONTWRITEBYTECODE=1`). The launcher sets
  `OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1` (override `AH_BLAS_THREADS`): numpy's BLAS otherwise oversubscribes this
  80-core host and the IK post-pass took over a minute instead of about 0.3 s.
* Client: any env with `httpx` (both `trajgen` and `sonic` have 0.28.1).
* No new packages. The HTTP server is the standard library's `ThreadingHTTPServer`, not FastAPI (see
  `docs/architecture.md` §9): `fastapi`/`uvicorn` are absent from `.envs/trajgen`.

## How to test

```bash
# CPU, both envs (unit + contract + doctests); the contract test starts a fake server in the OTHER env
for e in trajgen sonic; do CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  .envs/$e/bin/python -m pytest -p no:cacheprovider tests/unit/test_motiongen_api_validation.py \
  tests/unit/test_motiongen_api_library.py tests/unit/test_motiongen_api_jobs.py tests/unit/test_motiongen_api_http.py \
  tests/contract/test_api1_contract.py tests/gpu/test_motiongen_api_live.py -m "not gpu" \
  --doctest-modules src/agentic_humanoids/motiongen/service/ services/motiongen_server/app.py > logs/api1_tests_$e.log 2>&1;
  tail -1 logs/api1_tests_$e.log; done
# GPU in-process (trajgen, minutes):
services/motiongen_server/run_gpu.sh 3 logs/api1_gpu_inproc_test.log env OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  .envs/trajgen/bin/python -m pytest -p no:cacheprovider -m gpu tests/gpu/test_motiongen_api_live.py -k inprocess -s
# GPU live server + client smoke (server from start_server.sh on port 8765; sonic env):
.envs/sonic/bin/python services/motiongen_server/smoke.py --url http://127.0.0.1:8765 --target 0.30 -0.15 1.0 --k 4 --respacing ddim50
```
