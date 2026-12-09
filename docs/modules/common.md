# common: errors, logging, GPU helpers, config, run manifests

`src/agentic_humanoids/common/`. **Env:** any (`trajgen` py3.10 or `sonic` py3.11). Dependencies are pydantic v2,
numpy, pyyaml and the standard library.

## Purpose

These are the shared pieces every module uses: one error taxonomy, structured JSONL logs, a GPU picker that
respects the one-GPU-per-process rule, a versioned YAML config loader with overrides, and a manifest for every
run directory.

## Errors

Errors cross module boundaries as `ErrorInfo` JSON, never as bare exceptions. Inside a process, raise
`AHError(info)`.

| Code | Typical stage | Meaning | Retryable |
|---|---|---|---|
| INVALID_REQUEST | request | schema or value validation failed | no |
| UNKNOWN_SKILL | request / agent | skill id not in the registry | no |
| TARGET_UNREACHABLE | request / perception | target outside the reachable workspace | no |
| GENERATION_FAILED | generation | diffusion / IK pipeline raised or produced garbage | yes |
| NO_FEASIBLE_CANDIDATE | generation / adapter | every candidate rejected by validation | yes |
| TIMEOUT | any | a stage exceeded its deadline | yes |
| SERVICE_UNAVAILABLE | any | generation server / GPU / provider unreachable | yes |
| TRACKING_FAULT | tracking | tracker diverged, a guard fired | no |
| ROBOT_FELL | tracking / sim | fall detected | no |
| SIM_ERROR | sim | simulator crashed or misbehaved | no |
| PERCEPTION_FAILED | perception | target not detected or depth invalid | yes |
| AGENT_INVALID_OUTPUT | agent | malformed or non-schema tool call | yes |
| AMBIGUOUS_INSTRUCTION | agent | needs a clarification, not a retry | no |
| INTERNAL | any | bug or unexpected exception | no |

```python
from agentic_humanoids.common.errors import target_unreachable, AHError, from_exception
e = target_unreachable("button 2.4 m away", stage="request", detail={"dist_m": 2.4})
e.model_dump_json()
# {"code":"TARGET_UNREACHABLE","message":"button 2.4 m away","detail":{"dist_m":2.4},"retryable":false,"stage":"request"}
from_exception(TimeoutError("x")).code      # ErrorCode.TIMEOUT
```

## Public interface

| Area | Signature / call | Notes |
|---|---|---|
| errors | `ErrorCode`, `ErrorInfo(code, message, detail={}, retryable=None, stage=None)`, `AHError(info)` (`.to_json()`, `AHError.from_json()`), `make_error(code, msg, stage=, detail=, retryable=)`, one constructor per code (`invalid_request`, `target_unreachable`, ...), `from_exception(exc)` | `retryable` defaults come from the table above |
| logging | `configure_logging(jsonl_path=None, *, level="INFO", stderr_level="WARNING")`, `get_logger(name="")` (-> `ah.<name>`), `request_context(request_id, *, stage=None, run_id=None)`, `get_request_id()`, `set_request_id(id)`, `set_run_id(id)`, `JsonFormatter`, `log_event(logger, level, msg, **fields)` | JSONL to file, quiet stderr |
| gpu | `pick_gpu(min_free_gb=20.0, prefer=(8, 9), *, gpus=None, environ=None) -> int`, `query_gpus(timeout_s=10.0) -> list[GpuInfo]`, `parse_nvidia_smi_csv(text)`, `isaac_env(gpu, tmpdir=None)`, `jax_env(gpu)`, `apply_env(env)`, `ensure_isaac_lock_permissions()`, `job_tmpdir(root) -> Path` | `AH_GPU=n` overrides the choice. Shell twin: `source scripts/env/host_env.sh isaac|jax <gpu>`. `job_tmpdir` returns `<root>/.tmp` with symlinks resolved (falls back to `/tmp/ah-<uid>` if longer than 75 bytes), so `mp.Manager()` sockets fit Linux's 107-byte path limit even in a code snapshot; shell twin: `scripts/env/tmpdir.sh` |
| config | `load_config(name, overrides=None, *, model=None, root=None, environ=None)`, `load_config_dict(...)`, `config_root()`, `ConfigModel`, `ExampleConfig`, `ConfigError`, `dump_resolved(cfg, path)`, `config_hash(cfg)`, `deep_merge`, `apply_overrides`, `interpolate_env` | see below |
| runs | `RunContext(experiment, *, config=None, seeds=None, gpu_id=None, parent_run_id=None, runs_root=None, command=None, headline_metric_keys=None)` (context manager; `runs_root` defaults to `$AH_RUNS_DIR` or `<repo>/runs`), `run.path(...)`, `run.write_metrics({...})`, `write_manifest`, `append_index`, `read_jsonl(path) -> list[dict]`, `git_info(root=None)`, `submodule_shas(...)`, `repo_root()`, `new_run_id()`, `dir_size_bytes(path)`, `code_snapshot(root=None) -> dict \| None`, `code_snapshot_id(root=None) -> str \| None` | see below |
| video_labels | `REPLAY_LABEL`, `PREVIEW_LABEL`, `KINEMATIC_LABEL` | the text burned into every video frame that is not an Isaac physics camera image (MuJoCo replays / reference previews; used by `render` and `sim.cameras`) |
| watchdog | `RunWatchdog(timeout_s, *, on_timeout=None, exit_code=75, poll_s=5.0)`, `with wd.guard(key): ...`, `STALL_EXIT_CODE` | ends the process when one guarded step exceeds `timeout_s`, even if the main thread is blocked in native code; `on_timeout(key, elapsed_s)` runs first (e.g. to record a TIMEOUT row); `timeout_s <= 0` disables it |

Log line example:
`{"ts": "...", "level": "INFO", "logger": "ah.motiongen", "msg": "candidate scored", "run_id": "...", "request_id": "req123", "stage": "generation", "fields": {"idx": 2, "score": 0.91}}`

### Config

Layout is `configs/<group>/<name>.yaml`, plus some top-level files such as `configs/tracking.yaml`. Every file
needs an integer `config_version`. `extends: group/base` deep-merges (dicts merge, lists and scalars replace).
Overrides are `dotted.key=value`, with the value parsed by `yaml.safe_load` (`x=true`, `x=1e-3`, `x=[1,2]`,
`x=null`). `${env:VAR}` and `${env:VAR:-default}` are interpolated. A `ConfigError` (code INVALID_REQUEST) names
the offending key in `detail["key"]`. Units go in key names (`standoff_m`, `timeout_s`).

```python
from agentic_humanoids.common.config import load_config
cfg = load_config("tracking/example", ["params.timeout_s=30"])      # dict, or a validated ConfigModel with model=
```

### Run directories

`runs/<exp>/<run_id>/{manifest.json, config_resolved.yaml, metrics.json, motions/, telemetry/, media/, logs/}`
and `runs/<exp>/index.jsonl`. `run_id = YYYYMMDDTHHMMSSZ-<8hex>`. The manifest records the git SHA and dirty flag,
the code snapshot id (`code_snapshot`), the submodule SHAs, package versions, the resolved config and its hash, seeds,
GPU, the command and the status. It is written atomically at start (`running`) and again at exit (`ok` | `error`).

A code snapshot (`scripts/eval/snapshot_code.sh`) is a frozen copy of the code trees whose root holds `SNAPSHOT.json`
(`id`, `hash`, `trees`, `parent_git_sha`, `parent_git_dirty`, `created_utc`). Runs from it record `code_snapshot` =
`$AH_CODE_SNAPSHOT` or the record's `id` (`null` in a normal checkout), and `git_sha` / `git_dirty` = the parent
repository's values recorded at snapshot time: git is not asked there, since it would describe the parent's
current worktree.

```python
from agentic_humanoids.common.runs import RunContext
with RunContext("exp", config=cfg, seeds={"global": 0}, gpu_id=0) as run:
    run.write_metrics({"success": 1.0})       # -> runs/exp/<run_id>/metrics.json
```

## UI event stream (`events.py`, M7)

`EventEmitter(sink, run_id, *, clock=time.time, sim_time=None, video_frame=None, strict=False)`:
`emit(kind, **fields) -> event | None` (envelope `run_id`, gap-free `seq`, `t_wall`, `t_sim`, `video_frame`, `call_id`;
validated against `schemas.ui_events`), `call_scope(call_id)`, `bind(sim_time=, video_frame=)`,
`EventEmitter.for_run(run_dir)` (`<run_dir>/events.jsonl`), `on_task_complete(fn)` (hooks run just before
`task_complete`; after it every emit is refused, so `task_complete` is always the last event; one emitter per run). Sinks: `NullSink`, `MemorySink`, `JsonlSink(run_dir)`,
`FanoutSink(*sinks)`. `StateSampler(run_dir, hz=None)` writes `state.jsonl` at `events.state_hz` (sim time; the
schedule restarts when sim time goes back after a reset). `run_dir_for(run_id)` -> `<repo>/<events.runs_subdir>/<run_id>`.
Helpers: `emitter_of(obj)` (``extra["events"]``, ``ui_events`` / ``events`` attribute), `emit(em, kind, ...)` (no-op
for None), `read_events(path)`, `check_invariants(events)`. Config: `configs/ui.yaml` `events`. The event kinds are
listed in [schemas.md](schemas.md#ui-events-m7).

## Configs read

`configs/<group>/*.yaml` on behalf of the caller. The groups `motiongen, tracking, sim, scenes, perception, agent, eval` have an `example.yaml` stub; `adapter, demo, experiments, real` do not.

## Tests

```bash
for e in trajgen sonic; do .envs/$e/bin/python -m pytest tests/unit/test_errors.py tests/unit/test_common_infra.py \
  tests/unit/test_code_snapshot.py tests/unit/test_common_watchdog.py --doctest-modules src/agentic_humanoids/common -q; done
scripts/ci/run_checks.sh [-e sonic] [-p "test paths"] [-l "lint paths"] [--sim]     # local quality gate
```

## Limitations

* `pick_gpu`'s default `prefer=(8, 9)` and `host_env.sh`'s default GPU 8 come from the development machine. Pass
  your own `prefer` list, or set `AH_GPU`, or use the job runner, which sets `CUDA_VISIBLE_DEVICES`.
* `configs/versions.yaml` (checkpoint and version manifest) is not read here yet.
* No pyright/mypy gate. Ruff is optional: `run_checks.sh` falls back to `compileall`.
