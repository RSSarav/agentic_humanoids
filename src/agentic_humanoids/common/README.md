# common — errors, logging, GPU/host helpers, config, run manifests

**Envs:** any (py3.10 trajgen/dreamcontrol, py3.11 sonic). Deps: pydantic>=2, numpy, pyyaml, stdlib only.
**Issues:** 125 (errors + logging), 126 (GPU/host), 010.1 (config), 010.2 (run manifest), 009 (quality gate script).

## Files
| File | Purpose |
|---|---|
| `errors.py` | `ErrorCode` (14 codes), `ErrorInfo` model, `AHError` exception, helper constructors |
| `logging.py` | JSONL logger (`JsonFormatter`), `request_id`/`run_id`/`stage` contextvars (`get_request_id`, `set_request_id`, `set_run_id`, `request_context`), quiet stderr (WARNING+) |
| `gpu.py` | `GpuInfo`, `query_gpus(timeout_s=10.0)`, `pick_gpu`, `parse_nvidia_smi_csv`, `apply_env`, `isaac_env(gpu, tmpdir=None)`, `jax_env`, `ensure_isaac_lock_permissions` (default `/tmp/isaaclab_app_launcher.lock`) (shell twin: `scripts/env/host_env.sh`); `job_tmpdir(root)`: the job `TMPDIR` (`<root>/.tmp` with symlinks resolved, so runs from a code snapshot keep multiprocessing socket paths under Linux's 107-byte limit; falls back to `/tmp/ah-<uid>` when `<root>/.tmp` is longer than 75 bytes (bytes, not characters); shell twin: `scripts/env/tmpdir.sh`) |
| `config.py` | `load_config`, `load_config_dict`, `config_root`, `deep_merge`, `apply_overrides`, `interpolate_env`, `ConfigError`, `ExampleConfig`, dotted overrides, `${env:VAR}`, `extends`, `dump_resolved`, `config_hash`, `ConfigModel` |
| `runs.py` | `RunContext`, `repo_root`, `new_run_id`, `git_info`, `submodule_shas`, `dir_size_bytes`, `write_manifest`, `append_index`, `read_jsonl` (skips a line cut off mid-write), git/submodule SHAs; `code_snapshot(root=None)` / `code_snapshot_id(root=None)`: the code-snapshot record `SNAPSHOT.json` and its id (`None` in a normal checkout) |
| `video_labels.py` | `REPLAY_LABEL` (`KINEMATIC REPLAY - no physics`), `PREVIEW_LABEL` (`REFERENCE MOTION PREVIEW - not simulated`), `KINEMATIC_LABEL`: the labels `render` and `sim.cameras` burn into every frame that is not an Isaac physics camera image |
| `events.py` | **UI event stream (M7)**: `EventEmitter(sink, run_id, *, clock, sim_time, video_frame, strict)` (`emit(kind, **fields)` stamps `run_id` / gap-free `seq` / `t_wall` / `t_sim` / `video_frame` / `call_id`, validates against `schemas.ui_events`, never raises unless `strict`; `call_scope(call_id)`; `bind(sim_time=, video_frame=)`; `for_run(run_dir)`; `on_task_complete(fn)`: hooks run just before `task_complete`, after which every emit is refused (`finished`), so `task_complete` is always last), sinks `NullSink`, `MemorySink`, `JsonlSink(run_dir)` (`events.jsonl`, created on the first event, flushed per line), `FanoutSink(*sinks)`; `StateSampler(run_dir, hz)` (`state.jsonl` at `events.state_hz` sim time; restarts its schedule when sim time goes back, i.e. after a reset); `run_dir_for(run_id)` (`<repo>/<events.runs_subdir>/<run_id>`); `emitter_of(obj)`, `emit(em, kind, ...)`, `read_events(path)`, `check_invariants(events)`, `jsonable`, `EventsConfig` / `load_events_config` (`configs/ui.yaml` `events`) |
| `watchdog.py` | `RunWatchdog(timeout_s, *, on_timeout=None, exit_code=75, poll_s=5.0, exit_fn=os._exit)` with `guard(key)`: a daemon thread that ends the process when one guarded step exceeds its limit, even when the main thread is blocked in native code (where `SIGALRM` handlers never run); `STALL_EXIT_CODE` = 75 tells a driver to relaunch with resume |

## Errors (`errors.py`)
Errors cross module boundaries as `ErrorInfo` JSON, never bare exceptions. Inside a process use `AHError(info)`.

| Code | Stage (typical) | Meaning | Retryable |
|---|---|---|---|
| INVALID_REQUEST | request | schema/value validation failed | no |
| UNKNOWN_SKILL | request/agent | skill id not in the registry | no |
| TARGET_UNREACHABLE | request/perception | target outside the reachable workspace | no |
| GENERATION_FAILED | generation | the diffusion/IK pipeline raised or produced garbage | yes |
| NO_FEASIBLE_CANDIDATE | generation/adapter | every candidate rejected by validation | yes |
| TIMEOUT | any | a stage exceeded its deadline | yes |
| SERVICE_UNAVAILABLE | any | generation server / GPU / provider unreachable | yes |
| TRACKING_FAULT | tracking | tracker diverged / guard fired | no |
| ROBOT_FELL | tracking/sim | fall detected | no |
| SIM_ERROR | sim | simulator crashed or misbehaved | no |
| PERCEPTION_FAILED | perception | target not detected / depth invalid | yes |
| AGENT_INVALID_OUTPUT | agent | malformed or non-schema tool call | yes |
| AMBIGUOUS_INSTRUCTION | agent | needs a clarification, not a retry | no |
| INTERNAL | any | bug / unexpected exception | no |

```python
from agentic_humanoids.common.errors import target_unreachable, AHError, from_exception
e = target_unreachable("button 2.4 m away", stage="request", detail={"dist_m": 2.4})
e.model_dump_json()
# {"code":"TARGET_UNREACHABLE","message":"button 2.4 m away","detail":{"dist_m":2.4},"retryable":false,"stage":"request"}
raise AHError(e)                      # exception form;  AHError.from_json(exc.to_json()).info == e
from_exception(TimeoutError("x"))     # -> ErrorInfo(code=TIMEOUT)
```
`tests/unit/test_errors.py` asserts exactly 14 unique codes; its check against the architecture decision record's
error-code list (ADR-10) is skipped when that record is not present, as in a fresh clone.

## Logging (`logging.py`)
```python
from agentic_humanoids.common.logging import configure_logging, get_logger, request_context, log_event
configure_logging("runs/exp/<run_id>/logs/run.jsonl")          # JSONL file (INFO+) and stderr (WARNING+)
with request_context("req123", stage="generation", run_id="<run_id>"):
    log_event(get_logger("motiongen"), "info", "candidate scored", idx=2, score=0.91)
```
Sample line:
`{"ts": "2026-11-23T09:42:30.337+00:00", "level": "INFO", "logger": "ah.motiongen", "msg": "candidate scored", "run_id": "...", "request_id": "req123", "stage": "generation", "fields": {"idx": 2, "score": 0.91}}`

## GPU / host (`gpu.py`)
Rules: exactly one visible GPU for Isaac, prefer GPUs 8/9 (8 is shared), JAX must not preallocate, the Isaac lock file must be 0666, `AH_GPU=n` overrides.
```python
from agentic_humanoids.common.gpu import query_gpus, pick_gpu, isaac_env, jax_env, apply_env
gpu = pick_gpu(min_free_gb=20, prefer=[8, 9])       # runs nvidia-smi; raises AHError(SERVICE_UNAVAILABLE) if none fits
env = {**os.environ, **isaac_env(gpu)}              # pass to subprocess.run(..., env=env)
```
Shell: `source scripts/env/host_env.sh isaac 9` (or `jax 9`).

## Config (`config.py`)
Layout `configs/<group>/<name>.yaml` (plus top-level files such as `configs/tracking.yaml`). A stub `example.yaml` exists in the groups `motiongen, tracking, sim, scenes, perception, agent, eval`; the other groups (`adapter, demo, experiments, real`) have none.
```python
from agentic_humanoids.common.config import load_config, ConfigModel, dump_resolved, config_hash
class TrackerCfg(ConfigModel):          # extra="forbid"; CONFIG_VERSION = 1
    policy_hz: float = 50.0
cfg = load_config("tracking/example", ["params.timeout_s=30", "paths=[a,b]"], model=ExampleConfig)
```
Grammar: `config_version` integer required; `extends: group/base` deep-merges (dicts merge, lists/scalars replace);
overrides are `dotted.key=value` with value parsed by `yaml.safe_load` (+ `1e-3` fix-up -> float): `x=true`, `x=1e-3`, `x=[1,2]`, `x=null`, `x=text`;
`${env:VAR}` / `${env:VAR:-default}` interpolation (whole-string interpolation is re-parsed, so `"${env:N}"` becomes the int 3).
Errors (`ConfigError`, code INVALID_REQUEST) carry `detail["key"]` = offending dotted key (unknown key, wrong type, `config_version` mismatch, missing env var).
Units go in key names (`standoff_m`, `timeout_s`).

## Run manifests (`runs.py`)
```python
from agentic_humanoids.common.runs import RunContext
with RunContext("exp", config=cfg, seeds={"global": 0}, gpu_id=9) as run:   # keyword-only: config, seeds, gpu_id, parent_run_id, runs_root, command, headline_metric_keys
    ...  # write into run.path("motions", "x.npz"), run.path("telemetry", ...), run.path("media", ...)
    run.write_metrics({"success": 1.0})
```
`runs_root` defaults to `$AH_RUNS_DIR`, else `<repo>/runs`. Layout: `runs/<exp>/<run_id>/{manifest.json, config_resolved.yaml?, metrics.json, motions/, telemetry/, media/, logs/}` and `runs/<exp>/index.jsonl` (one line per finished run).
`run_id = YYYYMMDDTHHMMSSZ-<8hex>`. Manifest keys: `schema_version, run_id, experiment, status (running|ok|error), started_utc, finished_utc, git_sha, git_dirty, code_snapshot, submodule_shas, versions, config, config_hash, seeds, host, gpu_id, command, parent_run_id, error` (+ `size_bytes`, `size_warning`). Written atomically at start (`running`) and at exit. `git_sha` / `git_dirty` are `null` while the repo has no commits or when the root is not the top level of a git work tree. A run dir > 2 GiB triggers a warning.

Code snapshots (`scripts/eval/snapshot_code.sh`, see the eval README): a snapshot root holds `SNAPSHOT.json` (`id` = `m4_<hash12>`, `hash`, `trees`, `parent_git_sha`, `parent_git_dirty`, `created_utc`), written last. There `git_info()` returns the recorded `parent_git_sha` / `parent_git_dirty` without asking git (the snapshot has no `.git`, so git would describe the parent's current worktree), and `code_snapshot` in the manifest is `code_snapshot_id()`: `$AH_CODE_SNAPSHOT` (exported by the snapshot's `scripts/eval/run_m4_benchmarks.sh`), else the record's `id`, else `null`.

## Quality gate
`scripts/ci/run_checks.sh [-e env] [-p "test paths"] [-l "lint paths"] [--sim]` — ruff (else compileall) then `pytest -m "not sim and not llm"` in trajgen and sonic; details to `logs/ci_<ts>.log`, one PASS/FAIL line per stage on stderr, non-zero exit on any failure.

## Tests
```bash
.envs/trajgen/bin/python -m pytest tests/unit/test_errors.py tests/unit/test_common_infra.py -q
.envs/sonic/bin/python   -m pytest tests/unit/test_errors.py tests/unit/test_common_infra.py -q

.envs/sonic/bin/python   -m pytest tests/unit/test_common_watchdog.py -q    # RunWatchdog
.envs/sonic/bin/python   -m pytest tests/unit/test_code_snapshot.py -q    # code snapshot record, git_info / code_snapshot provenance
.envs/sonic/bin/python -m pytest --doctest-modules src/agentic_humanoids/common -q   # docstring examples
```

## Extending this module
- New shared helpers go in the matching file here (`errors.py`, `logging.py`, `gpu.py`, `config.py`, `runs.py`,
  `watchdog.py`); keep `common` free of imports from other `agentic_humanoids` modules and of heavy deps (it must import in
  both the trajgen and sonic envs).
- Tests: add CPU tests to `tests/unit/test_common_infra.py` (or a new `tests/unit/test_common_<topic>.py`) and give every
  public function a doctest; run them in both envs.
- Contracts: the 14 `ErrorCode` values and the `ErrorInfo` JSON shape are a cross-module API (`tests/unit/test_errors.py`
  asserts the count; adding a code means updating that test, this README, `docs/modules/common.md` and `docs/apis.md`).
  Keep the manifest keys, `run_id` format, `config_version` requirement and `ConfigError.detail["key"]` stable.

## UI event stream (`events.py`, ticket M7)

The episode process writes, the UI process (M8) reads; nothing here imports `ui`. Code calls an `EventEmitter`; it stamps
the envelope, validates the event against `schemas/ui_events.py` and writes it to its sink. An invalid event is dropped
and counted in `emitter.errors` (an emit never stops a run). Without an emitter nothing is written.

`task_complete` is terminal. Hooks registered with `em.on_task_complete(fn)` run just before it is written (the
orchestrator's `attach_events` registers the run video's `stop_video`, so the `video` stop event comes first), and any
event emitted afterwards is refused and counted in `em.errors` (`strict=True` raises). Use one emitter per run folder;
`run_dir_for(run_id)` gives `<repo>/<events.runs_subdir>/<run_id>`. A `StateSampler` reused across a sim reset (sim time
going back) restarts its schedule, so the new episode is sampled from its first step.

```python
from agentic_humanoids.common.events import EventEmitter, StateSampler, read_events, check_invariants, run_dir_for
em = EventEmitter.for_run(run_dir_for("<run>"))           # runs/ui/<run>/events.jsonl
em.emit("user_message", text="sort the cubes")
with em.call_scope("c1_0"):                                 # events inside carry call_id = c1_0
    em.emit("skill_start", request_id="call0_place", skill="place", object_id="bucket_red")
evs = read_events("runs/ui/<run>"); check_invariants(evs)   # [] when every start has a result and task_complete is last
```

Sample line: `{"kind":"tool_call_start","run_id":"run1","seq":3,"t_wall":1765300000.1,"t_sim":null,"video_frame":null,"call_id":"c1_0","turn":1,"skill":"pick_side_table","args":{"object_id":"cube_red"},"tool_kind":"skill","attempt":1,"retry_of":null,"catalogue_ref":"skill:pick_side_table"}`.
`StateSampler` rows (`state.jsonl`): `{t_sim, t_wall, video_frame, root_pos, root_quat_wxyz, q[29], objects: {id: [x,y,z,qw,qx,qy,qz]}, attached, window}`.
Numbers (`state_hz` 10, rounding, file names, text cut-off `max_text_chars`, the per-message cut of `agent_prompt` events
`max_prompt_chars`) are in `configs/ui.yaml` `events`.

Measured (bluesclues, `OMP_NUM_THREADS=4 PYTHONPATH=src .envs/sonic/bin/python -m pytest -q -rf -m "not sim and not gpu"
tests/unit --junitxml=...`; the two runs ran at the same time on the same node, load average about 7). Before M7
(fbf580d): 824 s wall clock (`START_EPOCH` / `END_EPOCH` in `logs/m7fix_suite_before.log`), 2150 tests, sum of test
times 811.5 s (`logs/m7fix_suite_before.xml`). With M7 and its fixes (wave3/m7-fixes @ 49c23e6): 939 s wall clock,
2169 tests, sum of test times 926.7 s, of which `tests/unit/test_ui_events.py` is 115.7 s (its three `slow` kinematic
pick tests: 3-cube sort, pick + place with events, the no-emitter write check) and everything else 811.0 s. So the emit
points cost nothing measurable when no emitter is set; the new tests cost about 2 minutes. Both runs had the same 4
failures (test_eval_protocol `test_arm_requires_ids_exist_in_backlog_index` and `test_cells_file_is_up_to_date_with_037_model`,
test_gripper `test_press_aims_the_closed_inspire_hand_when_mounted`, test_real_pipeline `test_press_and_hand_target_geometry`).
pytest printed no final summary line in either log; the counts come from the junit XML files.
