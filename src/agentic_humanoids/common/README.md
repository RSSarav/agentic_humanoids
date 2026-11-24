# common — errors, logging, GPU/host helpers, config, run manifests

**Envs:** any (py3.10 trajgen/dreamcontrol, py3.11 sonic). Deps: pydantic>=2, numpy, pyyaml, stdlib only.
**Issues:** 125 (errors + logging), 126 (GPU/host), 010.1 (config), 010.2 (run manifest), 009 (quality gate script).

## Files
| File | Purpose |
|---|---|
| `errors.py` | `ErrorCode` (14 codes), `ErrorInfo` model, `AHError` exception, helper constructors |
| `logging.py` | JSONL logger, `request_id`/`run_id`/`stage` contextvars, quiet stderr (WARNING+) |
| `gpu.py` | `pick_gpu`, `parse_nvidia_smi_csv`, `isaac_env`, `jax_env`, `ensure_isaac_lock_permissions` (shell twin: `scripts/env/host_env.sh`) |
| `config.py` | `load_config`, dotted overrides, `${env:VAR}`, `extends`, `dump_resolved`, `config_hash`, `ConfigModel` |
| `runs.py` | `RunContext`, `write_manifest`, `append_index`, git/submodule SHAs |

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
A test parses ADR-10 in `internal/Plans/Simulation_Architecture_Decisions.md` and asserts the enum matches it.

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
Layout `configs/<group>/<name>.yaml`, groups `motiongen, tracking, sim, scenes, perception, agent, eval`; a stub `example.yaml` exists in each.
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
with RunContext("exp", config=cfg, seeds={"global": 0}, gpu_id=9) as run:
    ...  # write into run.path("motions", "x.npz"), run.path("telemetry", ...), run.path("media", ...)
    run.write_metrics({"success": 1.0})
```
Layout: `runs/<exp>/<run_id>/{manifest.json, config_resolved.yaml?, metrics.json, motions/, telemetry/, media/, logs/}` and `runs/<exp>/index.jsonl` (one line per finished run).
`run_id = YYYYMMDDTHHMMSSZ-<8hex>`. Manifest keys: `schema_version, run_id, experiment, status (running|ok|error), started_utc, finished_utc, git_sha, git_dirty, submodule_shas, versions, config, config_hash, seeds, host, gpu_id, command, parent_run_id, error` (+ `size_bytes`, `size_warning`). Written atomically at start (`running`) and at exit. `git_sha` is `null` while the repo has no commits. A run dir > 2 GiB triggers a warning.

## Quality gate
`scripts/ci/run_checks.sh [-e env] [-p "test paths"] [-l "lint paths"] [--sim]` — ruff (else compileall) then `pytest -m "not sim and not llm"` in trajgen and sonic; details to `logs/ci_<ts>.log`, one PASS/FAIL line per stage on stderr, non-zero exit on any failure.

## Tests
```bash
.envs/trajgen/bin/python -m pytest tests/unit/test_errors.py tests/unit/test_common_infra.py -q
.envs/sonic/bin/python   -m pytest tests/unit/test_errors.py tests/unit/test_common_infra.py -q
.envs/sonic/bin/python -m pytest --doctest-modules src/agentic_humanoids/common -q   # docstring examples
```
