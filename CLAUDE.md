# CLAUDE.md — guide for coding agents working in this repository

You are inside the `agentic_humanoids` repository. **Every path in this file, and every path you write in code, docs or
reports, is relative to the repository root.** Never hard-code absolute or host-specific paths, user names or host names:
code finds the repo root from `__file__` (or the `AH_ROOT` environment variable), shell scripts from `BASH_SOURCE`.

To extend existing code (where new code goes, recipes for new skills/backends/metrics/hardware tools, doc-sync checks),
read `docs/building_on_the_code.md` and the "Extending this module" section of the owning module's README.

## What this project is

The main execution pipeline uses a simulated Unitree G1 (29 DoF):

natural-language instruction (+ scene) → **perception** → **agent** (replay or live provider) → 3D grounding →
**motiongen** (DreamControl: OmniControl diffusion + PyRoki retarget + IK) → **adapter** (DreamControl 27-DoF → G1-29,
ground fix, validation) → **tracking** (pretrained GEAR-SONIC whole-body policy in Isaac Lab) → **sim** (scenes, detectors)
→ **eval** (metrics, sweeps, statistics). See `deploy` for hardware transport and `docs/real_robot.md` for the standing-press workflow.

Three APIs (see `docs/apis.md`):
- **API-1** `generate_motion(MotionRequest) -> MotionResult` — `src/agentic_humanoids/motiongen/` (library) and
  `services/motiongen_server/` (localhost HTTP job service) + `src/agentic_humanoids/motiongen/service/client.py`.
- **API-2** `execute_skill(SkillRequest, runtime) -> ExecutionResult` — `src/agentic_humanoids/orchestrator/execute_skill.py`
  (closed-loop re-grounding: plan the reach in the *measured* pelvis frame, because SONIC does not track root position).
- **API-3** `execute_instruction(instruction, observation, runtime, agent_cfg) -> TaskResult` —
  `src/agentic_humanoids/orchestrator/execute_instruction.py`.

All APIs return structured errors (`ErrorCode` in `src/agentic_humanoids/common/`) instead of raising across module boundaries.

## Layout

| Path | Contents |
|---|---|
| `src/agentic_humanoids/<module>/` | one package per module, each with a `README.md`: `common`, `schemas`, `skills`, `frames`, `adapter`, `motiongen` (+ `ik/`, `service/`), `tracking`, `sim`, `render`, `perception`, `agent`, `orchestrator`, `eval`, `deploy`, `real`, `library` (skill-library code; catalogue in `library/`), `taskloop` (generic task loop for any typed task) |
| `services/motiongen_server/` | API-1 HTTP service |
| `configs/` | all tunable numbers (YAML, validated by pydantic models); never inline constants |
| `schemas/json/` | JSON-schema goldens (regenerate with `scripts/tools/export_json_schemas.py`) |
| `scripts/` | entry points per module, env installers (`scripts/env/`), GPU job runner (`scripts/remote/clifford/run_job.sh`) |
| `tests/{unit,contract,sim,gpu,regression}/` | pytest; markers `sim`, `gpu`, `slow`, `llm` (`llm` is never selected) |
| `docs/` | public documentation: `index.md`, `getting_started.md`, `apis.md`, `modules/<module>.md`, `results.md` |
| `submodules/` | upstream DreamControl and GR00T-WholeBodyControl, cloned at the commits in `scripts/remote/clifford/submodules.pins` — **never modify** |

Git-ignored and possibly absent in your clone: `internal/` (private plans and notes), `runs/` (generated outputs),
`logs/`, `.tmp/`, `assets/` (downloaded checkpoints), `.envs/` (virtualenvs), `submodules/` contents. Do not write
public docs into `internal/`, and do not make code depend on it.

## Environments (never merge them)

- `.envs/trajgen/bin/python` — Python 3.10: diffusion sampling, PyRoki/JAX retarget, IK, the API-1 server.
- `.envs/sonic/bin/python` — Python 3.11: Isaac Sim 5.1 / Isaac Lab 2.3.2, SONIC, perception, agent, orchestrator, eval.
- Build with `scripts/env/install_trajgen_env.sh` and `scripts/env/install_sonic_env.sh` (reference wrapper with known fixes:
  `scripts/remote/clifford/02_setup_envs.sh`; trajgen needs a uv-managed Python with headers:
  `UV_PYTHON_PREFERENCE=only-managed`). The package itself is installed editable with `--no-deps` into both envs.
- **Data crosses envs only as `CanonicalMotion` `.npz` + JSON** (never pickled torch/jax objects).

## Contracts you must keep

- `CanonicalMotion`: 29 joints in MuJoCo/SDK order, `q` in radians, `root_pos` world z-up with foot soles at z = 0,
  quaternions **wxyz** (xyzw only at the SONIC motion-library boundary), `fps`, `phases`, `contact_frame`, `target`.
- Frames: world (z-up, x forward), `robot_base` (yaw-only, captured at request time), pelvis, camera (OpenCV optical).
- The +0.035 m ground-height fix is applied exactly once (adapter import).
- The adapter is strict: non-zero waist roll/pitch is rejected unless the `arm_reik` policy is configured.
- Picking uses an **attachment-grasp** abstraction (SONIC's G1 asset has fixed fingers); disclose it in every pick result.
- Perception backends are pluggable (`gt`, `oracle`, `learned`, `hybrid`, chosen by `perception.backend`); downstream code
  must not depend on a specific backend.

## Running things

- **Headless only.** Never open a GUI, viewer or livestream. Images and video: Isaac RTX cameras (where the driver supports
  them) or MuJoCo EGL (`MUJOCO_GL=egl`).
- **One GPU per process, idle GPUs only.** Launch GPU work through
  `scripts/remote/clifford/run_job.sh <gpu> logs/<name>.log <command...>`; it refuses busy GPUs, pins
  `CUDA_VISIBLE_DEVICES` and writes `[run_job] EXIT_CODE=<n>` at the end of the log. Check `nvidia-smi` first and never
  touch processes you did not start.
- Long output goes to `logs/<name>.log`; read it with `tail`/`grep`. Do not print large logs or open large files.
- CPU tests: `.envs/sonic/bin/python -m pytest -m "not sim and not gpu" tests/unit` (and the same with
  `.envs/trajgen/bin/python` for trajgen-side modules). Doctests: `--doctest-modules src/agentic_humanoids/<module>`.
- Plans tooling (only if `internal/` is present): `python3 scripts/plan_tools/check_plan.py`, `progress_checklist.py`.

## Definition of done for any change

1. Code under the owning module, type hints, small files; configurable numbers in `configs/`.
2. Every public function/class has a docstring with a **runnable sample input and output**.
3. The module `README.md` (and `docs/modules/<module>.md` if the interface changed) is updated.
4. Tests added or updated, and passing (CPU tests at least; `sim`/`gpu` tests for runtime changes).
5. Report measured numbers only; state failures plainly.
6. Do not edit another module's code to make yours work: document the request in that module's README or open an issue.
7. Never modify `submodules/`; never commit secrets, checkpoints, generated `runs/` or large binaries.
