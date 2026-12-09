# tracking: SONIC closed-loop runtime in Isaac Lab

> Interface as of this snapshot. This module is still being extended; the docstrings carry runnable examples.

`src/agentic_humanoids/tracking/`. **Env:** `.envs/sonic` (Isaac Sim 5.1 / Isaac Lab 2.3.2) plus one GPU for
`SonicTracker`. The pure helpers (`reference`, `telemetry`, `guards`, `clock`, `segments`, `config`, `dr`,
`smpl`, `studies`) also import in trajgen.

## Purpose

This module runs NVIDIA's pretrained **GEAR-SONIC** whole-body policy (`sonic_release/last.pt`) headless in Isaac
Lab against reference motions supplied at runtime. A reference can be **replaced mid-episode without resetting
(teleporting) the robot**. A `CanonicalMotion` goes in. A closed-loop simulated G1, a run summary (status +
`ErrorInfo`) and per-step telemetry come out.

## How it works

1. **Launch:** runs SONIC's own `eval_agent_trl.py` unmodified (via `runpy`) with Hydra overrides. A hook
   captures the live `env` and `model`, so observations, history buffers, terminations and the checkpoint are
   exactly SONIC's. PhysX enhanced determinism is on. A button wall and props can be injected through `sim`.
2. **Reference:** `set_motion` resamples the motion to 50 Hz, checks the sole-at-0 height convention, re-grounds
   it rigidly to the robot's measured pelvis xy/yaw, prepends a 0.5 s quintic lead-in from the measured pose, pads
   an end hold (at least 2 s), and writes it into SONIC's motion library (one entry). SONIC's own FK computes the
   body targets.
3. **Step:** `policy.act_inference` + `env.step` at 50 Hz. After each step it reads the state once, runs the
   **guards** (fall, NaN, joint limit, timeout, SONIC termination -> `ROBOT_FELL`, `TRACKING_FAULT`, `TIMEOUT`),
   writes a telemetry row, runs step callbacks (in-loop detectors), and extends the end hold as needed.
4. **Chaining:** `SegmentQueue` executes motions back to back, holding the last pose in between.
5. **Domain randomization (optional):** with `domain_randomization` and `dr_per_reset` on, each `reset(seed)`
   re-creates the PhysX scene and re-draws SONIC's startup DR terms from the seed. The same seed gives a
   bitwise-identical episode.

## Public interface

```python
from agentic_humanoids.tracking import SonicTracker, TrackerConfig, SegmentQueue
from agentic_humanoids.schemas.motion import load_npz
tr = SonicTracker(TrackerConfig.load(overrides={"scene": "configs/scenes/button.yaml"}))   # ~40-60 s, once per process
tr.reset(seed=0)                                    # standing default pose -> robot_state dict
out = tr.execute(load_npz("runs/import_dc/Kick/11_n.npz"), name="kick")
out["status"], round(out["mpjpe_l_mm"], 1)          # ('ok', 20.6)   (measured, DR off)
seg = tr.set_motion(load_npz("runs/import_dc/Button_Press/12_n.npz"), name="press")   # hot swap, no reset
tr.run_until_ref_done(extra_hold_s=1.0)["status"]   # 'running'
tr.save_telemetry("runs/tracking/demo/telemetry.npz")   # + telemetry.meta.json
tr.close()
```

| Call | Meaning |
|---|---|
| `SonicTracker(cfg: TrackerConfig | None = None, app_hooks: list[Callable] | None = None)` | launch Isaac + SONIC; `app_hooks` run right after Kit starts |
| `reset(seed=None, reference=None, *, spawn_xy_yaw=None, settle_s=None, dr_seed=None) -> dict` | standing pose (or spawn on `reference` frame 0), optional env-local `(x, y, yaw)`; clears history, guards, telemetry |
| `set_motion(motion, **kw) -> dict` / `set_reference(q, root_pos, root_quat, fps, *, align, lead_in_s, ground_fix_m, end_hold_s, time_scale, name, source, smpl)` (alias `chain_reference`) | hot-swap a reference, no reset; returns the segment (incl. `contact_lib_frame`) |
| `step(n)` | StepInfo `{time_s, ref_idx, ref_done, guard, status, q, qd, root_pos, root_quat, body_pos, ...}` |
| `run_until_ref_done(max_s, extra_hold_s)` | run until the motion ends, a guard trips, SONIC terminates, or the time budget runs out |
| `execute(motion, *, max_s=120.0, extra_hold_s=0.0, telemetry_path=None, **kw) -> dict` | RunSummary `{status: ok/fell/fault/timeout/invalid, error, steps, time_s, mpjpe_l_mm, pelvis_drift_m}`; never raises for runtime faults |
| `robot_state()`, `body_poses()`, `reference_body_pose(body, frame)`, `dr_draw()` | ground-truth state, reference FK, current DR draw |
| `set_button(xyz, yaw)`, `button_travel()`, `add_step_callback(fn)` | scene helpers, in-loop detectors |
| `telemetry_arrays()`, `save_telemetry(path, meta)` | per-step arrays (`telemetry/1`) |
| `SegmentQueue(tracker, max_s_per_segment=120.0, stop_on_error=True)` | `.push(m, ...)`, `.run()`, `.on_segment_end(cb)`, `.hold(s)` |
| `list_example_clips()`, `clip_info(name)`, `load_example_clip(name) -> CanonicalMotion` (`tracking.example_clips`) | SONIC's 13 shipped example clips as `CanonicalMotion` (source of the `play_motion` skill) |
| `load_telemetry`, `mpjpe_l`, `mpjpe_g`, `compare_runs`, `validate_file`, `GuardSet`, `PlaybackClock` | telemetry I/O and metrics, guards, playback clock |

Telemetry (`telemetry/1`, read by `eval.telemetry`): per step `time_s, ref_idx, robot_q, ref_q, robot_root_pos/quat,
ref_root_pos/quat, robot_body_pos/ref_body_pos (14,3), actions, terminated, ref_done, guard_code`, hand positions,
foot and hand contact flags and forces, and in scene runs `button_travel, button_pose, prop_pose`. The sidecar
`<name>.meta.json` holds the config hash, seed, checkpoint sha256, git SHAs and frame conventions.
`scripts/tracking/metrics_from_telemetry.py <telemetry.npz>` computes eval's tracking, end-effector and stability
metrics from the file alone.

SMPL encoder (`use_encoder: smpl`): every reference then needs an SMPL track from
`adapter.smpl_converter.human_to_sonic_smpl`. Without one, the tracker refuses with `INVALID_REQUEST`.

## Configs read

`configs/tracking.yaml`: `checkpoint` (`submodules/GR00T-WholeBodyControl/sonic_release/last.pt`), `gpu`
(null = the caller's `CUDA_VISIBLE_DEVICES` or `$AH_GPU`), `use_encoder`, the switches `domain_randomization`,
`dr_per_reset`, `observation_corruption`, `push_events`, `sonic_terminations`, `num_envs`, `reset_physics`,
`contact_force_threshold_n`, `deterministic_physics`, `settle_s`, `enable_cameras`, `ground_fix_m`,
`height_check(_tol_m)`, `end_hold_s`, `lead_in_s`, `velocity_source`, `scene`, `props`, `max_wall_s`, `guards`, `work_dir`.
Also `configs/tracking/example_clips.yaml` (SONIC example clips, `example_clips.py`, used by the `play_motion` skill). Also `configs/scenes/button.yaml` (via `scene:`) and
`configs/tracking_studies.yaml` (E6/R153 studies).

## Tests

```bash
.envs/sonic/bin/python -m pytest tests/unit/test_tracking_*.py --doctest-modules src/agentic_humanoids/tracking -q   # CPU, seconds
scripts/remote/clifford/run_job.sh <gpu> logs/tracking_sim.log .envs/sonic/bin/python -m pytest tests/sim/test_tracking_sim.py -m sim -q
scripts/remote/clifford/run_job.sh <gpu> logs/tracking_final.log scripts/tracking/run_final_validation.sh   # all stages + clips, ~75 min
```

Single stages: `scripts/tracking/validate_tracking.py --stage <main|g2d|guards|dc14|chain3|hold300|sanity|analytic|dr|drseeds|slowdown|numenvs|parity|reset>`,
or several in one job via `scripts/tracking/run_remaining_stages.sh g2d:A g2d:B guards`.

## Limitations

* One `SonicTracker` per process, because Isaac Sim cannot launch twice. `close()` frees the env, but the CUDA
  context lives until the process exits.
* About 15 control steps/s wall time on an RTX 3090 (measured), roughly 3x slower than real time.
* Bitwise reproducible for the same seed and call sequence. Runs with `num_envs` 1 and 2 are **not** bitwise
  equal (0.085 m max body difference over 24.8 s, measured).
* SONIC mode 0 has no root-position input, so references drift in the world. Closed-loop re-grounding lives in
  the [orchestrator](orchestrator.md).
* Fixed Dex3 fingers mean there are no grasp physics; grasping is `sim`'s attachment abstraction.
* `ground_fix_m` defaults to 0.0, because CanonicalMotion already has the sole at z = 0. Pass 0.035 only for raw
  DreamControl arrays.
