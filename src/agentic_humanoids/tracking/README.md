# tracking - SONIC closed-loop runtime (milestone M2D)

Runs NVIDIA's pretrained **GEAR-SONIC** whole-body policy (`sonic_release/last.pt`) in Isaac Lab (headless,
`.envs/sonic`) against reference motions that **we supply at runtime and can replace mid-episode without
resetting (teleporting) the robot**, optionally inside the `sim` button scene. A `CanonicalMotion` goes in; a
closed-loop simulated G1, a structured run summary (status + `ErrorInfo`) and per-step telemetry come out.

Issues: 136 (runner design), 051/052 (reference buffer), 053 (playback clock), 054 (`SonicTracker`), 017
(deterministic reset), 016 (physics sanity), 056 (telemetry), 058 (guards), 137 (chaining), 138 (determinism).

## How it works

1. **Launch** (`launch.py`): `SonicTracker()` executes SONIC's own `eval_agent_trl.py` unmodified (via `runpy`) with
   Hydra overrides for `num_envs` envs (default 1), and switches for startup DR, observation corruption, push events
   and SONIC's eval terminations, plus a standing placeholder motion file. A hook on `ImEvalCallback.on_step_end`
   captures the live `env` and `model`, then aborts the rest of SONIC's loop, so observation terms, history buffers,
   terminations and the checkpoint are exactly SONIC's. Before Kit builds the scene, an `AppLauncher` hook turns on
   PhysX enhanced determinism and (if `scene:` or `props:` is set) injects the button wall / props via
   `sim.scene_builder.install_scene_patch`.
2. **Reference** (`reference.py`): the motion library holds **one** entry. `set_reference`/`set_motion` resamples
   the (T,29) MuJoCo-order motion to 50 Hz (clamped cubic spline + `RotationSpline`), checks the sole-at-0 height
   convention, **re-grounds** it rigidly to the robot's measured pelvis xy/yaw, prefixes a 0.5 s quintic lead-in
   from the measured pose, pads an end hold (at least 2 s), writes it into SONIC's motion library (SONIC's own
   FK/velocity code; tensor contract below) and points the command cursor at frame 0. The robot is never reset, so
   segments chain.
3. **Step** (`sonic_tracker.py`, `readout.py`): `policy.act_inference` + `env.step` at 50 Hz. After every step: one
   GPU->CPU copy of the state (`StateReader`: joints, 14 tracked bodies, hands, contacts, button, props),
   **guards** (`guards.py`: fall / NaN / joint limit / timeout / SONIC termination -> `ROBOT_FELL`,
   `TRACKING_FAULT`, `TIMEOUT`), a telemetry row (`telemetry.py`), step callbacks, and an automatic extension of the
   end hold once the real motion has ended and before the library would run out (long waits never hit SONIC's
   end-of-motion reset).
4. **Chaining** (`segments.py`): `SegmentQueue.push(motion)`; `run()` executes the queue back to back, holding the
   last pose in between; `on_segment_end` callbacks can push the next segment (closed-loop re-grounding, 139).
5. **Domain randomization per reset** (`dr.py`): with `domain_randomization: true` and `dr_per_reset: true` (default)
   every `reset(seed)` re-creates the PhysX scene (masses, COMs, materials back to the USD values; Isaac Lab re-creates
   the articulation data, so the default joint positions are nominal again), seeds python/numpy/torch with the DR seed
   (`dr_seed`, default = `seed`), re-initialises the class-based startup terms (the friction buckets are sampled in
   `__init__`) and runs `event_manager.apply(mode="startup")`: SONIC's four startup DR terms (link friction /
   restitution, default joint offsets, torso COM, wrist/torso mass) are drawn again exactly as at env creation. Then
   it re-seeds with `seed` for the episode. Same seed -> same draw and a bitwise-identical episode; different seeds ->
   independent draws. The draw (per-body mass scale, COM offset, per-joint default offset, per-shape friction /
   restitution, `nominal_hash`, `draw_hash`) is returned by `dr_draw()` and written to telemetry meta (`dr`).
   DR off: unchanged (PhysX re-created from the 2nd reset on, `reset_physics`).

## Public interface (all docstrings carry a sample input/output)

```python
from agentic_humanoids.tracking import SonicTracker, TrackerConfig, SegmentQueue, load_telemetry, mpjpe_l
from agentic_humanoids.schemas.motion import load_npz

tr = SonicTracker(TrackerConfig.load(overrides={"scene": "configs/scenes/button.yaml"}))  # ~40-60 s, once
tr.reset(seed=0)                                    # standing default pose; -> robot_state dict
tr.step(50)["status"]                               # 'running'
kick, press = load_npz("runs/import_dc/Kick/11_n.npz"), load_npz("runs/import_dc/Button_Press/12_n.npz")
out = tr.execute(kick, name="kick")                 # chained, run to the end
out["status"], round(out["mpjpe_l_mm"], 1)          # ('ok', 20.6)
seg = tr.set_motion(press, name="press")            # second reference, no reset; seg["contact_lib_frame"]
p, q = tr.reference_body_pose("right_wrist_yaw_link", seg["contact_lib_frame"])
tr.set_button(face_xyz, yaw)                        # place the cap (env-local m); see validate_tracking._place_button_for
tr.run_until_ref_done(extra_hold_s=1.0)["status"]   # 'running'
tr.save_telemetry("runs/tracking/demo/telemetry.npz")   # + telemetry.meta.json
tr.close()
```

| call | meaning |
|---|---|
| `reset(seed, reference=None, *, spawn_xy_yaw=None, settle_s=None, dr_seed=None)` | seed python/numpy/torch; standing pose (or spawn on `reference` frame 0, replay mode), optionally at an env-local `(x, y, yaw)` and settled; clears history, guards, telemetry; button and props back to their configured poses; DR on: fresh draw from `dr_seed` (default `seed`) |
| `dr_draw()` | the DR draw in effect: `{seed, mode, terms, mass_scale, com_offset_m, joint_default_offset_rad, friction_static/dynamic, restitution (+ _range), nominal_hash, draw_hash, action_offset_err_rad}`; `None` with DR off |
| `set_reference(q, root_pos, root_quat, fps, *, align=True, lead_in_s=None, ground_fix_m=None, end_hold_s=None, time_scale=1.0, name=None, source=None, smpl=None)` / `chain_reference(...)` (alias) | hot-swap raw arrays, no reset; returns the segment dict; `smpl` = SMPL track (needed with `use_encoder: smpl`) |
| `set_motion(CanonicalMotion, **kw)` / `load_motion(path)` | same from a CanonicalMotion (height convention checked; `INVALID_REQUEST` if feet start > 20 mm below the floor); segment gains `contact_lib_frame`, `end_effector`, `source` |
| `step(n)` | StepInfo `{time_s, steps, segment_id, ref_idx, ref_time_s, ref_done, terminated, ref_exhausted, guard, status, action_norm, q, qd, root_pos, root_quat, body_pos, body_names}` |
| `run_until_ref_done(max_s, extra_hold_s)` | until the motion ended / guard / termination / budget (`status='timeout'`) |
| `execute(motion, *, max_s, extra_hold_s, telemetry_path, **kw)` | RunSummary `{status: ok/fell/fault/timeout/invalid, error (ErrorInfo dict), segment, steps, time_s, mpjpe_l_mm, pelvis_drift_m}`; never raises for runtime faults |
| `robot_state()` | ground-truth q, qd, pelvis pose, 14 tracked body positions |
| `body_poses()`, `origin()`, `isaac_scene()` | all robot bodies incl. the Dex3 hand links (merged into the wrist with `hand_model: fixed`, own bodies with `dex3`) (env-local, wxyz); env 0 origin; the live Isaac Lab `InteractiveScene` |
| `hands` | `sim.dex3_hand.FingerDriver` with `hand_model: dex3`, `sim.inspire_isaac.InspireFingerDriver` with `hand_model: inspire` (same API: `set(side, closure)`, `q(side)`), else None. `hand_model: rubber` = alias of `fixed` |
| `segment_frame(src_frame, src_fps)`, `reference_body_pose(body, frame)` | where a source frame landed in the 50 Hz library; reference body pose there (SONIC FK) |
| `set_button(xyz, yaw)`, `button_travel()`, `scene` | button scene helpers (needs `scene:`) |
| `add_step_callback(fn)` | `fn(tracker, row)` after every step (in-loop detectors) |
| `telemetry_arrays()` / `save_telemetry(path, meta)` / `run_meta()` | per-step arrays (below) |
| `SegmentQueue(tracker, max_s_per_segment=120.0, stop_on_error=True)` | `.push(m, blend_s=None, name=None, hold_s=0, **kw)`, `.run(max_segments=None)` -> list of RunSummary (a segment count, not a time budget), `.on_segment_end(cb)`, `.hold(seconds)` |
| `GuardSet`, `GuardConfig`, `GuardEvent`, `PlaybackClock`, `compare_runs`, `validate_file`, `Telemetry`, `load_telemetry`, `mpjpe_l`, `mpjpe_g` | guards (058), clock (053), determinism diff (138), telemetry file check (056), telemetry recorder / loader / metrics |
| `sonic_tracker.motion_source_id(provenance)` | host-independent motion source id written to telemetry |
| `native.list_motions(pkl)`, `native.load_motion(pkl, key)` | read a SONIC motion-lib PKL into tracker arrays (CPU, needs `joblib`) |
| `reference.prepare_reference`, `resample_reference`, `align_to_pose`, `blend_in`, `hold_pad`, `standing_reference`, `constant_reference`, `to_motionlib_entry`, `check_height_convention` | pure reference helpers behind `set_reference` |

Conventions: MuJoCo/SDK joint order, world z-up with the env origin removed, wxyz quaternions, rad, m, 50 Hz.

### SONIC's SMPL encoder (`use_encoder: smpl`, E6 / issue 148)
SONIC's universal-token policy has a g1 encoder (mode 0, robot joint angles; our default), a teleop encoder and an
**SMPL encoder** that reads human joints instead of robot joints: 24 SMPL joints (body 0-21 + thumb tips) in the SMPL
root frame, the SMPL root orientation relative to the robot pelvis (10 future frames, 20 ms apart) and 6 robot wrist
joints. `TrackerConfig.load(overrides={"use_encoder": "smpl"})` selects it; every reference then needs a **SMPL
track** (one frame per source frame of `q`): `reset(seed, reference={..., "smpl": track})` or
`set_reference(..., smpl=track)`, with `track = adapter.smpl_converter.human_to_sonic_smpl(joints_world, fps)`.
`tracking/smpl.py` puts the track on the reference's 50 Hz timeline (lead-in holds the first frame, cubic-resampled robot
frames get linearly interpolated joints / slerped rotations, end hold repeats the last frame) and applies the
re-grounding yaw, then the tracker writes it into SONIC's SMPL record of the library entry and marks the motion as
having SMPL data. The robot reference stays in the library (spawn pose, SONIC's terminations, the wrist joints the
SMPL encoder reads, scoring). Without a track the tracker refuses (`INVALID_REQUEST`): SONIC would otherwise feed the
encoder zeros. At launch an SMPL placeholder (rest skeleton standing, `smpl.standing_smpl_record`) is written because
SONIC's encoder sampling divides by zero for a library without SMPL data when only the SMPL encoder is enabled.
Mechanics (SONIC source): with `use_encoder=smpl` the g1 and (50 %) teleop tokens are also computed for SMPL motions
but the SMPL tokens overwrite them (`assemble_all_tokens`), so the policy acts on the SMPL tokens.

### Retarget studies (E6 SMPL encoder, R153 native 29-DOF retarget)
`scripts/tracking/build_study_inputs.py` (trajgen, GPU) builds paired inputs per sample (pipeline reference R27, native
free-waist R29, SMPL track); `scripts/tracking/run_retarget_studies.{py,sh}` (sonic, GPU) tracks them
(`reset(seed=1000, reference=...)`, eval metrics 088/089/090); `tracking.studies.summarize` aggregates (Wilson CIs for
falls, bootstrap CIs of medians and of paired differences). Config: `configs/tracking_studies.yaml`.

### Switches (`configs/tracking.yaml`)
`domain_randomization`, `observation_corruption`, `push_events` and `sonic_terminations` are each on/off.
`dr_per_reset` (default `true`; only with DR on): re-draw DR on every `reset(seed)` (above); `false` = the legacy single
launch-time draw per process (no PhysX re-creation, so same-process DR-on repeats are not bitwise).
`sonic_terminations: false` removes SONIC's eval termination terms (anchor position/orientation, end-effector and
foot position errors) through SONIC's own `train_only_terminations` list; only the library `time_out` stays, so a fall
is reported by our fall guard (`guard: fall`) instead of `sonic_termination`. `num_envs` (default 1) exists for the
determinism check only: env 0 is driven and recorded.

### Tensor contract (051): what lands in SONIC's motion library
The entry written by `reference.to_motionlib_entry` is loaded by SONIC's `MotionLibBase.load_motions`
(`gear_sonic/utils/motion_lib/motion_lib_base.py`), which builds every tensor itself:

| SONIC tensor (one library frame per 50 Hz step) | built from | order / convention |
|---|---|---|
| `dof_pos` (reference q, `mc.joint_pos`) | `pose_aa[:, 1:] = DOF_AXIS * Reference.q`, summed per joint | entry MuJoCo order; SONIC reorders with `mujoco_to_isaaclab_dof` -> Isaac Lab order |
| `dof_vel` | SONIC finite differences of `dof_pos` (`velocity_source: loader`), or `Reference.qd` (`analytic`) | Isaac Lab order |
| `body_pos_w`, `body_quat_w` (14 tracked bodies, `mc.body_pos_w`) | SONIC FK on the G1 MJCF from `pose_aa` + `root_trans_offset` | sliced by `body_indexes`; quats converted xyzw -> **wxyz** by SONIC |
| root (`body_pos_w[:, 0]`, anchor) | `root_trans_offset = Reference.root_pos`, `pose_aa[:, 0] = rotvec(Reference.root_quat)` | `Reference.root_quat` wxyz -> `root_rot` **xyzw** at the PKL boundary |
| `body_lin_vel_w`, `body_ang_vel_w`, `root_ang_vel_w` | SONIC finite differences of the FK result | world frame |
| motion length (`motion_num_steps`) | `Reference.num_frames` = lead-in + motion + end hold | `n_motion` (real motion end) is kept by the tracker for `ref_done` |

Our side: `Reference` (`q (N,29)` MuJoCo order, `root_pos (N,3)`, `root_quat (N,4)` wxyz, 50 Hz, `n_lead_in`,
`n_motion`). The action-parity stage checks that this conversion feeds the policy the same as SONIC's own PKL entry.

### Telemetry (`telemetry/1`, read directly by `eval.telemetry.load_telemetry`)
Per step: `time_s, ref_time_s, segment_id, ref_idx, robot_q, robot_qd, ref_q (29), robot_root_pos/quat,
robot_root_linvel/angvel, ref_root_pos/quat, robot_body_pos/ref_body_pos (14,3), robot_body_quat/ref_body_quat (14,4),
actions (29), terminated, ref_done, guard_code`, hands `right_hand_pos, left_hand_pos` (robot `rubber_hand` palm point =
wrist_yaw_link + (0.0415, +-0.003, 0)) and `ref_right_hand_pos, ref_left_hand_pos`, contacts `foot_contact,
hand_contact` ([left, right] bool: net contact force on the ankle_roll / wrist_yaw body > `contact_force_threshold_n`;
the sensor is unfiltered, so a hand flag means contact with anything, including the robot's own body: in G2D the
right hand rests on the thigh with 3-4 N before it reaches the button; use `button_travel`/`button_pose` or
`sim.ButtonDetector` for hand-vs-button) with `foot_contact_force_n, hand_contact_force_n` (a kick's airborne phase
shows as no foot in contact); scene runs add `button_travel, button_vel, button_pose (7)` and `prop_pose (P,7)`.
File-level: `body_names, segments_json, schema_version` (+ `prop_names`). Sidecar `<name>.meta.json`: config and its
hash, seed, checkpoint + sha256, git SHAs (repo, SONIC submodule, dirty flag), motion sources per segment, joint names
and frame conventions, contact bodies, button pose, props. Telemetry lives in memory until `reset`, so
`save_telemetry` works after any abort (guard trip, SONIC termination); `telemetry.validate_file(path)` checks a file.
`scripts/tracking/metrics_from_telemetry.py <telemetry.npz>` computes eval's 088 (tracking), 089 (end effector) and
090 (fall/stability) metrics from the file alone.

### SONIC example clips (`example_clips.py`, issue 155)
`list_example_clips()` / `clip_info(name)` / `load_example_clip(name) -> CanonicalMotion` read the 13 shipped clips
straight from `gear_sonic_deploy/reference/example/<name>/*.csv` (no PKL conversion needed): joints Isaac Lab -> MuJoCo
order, root = body 0 (pelvis), wxyz, fps 50 from `configs/tracking/example_clips.yaml`. Measured: all 13 equal SONIC's
motion-lib conversion (`runs/tracking/motions/deploy_examples.pkl`) to < 1e-5. Clips (`_M` = mirrored; two lunges ship
only mirrored): dance 9.94 s (+M), forward_lunge_M 7.98 s, macarena 27.50 s (+M), neutral_kick 3.30 s (+M), squat 8.48 s,
tired_forward_lunge_M 16.20 s, tired_one_leg_jumping 10.00 s (+M), walking_quip_360 9.10 s (+M). These clips are the
motion source of the `play_motion` skill (registered in `configs/skills.yaml`, executed through API-2 by
`orchestrator/play_motion.py`, config `configs/orchestrator_play_motion.yaml`).

### Ground fix (`ground_fix_m`, default 0.0)
`CanonicalMotion` is sole-at-0 = SONIC's convention, and the adapter already applied DreamControl's +0.035 m at
import. Pass `ground_fix_m=0.035` only for **raw** DreamControl arrays (ankle-origin convention; 0/14 survive without).

## Example I/O (measured on this host, RTX 3090, DR off)
* Native SONIC clips (`main` stage): kick mpjpe_l 25.5 mm (guide 25.2), squat 36.3 (36.3), walking 20.0.
* G2D: stand -> Kick 11 -> Button_Press 12 in the button scene, one episode, no reset: kick mpjpe_l 20.6 mm, press
  18.6 mm, button bottomed (10 mm travel). Numbers: `docs/results.md` (Tracking).
* `reset(seed=0, spawn_xy_yaw=(0.3, -0.2, 0.5), settle_s=1.0)`: pelvis z 0.760 m, tilt <= 1.1 deg, feet move 0.6 mm.
* `execute(motion, time_scale=1/1.5)` on a 215-frame 20 Hz clip: 802 steps = 16.04 s of playback (clock: 802).
* `sonic_terminations: false` + a raw-height motion: `{'guard': 'fall', 'code': 'ROBOT_FELL', 'time_s': 1.4}`.

## Environment
`sonic` env (py3.11, Isaac Sim 5.1 / Isaac Lab 2.3.2) + one GPU for `SonicTracker`; `reference.py`, `telemetry.py`,
`guards.py`, `clock.py`, `segments.py`, `config.py`, `launch.py`, `readout.py`, `dr.py`, `smpl.py`, `studies.py` (pure
helpers) also import in `trajgen`.
GPU choice: `CUDA_VISIBLE_DEVICES` set by the caller (`run_job.sh`), else `tracking.gpu`, else `$AH_GPU`; never a guess.

## Run the tests
```bash
# CPU (seconds, either env)
.envs/sonic/bin/python -m pytest tests/unit/test_tracking_reference.py tests/unit/test_tracking_runtime.py tests/unit/test_tracking_fixpass.py tests/unit/test_tracking_dr.py tests/unit/test_tracking_smpl.py tests/unit/test_tracking_studies.py tests/unit/test_tracking_example_clips.py -q
.envs/sonic/bin/python -m pytest --doctest-modules src/agentic_humanoids/tracking -q
# GPU (each stage launches Isaac once; 1-20 min). Through the wrapper on an idle GPU:
scripts/remote/clifford/run_job.sh 1 logs/tracking_pytest_sim.log .envs/sonic/bin/python -m pytest tests/sim/test_tracking_sim.py -m sim -q
# or the whole validation in one job (~75 min): all sim-test stages fresh, the analytic stage, both result clips
scripts/remote/clifford/run_job.sh 1 logs/tracking_final.log scripts/tracking/run_final_validation.sh
# single stages / several in one job (stage:tag)
scripts/remote/clifford/run_job.sh 1 logs/tracking_stages.log scripts/tracking/run_remaining_stages.sh g2d:A g2d:B guards guards:noterm
```
Other scripts: `scripts/tracking/make_clips.py <telemetry.npz> <out.mp4> "<label>" [ref|executed]` (MuJoCo EGL demo
clip with the reference ghost), `scripts/tracking/smpl_positive_control.py` (SMPL-encoder positive control on SONIC's
own paired sample), `build_study_inputs.py` / `run_retarget_studies.{py,sh}` (above), `metrics_from_telemetry.py`.

Stages (`scripts/tracking/validate_tracking.py --stage ...`): main, g2d, guards (+`noterm`), dc14, chain3, hold300,
sanity, analytic, dr, drseeds (`A`/`B`: DR re-drawn per reset seed, cross-process), slowdown, numenvs (`1`/`2`),
parity, reset.

## Configs
`configs/tracking.yaml` (`TrackerConfig`): `gpu`, `seed`, `use_encoder`, `observation_corruption`,
`domain_randomization`, `dr_per_reset`, `push_events`, `sonic_terminations`, `num_envs`, `deterministic_physics`,
`reset_physics`, `settle_s`, `contact_force_threshold_n`, `enable_cameras`, `hand_model`, `dr`, `ground_fix_m`, `height_check`,
`height_check_tol_m`, `end_hold_s`, `lead_in_s`, `placeholder_s`, `velocity_source`, `checkpoint`, `scene`, `props`,
`max_wall_s`, `guards` (`GuardConfig` fields), `work_dir`, `log_dir`. Also `configs/tracking/example_clips.yaml`
(example-clip fps / directory), `configs/tracking_studies.yaml` (studies).

## Extending this module
- **New tracker option:** add the field to `TrackerConfig` (`config.py`) and `configs/tracking.yaml` (with a comment),
  wire it in `launch.hydra_overrides` if it maps to a SONIC Hydra switch, record it in `run_meta()`; add a CPU test in
  `tests/unit/test_tracking_*.py` and, for runtime behaviour, a stage in `scripts/tracking/validate_tracking.py` /
  `tests/sim/test_tracking_sim.py`.
- **New guard:** a field in `GuardConfig` + check in `GuardSet` (`guards.py`) mapping to an existing `ErrorCode`; test
  in `tests/unit/test_tracking_runtime.py`.
- **New telemetry key:** add it in `telemetry.empty_row` / `readout.StateReader`, keep `schema_version` (`telemetry/1`)
  compatible or bump it, and update `validate_file` and `eval.telemetry` consumers.
- **New motion source** (e.g. more example clips): produce a `CanonicalMotion` (29 joints MuJoCo order, wxyz, soles at
  z = 0) and feed `set_motion`; never edit SONIC under `submodules/`. The wxyz -> xyzw conversion happens only in
  `reference.to_motionlib_entry`.

## Known limits
* One `SonicTracker` per process (Isaac Sim cannot be launched twice); `close()` frees the env but the CUDA context
  lives until the process exits.
* About 15 control steps/s wall on an RTX 3090 (about 3x slower than real time).
* Determinism: bitwise reproducible for the same seed and call sequence, both across fresh processes and for repeats
  inside one process (DR off: `reset_physics: true` re-creates the PhysX scene on every reset after the first; DR on:
  `dr_per_reset: true` re-creates it and re-draws DR from the seed on every reset). Legacy `dr_per_reset: false`: one
  DR draw per process, same-process DR-on repeats not bitwise.
* Hands: `hand_model: fixed` (default) = SONIC's asset, Dex3 fingers fixed and merged into the wrist body.
  `hand_model: dex3` = the same URDF with the 14 finger joints articulated (`sim.dex3_hand`, installed as an app hook
  before SONIC builds the env); SONIC's action and joint observations are restricted to the 29 body joints by name,
  the first 29 Isaac Lab joints are checked to be SONIC's body joints (else `SIM_ERROR` at launch; `readout`, `dr`
  and `il2mj` index them), the fingers follow `SonicTracker.hands` (`FingerDriver`, PD targets written before every
  `env.step`, both hands open on `reset`). `run_meta()` records `hand_model` and `hand_patch`. Measured
  (`scripts/sim/dex3_hand_probe.py`, clifford, seed 0, one run each): standing 5.6 s MPJPE 8.87 mm dex3 vs 8.80 mm
  fixed, two bank pick clips 11.64 / 10.03 mm vs 11.70 / 12.43 mm, no fall, pelvis z 0.753-0.789 m in both; free-hand
  close reached every finger target within 7.4 mrad.
* SONIC mode 0 has no root-position input: open-loop references drift in the world (closed-loop re-grounding is 139).
