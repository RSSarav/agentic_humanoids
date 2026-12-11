# orchestrator: closed-loop re-grounding, API-2 and API-3

> Interface as of this snapshot. This module is still being extended; the docstrings carry runnable examples.

`src/agentic_humanoids/orchestrator/`. **Env:** `.envs/sonic`. The simulator runtime (`isaac_runtime.py`) needs
one GPU. Planning, IK, the state machine, the fakes and the tests are CPU/numpy.

## Purpose

SONIC (mode 0) reads no root position, so an open-loop reference drifts in the world. In the first open-loop sim,
**1 of 6** buttons were pressed, and every miss was root drift (world hand error 55-694 mm vs 12-37 mm
pelvis-relative, measured). The orchestrator closes the loop **outside** SONIC: it measures where the robot
actually is and re-plans the reach there. It also implements API-2 (`execute_skill`) and API-3
(`execute_instruction`).

## How it works (one press request)

1. **Validate and resolve:** registry alias -> skill id; target frame -> world button face; the press direction is
   `-approach_normal` (else the robot heading).
2. **Pressing hand and workspace check:** a button on the robot's left is pressed with the left hand
   (`press.allow_left_mirror`, default true; stand skill: the target's side in the pelvis frame; walk-up skill: more
   than `approach.left_min_lateral_m` = 0.10 m to the left in the wall-facing frame at request time). Every clip source
   is right-handed, so a left-hand clip is the source's clip for the mirrored target `(x, -y, z)`, mirrored back across
   the robot's sagittal plane (joints, root, phases; `provenance.left_mirror`). The walk-up approach then aims for the
   mirrored standoff. Classify the target with the reachable set (`motiongen.ik`) for that hand. Outside it, return
   `TARGET_UNREACHABLE` with `reason: out_of_workspace` before anything moves (reported separately, never counted
   as a failure).
3. **Approach** (walk-up skill only): pick a DreamControl walk-up clip prefix that matches the needed
   displacement, execute it, re-measure, and repeat up to 4 times until the button is at the standoff. The arms
   follow the clip only until it starts raising an arm, then blend to the standing arm pose and stay there
   (`approach.arm_pose: walking`; `reach_freeze` = the earlier freeze at the stop frame, which could hold a
   half-raised arm through the standstill). If the reach plan later misses the 30 mm contact gate by at most 30 mm,
   the robot takes a short corrective step toward the standoff and re-plans, at most twice
   (`approach.corrective`); beyond that margin the request is still refused. The step's stop is matched on the walk
   clip's foot displacement at a completed step (`corrective.stop_by: feet`); matching the pelvis displacement
   (`pelvis`, the earlier rule) could pick a stop where the pelvis leans forward while the feet stay put.
4. **Re-ground:** hold, measure the pelvis (`pose_source`: `gt` = simulator, `perception` = estimator, `nominal` =
   open loop), and express the contact point (button face + 15-20 mm penetration) in that frame. Take a
   stand-in-place press clip (`auto`: the DreamControl `Button_Press_real2` bank, nearest contact first; `api1`;
   `ik` = IK-only reference). If needed, escalate the reach: a 0.25 m IK radius, then 0.30 m, then API-1. A
   posture gate rejects plans whose IK moves an arm joint more than 1.7 rad.
5. **Press clip:** arm IK to a pre-press point 6 cm in front of the button, a 0.9 s hold, a straight IK stroke at
   0.15 m/s, a 0.3-0.5 s dwell, then retract. A predicted contact error above 30 mm gives `TARGET_UNREACHABLE`.
   In the **plan**, the hand's front stays at least `press.clearance_m` (30 mm) behind the button's face plane before
   the pre-press point (arm IK pulls violating frames back), so the stroke along the press normal is the only planned
   motion toward the cap. This is a property of the reference: in execution the pelvis leans into the reach and the arm
   overshoots, and the measured hand came to a median of 19 mm from the face plane before the stroke (20 walk-up runs).
6. **Execute:** hot-swap into `tracking.SonicTracker` (no reset), with `sim.ButtonDetector` in the loop. The
   default **C3+S2** adds an **arm servo** during the pre-press hold: every 0.3 s it compares the measured hand
   tip with the reference and re-solves the press so that command + SONIC's arm bias lands on the target. An opt-in
   **executed clearance guard** in the same servo (`servo.clearance_guard: true`, default false) measures the hand
   against the face plane from the reach start to the stroke and moves the pre-press point back when the hand would
   come closer than `press.clearance_m` (the stroke then starts further back, at the same speed, and ends at the same
   target). The servo's **stroke follow** (`servo.stroke_follow`, default true) adds a full update just before the
   stroke and, during the dwell, pushes deeper only while the measured hand front is less than 8 mm past the cap face
   (the pelvis moves back a few millimetres while the hand pushes, which left some strokes shallow); `false` restores
   the earlier servo. The
   reach's arms start at the measured arm joints and blend into the clip during its pre-reach hold
   (`execution.reach_arm_blend_s`, 1.0 s; 0 = off). When that hold is shorter, the blend ends at the reach start
   (`execution.reach_arm_blend_fit: cut`, default); `pad` first holds the clip's first frame for the missing frames, so
   the blend always takes the full time (the reach starts that much later). `pad` applies to this arm blend only; the
   whole-body blend after a walk keeps the cut.
   Each segment's lead-in starts at the robot's measured state (`execution.lead_in_from: measured`, default), so the
   reference SONIC follows jumps by SONIC's tracking error at every hand-off (0.17-0.24 rad at a knee while standing);
   `reference` starts it at the reference frame SONIC followed last, which keeps the reference continuous (open-loop
   segments, which are not re-grounded, also blend the pelvis position and heading from that frame). Both
   options are off by default; the default is what the M4 results were measured with. In a simulator check (button
   presses, DR on, standing and walk-up, 70 paired runs), `reference` removed the jump (median 0.18 to 0.0003 rad) but
   changed the robot's own motion little (robot jerk RMS within about 1 %), and success was unchanged standing
   (closed-loop walk-up 15/18 vs 16/18). On motion-bank clips `pad` added only 1-2 frames, with no measurable effect;
   it has not been run on API-1 clips.
   After a walk, the reach starts with a **whole-body lead-in** (`execution.reach_leadin: whole_body`): the hold after
   a walk keeps the walk clip's last pelvis pitch, while the reach clip is upright, and SONIC follows pelvis
   orientation but not position, so the pelvis used to swing 15-40 mm along the press axis after the reach was
   planned. Now a pre-pose segment blends every joint and the pelvis height and tilt from the measured state to the
   reach clip's first frame (1.0 s) and holds it (1.0 s); then the pelvis is measured again and the same clip is
   re-fitted there (`regrounding.late_reground`), so the approach to the pre-press point and the stroke use the
   post-lead-in pelvis. `execution.reach_leadin=arms regrounding.late_reground=false press.clearance_m=0
   approach.corrective.enabled=false` restores the previous behaviour.
   The same pre-pose also runs without a walk when the pose SONIC holds is far from the reach clip's first frame (an
   arm still raised, a crouch, the end of a played clip): `execution.reach_leadin_gap_speed_rad_s` (2.0 rad/s; 0 = off)
   is the joint speed the short lead-ins may need before the whole-body pre-pose takes over.
   `SkillRequest.options["motion_prompt"]` (written by the agent) is sent to API-1 as `options.prompt` when the motion
   source generates live (`motion.source=api1`); `extra.motion_prompt` records whether it was applied.
   The pick skills (wave6) take the same option through their own source, `configs/orchestrator_pick.yaml`
   `motion_source` (`mode: live` / `cache_first` + `transport: http`, explicit `fallback: bank_only`, per-skill K and
   deadline): `extra.api1` records the source that served (`live` / `cache` / `bank`), the text DreamControl got and
   any fallback (`src/agentic_humanoids/orchestrator/pick/README.md`, "Live DreamControl and the agent's motion_prompt").
7. **Result:** metrics, an error split (generation / tracking / drift), a run directory and an `ExecutionResult`.
   It never raises.

Conditions (`condition=` argument, `SkillRequest.options["condition"]`, or `--condition`; presets in
`configs/orchestrator.yaml: conditions`):

| condition | what it is |
|---|---|
| **C3+S2** (default) | re-ground on the simulator pelvis + arm IK + online arm servo |
| C3 | re-ground + arm IK, plan once (the pre-registered condition) |
| C1 / C1b | open loop, walk-up / stand-in-place |
| C2, C3+152 | drift warp of the remaining reference (no re-grounding / after re-grounding) |
| C3p, C3p+S2 | C3 / C3+S2 on perception's pelvis estimate (a wall fiducial, placed where the torso camera sees it) |
| C4 | C3 without the IK post-pass |
| C5, C5+S2 | C3 with an IK-only reach reference instead of DreamControl |

Besides the button presses above, API-2 dispatches `play_motion` (one named SONIC example clip, open loop;
`play_motion.py`, `configs/orchestrator_play_motion.yaml`), the pick skills `pick_side_table`, `pick_ground` and
`place` (`orchestrator/pick/`, `configs/orchestrator_pick.yaml`, attachment grasp) and any executor registered in
`skill_executors` (see below). Pick / place defaults since place-fix: `side_palm` grasp (palm toward the object,
palm-region attach + snap with a snap limit (5 cm / 30 deg, larger snaps are refused), the hand turned about the table
normal onto the nearest box face (`grasp.style_params.side_palm.align_to_faces`, partial turns as fallback), attach,
snap and refusal counts in every row), hand-table clearance gate with re-plan (`plan_collision` when still
penetrating), `pick_side_table` accepts `SkillRequest.options["hand"]` (`right` / `left`), and `place` runs closed
loop (`place_exec.py`: release at the lowest reachable point over the opening, measured vs planned release, bounded
corrections, success = `ContainerRestDetector`, the strict BasketDetector alongside). The release gate measures the held
object with simulator ground truth (privileged state). With the basket on the floor the right hand reaches over the
opening only 0.42-0.64 m above the rim (measured, `t_sort_fix_v3`/`v4`), so the cube is dropped; "just above the rim"
(0.04-0.07 m) holds only with the basket raised (`scenes.basket_stand_m: 0.5`). `pick.config.PRE_PLACE_FIX`
restores the earlier behaviour. Among the `skill_executors` is `rotate_wrist` (`wrist.py`, `configs/orchestrator_rotate_wrist.yaml`):
`options={"side": "left"|"right", "axis": "roll"|"pitch"|"yaw", "angle_deg" | "target_deg": float}`; it holds the
current pose, turns one wrist joint on a minimum-jerk profile (clamped to the MJCF limits minus a margin, `clamped`
reported), tracks it with SONIC without a reset (also mid-task; an attached object follows the palm through the
attachment-grasp weld, disclosed as `provenance.extra.grasp_mode`), re-commands the residual of SONIC's steady-state
wrist error, and reports commanded / requested vs measured final angle, `achieved_delta_deg`, the limits,
`max_tracking_error_deg`, `duration_s`, `fell`, `clamped`. Success is judged against the **requested** angle: a request
the joint limit cuts short is `TASK_FAILED` / `TARGET_UNREACHABLE`. UI events (M7): with an emitter in `runtime.extra["events"]`
(`orchestrator.events.attach_events(runtime, emitter, state_sampler=None, *, stop_video_on_complete=True)`), `execute_skill` emits `skill_start`,
`detector_status` and `skill_result` (always paired; `why.executor` = `execute_skill.executor_path(skill_id)`, the path the dispatch took), `SkillToolEnv.perceive` emits `perception_result` (backend chosen by config),
the pick runtimes feed a `StateSampler` (`state.jsonl`) and the run video emits `video` start / stop (the stop just
before `task_complete`) and stamps `video_frame` on every event (schema: [schemas.md](schemas.md#ui-events-m7)). `agent_env.SkillToolEnv` is the agent loop's
`ToolEnv` over API-2 (each tool call -> one `execute_skill` on the same runtime), so the agent drives `rotate_wrist`,
`pick_side_table` and `place` in sim. `free_motion` (M3, `executors/free_motion.py`,
`configs/orchestrator_free_motion.yaml`) is executor kind `free_motion` (`configs/skills.yaml` `executor.kind`): `options={"text": str}` -> API-1
`MotionRequest(text=..., target=None)` (HTTP by default) placed at the measured pelvis -> SONIC tracking with
`fall_guard` (`ABORTED` / `ROBOT_FELL` on a fall); metrics `success`, `fell`, `duration_s`, `mpjpe_l_mm`
(root-relative), `mpjpe_g_mm`; prompt fidelity is not measured. A pick that executed without success (`TASK_FAILED`) carries an error since
wave4 pick-failure-reason (it was `null`): `TRACKING_FAULT`, a one-line message with the measured numbers, and flat
scalar `detail` that `SkillToolEnv` hands to the model as `data["error_detail"]` (`reason` no_attach / dropped /
released / lift_short, `failed_phase` grasp / lift / hold, `release_lift_m` when the attach ended before the end, hand, object x / y in the stance robot frame, `palm_obj_min_mm`,
the attach rule and thresholds from `configs/sim/grasp.yaml`, refused attach steps, `align_frac`, drift, lift vs the
PickDetector thresholds; `orchestrator/pick/failure.py`). Plan failures (`ERROR`) add hand, object x / y and
`failure_mode` to their detail; `ik_transit` names the variant the transit search ranks first (fewest keep-out frames within the IK limit, else the
smallest IK error, saying none met the limit) with its own IK error and keep-out frames.

P1: `SkillToolEnv(runtime, perceiver=None, *, run_dir, seed, on_call, events, target_yaw=False, vlm=None)` targets
object skills at a camera perceiver's perceived positions (`world_target`; `PERCEPTION_FAILED` for an unseen cube, the
layout for fixture classes) and serves `locate` / `inspect`; `pick.instruction.SortCameraPerceiver`,
`sort_perception_config`; `run_agent_sort(..., perceiver=None, vlm=None)`; `sort_run.py --perception <backend>`; pick
option `target_yaw_rad` (perceived box yaw).

wave6 (camera perception loop): `SkillToolEnv(..., artifacts_dir=None, hide_sim_container_verdict=False)` writes a
perception trace per `perceive` (`perception_trace` event) and serves `verify_placed(object_id, container_id)` (also run
after every place that released the object: `data["camera_check"]`, and at episode end: `final_checks()`; each a
`completion_check` event with an evaluation-only SortDetector comparison); `orchestrator/perception_loop.py`. The agent
sort in Isaac defaults to `sort.perception.backend` (`hsv_ransac`); episode rows add `perception_traces`,
`perceive_error_mm`, `completion_checks`, `completion_check_summary`. See `src/agentic_humanoids/orchestrator/README.md`
"Camera perception loop of the agent sort".

Pre-pick posture and sort spawn (wave4 posture fix; `configs/orchestrator_pick.yaml`, measurements in
`src/agentic_humanoids/orchestrator/pick/README.md` "Pre-pick posture and sort standoff"):

| key | default (yaml) | model default | what it does |
|---|---|---|---|
| `execution.settle_pose` | `bank_frame0` | `standing` | what the holds before any motion (`object_settle`, `generation_hold`) and `return_to_ready` without a reference track: frame 0 of the first `pick_side_table` pick-bank entry (`orchestrator/pick/posture.py`, `settle_reference(pcfg, bank=None)`, used by `PickRuntimeBase.settle_motion`; no bank on the host -> standing with a warning) or all-zero joints |
| `execution.fake_settle_lean_m` | 0.024 | 0.0 | CPU fake only (`KinematicPickRuntime`, `settle_lean_m=None` reads it; overridden by `sort_run.py --fake-settle-lean-m` or `pick_run.py --set execution.fake_settle_lean_m=<v>`): one-off forward pelvis move the first time the fake holds pick-bank frame 0 (none under `standing`), modelling SONIC's measured move onto the bank legs; 0.024 = mean of the measured first-pick moves +22.3 / +24.5 / +25.3 mm (Isaac, `24482cc`, L0 s0) |
| `sort.standoff_back_m` | 0.0 | 0.0 | the sort robot spawns this far behind `sort.stance_xy_yaw` along its heading; buckets, cubes and table stay at the stance. 0 is the only value that sorted 3/3 in the Isaac A/B (L0 s0, n=1 per value: 0.03 and 0.045 sorted 2/3); kept as a setting (`--set sort.standoff_back_m=<v>`); `orchestrator/pick/README.md` "Pre-pick posture and sort standoff" |

`orchestrator/pick/scenes.py`: `sort_spawn_xy_yaw(pcfg)` = `sort.stance_xy_yaw` moved back by `sort.standoff_back_m`;
`task_spawn_xy_yaw(pcfg, task)` = the nominal spawn of any task (sort: `sort_spawn_xy_yaw`; others: `tasks.<id>.spawn_xy_yaw`).
A sort task may not set its own `spawn_xy_yaw` (config error).

Camera grounding (P1): `SkillToolEnv(runtime, perceiver=None, *, run_dir, seed, on_call, events, target_yaw=False, vlm=None)` targets
object skills at a camera perceiver's perceived positions (`world_target`; `PERCEPTION_FAILED` for an unseen cube, the
layout for fixture classes) and serves `locate` / `inspect`; `pick.instruction.SortCameraPerceiver`,
`sort_perception_config`; `run_agent_sort(..., perceiver=None, vlm=None)`; `sort_run.py --perception <backend>`; pick
option `target_yaw_rad` (perceived box yaw).

API-3 is a state machine (`state_machine.py`, `TRANSITIONS` is the single source of truth): OBSERVE -> PERCEIVE ->
DECIDE (agent provider: `replay` by default, or any provider from `configs/pipeline.yaml` / `--provider`) -> GROUND -> VALIDATE -> EXECUTE_SKILL ->
VERIFY -> (GROUND for the next plan step) -> DONE. Any state can end in ABORTED (cancel, fall), ERROR (timeout,
system error); NEEDS_CLARIFICATION is reached from DECIDE. It has per-state timeouts and the retry policy.

## Public interface

Signatures, fields and examples are in [apis.md](../apis.md#api-2-execute_skill). In short:

```python
from agentic_humanoids.orchestrator.execute_skill import OrchestratorRuntime, execute_skill          # API-2
from agentic_humanoids.orchestrator.execute_instruction import InstructionRuntime, execute_instruction  # API-3
orch = OrchestratorRuntime.from_config(tracker_overrides={"gpu": 0})   # or orchestrator.fakes.make_fake_runtime() on CPU
res = execute_skill(req, orch, condition="C3")                         # ExecutionResult
task = execute_instruction("Press the elevator button", None, InstructionRuntime.from_orchestrator(orch), {"case_id": "direct_001"})
```

CLI (`scripts/orchestrator/ah.sh` = `python -m agentic_humanoids.orchestrator.cli`): `run-skill --skill S --target
X Y Z [--frame robot_base] [--slow-down F] [--seed N] [--condition C] [--open-loop] [--dry-run] [--out DIR] [--gpu N]
[--set a.b=v ...]` and `run-instruction "TEXT" [--case-id ID] [--cassette PATH] [--provider replay] [--button X Y Z]
[--seed N] [--condition C] [--out DIR] [--gpu N] [--set a.b=v ...]`. It prints exactly one JSON line. Exit
codes: 0 SUCCEEDED, 1 TASK_FAILED, 2 validation, 3 ERROR, 4 ABORTED, 5 NEEDS_CLARIFICATION, 6 unavailable.

Run directory: `result.json`, `plan.json`, `approach.json`, `motion_reach.npz`, `telemetry.npz`; for API-3 also
`scene_graph.json`, `observation.npz`, `state_log.jsonl`, `llm_transcript.jsonl` (redacted); and
`manifest.json` (git SHA, submodule SHAs, config hash, seeds), which is written last.
`reporting.load_run(dir)` reads it back.

Run videos (`orchestrator.video`): both Isaac runtimes record the Isaac RTX cameras of `configs/ui.yaml` `video`
(world camera; plus a workspace close-up for pick scenes) into `<run>/video/` (`world_camera.mp4`, `closeup_camera.mp4`,
`composite.mp4`, `provenance.json`), 1280x720 at 25 fps = sim real time, with a banner (sim time, skill, phase,
`ATTACHED: <obj> (sim weld, not a physical grasp)`):

```python
rt.start_video("runs/x/video", run="x"); rt.set_video_label("skill", "place"); rt.add_video_overlay(hook); rt.stop_video()
```

`IsaacPickRuntime(..., video=make_video_session(scene_kind))` / `IsaacButtonRuntime(..., video="auto")`; `video=None` (the
default) or `video.record.enabled: false` = no video. Without Isaac RTX on the host (no `AH_ISOLATE=bwrap`, blocked
driver) the same calls write the MuJoCo replica, labelled `KINEMATIC REPLAY - no physics` on every frame.

Runtimes that carry perception's RTX torso camera (`IsaacButtonRuntime(inject_scene=False)` in `pipeline.py`, `live_perception.py`, `run_nl_button.py`, `demo_e2e/run_e2e.py`; `IsaacPickRuntime(camera=...)`) get no video session unless `video.record.with_perception: true`: the session's `video.rtx` settings are global Kit render settings (antialiasing, samples per pixel, DLSS mode) and would change the perception images, and its render gate would starve the torso camera. With `with_perception: true` the video records ungated and leaves Kit's render settings at their defaults; what that costs and whether it changes perception results has not been measured.
`video.runtime_video(video, scene_kind, perception_camera)` applies this rule.

## Configs read

`configs/orchestrator.yaml` (condition presets, approach, re-grounding, press clip, servo, drift warp, `banks`,
`api1` source, `state_timeouts_s`, CLI ranges, `tracker_overrides`), `configs/orchestrator_retry.yaml` (retry
policy, `benchmark_mode`), `configs/orchestrator_pick.yaml` (pick / place), `configs/orchestrator_play_motion.yaml`,
`configs/orchestrator_rotate_wrist.yaml`, `configs/orchestrator_free_motion.yaml`, `configs/pipeline.yaml` / `configs/pipeline_full.yaml` (`agent.provider`, `perception.backend`, `motion.source`), `configs/ui.yaml` `video` (run videos), and through the tracker `configs/tracking.yaml` and `configs/scenes/button.yaml`.
Banks: `runs/orchestrator/bank/press_stand` (built by `scripts/orchestrator/build_press_bank.py`) and
`runs/import_dc/Button_Press` (adapter import), see
[getting_started](../getting_started.md#3-local-data-some-modules-read-built-from-the-submodules).

## Tests and runs

```bash
OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= .envs/sonic/bin/python -m pytest tests/unit/test_orchestrator_*.py \
  --doctest-modules src/agentic_humanoids/orchestrator -q -p no:cacheprovider          # CPU, 1-2 min
OMP_NUM_THREADS=4 scripts/remote/clifford/run_job.sh <gpu> logs/orch_test_sim.log .envs/sonic/bin/python -m pytest \
  tests/sim/test_orchestrator_sim.py -m sim -q -p no:cacheprovider                    # Isaac + SONIC
```

Experiment scripts: `scripts/orchestrator/run_m2e_m3d.sh` (re-grounding grids, hold check, drift warp),
`run_nl_button.py` (API-3 benchmark), `run_nl_demo.py` + `render_nl_demo.py` (end-to-end skills demo through API-3,
`configs/demo_nl_skills.yaml`), `run_full_pipeline.sh` (everything live: Claude agent, live-camera perception, live
API-1; `configs/pipeline_full.yaml`), `summarize_runs.py`, `render_press_clip.py`, `run_play_motion.py` + `render_play_motion_clip.py` (`play_motion`), `run_free_motion.sh` + `free_motion_run.py` (`free_motion` prompts x seeds through API-1 HTTP and SONIC, Isaac RTX video, one live-agent run), `rotate_wrist_run.py` (`rotate_wrist` in Isaac: standing, holding, and agent-driven through `SkillToolEnv`; Isaac RTX video), `wrist_effort_probe.py` (wrist reference / policy action / PD target / torque log: why a wrist joint stops short),
`pick_run.py` + `pick_report.py` / `pick_compare.py` / `pick_render_clip.py` (pick / place; `--task t_sort_probe` = the M0b
cube pick -> place grid, results in `src/agentic_humanoids/orchestrator/pick/README.md`), `sort_reach_map.py`
(M0a bucket reach map for the colour sort, CPU, robust to stance errors in x, y and yaw; `orchestrator.pick.sort_reach`, `configs/sim/scenes/sort_bins.yaml`;
result in `orchestrator/pick/README.md`). Always cap BLAS threads
(`OMP_NUM_THREADS`).

API-2 dispatch (plan M4, G1): the `executor` section of each `configs/skills.yaml` entry gives its executor kind
(`generated_reach`, with `params.grasp` for the attachment-grasp picks; `engineered_place`; `walk`; `named_clip`;
`ready` = `return_to_ready`, the arms back to the clip's standing pose between pick / place pairs, its params the ready
numbers; `mechanical` = `rotate_wrist`; `walk_bank_step` = `shift_stance`; `free_motion`, M3); a new kind is
registered with `orchestrator.executors.register_executor_kind`. Ids without an executor keep the press path and its errors
(`UNKNOWN_SKILL` vs `INVALID_REQUEST` `skill_not_executable`). New skills can still plug in through
`orchestrator.skill_executors.register_skill_executor(skill_id, run, validate=None)`, which `execute_skill` and
`validate_request` consult before the kinds, so API-2 and API-3 dispatch to the new executor unchanged (the agent also
needs the skill in `configs/skills.yaml`). `orchestrator.world.world_state(sim, prev)` builds a `schemas.WorldState`
(objects, containers, which hand holds what; simulator ground truth) between skills. The scripted colour sort (plan M5,
`orchestrator.pick.sort.run_scripted_sort`, `scripts/orchestrator/sort_run.py`) runs pick -> place -> ready per cube. The whole pipeline is wired
from `configs/pipeline.yaml` (`task: button | pick | sort`; the sort in plan mode: `configs/pipeline_sort.yaml`) by `orchestrator.pipeline.build_pipeline` (see [getting_started](../getting_started.md#6-the-whole-pipeline-end-to-end)).

## Subtask chain with automatic checks (wave7; `subtasks/`, `configs/orchestrator/subtask_checks.yaml`)
A pick (and a place) can run as a chain of subtasks instead of one open-loop motion. Each subtask gets fresh
perception, its own motion generated from the robot's **current measured state**, the robot executes it, then the
subtask's checks (plain code verifiers) run before the next subtask. The first failed check stops the chain.

| skill | subtasks (motion) |
|---|---|
| pick (`pick_side_table`; real `pick_stand`) | stance (walk only if out of reach) -> approach (DreamControl whole-body reach to a pre-grasp point `pre_grasp_standoff_m` 8 cm off, with the agent's `motion_prompt`) -> pre_grasp (IK correction from the measured palm to the freshly perceived target) -> close (IK stroke + hand close) -> lift (IK, 6 cm) |
| `place` | transport (IK) -> lower (IK) -> release (hand open) -> retreat (IK) |

Checks (YAML: `check`, `sensors`, `when`, `error_code`, thresholds):

| check | id | sensors | passes when |
|---|---|---|---|
| C1 target fresh | `target_fresh` | camera | object moved <= 2 cm since the plan |
| C2 stance | `stance` | camera, odometry, imu | object inside the reach band, tilt <= 10 deg |
| C4a approach | `approach_window` | joint_encoders, camera | palm 2-15 cm from the grasp point (HERO window) |
| C4 pre-grasp | `palm_to_target` | joint_encoders, camera | palm <= 3 cm from the fresh pre-grasp point, hand <= 25 deg off |
| C5 contact | `contact` | hand_force | >= 2 fingers over 0.5 N (sim) / 150 raw FORCE_ACT (Inspire); attachment grasp: the weld (disclosed) |
| C6 lift | `lift` | camera, joint_encoders | object rose >= 3 cm, palm-object lag <= 2 cm |
| C7 transport | `in_hand` | camera, joint_encoders, hand_force | held, object <= 12 cm from the palm |
| C8 place | `placed` | camera, container, hand_force | object inside the container footprint, released |

* **Sensors**: `subtasks.sensors.SensorSource` = anything with `read(name, **args) -> dict` (the wave7 sensor
  registry has this shape and replaces the adapters). Real G1: `real.subtask_runner.RealSensorSource` (rt/lowstate
  joints + FK palm at the feet/IMU pelvis, IMU tilt, Inspire `FORCE_ACT`, head-camera `locate`; every read logged with
  its camera evidence; no ground truth). Sim: `SimSensorSource` + `GroundTruthSensorSource` (privileged state grades
  every check: `gt_passed`, `agree`, `check_accuracy`).
* **Limits (code-enforced, `limits`)**: a retry identical to the failed attempt (same target incl. aim offset, stance,
  hand, grasp yaw, subtask) is refused before anything moves (`INVALID_REQUEST`, `reason: identical_retry`); at most 3
  replans per object (`TARGET_UNREACHABLE`, `replan_budget_exhausted`, `escalate: true`); the same (subtask, check)
  failing 3 times sets `escalate: true`.
* **What the agent sees**: `ExecutionResult` `SUCCEEDED` / `TASK_FAILED` (`ERROR` when nothing moved); the error
  message names subtask, check and numbers ("pick_side_table(cube) stopped at pre_grasp: pre_grasp failed: palm 4.1 cm
  left, 2.3 cm short, 0.0 cm high: 4.7 cm from the pre-grasp point (limit 3.0 cm)"); `error.detail`: `failed_subtask`,
  `failed_check`, `m_<measured>`, `t_<threshold>`, `escalate`, `replans`; `provenance.extra.subtasks` (per subtask ok
  + each check's verdict and message, also `ToolResult.data["subtasks"]` in `SkillToolEnv`). Options:
  `subtask` (run one), `from_subtask`, `aim_dx_cm` / `aim_dy_cm` / `aim_dz_cm`, `hand`, `grasp_yaw_deg`, `motion_prompt`.
* **UI**: each subtask = `skill_stage` (`running`, then `ok` / `failed`; additive `subtask`), each check =
  `detector_status` `check:<id>` (additive `subtask`, `message`, `sensors`, `gt_passed`), drawn as a chip with the
  message.
* **Where it runs**: real G1: `real.subtask_runner.attach_subtask_chain(executor, RealSubtaskBackend(sensors, cfg,
  generate=..., execute=..., walk=...))` routes `RealPressExecutor`'s pick / place through the chain (`generate` /
  `execute` / `walk` are injected: live API-1 DreamControl, export + gantry checks + stream on the robot, SONIC planner
  walk; without the attach the one-shot reference folder is planned as before). Sim: `enabled: false` (default) keeps
  the one-shot `pick.execute`; `enabled: true` or `SkillRequest.options["subtask_chain"] = true` runs
  `subtasks.sim_backend.execute_sim_chain`.
* **Not verified**: nothing of the chain has run on the robot or in Isaac; only CPU unit tests with fake sensors /
  a fake robot (`tests/unit/test_subtask_checks.py`). The agent tool schema does not expose `subtask` / `aim_*` yet
  (catalogue change in `configs/skills.yaml` + its snapshot test).

## Limitations

* Left-hand presses are mirrored right-hand clips (the generators and banks are right-handed). A walk-up to a
  left-hand button uses mirrored walk-up clips; a button within 0.10 m of the robot's centre line keeps the
  right-hand standoff.
* Pressing above about 1.25 m needs the arm servo: without it (C3, C3p) SONIC's raised-arm tracking error of
  100-140 mm misses the cap on either side at z 1.30.
* The approach reuses DreamControl walk-up clips, which only walk forward. A button far to the side (about 0.4 m
  lateral after the first walk) is not recovered.
* Above about 1.25 m the press is marginal: SONIC's raised-arm tracking error is 110-220 mm, and the servo removes
  most but not all of it (stand z 1.30 pressed, z 1.33 missed; measured).
* The default clip source is the shipped stand-in-place bank plus IK, because live API-1 generation takes minutes
  per request. `provenance.extra.motion_source` records the source of each run.
* Measured success rates use n = 10-18 per arm, below the protocol's n >= 50 for task claims. See
  [results.md](../results.md).
* The stroke follow keeps pushing during the dwell until the measured hand is 8 mm past the cap face; when it never
  gets there the push runs to its 30 mm bound and the pelvis moves back up to about 27 mm (1 of 21 walk-up runs).
  Lateral misses (the stroke sliding past the cap edge) are not corrected.
* The fake runtime is a kinematic model for control-flow tests, not a physics claim.
