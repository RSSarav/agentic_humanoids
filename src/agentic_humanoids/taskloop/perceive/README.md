# taskloop.perceive — track P: perception in robot_base, state, perception gates, explore

The live implementations of two task-loop Protocols, plus the perception gates and the explore executor:

* `Perceiver` -> `LivePerceiver`: the skill library's perception primitives (`real.ask` service: `detect` ->
  `segment` -> `deproject`, or `locate(method=colour)`) on ONE fresh head-camera frame, placed in `robot_base` with
  the CURRENT joints;
* `StateReader` -> `LowstateReader`: `rt/lowstate` (+ Inspire force / angles) with both palm points by FK;
* C0 / C1 / C2 gates (`check_target`, `check_stance`, `PalmVerifier`), R6 explanations, R9 doubt (duplicates of one object merged; the loop settles the rest by sensing);
* the explore executor (`ExploreSession`, `handle_explore_tool`).

It uses only general pieces. It does not use the old press pipeline: no `real/plan.py` or `real/executor.py`, no
`RealTabletopPerceiver` HSV box detection, no `g1_real.yaml` objects. Nothing here commands the robot. Motions go
through the `MotionGenerator` and `Executor` Protocols, which the motion and robot-I/O tracks implement. The tests use
the fakes.

## Files

| File | Contents |
|---|---|
| `config.py` | `PerceiveConfig` = `configs/taskloop_perceive.yaml` (shared numbers stay in `configs/taskloop.yaml`) |
| `kinematics.py` | `BaseKinematics`: pelvis from the IMU roll / pitch + leg FK (soles at z = 0), head camera = torso FK x D435 mount (`hse_mount_override`, 47.6 deg), palm = wrist yaw link x Inspire `palm_centre_m` |
| `state.py` | `LowstateReader` (StateReader); sources `capture_lowstate_source` (read-only `g1_task.sh capture-lowstate`), `npz_lowstate_source`, `hands_from_suite` (sensors registry). A hand-sensor timeout or fault never fails the read: joints + IMU (all the camera pose needs) are returned, hands are left unknown (empty, never stale), the reason is in `last_hands_error` and the state's `source`, and a warning is logged |
| `locate.py` | `LivePerceiver` (Perceiver): `locate_rb`, `hypotheses`, `visual_diff`; `measure_object` (extents + centre), `frame_time` |
| `vlm_locate.py` | `ClaudeBoxLocator` (locate method `claude`: Claude's own box on the frame, strict JSON `VLM_BOX_SCHEMA`, labelled pixel grid), `parse_box_reply` (code checks / scales the box, label -> score), `box_iou` |
| `hypotheses.py` | `ClaudeHypothesisRanker` (LLM backend: image on the first look, text after), `parse_hypotheses` (code enforces the move bounds) |
| `verify.py` | `check_target` (C0 + the R9 doubt test), `same_object` / `distinct_candidates` (detections whose robot_base boxes overlap are ONE object: merged before the ambiguity test), `check_stance` (C1), `PalmVerifier` (C2 HERO), `explain` (R6), `ambiguity_question` (the `ask_user` wording; used only with `autonomy.ask_user: true`), `check_lift` / `LiftCheck` (C5 visual vote: the re-located object rose >= `pick.lift_min_rise_m` above its pre-grasp height, near the palm; used by `steps.Steps` with the sustained finger force) |
| `explore.py` | `ExploreSession` (levels 0-4, caps, approval cards via the Executor), `handle_explore_tool` (Claude's `explore` call), `ExploreOutcome` |
| `synthetic.py` | ray-cast synthetic RGB-D frames of boxes in `robot_base` through the same extrinsics (tests, dry runs) |

## Research patterns implemented here

| | Pattern | Where |
|---|---|---|
| R4 | HERO error estimation: palm by FK on the measured joints + the Inspire palm offset vs the re-perceived target; goal shift `-1.6 x error` | `PalmVerifier.verify` -> `verify_palm` |
| R5 | Being-0 stance gate + active viewpoint | `check_stance`, `ExploreSession` |
| R6 | REFLECT structured failure | `explain` (gate, measured, threshold, tried, likely cause, next step) |
| R9 | self-verification in place of KnowNo's question (the doubt test is kept; no conformal calibration, nobody asked) | `locate_rb` (merged candidates, `second_score`, `n_candidates`, candidate `extents_m` / `box` in `evidence`), `same_object` / `distinct_candidates`, `check_target` `AMBIGUOUS` / `LOW_CONFIDENCE` |
| R10 | CaP-X context hygiene | `hypotheses` (an image only on the first look per object), `visual_diff` (text, not a second image) |
| R11 | verifier rule | C2 is decided by the geometric FK vote. A VLM vote is secondary and cannot override a FAIL |
| R12 | caps / no identical retry | explore caps (`max_moves`, `max_displacement_m`, per-move bounds) are enforced before generation |
| R13 | gate log | every C0 / C1 / C2 / `explore_found` verdict is written to `GateLog` with its measured values and thresholds |
| R7 | Text2Motion feasibility | every explore move calls `MotionGenerator.feasibility` before `generate` |

## How a point gets into robot_base

1. **Frame**: `service.snapshot()` gives the newest frame. Its arrival time comes from `received`, else from the
   `stamp` string (the UI server's 1 s resolution). If that time is unknown or more than `perception.max_age_s`
   old, the frame is refused.
2. **State**: one `StateReader.read()`, which must be within `state.max_skew_s` of the frame. `BaseKinematics`
   then builds: pelvis at `(0, 0, h)`, with `h` from leg FK so that the lower sole is at z = 0 (this also holds in
   the `look_lower` squat). The IMU gives roll and pitch; yaw is dropped. The torso follows from waist FK on the
   measured joints, and the camera is the torso pose times the D435 mount.
3. **Candidates**: each detection's mask depth points are moved to `robot_base`, with MAD outliers dropped. Point =
   the centre (front-face x percentile + half the depth, y / z mid-span). Extents = 5-95 % spans. Depth along the approach
   (`depth_policy: auto`): the measured x span when the camera sees the top face (camera above the object's top) or
   the span is at least `min_visible_depth_m`; only for a front-only view is it guessed as the width, capped at
   `max_assumed_depth_m` (a wide, thin object is not pushed behind itself). A candidate is rejected (and listed in `evidence.rejected`) when it has no depth, too little
   valid depth, or lies outside the workspace. Points within `merge_radius_m` are merged.
4. **Doubt (R9)**: the result carries the best score, the second score, the number of candidates and the candidate
   list (each with `point_rb`, `extents_m`, `box`). C0 first merges detections of the same physical object
   (`same_object`: boxes overlapping by `perception.same_object_overlap` of the smaller one, or one centre inside the
   other box; a box and one of its faces are one object), then tests the DISTINCT runner-up against
   `perception.ambiguity_margin`. Real doubt is settled by the loop by sensing (`taskloop/README.md`
   "Self-verification": a second look, Claude vision, an explore move); nobody is asked.

Measured on synthetic frames, rendered with the same chain (`tests/unit/test_taskloop_perceive.py`): the error is
0.7-1.1 cm to the true centre of an 8 x 8 x 12 cm box 0.45 m ahead, at 160x120, 320x240 and 640x480. This holds at
zero pose, waist yaw -0.25 rad, waist pitch 0.2 rad, and a squat with 0.03 rad IMU pitch. The error is a bias of
the 5-95 % spans (height ~1.5 cm short), not noise. A state 0.3 rad off in waist yaw moves the point by more than
10 cm, so the current joints matter. This only checks that the chain is consistent. The mount
(`hse_mount_override`) is Unitree's URDF and is **not calibrated on our robot** (`camera.pitch_correction_deg`,
`mount_offset_m` are 0).

## Explore (object not found)

0. Retry the current view: lower threshold (`retry_score_scale`), then `retry_methods` (colour). This needs no
   motion. Last, the VLM fallback (`claude` in `retry_methods`, `perception.vlm_fallback`; run by `taskloop.steps`
   with the C0 check, skipped inside `ExploreSession`): ONE Claude call for a box (`vlm_locate.py`) -> SAM with that
   box -> the same robot_base path. Its score is Claude's label (`vlm_locate.scores`: certain 0.6 / likely 0.3 /
   unsure 0.1), so `unsure` is below `min_confidence` (the loop looks once more with the detector, else C0 fails
   `LOW_CONFIDENCE`); IoU with the detector's best box on the same frame below `perception.vlm_disagree_iou` is a
   disagreement (`evidence.vlm_disagree`: one more Claude look must agree, else C0 fails `AMBIGUOUS`). Neither asks. A perception server without the box prompt
   (`segment(box=...)`, added with this method) gets the inner `vlm_locate.local_inner_crop` of the box as the mask,
   deprojected here.
1. Claude ranks likely locations from the view: the image on the first look, then text history plus visual diffs.
   Moves outside the bounds are dropped by code.
2. One small move toward the best hypothesis, of any size within the caps: back / forward, sidestep, turn by any
   angle, `look_lower` (knees / hips; the adapter rejects waist roll / pitch) or `stand_tall`. The sequence is
   feasibility, then a DreamControl motion (`MotionGenerator.generate`), then the approval card (`Executor`,
   `moves_robot=True`, always asked; a failed export is refused there), then SONIC. After the move: re-locate,
   level-0 retry, visual diff, and an `explore_found` verdict.
3. Walk to a farther viewpoint (`walk`, up to `max_walk_m`).
4. `ExploreSession` (code-driven, not used by the task loop) stops as `escalated` when the caps are spent, there is
   no hypothesis or no move within the caps, or a refusal or failure occurs; it asks only if it was given a
   `UserAsker`. The task loop runs Claude's `explore` calls itself (`taskloop.steps`) and gives none: spent caps make
   Claude change the plan. If the user rejects a card, the session stops (`rejected`).

`ExploreSession.run()` runs this loop driven by code (`chooser` picks the move). `handle_explore_tool(session,
args)` runs Claude's `explore` tool call: one move with Claude's hypotheses, validated against the catalogue. An
invalid call spends nothing.

## Usage (wiring by the loop track)

```python
from agentic_humanoids.real.ask import HttpPerception
from agentic_humanoids.taskloop.perceive import (LivePerceiver, LowstateReader, PalmVerifier, ExploreSession,
                                                 ClaudeHypothesisRanker, capture_lowstate_source, check_target)
state = LowstateReader(capture_lowstate_source(REPO / "runs/real", env=env))     # read-only rt/lowstate over ssh
per = LivePerceiver(HttpPerception(ui_url), state, cfg, ranker=ClaudeHypothesisRanker.from_settings())
obs = await per.locate_rb("red cup")
g = check_target(obs, cfg, node_id="find", log=gate_log)             # AMBIGUOUS -> settle by sensing (taskloop.steps._settle)
...                                                                  # dc_motion (motion track) + Executor (robot-I/O track)
gate, v = await PalmVerifier(state, per, cfg, log=gate_log).verify("right", phrase="red cup", target=obs)
# v.decision: pass | ik_correct (MotionGenerator.ik_correct(v.error_rb, ...)) | regenerate (goal_shift_rb=v.shift_rb) | reapproach
```

## Requests to other modules (not done here: CLAUDE.md rule 6)

- `ui/server.py` `/api/perception/frame`: please add the frame's float `received` (arrival wall time) to `meta`, and
  `real.ask.HttpPerception.snapshot` should pass it on. Today only the 1 s `stamp` string arrives, so the age check
  has 1 s resolution over HTTP. In-process services (`LocalPerception`) already carry `received`.
- A lowstate source faster than one ssh `capture-lowstate` per read (a few seconds) would help C2. A robot-side
  reader streaming over the run's `RobotLink` is one option. `LowstateReader` takes any callable, so no change is
  needed here.

## Extending

- A new locate method: add it to `LivePerceiver._rows`, using library primitives only. Never add an object-specific
  detector.
- A new explore move kind: add it to `vocab.ExploreKind` (interfaces, shared), `ExploreMove.check`, `walk_of` and
  `explore.texts`.

## Tests

`tests/unit/test_taskloop_perceive.py` and `--doctest-modules src/agentic_humanoids/taskloop/perceive` (sonic env;
pure numpy + pydantic, colour grounder only, no model or robot).
