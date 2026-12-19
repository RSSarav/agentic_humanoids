# taskloop

Generic task loop for **any typed task** on the real G1 (one flow; not built on the old press pipeline). Claude
orchestrates a fixed tool catalogue; code enforces every limit, retry and approval. DreamControl generates every
motion live (reach, explore postures, walks); small errors are corrected with our own IK at the Inspire palm point.
Every robot motion shows an approval card that is always asked (`details["moves_robot"] = True`, never
auto-approved) and then streams to SONIC; the export joint-limit / speed check is a hard refusal; no sim gate.

The agent is **autonomous** (`configs/taskloop.yaml` `autonomy`): it never asks the user (doubt is settled by sensing)
and it never stops on a failure (a spent budget starts a new strategy with a different plan). A run ends only on
success, the user's Stop / a rejected card, or a safety stop. Section "Autonomy" below.

This package holds the **interfaces** the parallel tracks implement (perception, motion, robot I/O / loop), the pure
logic they share (plan-graph check, gates, retry guard, HERO window, standoff, explore bounds), fakes for tests, and
**the loop itself** (`loop.py`, `steps.py`, `brain.py`, `loop_events.py`, `wiring.py`): typed actions from the live UI
(`scripts/real/ui_run.py`) run here; questions keep the `real.ask` path.
Robot I/O is `async` and goes over the run's one `real.robot_link.RobotLink` ssh master, logged by `real.run_log`
(never a subprocess per call).

## Files

| File | Contents |
|---|---|
| `interfaces.py` | the one import point: data types (`TargetObs`, `NotFound`, `RobotStateObs`, `ExploreMove`, `LocationHypothesis`, `ExploreStep`, `WalkSpec`, `DCMotionSpec`, `HandCommand`, `ExportChecks`, `FeasibilityReport`, `GeneratedMotion`, `MonitorBreach`, `ExecutionResult`, `VerifyResult`), pure helpers (`standoff_m`, `hero_decision`, `verify_palm`, `stance_check`), Protocols (`Perceiver`, `StateReader`, `MotionGenerator`, `Executor`, `HandActuator`, `Monitor`, `UserAsker`); re-exports everything below |
| `vocab.py` | closed sets: hands, explore kinds, hand actions, grasp types, motion kinds, sensor kinds, preconditions, gates (`GATES`: C0-C8 + `motion_done` / `explore_found`, each with its deciding sensor) |
| `catalogue.py` | Claude's tool catalogue (`TOOLS`, `tool_names(ask_user=False)`, `claude_tools(ask_user=False)`, `validate_tool_call`); the pick tools `grasp_plan`, `ground_reach`, `rise` and `walk` to an object (section "Pick with a planned grasp"); `reflect` (not an end: what was learned + the next strategy); `ask_user` is offered only with `autonomy.ask_user: true`; `ALIASES` (`report_infeasible` -> `reflect`); `clip_strings` (an over-long string is cut with a note, never refused) |
| `graph.py` | `TaskGraph` / `SubtaskNode` (`role`: `main` / `recovery`) / `RecoveryEdge`; main path vs recovery branches (`main_order`, `recovery_only`, `edge_kind`, `edge_lines`, `execution_text`); `fingerprint` (what a plan executes: R12 at the plan level); `static_check` (every issue says how to fix it) |
| `gates.py` | `Vote`, `GateResult`, `decide`, `gate_line` + `SCORE_SCALES` (the verdict line Claude reads: measured vs threshold and what the score means), `FailureExplanation`, `RetryGuard`, `GateLog`, `StepFeedback`, `summarize_history` |
| `config.py` | `TaskloopConfig` = `configs/taskloop.yaml` (`load_taskloop_config`); `autonomy` (`AutonomyCfg`), `perception.same_object_*` / `disambiguate` / `track_radius_m` |
| `trace.py` | `emit_plan(em, graph, reason=, accepted=, issues=)` / `emit_stage(em, node_id, attempt, stage, status, numbers=, why=, changed=, approval_id=)`: the `plan_graph` / `plan_stage` events of the UI's Plan panel (`ui/plan_view.py`); no-ops without an emitter, never raise |
| `fakes.py` | scripted fakes of every Protocol (record calls; no robot, camera, GPU or LLM) |
| `stubs.py` | the original placeholders (each raises `NotImplementedError`); no longer used by `wiring.py`, kept for the interface tests |
| `perceive/` | track P (own README): `LivePerceiver` (Perceiver), `LowstateReader` (StateReader), C0 / C1 / C2 gates (`check_target`, `check_stance`, `PalmVerifier`), explore executor (`ExploreSession`, `handle_explore_tool`); settings `configs/taskloop_perceive.yaml` |
| `motion/` | track M (live implementations): `DreamControlGenerator` (MotionGenerator: live DreamControl via API-1, own IK at the Inspire palm, export checks), `SonicExecutor` (Executor: always-asked approval, verified copy, `stream_motion.py --manager`, soft stop on a breach), `SonicMonitor` (Monitor, R8); see `motion/README.md`; the matching classes of `stubs.py` are superseded by these |
| `loop.py` | `TaskLoop` / `LoopDeps` / `LoopOutcome` / `run_task`: plan graph first (R1), main path node by node, recovery edges (retry / recovery branch / replay) without Claude (R2), feedback text with the gate verdict (R3), a required replan on identical failures (R12), strategy reset on a spent budget (never an end), `done` only when every main-path gate passed |
| `steps.py` | `Steps`: what each tool does (locate + step-0 retries + self-verification `_c0` / `_settle`, explore, dc_motion, ik_correct, hand, walk), the C2 verify -> correct loop (R4), R5 stance, R7 feasibility, R8 breach -> failure, safety stops (fall, controller exit, controller fault), `reset_posture` (a new strategy starts standing, hand open), R11 gate evaluation, R13 logging; `pregrasp_point`, `suggest_walk` |
| `brain.py` | `ClaudeBrain` (`agent.llm.backends` `ask_text`, JSON protocol `{"tool", "args", "reasoning"}`), `ScriptedBrain` (tests), `system_prompt(cfg)` (autonomous; `ask_user` only when switched on), `parse_reply` / `first_json_object` (the first JSON object of a reply counts; text after it is ignored) |
| `loop_events.py` | `LoopEvents`: the live-UI cards (prompt, Claude text, tool start / result, stages, perception overlay, motion summary, HERO numbers, gate statuses, task_complete); `goal_numbers(spec)` puts `kind` / `hand` / `target_rb` / `goal_rb` / `walk_rb` on the `plan` + `generate` stages and `verify` adds `palm_rb` / `target_rb` / `hand`, for the UI's 3D event scene (`ui/README.md`) |
| `wiring.py` | `build_deps` for `ui_run.py`: the live classes (`LivePerceiver` on the run's perception service + `ClaudeHypothesisRanker`; `LowstateReader` on `real.lowstate_stream` or one ssh capture per read (`robot_io.lowstate`) + Inspire hand sensors; `DreamControlGenerator` and `SonicExecutor` sharing one `PoseTracker`, the executor monitoring every streamed motion on the state reader; `hands.InspireHandActuator` only with `robot_io.hands_command`); dry runs read a labelled standing state; `aclose` ends the lowstate stream with the run; `UiUserAsker` (question on the approval card; reached only with `autonomy.ask_user: true`), `NoStreamExecutor` / `NoStreamHandActuator` (cards, nothing streamed) |
| `grasp_plan.py` | interface (1) of the box pick: `plan_grasp(BoxTarget, hand_model(), GraspPlanConfig.from_yaml(), hand=None) -> GraspPlan` (`feasible`, `reason`, `hand`, `grasp_type`, `approach` top / side, `grasp_point_rb`, `palm_yaw_rad`, `standoff_m`, `aperture_needed_m` / `aperture_max_m`, `close_targets` + `preshape_registers` / `contact_registers` / `close_registers`, `squeeze_registers` / `force_set_registers` / `grip_force_n`, `expected_contacts`, `wrist_pos_rb` / `wrist_rot_rb` / `wrist_quat_wxyz`, `checks`); `box_target_from_obs(TargetObs)`; `squeeze_targets(plan, driver.contact, sent)` (the squeeze after the driver's contact stop); the hand model is MEASURED on the sim robot's Inspire meshes (`configs/sim/inspire_grasp_geometry.yaml`, `sim.grasp_rig`), settings `configs/taskloop_grasp.yaml`; refuses with every reason (box wider than the measured opening, too narrow, hand below the pinch would hit the floor / table, open hand would push the box on the way in, < 2 contacts, squeeze needed > grip) |
| `lidar.py` | `LidarCorridor` (the head LiDAR's `lidar` real sensor, posed with the run's StateReader): the read-only `lidar` tool (any time, offered only when a LiDAR is wired: real runs with `robot_io.lidar`; also a read-only plan node with no motion - it never blocks the plan: with no LiDAR in the run, or a failed read, the node is `skipped` with the reason) and `walk_displacement` - the walk step reads it before and after and adds `before_m` / `after_m` / `measured_dx_m` / `commanded_dx_m` to the `motion_done` verdict and the step text (distance to the table edge ahead, else the nearest surface ahead) |
| `hands.py` | `InspireHandActuator` (HandActuator): always-asked card, then a Modbus jaw command with the driver's contact stop; on by default (`robot_io.hands_command`; left .210 / right .211 confirmed 2026-12-07) |
| `loop_config.py` | `LoopConfig` = `configs/taskloop_loop.yaml` (turn budgets per strategy, tactile / place gate thresholds, walk bounds, texts of code-built motions, `safety`: what counts as a safety stop) |

## Grasp planning (`grasp_plan.py`)

Never assumes a grasp works: every check is a number from the measured hand table, and the physics of each planned
grasp was run in `sim.grasp_rig` (README of `sim`: which sizes / frictions / masses hold and slip). For the demo box
(5.5 cm, floor) the top grasp is refused (the hand reaches 0.093 m below its pinch centre) and a side pinch (fingers
horizontal along a box face normal, index side down, thumb + index + middle) is planned with the pinch at the box's
mid-height (0.029 m) and the lowest hand point 8 mm above the floor. The same box on a table (`SceneConfig(table=True)`)
plans the same way with the table top as the support.

How the loop closes the hand (measured in the rig with the loop's own driver): `hands` / `real.gripper.InspireHand`
jaw close with its contact stop, then write the plan's `force_set_registers` to FORCE_SET and
`squeeze_targets(plan, driver.contact, sent)` to ANGLE_SET. The plan needs no mass (perception cannot weigh): it holds
`assumed_mass_kg` 0.3 at `friction_assumed` 0.5 x2 -> 5.89 N -> FORCE_SET 601; the measured grip at `squeeze_closure`
0.18 is 8.45 N (min over frictions and solvers), so the force stop sets the squeeze.

Gate thresholds vs the rig's measured forces (`configs/taskloop_loop.yaml` `gates`; rig `force_act` / 101.97, the
loop's reader divides by `counts_per_n` 100: +2 %), the 32 planned grasps (4.5-6.0 cm, mu 0.3-0.8, 0.15 / 0.3 kg):

* **C3 right after the driver's contact stop fails in 32 of 32** (thumb 0-0.84 N: the stop latches at 1.47 N and the
  finger relaxes); after the squeeze C3 passes 32 of 32 -> evaluate C3 after the squeeze (or read the driver's
  `contact` dict / `peak_force`), not between the contact stop and the squeeze. Not a threshold change;
* C4 (1.5 N, 2 fingers) after the squeeze: 32 of 32 (elliptic); C5 (1.0 N, 2 fingers, min over the hold): 32 of 32 -
  thumb 5.28-13.4 N, index 2.2-9.8 N (5.5 cm: thumb 5.28-5.89, index 3.4-6.8, margin >= 2.4 N);
* **force alone cannot see slip**: with SONIC's pyramidal solver C5 passed in 24 trials where the box slid > 1 cm or
  did not rise 0.135 m (3 of 32 held); a box that fell out reads 0 N. C5 needs the head-camera / depth rise check too.

## Research patterns built in

From the harness report (`internal/reports/Reliable humanoid agent harness.md`, private):

| | Pattern | Where |
|---|---|---|
| R1 | GaP typed plan graph, statically checked; replans re-checked | `graph.TaskGraph`, `static_check`, `TaskGraph.revised`, tool `plan_graph` |
| R2 | BT / GaP split: authored local recovery first (a self retry, a recovery branch, a replay of the main path), then Claude with a required plan change, then a strategy reset. Nothing in this chain asks the user or ends the task | `RecoveryEdge(max_times)`, `TaskGraph.edge_kind`, `RetryGuard` (`escalate` = Claude must replan), `TaskLoop._new_strategy` |
| R3 | Inner Monologue: short text state after every step | `StepFeedback.to_text` |
| R4 | HERO error estimation + goal shift (gain 1.6) | `verify_palm`, `hero_decision`, `DCMotionSpec.goal_shift_rb` |
| R5 | Being-0 stance / viewpoint adjustment | `stance_check` (C1), `ExploreMove` |
| R6 | REFLECT structured failure explanation | `FailureExplanation` |
| R7 | Text2Motion / AutoTAMP pre-execution feasibility | `FeasibilityReport`, `MotionGenerator.feasibility` |
| R8 | DoReMi / Code-as-Monitor runtime monitors | `Monitor`, `MonitorBreach`, `monitors` config |
| R9 | Self-verification in place of KnowNo's question. Kept from KnowNo: the test "more than one plausible answer -> do not guess". NOT kept: its conformal calibration (the score is an uncalibrated OWLv2 score, thresholds are starting proposals) and its human help. Doubt is settled by sensing: detections of one physical object merged in 3D, a second look, Claude vision that must coincide with a detector candidate, then a bounded explore move | `TargetObs.is_ambiguous`, `perceive.verify.same_object` / `distinct_candidates`, `Steps._doubt` / `_settle` / `_track`; `ask_user` + `UserAsker` exist only behind `autonomy.ask_user: true` (default off) |
| R10 | CaP-X context hygiene | fixed `TOOLS`, `Perceiver.visual_diff`, `summarize_history` |
| R11 | Verifier rule: cheapest correct sensor decides, primary FAIL overrides visual success | `GATES[*].deciding_sensor`, `decide` |
| R12 | Retry must change something | `DCMotionSpec.fingerprint`, `RetryGuard` |
| R13 | Log every gate verdict | `GateLog` (`<run>/gate_verdicts.jsonl`) |

## The decision rules (numbers from `configs/taskloop.yaml`)

- **Correction** (C2, palm by FK on measured joints + Inspire palm offset vs the re-located target, `error = palm -
  target`): `< hero.pass_m` (0.02) pass; `< hero.ik_max_m` (0.10) own IK correction with the goal shifted by
  `-shift_gain x error` (1.6); `<= hero.abort_m` (0.15) regenerate DreamControl with the shifted target; above it
  re-perceive and re-approach.
- **Standoff**: half the object's depth along the approach + `palm_clearance_m` + the grasp type's extra, Claude's
  adjustment clipped to `+-claude_adjust_max_m`, clamped to `[min_m, max_m]`.
- **VLM fallback** (`perception.vlm_fallback`, `claude` in `explore.retry_methods`): when the detector (OWLv2 at
  `min_confidence`, then x `retry_score_scale`, then colour) finds nothing, or only a candidate below
  `min_confidence`, step 0 makes ONE Claude call on a fresh frame (`locate` method `claude`,
  `perceive/vlm_locate.py`): Claude returns strict JSON `{"visible", "box": [x0, y0, x1, y1], "point": [x, y],
  "confidence": "certain" | "likely" | "unsure", "reason"}` in the sent image's pixels (labelled grid every
  `vlm_locate.grid_px`); code scales and checks the box, prompts SAM with it (`segment(box=...)`) and runs the same
  depth / workspace / extents path, so downstream is unchanged. The label becomes the score (`vlm_locate.scores` in
  `configs/taskloop_perceive.yaml`: 0.6 / 0.3 / 0.1), so `unsure` is below `min_confidence`: code looks once more
  with the detector on a fresh frame (a detection that passes C0 on its own score decides), else C0 fails
  `LOW_CONFIDENCE`. The detector's boxes on the same frame are compared: Claude's box vs the best detector box scoring
  at least `vlm_compare_min_score`, IoU below `vlm_disagree_iou` (0.3) = the two sensors disagree: one more Claude look
  on a fresh frame must agree with the detector, else C0 fails `AMBIGUOUS`. Claude seeing nothing while the detector
  had a weak candidate keeps the detector's (C0 then fails on its low score after one more look). A failed C0 is never
  a question: its suggestion is an explore move to another viewpoint. Not visible / no reply
  within `vlm_locate.timeout_s` / a bad box: a `NotFound` with Claude's reason (never an exception). Claude (the
  planner) can also call `locate` with `method: claude` (one call, no retries). The chat's `sensor_call` picture draws
  Claude's box (source `claude`, magenta) next to the detector's boxes with Claude's reason in the caption; the
  `localize` stage says which method found the object.
- **Explore** (object not found): 0 retry the current frame (threshold x `retry_score_scale`, `retry_methods`);
  1 Claude ranks likely locations; 2 one small bounded move toward the best (`ExploreMove.check`), re-locate, update;
  3 walk to a farther viewpoint; 4 caps spent (`max_moves`, `max_displacement_m`, per-move sizes): Claude must change
  the plan (never a question).
- **Self-verification** (R9, `perception`): detections whose robot_base boxes overlap by `same_object_overlap` of the
  smaller box (each grown by `same_object_margin_m`), or whose centre lies inside the other box, are ONE object (a box
  and one of its faces) and are merged before the ambiguity test. Two DISTINCT objects within `ambiguity_margin` of
  each other, or a best score below `min_confidence`: `disambiguate` runs in order - `fresh_frame` (locate again; a
  result without doubt is taken), `claude` (Claude vision on a fresh frame; taken only when its object coincides in 3D
  with one detector candidate). Still doubtful -> C0 fails (`AMBIGUOUS` / `LOW_CONFIDENCE`) and the plan's recovery
  moves to another viewpoint. After a reach the hand hides the object: the candidate within `track_radius_m` of where
  the object was located before the motion is that object, whatever its rank. No threshold is lowered anywhere here.
- **Retries** (all per strategy): `max_tries_per_gate`, identical request refused, `identical_failures_escalate`
  identical failure codes -> Claude must send a changed plan, `max_replans`, `wall_clock_s` -> a new strategy.

## Pick with a planned grasp (box on the floor / a low table)

Claude plans the graph itself from the tool descriptions and the system prompt's rules (no hard-coded plan). For
"pick up the box" with the box out of view the plan the tools lead to is: `locate` (C0; `NOT_FOUND` -> recovery edge
to) `explore` (turn in place via the SONIC planner, re-locate, until `explore_found`) -> `grasp_plan` (gate
`grasp_planned`) -> `walk` with `object` + `stance_for: ground_reach` (C1) -> `ground_reach` (C2) -> `hand` grasp (C3 +
C4) -> `rise` (C5_lift) -> `done`. What code does at each step (`steps.py`):

| step | code | verdicts / events |
|---|---|---|
| `grasp_plan` | fresh target -> the grasp track's `plan_grasp(target, hand_model, cfg)` (`taskloop/grasp_plan.py`, injected as `LoopDeps.grasp_planner` in tests; default `steps.default_grasp_planner`). Infeasible -> `GRASP_INFEASIBLE`; planned but not reachable by the ground reach with either hand -> `GRASP_UNREACHABLE`. Both are plain failures whose text starts with the measured reason; Claude changes the plan (another viewpoint, stance or hand), nobody is asked and a grasp is never forced or assumed | `grasp_planned` verdict with hand, grasp type, approach, grasp point, palm yaw, aperture needed vs max, expected contacts; `plan` stage (numbers `target_rb` / `goal_rb` for the 3D view) |
| `walk` (object) | re-locate; the grasp re-planned on that view; turn in place to face it when its bearing > `pick.face_turn_deg`; then legs of at most `walk.max_distance_m` so the grasp point lands at `pick.stance_rb[stance_for][hand]` (at most `pick.max_walk_legs` motions) | each walk an `approach` + `execute` stage; C1 = planar distance of the re-planned grasp point to the stance <= `pick.stance_tol_m` (`plan` stage "stance (C1)") |
| `ground_reach` | needs `grasp_plan`; re-plans on the fresh view (the robot moved); C1 again; `DCMotionSpec(kind="ground_reach", target_rb=grasp point, hand, grasp_type, standoff_m, palm_yaw_rad if the spec has it)` -> R7 feasibility -> DreamControl -> card -> SONIC; then C2 = palm by FK vs the grasp RE-PLANNED on the re-perceived box (hidden by the hand: the pre-motion grasp point may only confirm a pass), own IK / regenerate inside the HERO window | `plan`, `generate`, `execute`, `verify` (with `-> <decision>`), `refine` stages |
| `hand` grasp | with a plan for this hand: per-finger close targets (`HandCommand.close_targets` -> `hands.finger_targets`), then C3 (thumb + one AND every `expected_contacts` finger loaded, `MISSING_CONTACTS`) and C4 (force on `closure_min_fingers`; with measured angles a secondary tactile vote: the planned fingers stalled short of their targets by `gates.closure_stall_margin`, else `CLOSED_PAST_OBJECT`) | `grasp` stage; C3 / C4 verdicts |
| miss (C3 / C4) | authored back-off (`pick.back_off_on_miss`): open the hand (card) and stand up empty (DreamControl `rise`), `pick_retries += 1`; the next `ground_reach` changes the request (grasp point lowered `pick.retry_lower_m` per miss, never below the box bottom, new DreamControl seed: R12); the plan's recovery edge (e.g. `any -> grasp`) replays grasp_plan -> walk -> ground_reach -> hand without Claude | `release` stage, recovery note |
| `rise` | needs a passed grasp (`holding`); `DCMotionSpec(kind="rise", hand)` from the measured crouch, `expect_contact`; C5 | `execute`; `verify` "lift (C5)" stage with `rise_m`, `bottom_m`, `palm_dist_m`, the box picture in the chat |
| C5 | deciding: finger force on `gates.lift_min_fingers` at `gates.lift_force_n` in each of `pick.lift_sustain_reads` reads; geometric vote (R11, its FAIL overrides): `perceive.verify.check_lift` - the re-located box rose >= `pick.lift_min_rise_m` above where it was before the reach and is within `pick.lift_max_palm_dist_m` of the palm (`LIFT_NOT_SEEN` / `NOT_LIFTED` / `NOT_IN_HAND`). Force lost (slip) -> open + count a miss; held but not seen risen -> the hand is NOT opened (never dropped from height) | C5 verdict |

Static check additions: `GRASP_NOT_PLANNED` (a `ground_reach` / `rise` without an earlier `grasp_plan` of its object),
`RISE_WITHOUT_GRASP`; new precondition `grasp_planned`. Settings: `configs/taskloop_loop.yaml` `pick` (stance per hand,
lift thresholds, retry change) and `gates.closure_stall_margin`; all starting proposals, not calibrated.
Other tracks' interfaces used: `MotionKind` `ground_reach` / `rise` (reach track; `vocab.py`) and `plan_grasp`
(grasp track). Until they merge, a spec with those kinds is refused as `MOTION_KIND_MISSING` and the planner import
error is `GRASP_PLAN_ERROR` (plain failures); `tests/unit/test_taskloop_pick.py` widens the kinds and fakes the planner.
UI note (owned by `ui/`): `ui/plan_view.py` `_TOOL_STAGE` has no entry for `grasp_plan` / `ground_reach` / `rise`
yet; their `skill_stage` events carry the stages.

## The loop (`loop.py`)

1. **Plan** (R1): Claude must send `plan_graph` first; any other tool (a motion above all) is refused. `static_check`
   issues go back as text, each with how to fix it; a refused plan costs nothing but a turn. A plan has a **main
   path** (the nodes that run in order: every node no recovery edge points at, or `role: main`) and **recovery
   branches** (nodes reached only through a recovery edge, or `role: recovery`): a recovery branch never runs in list
   order. The accepted-plan result shows Claude the EXECUTION ORDER, and every turn's prompt repeats it as MAIN PATH /
   RECOVERY BRANCHES / RECOVERY EDGES (with how often each edge was used). A later `plan_graph` is a replan: checked
   again; it must change what is executed (`REPLAN_NO_CHANGE` otherwise) and only an accepted, changed replan counts
   against `retries.max_replans`; the finished main-path prefix that is unchanged and still true stays finished.
2. **Advance**: each turn Claude sees the current node (the innermost open recovery branch, else the first main-path
   node not passed / skipped / recovered) and calls its tool; its arguments are merged over the node's inputs (the
   object may only change by a replan). `plan_graph` and `reflect` are always allowed; `done` only when every
   main-path node passed. `turns.auto_advance: true` runs nodes with complete inputs without a Claude turn (GaP
   runtime mode; default off).
3. **Steps** (`steps.py`): perception + explore, R7 feasibility before every generation, export checks (hard refusal),
   the always-asked card + SONIC (`Executor`), R8 breach -> `MONITOR_<KIND>`, the reach's verify -> correct loop (R4:
   own IK below `hero.ik_max_m`, regenerate up to `hero.abort_m`, else fail `ERROR_ABOVE_WINDOW`), tactile gates.
   Every step's text carries its gate verdict line, e.g. `C0_target_fresh PASS: score 0.581 >= min 0.15 (OWLv2
   detector score, not a probability), runner-up 0.125 (clear of the 0.1 margin)`: a PASS is a pass whatever the
   number looks like. C0 accepts a detection at `perception.min_confidence` 0.15 (OWLv2 open-vocabulary scale; the
   real Gatorade bottle scored 0.29, the sim box 0.58).
4. **Failure** (R2 / R6), innermost first: (a) authored retries inside the step; (b) the node's recovery edges (`on` =
   gate id, failure code or `any`, matched without regard to case) run by code without a Claude turn where the inputs
   are complete: a self edge retries the node; an edge to a recovery branch runs that node and then retries the failed
   node (or counts it as recovered when the branch proves the same fact, e.g. `explore` for a failed `locate`); an
   edge to an earlier main node replays the main path from it; (c) Claude gets `FAIL <gate> [code]: measured vs
   threshold; tried; likely; next` and retries with a change or replans. When a step's local retries are spent
   (`identical_failures_escalate` identical codes, a gate budget, the explore caps) the loop REQUIRES a changed plan:
   only `plan_graph` / `reflect` are accepted.
5. **Strategy reset** (never an end): when a per-strategy budget is spent (`retries.wall_clock_s`, `turns.max_turns`,
   `retries.max_replans`, `turns.max_plan_attempts` refused plans, `turns.max_invalid_replies` refused replies) or
   Claude calls `reflect`, the loop writes a REFLECT summary of the strategy (why it ended, the plan with each node's
   state, the distinct failures); if the robot is crouched it opens a holding hand (the object stays on its support,
   never dropped from height) and stands up (`Steps.reset_posture`, through the usual cards); it forgets everything
   perceived and planned, takes a fresh look, restarts every counter and requires a plan
   whose execution fingerprint differs from every earlier plan (`IDENTICAL_STRATEGY` otherwise). The summaries stay in
   the prompt (`autonomy.max_reflections_chars`). The Plan panel shows it as the next plan version with the reason
   `strategy N: ...`; gate verdicts carry the strategy number.
6. **End**: `done` (every main-path gate passed) / `rejected` (the user rejected a card; the page's Stop cancels the
   run from outside) / `safety_stop` (`configs/taskloop_loop.yaml` `safety`: IMU tilt beyond `fall_tilt_deg` after a
   motion; a monitor soft stop that is the controller's exit, `soft_stop_ends_run`; `max_executor_errors` motions in a
   row that could not be sent at all) / `error` (the planner LLM unreachable after `autonomy.brain_retries`, a stub
   track) -> `LoopOutcome` (+ `strategies`, `reflections`) + `task_complete`; gate verdicts in
   `<run>/gate_verdicts.jsonl`. There is no `infeasible`, `budget`, `escalated` or `failed` outcome any more;
   `strategy_cap` exists only with the opt-in `autonomy.max_strategies` (default 0 = no cap).

## Autonomy (never asks, never stops on a failure)

User directive 2026-12-18. Diagnosis of the sim run that asked four questions and then gave up (`ui_20261218_172016`,
"pick up the box"; C0 had PASSED at score 0.581 with the runner-up at 0.125), each defect with its fix and a replay
unit test (`tests/unit/test_taskloop_loop.py`, `tests/unit/test_taskloop_pick.py`):

| | What went wrong in that run | Fix |
|---|---|---|
| D1 | recovery-only nodes (`explore`, `ask_user`, a corrective walk) ran in list order as if they were steps of the task | main path vs recovery branches (`TaskGraph.recovery_only`, `role`); the accepted-plan result and every prompt show the execution order; `static_check` says how to fix each issue (`RECOVERY_NODE_UNUSED`, `AFTER_RECOVERY_NODE`, `FORWARD_EDGE_NO_PROOF`, `RECOVERY_SKIPS_GATE`) |
| D2 | Claude read the passing score 0.58 as "low confidence" and asked | every step line carries the gate verdict (`gates.gate_line`); the prompt explains that detector scores are not probabilities and that PASS is decided by code |
| D3 | refused and ignored replans used up the replan budget; the spent budget left only "ask" / "give up" | a refused or unchanged plan costs no replan; a spent budget starts a new strategy |
| D4 | one reply was lost to text after its JSON (`Extra data`); a 368-character reason was refused | `brain.first_json_object`; `catalogue.clip_strings` cuts and says so |
| D5 | the run ended `infeasible` | no terminal failure: strategy reset (step 5 above); `report_infeasible` is an alias of the non-terminal `reflect` |
| D6 | the walk node kept its placeholder zeros and "walked" 0 m | `EMPTY_WALK` at plan time; a walk with an object and no displacement walks to the located target's stance |
| (a) | a second detection of the same box (one of its faces) could count as a competing object | merged in 3D before the ambiguity test; real doubt is settled by sensing ("Self-verification" above) |
| (d) | `ask_user` in the catalogue, the prompt and the recovery targets | `autonomy.ask_user: false` (default): not offered, not mentioned, refused as a plan node (`ASK_USER_DISABLED`) and as a call |
| (e) | the sim auto-approve "answered" the question cards with its own notice text | `real.approval`: a card that needs a typed answer (`needs_answer`, every `ask_user`) is never auto-approved |
| | recovery edges written `on: c0_target_fresh` never matched | `on` is matched without regard to case |

Limits, stated plainly: with `autonomy.max_strategies: 0` a task that cannot be done (an object the arm cannot reach
from any stance) cycles strategies until the user presses Stop; each turn is one LLM call. The checks above were run
on fakes with a scripted Claude (`ScriptedBrain`), not yet in the sim or with the live planner.

Frame / standoff convention of the loop: the reach's pre-grasp point is the target minus `standoff_m` along robot_base
+x (`steps.pregrasp_point`); the generator must apply `DCMotionSpec.standoff_m` the same way. `extents_m[0]` (depth
along x) sets the standoff.

Live UI (`scripts/real/ui_run.py`): a typed action runs `run_taskloop` under `amain` (one ssh link, the page's Stop
cancels). Robot streaming only for a real run with `--execute stream`; dry runs and `push` / `none` show every card and
stream nothing. `ask_user` (only with `autonomy.ask_user: true`) is an approval card: the answer is typed in the note
box, Approve sends it; the sim auto-approve never answers it.

## Usage

```python
from agentic_humanoids.taskloop.interfaces import TaskGraph, static_check, claude_tools
from agentic_humanoids.taskloop.config import load_taskloop_config
cfg = load_taskloop_config()
tools = claude_tools()                       # give these to the LLM backend (agent/llm/backends.py)
g = TaskGraph.model_validate(plan_args)      # the plan_graph tool's arguments
issues = static_check(g, known_objects=set(), cfg=cfg)   # [] -> accepted; else return the issues to Claude
```

## What the loop tells the UI (Plan panel)

The live UI's Plan panel (`ui/plan_view.py`) draws each step of the graph, every attempt of it and the stages of each
attempt. It already reads the events the loop emits through `loop_events.LoopEvents` (wave7/tl-loop), with no extra
calls:
- the `plan_graph` call's `tool_call_result`: `data["graph"]` is the accepted graph; a failed result is a refused
  version in the version strip.
- each node's `tool_call_start` (`attempt`) / `tool_call_result`. The call is matched to the first unfinished node
  with that tool and object, or to `args["node_id"]` when given.
- the `skill_stage` events of the call:
  - `perceive` / `localize` -> locate;
  - `plan` -> reachable / stance;
  - `generate` (title `IK ...` -> IK correct);
  - `refine` -> IK correct;
  - `execute` -> SONIC stream;
  - `approach` -> explore or walk;
  - `verify`, with `error_cm`, `tol_cm`, `shift_*_cm` and `-> <decision>` in its summary;
  - `grasp` / `release` -> hand.
  A stage after a failed verify in the same call (the loop's own IK correction or regeneration) starts a new attempt.
- `approval_request` (`details["node"]`) / `approval_result`.
- `detector_status`: the gate verdicts. These are deduplicated against `<run>/gate_verdicts.jsonl`, which is also read.

Optional, for more detail: `trace.emit_plan` after each accepted (or refused) graph, and `trace.emit_stage` around
each stage. Stage names: `locate`, `explore`, `feasibility`, `generate`, `ik`, `export`, `approval`, `stream`, `hand`,
`monitor`, `verify`, `ask`. The numbers the panel words are listed in `trace.py`. `tests/fixtures/ui/taskloop_plan`
shows these event shapes, and `tests/unit/test_plan_view.py::_tl_loop_run` shows the LoopEvents shapes.

## Extending this module

- A new tool: add it to `catalogue.TOOLS` (and, if it can be a node, to the graph rules in `graph._gives` /
  `static_check`); never let Claude run free code.
- A new gate: add a `GateDef` to `vocab.GATES` with its deciding sensor (R11); log its verdicts with `GateLog`.
- A new tool's behaviour goes in `steps.Steps.<tool>(cid, node, args) -> StepResult`; the loop dispatches by name.
- A new gate the loop evaluates: `steps.Steps.eval_gate`, thresholds in `configs/taskloop_loop.yaml` `gates`.
- A track implements a Protocol of `interfaces.py` (replace the matching class of `stubs.py`) and tests it against
  the fakes' behaviour; Protocols are `runtime_checkable`.

Running a task (fakes + a scripted Claude here; `wiring.build_deps` gives the live components):

```python
import asyncio
from agentic_humanoids.taskloop.loop import LoopDeps, run_task
from agentic_humanoids.taskloop.brain import ClaudeBrain
out = asyncio.run(run_task("reach the bottle", LoopDeps(perceiver, state, generator, executor, hands, asker, ClaudeBrain()), "runs/real/x"))
out.status, out.summary, out.motions
```

## Tests

`tests/unit/test_taskloop_interfaces.py`, `tests/unit/test_taskloop_loop.py` (dry-run scenarios on the fakes: safety
stops, strategy resets, the replay of the failed run's first plan, refused / unchanged replans, the `ask_user` switch),
`tests/unit/test_taskloop_pick.py` (the box pick on a small fake world: search, plan, walk, reach, grasp, lift; a missed
grasp backing off and retrying with a change; an infeasible grasp as a plain failure; C5 needing the camera; the
replay of the failed run: a duplicate detection + a C4 miss recovered with no question),
`tests/unit/test_taskloop_vlm_locate.py` (Claude-vision locate; unsure / disagreeing boxes settled by sensing or failed, never asked),
`tests/unit/test_real_live_ui.py` (ui_run routes typed actions to the loop); doctests: `--doctest-modules src/agentic_humanoids/taskloop` (any env with
pydantic + pyyaml).
