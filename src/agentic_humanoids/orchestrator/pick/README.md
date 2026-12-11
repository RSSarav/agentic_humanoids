# orchestrator.pick — picking and placing through SONIC (issues 061, 062, 082, 083)

**Grasp mode** (wave 6): `grasp.mode` (`configs/orchestrator_pick.yaml`, null = `configs/sim/grasp.yaml` `grasp_mode`,
default `attach`) or `IsaacPickRuntime(..., grasp_mode=)`, fixed at launch. `physics` = real finger grasp: the runtime
launches SONIC with articulated Dex3 fingers (tracking `hand_model: dex3`, `sim.dex3_hand`); when the grasp window
opens (stroke end, `reference.window_open: contact`) the grasping hand's fingers close (0.5 s PD ramp to
`configs/sim/dex3_hand.yaml` `close`, each joint stops at contact), when the window closes (`place` release,
`release()`) they open; nothing is welded, gravity stays on, no weight force, the object is held by contact + friction
only. `attached()` then means HELD (finger contact >= 0.5 N and the object centre in the hand box), `attach_rel()` is
the held object's measured palm-frame pose (the place plan uses it), the recorder adds `finger_closure`, `finger_q`,
`finger_contact_n`, `hand_body_pos/quat`, and the video shows no weld banner. Every result discloses the mode in
`provenance.extra.grasp_mode`: `physics (articulated Dex3 fingers closed by PD at the grasp; friction-only hold, no
attachment)` or `attach (attachment abstraction: fixed Dex3 fingers)`. `pick_run.py --set grasp.mode=physics` runs
a grid in physics mode; `scripts/orchestrator/grasp_eval_report.py` measures lift-and-hold, slip and table
penetration from the recorded cells (results below, "Physics grasp").

**`grasp.mode: attach` = ATTACHMENT ABSTRACTION** (the fallback). SONIC's G1 asset has fixed Dex3 fingers. The simulator (sim 141) welds the object to
the palm point (`*_wrist_yaw_link` + `palm_offset_m`, DreamControl's `rubber_hand`) once that point is within 4 cm of the
object's surface with a relative speed < 0.25 m/s while the motion's grasp window is open. Fingers never close. Every
result says so (`provenance.extra.grasp_mode`). Since place-fix the table pick uses the stricter rule (`grasp.attach_rule:
region`): attach only when the object centre is inside a palm-frame box between the thumb and the finger plate and the
object's near face is within `region_max_gap_m` (2.5 cm) of the palm surface, then snap it (`grasp.snap: true`, 0.3 s
blend) to a canonical in-hand pose; a weld whose snap would exceed `max_snap_m` / `max_snap_deg` (5 cm / 30 deg) is
refused. Every pick row reports `attach_dist_mm` (palm point to the object's SURFACE at the weld, the quantity the 4 cm
rule tests), `attach_centre_mm` (palm point to the object centre), `snap_mm` / `snap_deg` (the displacement the snap
applied), `attach_refused_{region,speed,snap}_steps`, and the video banner says `ATTACHED ... (sim weld, not a physical
grasp)`.

Env: sonic (py3.11). The simulator part needs one GPU (headless); planning, fakes and tests are CPU.

## How it works

`execute_pick_skill(SkillRequest, runtime) -> ExecutionResult` (API-2; also reached through
`orchestrator.execute_skill.execute_skill`, which dispatches `PICK_SKILLS` here). Never raises.

| skill | profile | pipeline |
|---|---|---|
| `pick_side_table` (061, 082) | `table` | walk-bank approach until the object is in the stand pick band -> generation hold -> measure the simulator pelvis -> `side_back` grasp plan -> API-1 pick clip (step-1 generation, pick bank by default) -> generated reach kept until the hand would enter the table keep-out box, IK transit over the table edge, settle (pick servo), descent, stroke, dwell (window opens at contact), IK lift, hold -> SONIC + PickDetector |
| `pick_ground` (062) | `ground` | API-1 ground clip (walks + crouches) re-anchored on the robot -> `side_back_down` plan (fingers down beside the ball on a low stand) -> settle (servo), vertical stroke, dwell -> the clip's own stand-up carries the ball -> PickDetector |
| `place` (083) | `place` | needs a held object. `place.mode: closed_loop` (place-fix, default; `place_exec.py`): IK on the held object's centre to the lowest reachable release over the opening (`release_clearances_m` above the rim, centre / half-way / near point), measure the object, correct up to `max_release_corrections` times until it is within `release_gate_max_err_m` of the plan and over the opening, release, hold until `ContainerRestDetector` is done (BasketDetector reported alongside). `open_loop`: the earlier carry to `release_height_m` over the centre + BasketDetector. Engineering, not generated. |

**Default grasp style `side_palm` (place-fix).** Same hand orientation as `side_back` but the hand is on the object's
OUTBOARD side, palm toward it: the object sits `pocket_x_m` (0.085 m) along the fingers between the finger plate
(palm surface 0.020 m from the palm point) and the thumb. The approach band follows the side (`approach.style_lateral`),
and `tasks.<task>.pick_hand: container` picks with the hand on the bucket's side (forwarded as
`SkillRequest.options["hand"]`). `clearance.gate: true` re-plans a pick whose kinematic hand-table clearance check
reports penetration (up to `max_replans`, raising the palm by `replan_raise_m` each time) and fails it with
`plan_collision` instead of executing it. `align_to_faces: true` turns the hand about the table normal onto the
object's nearest box face (at most `align_max_deg`, 45 deg) so the palm meets a face flat; when the turned hand has no IK
solution the pick tries the fractions in `align_fallback_fracs` (0.5, then 0 = no turn) and records the attempts in
`provenance.extra.align_attempts` and `metrics.hand_yaw_deg`. `config.PRE_PLACE_FIX` is the override list that restores the earlier
behaviour (side_back, surface rule, no snap, open-loop place, no gate).

Why `side_back` was used before (measured on the hand mesh): the fixed thumb sticks 11 cm out of the palm, so a palm-facing approach
hits the object with the thumb. The back of the hand goes beside the object (palm point ~2 cm from its surface), the
fingers along the approach. The fingers stick 17.5 cm ahead of the palm point, so the generated reach (which rises at
~45 deg) would push them through the table top; the reach is cut before that and an IK transit (fingers pitched,
searched over variants, kinematically checked against the table) brings the hand over the table edge.

Closed loop: re-grounding on the simulator pelvis before planning (139), and for walking clips the target is re-requested
for the clip's start offset (the tracker aligns frame 0 on the robot). Then, selected by `configs/orchestrator_pick.yaml`
(the earlier behaviour stays selectable):

| setting | default | earlier behaviour | what it does |
|---|---|---|---|
| `servo.mode` | `grasp` | `settle` | closed-loop grasp (`grasp_servo.py`): re-measure pelvis + palm (simulator) through the settle hold, descent, stroke and dwell, re-plan the rest of the block in the measured pelvis frame (lag-compensated, like the press S2 `ArmServo`), extend the dwell while the palm is off the grasp point, stop once attached |
| `approach.mode` | `corrective` | `walk_loop` | first walk, then bounded corrective steps (forward = first steps of a bank walk, backward = time-reversed walk prefix) until the object sits in the standing pick's band (`stance.py`) |
| `reference.lift_m` | 0.25 | 0.15 | IK lift after the grasp (PickDetector needs >= 0.10 m) |
| `grasp.ik.stop_rel`, `reference.skip_precheck_block` | 1e-6, true | 0, false | planning time: LM early stop, no discarded pre-check block (identical plans on the t061_v7 clips) |
| `execution.settle_pose` | `bank_frame0` | `standing` | holds before any motion (object settle, generation hold) track frame 0 of a pick-bank clip (`posture.py`), so the first pick is planned in the posture it runs in (section "Pre-pick posture and sort standoff") |
| `execution.fake_settle_lean_m` | 0.024 | 0.0 | CPU fake only: one-off forward pelvis move when `KinematicPickRuntime` first holds pick-bank frame 0 (none under `standing`); the mean of the measured Isaac first-pick moves onto the bank legs, +22.3 / +24.5 / +25.3 mm (same section); `sort_run.py --fake-settle-lean-m` or `pick_run.py --set execution.fake_settle_lean_m=<v>` override |
| `sort.standoff_back_m` | 0.0 (Isaac A/B, same section) | 0.0 | the sort robot spawns this far behind `sort.stance_xy_yaw` (0: at the stance); buckets, cubes and table stay (same section) |
| `place.fallback` | `closest_reachable` | `none` | 083: when no ordered release point has an exact hand pose, release at the reachable point over the opening nearest its centre (`place_search.py`) |

API-3 (`instruction.py`): `make_pick_instruction_runtime(prt, perceiver)` -> the unchanged
`orchestrator.execute_instruction.execute_instruction`; perceivers `GTPickPerceiver` (privileged) and
`LiveTabletopPerceiver` (perception 071 `localize_tabletop` on a live Isaac RTX torso-camera frame, configured backend).
The replayed agent cases are `attr_013` ("Pick up the green mug on the table") and `multi_006` (red ball -> basket); the
plan-only fixture is `multi_001`. For the executed 083 the engineering `place` is marked executable in-process.

## Files

| file | purpose |
|---|---|
| `__init__.py` | `PICK_SKILLS` (dispatch list) |
| `config.py` | pydantic model of `configs/orchestrator_pick.yaml` (`load_pick_config`) |
| `scenes.py` | seeded layouts: table (objects in the side-grasp strip), ground stand, ball + basket, sort; spawn perturbation per seed; nominal spawn per task (`task_spawn_xy_yaw`; sort: `sort_spawn_xy_yaw` = stance moved back by `sort.standoff_back_m`) |
| `posture.py` | pre-pick posture (`execution.settle_pose`): `settle_reference(pcfg, bank=None)` = 2-frame static pose of pick-bank frame 0 (or standing); used by `PickRuntimeBase.settle_motion` and `return_to_ready` |
| `grasp.py` | palm offset, `side_back` / `side_back_down` waypoints, hand-pose IK (position + fingers + palm normal + posture), kinematic clearance report |
| `reference.py` | executed reference from a generated clip (cut + transit / blend, block IK, clip retract), `resolve_block` (servo), `place_reference` |
| `servo.py` | `PickServo` on_step callback (settle hold only, `servo.mode: settle`); `remaining_pick` (window-aware hot-swap) |
| `grasp_servo.py` | `GraspServo` (closed-loop grasp, `servo.mode: grasp`), `replan_tail`, `make_pick_servo` |
| `stance.py` | approach correction (`approach.mode: corrective`): `stance_check`, `corrective_step`, `reverse_walk`, `approach_corrective`; `step_directions` / `directions_summary` (which pure steps the bank serves) |
| `shift_stance.py` | API-2 `shift_stance` (one bounded stance step from the walk bank; refusals carry `failure_detail` with the available steps) |
| `place_search.py` | 083 release-point search over the container opening (`place.fallback: closest_reachable`) |
| `place_exec.py` | closed-loop place (`place.mode: closed_loop`): `release_candidates`, IK on the held object's centre, measured-vs-planned release, correction loop (keep-inside revert), container detector |
| `place_correct.py` | release correction: SONIC-trackable place IK box (`arm_limits`), local joint-step correction on the measured arm (`local_correction`), `arm_move_reference` |
| `sort_reach.py` | M0a sort reach map, pure part: `configs/sim/scenes/sort_bins.yaml` model, bucket AABB, robot / table keep-outs (robot box moved by a stance error), stance perturbations (`box_perturbations`, `to_perturbed_rb`, `perturbation_counts`), sweep cells, `sites_of` / `robust_of` / `candidates_robust`, `select_layouts` |
| `sort_reach_ik.py` | M0a sort reach map, kinematic part: held-cube pose after a standing side pick (`held_state`), one bucket cell through `closest_reachable_release` from the nominal or a perturbed stance (`evaluate_cell(..., delta=(dx, dy, dyaw_deg))`) |
| `metrics.py` | pure per-run numbers: palm-to-grasp-point distance at the grasp / at the window opening, Wilson text |
| `runtime.py` | `IsaacPickRuntime`: SONIC + props + attach driver + Pick/Basket detectors, sticky grasp window, telemetry, run video (Isaac RTX world + close-up camera, `orchestrator.video`) |
| `fakes.py` | `KinematicPickRuntime` (CPU stand-in, same interface) |
| `execute.py` | API-2 pick / place, diagnostics, failure classification, run directories |
| `motion_source.py` | wave6: `PickMotionSource` (the pick's API-1 requests: agent prompt -> `options.prompt`, explicit bank fallback, per-request latency, `generation_status` events), `pick_motion_prompt`, `motion_facts` / `motion_record` (what the agent and the sort rows see) |
| `failure.py` | the structured error of a failed pick (`pick_failure_error`, `attach_limits`): what the agent sees, section "What the agent sees when a pick fails" |
| `instruction.py` | API-3 perceivers (sort buckets reachable: `sort_bucket_ids`), agent overrides (`agent_overrides`: all_skills, `executable_skills=[place]` when placing; no in-process patch), `make_pick_instruction_runtime` (the call's provider, default replay) |

Scripts: `scripts/orchestrator/pick_run.py` (seeded grids, rows.jsonl + summary.json with Wilson CIs; `--set` overrides
recreate earlier settings), `pick_report.py` (markdown tables), `pick_compare.py` (old-vs-new table, grasp-point errors
recomputed from telemetry), `pick_ground_workspace.py` (062: lowest palm reachable from the generated / executed crouch),
`pick_render_clip.py` (debug only: MuJoCo kinematic replay from telemetry, every frame labelled `KINEMATIC REPLAY - no
physics`; any task id, the run's `config_snapshot.json` overrides, `pick/` + `place/` cells), `sort_reach_map.py` (M0a
bucket reach map, below), `stance_step_coverage.py` (which `shift_stance` requests the walk bank serves, section "Stance steps").

**Videos.** `pick_run.py` records every cell into `<out>/<run_id>/video/` with the Isaac RTX cameras (`configs/ui.yaml`
`video`, preset `tabletop` for `table` / `ball_basket` tasks): `world_camera.mp4`, `closeup_camera.mp4` (table edge +
basket), `composite.mp4`, 1280x720 at 25 fps = sim real time, banner with sim time, skill, phase and
`ATTACHED: <obj> (sim weld, not a physical grasp)` while the attachment grasp holds the object, and `last:` with each
finished skill's outcome (`skill_outcome_text`; `pick_run.py` calls `place` even after a failed pick, which returns
at once, so the banner says why). A pick -> place cell
records 1 s more (`after_place` hold) so the video shows where the cube comes to rest; no detector reads those steps.
RTX needs `AH_ISOLATE=bwrap` on clifford; elsewhere the video is the labelled MuJoCo replica. `--no-video` turns it off.
Recording costs about 47 % of the sim's steps/s (paired, `sim/cameras/README.md`), and a `t_sort_probe` cell took 371-476 s
wall with it on. Example: `runs/orchestrator/pick/t_sort_video_v5/t_sort_probe_L0_s0/video/composite.mp4` shows the
pick, the carry (ATTACHED) and the `place:drop` miss: the hand stays at the table edge and the cube falls under the table (the row's `release_from_centre_mm` is the planned offset, not a measurement).

## Example

```python
from agentic_humanoids.orchestrator.pick.config import load_pick_config
from agentic_humanoids.orchestrator.pick.execute import PickRuntime, execute_pick_skill
from agentic_humanoids.orchestrator.pick.fakes import KinematicPickRuntime
from agentic_humanoids.orchestrator.pick.scenes import task_scene
from agentic_humanoids.schemas import SkillRequest
pcfg = load_pick_config()
rt = PickRuntime.from_config(KinematicPickRuntime(pcfg, task_scene(pcfg, "t062", position=[0.66, -0.15])), pcfg=pcfg, walk=False)
rt.sim.reset(0); o = rt.sim.objects()["ball_red"]
res = execute_pick_skill(SkillRequest(skill_id="pick_ground", object_id="ball_red", target={"position": list(o["pos"]), "frame": "world"}), rt)
res.status.value, res.metrics["success"]          # ('SUCCEEDED', True)  (kinematic fake; Isaac: IsaacPickRuntime)
```

## Sort reach map (plan M0a, kinematic probe)

Question: can three coloured buckets stand so that the robot places a held 6 cm cube into each from ONE standing stance
next to the table, or does the sort need walking? `scripts/orchestrator/sort_reach_map.py` answers it on the CPU with
the existing place planner, no SONIC and no physics:

1. **Held state** (`sort_reach_ik.held_state`). The cube sits in the side-grasp strip, 0.33 m ahead of the pelvis
   (`approach.calib_target_x_m`) and 0.20 m to the grasping hand's side (`approach.standoff_y_abs_m`). `plan_side_back`
   gives the grasp and lift waypoints and `solve_hand_pose` the arm pose at each (both 0.0 mm residual). The attach
   offset is the cube centre in the hand frame at the grasp, which is what the attachment grasp welds. The left hand
   uses the left `ArmChain` directly: the G1 is symmetric, and `left_hand.py` mirrors generated press clips, which this
   probe does not need.
2. **Sweep** (`configs/sim/scenes/sort_bins.yaml`). Bucket centres sit on arcs around the pelvis: radius 0.30-0.70 m,
   bearing every 15 deg. Each bucket is a `basket_object` with 0.22 x 0.22 m inside and 0.15 m walls, standing on the
   floor or on a 0.3 m or 0.5 m stand. Every cell is run for each hand, so 1296 cells. A cell is skipped as `blocked`
   when the bucket's outer walls overlap the robot box (robot_base x -0.25..0.20, |y| <= 0.22 m) or the table top
   plus 3 cm.
3. **Planner** (`sort_reach_ik.evaluate_cell`). Each remaining cell goes through
   `place_search.closest_reachable_release`, with the `place` numbers from `configs/orchestrator_pick.yaml`: a 3 x 3
   grid over the opening at 0.55/0.45/0.35/0.25 m above the rim, and an IK tolerance of 5 cm. The planner predicts
   where the cube hangs for the pose the IK actually reaches. A cell counts as reachable at the **margin** tier when
   that predicted centre is inside the opening by r + 3 cm (`detector` tier: inside by r only).
4. **Robustness and layouts** (`sort_reach.robust_of`, `sites_of`, `select_layouts`). Every usable (cell, hand) is
   evaluated again from every perturbed stance in `stance.perturbations`: (dx toward the table, dy along it, dyaw).
   The default is `sort_reach.box_perturbations(0.05, 0.05, 5)`, which gives 14 stances: the 6 single-axis ones
   (±5 cm in x, ±5 cm in y, ±5 deg in yaw) and the 8 corners where all three errors act at once. In a perturbed stance
   the pelvis moves and turns. The held arm pose and the attach offset move with it, and the approach axis follows the
   pelvis heading, as in `execute.py`. The bucket and the table stay where they are. The robot keep-out box moves with
   the stance; the table keep-out does not (`blocked_reason(..., delta=)`). Sites need a bearing within
   ±120 deg (beside the robot, not behind it). Layouts are 3 sites with at least 5 cm between their outer walls. They
   are ranked by their worst predicted centre distance, and each chosen layout differs from the others by a mean
   matched-site distance of at least 0.15 m.

Measured (cluster bluesclues, sonic env, CPU). Nominal sweep: run `runs/orchestrator/sort_reach_map/v6`, log
`logs/m0a_reach_v6.log`, 32 workers, 1296 cells in 165 s. The counts are identical to the earlier run `v4`.

| stand / hand | blocked | reachable (margin) | reachable (detector only) | unreachable |
|---|---|---|---|---|
| floor (rim 0.16 m) / right | 123 | 10 | 3 | 80 |
| floor / left | 123 | 9 | 2 | 82 |
| 0.3 m (rim 0.46 m) / right | 123 | 24 | 5 | 64 |
| 0.3 m / left | 123 | 24 | 6 | 63 |
| 0.5 m (rim 0.66 m) / right | 123 | 24 | 5 | 64 |
| 0.5 m / left | 123 | 24 | 6 | 63 |

- The table blocks every bucket in front. Within ±120 deg the **right hand reaches only buckets on the right**
  (bearing -75 to -120 deg, 0.35-0.60 m) and the left hand only buckets on the left; no bucket is reachable by both
  hands. Only directly behind the pelvis (bearing ±165-180 deg, outside the layout range) do both hands reach.
- On 0.3 m and 0.5 m stands the reachable band is the same: the planner's release heights (0.25-0.55 m above the rim)
  absorb the stand height. Floor buckets are reachable only at 0.35-0.50 m from the pelvis.
- Release height: 51 of the 142 reachable cells place the predicted cube centre 0.58 m over the rim (the first search
  height, 0.55 m + r). Over all reachable cells the range is 0.28-0.66 m, so the cube falls about 0.4-0.8 m to the bucket floor.
- **Stance tolerance in x, y and yaw.** All rows re-check the same 87 usable (cell, hand) pairs of `v6`
  (`--reuse-cells v6`). The default box is run `v7` / `v7_confirm`, logs `logs/m0a_reach_v7*.log`, 1218 perturbed
  cells in 191-195 s. The larger single-axis errors are runs `v7_x10` ... `v7_y10`, log `logs/m0a_reach_v7_var.log`.

  | stance error checked | (cell, hand) pairs still reachable at the margin tier, per error | layouts with 3/3 buckets | recorded 6 layouts still 3/3 |
  |---|---|---|---|
  | none (nominal stance) | 87 / 87 | 6 | 6 / 6 |
  | x ±0.05 m (toward / away from the table) | -0.05: 85, +0.05: 77 | 6 | 6 / 6 |
  | y ±0.05 m (along the table) | 64 each (15 blocked) | 6 | 6 / 6 |
  | yaw ±5 deg | 77 each (9 blocked) | 6 | 6 / 6 |
  | **8 corners (x, y, yaw at ±0.05 m, ±0.05 m, ±5 deg together)** | 56-65 (12-18 blocked) | 6 | 6 / 6 |
  | all 14 together (the default, `v7`) | 24 pairs robust to all 14 | **6** | **6 / 6** (`v7_confirm`) |
  | x ±0.10 m | -0.10: 81, +0.10: 71 | 6 | 6 / 6 |
  | x ±0.15 m | -0.15: 77, +0.15: 60 | 6 | 0 / 6 |
  | yaw ±10 deg | -10: 71, +10: 68 | 6 | 6 / 6 |
  | yaw ±15 deg | 61 each | 6 | 0 / 6 |
  | yaw ±20 deg | 48 each (32-33 blocked) | **0** | 0 / 6 |
  | y ±0.10 m | 42 each (26-27 blocked) | **0** | 0 / 6 |

  In `v7`, 931 of the 1218 perturbed rows stay at the margin tier. The other 287 split three ways:
  - 168 `blocked`: the moved or turned robot keep-out box meets a near bucket.
  - 53 reach only the `detector` tier.
  - 66 are `unreachable`.

  **y (along the table) is the tightest axis.** Under y ±0.05 m alone, 42 of 87 pairs survive, the same count as the
  earlier lateral-only run `v4`. Error toward the table (+x) costs more than error away from it. Alone, the x and yaw
  errors keep 6 layouts up to ±0.10 m and ±10 deg.

  The earlier lateral-only probe recorded a set of 6 layouts. Only 2 of those 6 survive the 8 corners (run `v7`):
  buckets 0.40 m to the side are `blocked` when dy and dyaw both turn the robot box toward them. That set also had
  the only floor buckets. `layouts.candidates` now holds the 6 layouts selected under all 14 errors. They are all
  on 0.3 m or 0.5 m stands, 0.45-0.50 m from the pelvis.
- **Table keep-out fix.** The lateral-only code subtracted the stance shift from the table position too, as if the
  table moved with the robot. Now the table stays fixed. The nominal sweep is unchanged by this (same counts in `v6`
  and `v4`).
- With 0.30 m buckets (the 083 basket size; run `v3_b30_s10`), even the nominal stance gives 0 layouts with 3/3: two
  buckets no longer fit on one side.

**DECISION: A, conditional.** All 3 of 3 buckets are reachable from one standing stance. The 6 MVP layouts are recorded
in `configs/sim/scenes/sort_bins.yaml` (`layouts.candidates`); `layouts.png` in the run draws them. Every layout has two
buckets on one side (one beside the robot, one behind-beside it) and one on the other side. The condition is that each
place starts within **±0.05 m in x, ±0.05 m in y and ±5 deg in yaw of the sort stance, all at once**, and is made
**with the hand on the bucket's side**. This was checked at the 6 face centres and 8 corners of that box, not inside
it. The tolerance is tightest along the table (y ±0.10 m alone gives 0 layouts). x alone holds to ±0.10 m and yaw
alone to ±10 deg. The walking error seen in t061 ("landed 4-9 cm short", an x error) is inside the x ±0.10 m that
holds when x is the only error; with y and yaw errors as well, only ±0.05 m is covered. What M5 needs from this:

- **Pick with the bucket's hand.** The cube for a right-side bucket must be picked by the right hand. The scene
  builder therefore places each cube on the side of its bucket's hand, or the pick chooses its hand from the target
  bucket.
- **Third cube.** Three cubes 0.23 m apart (`target_clear_m`) cannot all lie inside the standing pick band |y| 0.10-0.30
  m of one stance (this follows from the config numbers, it was not measured here). So at least one pick happens from a
  shifted stance. Before that cube's place, the robot either steps back to within the box above (±5 cm x/y, ±5 deg)
  of the sort stance, or that cube's bucket must be one that `robustness.jsonl` shows reachable from the shifted
  side. A sideways shift of 0.10 m is already too much for every layout (y ±0.10 m: 0 layouts). If neither can be met,
  the fallback is B (walking, M10).
- **Not covered.** This probe is kinematic only. It does not check arm collisions with bucket walls or stands, SONIC
  tracking of the carry (several layouts place behind-beside the pelvis, bearing -105 to -120 deg), the cube bouncing
  out after the drop, or the place executor's held radius. Today the executor uses 0.05 m for non-spheres, not the
  cube's 0.03 m; M0b changes `_held_radius`. M0b/M5 measure these on the GPU.

```bash
export AH_CLUSTER_ENV=configs/cluster.env   # laptop side
scripts/cluster/ah_remote.sh run m0a_reach_v6 -- env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 \
  .envs/sonic/bin/python scripts/orchestrator/sort_reach_map.py --tag v6 --workers 32
# re-check other stance errors on the same cells (~40 s per 2 perturbations x 87 pairs at 40 workers):
#   ... sort_reach_map.py --reuse-cells v6 --tag v7_y10 --set "stance.perturbations=[[0,-0.10,0],[0,0.10,0]]"
# bucket size: --set "bucket.inner_size=[0.30,0.30,0.15]"
```

Outputs: `cells.jsonl`, `robustness.jsonl` (one row per (cell, hand, `stance_delta`)), `summary.json` (decision,
layouts, counts, `per_perturbation`, `n_layouts_robust_by_axis`, `recorded_candidates_robust`), `table.md` (per
perturbation counts, layouts with their status at every perturbed stance, per stand and hand radius x bearing grids),
`reach_map.png` (predicted cube centre per cell) and `layouts.png`.

## Sort episodes: scripted baseline vs agent (M5 / M6)
`sort.py` has two episode drivers on the same scene (`sort_scene`), scoring (SortDetector) and row keys:
* `run_scripted_sort` — the **no-LLM baseline** of the skills' reliability: per cube pick (hand on the bucket's side)
  -> place -> return_to_ready, never recovers. A place that refuses to release because the cube is not over the
  opening (`place.release_outside_opening: false`, failure `out_of_reach`, cube still held) ends the episode.
* `run_agent_sort` — the agent (`--agent claude_cli`; `mock_loop` for plumbing) chooses every call through
  `AgentLoop` + `SkillToolEnv`: which cube, `hand`, `release_point` / `release_height_m`, `return_to_ready`,
  `shift_stance`, retries and when to stop (`sort.agent` in `configs/orchestrator_pick.yaml`). A fall ends skill
  execution (`_FallGuardEnv`). Failure label: `agent:<stop_reason>` if the loop did not finish, else the last failing
  call, else `sort:<status>`.
`scripts/orchestrator/sort_run.py [--agent PROVIDER]` runs either; the stall guard is reset after every skill
(`RunWatchdog.beat`), so `--run-timeout-s` limits the time without progress, not the episode. Video: the `agent`
banner label shows each call and its outcome.

Why the agent needs `shift_stance` (reach map `v9_palm_mixed`, stands 0.3 / 0.4 / 0.5 m, bluesclues CPU, 635 s): 6
layouts are reachable from the nominal stance but **0 are robust** to the ±5 cm / ±5° stance box (8 of 63 sites
robust). Robust per axis: x 4 layouts, y 0, yaw 0; under dy ±5 cm only 35-37 of 72 cells are reached (15-18 blocked),
under yaw ±5° 48 of 72. SONIC's pelvis drifts 6-8 cm during a carry, so a fixed layout cannot absorb it; re-stepping
from the measured offset is the agent's job.

## What the agent sees when a pick fails (wave4 pick-failure-reason)

Measured problem (Isaac sort runs with the Claude agent): a `pick_side_table` that ran without PickDetector success
returned `TASK_FAILED` with `error = null`; the agent saw only `failure_mode` and the generic message. Example: posture_c
call 6 (left hand, blue cube 0.285 m ahead, y 0.068 m): `palm_obj_min_mm` 61.4, `palm_err_at_contact_mm` 85.6,
`attach_refused_region_steps` 80, `attached` false, `drift_mm_at_grasp` 13.4; posture_b calls 2-3 (green): palm min 68.5
and 633.9 mm. With no reason the agent repeated the identical call or switched hands, then gave up.

Now every non-success pick result carries an `ErrorInfo` (`failure.py`, measured facts only: no advice, no new decision
logic). `SkillToolEnv` (`orchestrator/agent_env.py`) gives the model `error_code`, `message` (first 300 characters) and
`data["error_detail"]` = the scalar entries of `error.detail`:

| status | `error.code` | `detail.reason` / `failed_phase` | when |
|---|---|---|---|
| `TASK_FAILED` | `TRACKING_FAULT` (stage `execute`; the code `SkillToolEnv` already reported for an error-less failure and the one `rotate_wrist` uses for a lost object) | `no_attach` / `grasp` | the attachment grasp never held the target (`failure_mode` `grasp_window`, `tracking` or `drift` = which error term `classify_failure` found larger; the pick has no separate drift abort) |
| | | `dropped` / `hold` | the PickDetector counted a drop: the object reached the detector's `lift_m`, then fell below it while free (the detector counts a drop only after `lift_m`, so the phase is always `hold`) |
| | | `released` / `lift` (or `hold`) | attached, then not attached at the end of the pick, with no detector drop (e.g. lost below `lift_m`); `release_lift_m` = its height above the pick-start height on the last attached step; `lift` = it never reached `lift_m` |
| | | `lift_short` / `lift` or `hold` | attached through the end of the pick, the detector's lift + hold not met |
| `ERROR` | as before (`TARGET_UNREACHABLE` for plan failures, `GENERATION_FAILED`, ...) | as before (`ik_waypoint`, `ik_path`, `ik_transit`, `plan_collision`, ...) | plan / generation failed: nothing executed; the detail now also has `hand`, `object_x_rb_m`, `object_y_rb_m`, `failure_mode` |
| `ABORTED` | `ROBOT_FELL` | guard detail | as before |

`error_detail` of a `TASK_FAILED` pick (flat scalars): `reason`, `failed_phase`, `failure_mode`, `object_id`, `hand`,
`object_x_rb_m` / `object_y_rb_m` (object centre in the robot_base frame of the measured pick stance), `align_frac` (the
fraction of the face-alignment turn used, None when no turn was needed), `hand_yaw_deg`, `approach_in_reach`; the attach
rule and its thresholds from `configs/sim/grasp.yaml` with the pick's rule / snap (`attach_rule`,
`attach_max_rel_speed_mps`, surface rule `attach_epsilon_mm`, region rule `attach_region_palm_mm` (the palm-frame box)
and `attach_region_max_gap_mm`, with the snap limit `attach_max_snap_mm` / `attach_max_snap_deg`); the measurements
`attached`, `attached_other_object`, `dropped` (the detector's), `released` / `attached_at_end` / `release_lift_m`
(the executor's per-step attach state of the target over the pick segment, recorder rows; `release_lift_m` is
measured whether or not the detector counted a drop), `window_opened`, `palm_obj_min_mm` (palm point to the object SURFACE,
minimum over the open window before any attach), `palm_err_at_contact_mm`, `palm_grasp_mm_at_grasp`,
`attach_refused_{region,speed,snap}_steps`, `drift_mm_at_grasp`, `drift_mm`, `tracking_err_mm`,
`obj_moved_before_attach_mm`, `obj_tilt_before_attach_deg`, `max_lift_m`, `hold_time_s`; and the PickDetector
thresholds `lift_required_m` / `hold_required_s` (`configs/sim/detectors.yaml`). `palm_obj_min_mm` is compared with a
threshold only under the surface rule (`attach_epsilon_mm`); the region rule decides on the object centre in the
palm-frame box, so an attached cube can be 80 mm from the palm point (fake below: 79.8 mm); under the region rule the
message labels the palm value "(region rule: not used)". `failure_mode` stays `classify_failure`'s label (`drop` only
for a detector drop: a `released` pick has `failure_mode` `lift_short`).

Messages produced on the kinematic fake (`sort_scene` layout 0, `cube_green`, left hand; `tests/unit/test_pick_failure_reason.py`):

```
pick_side_table(cube_green): no attach, left hand (region rule, face gap <= 25.0 mm); palm min 87.3 mm to surface (region rule: not used), 143.5 mm off grasp point at contact; refused attach steps: region 83, speed 0, snap 108; object x 0.334 y 0.198 m (robot frame); pelvis drift at grasp 0.0 mm
pick_side_table(cube_green): attached to the left hand, then dropped at lift 0.122 m (hold phase); max lift 0.122 m, held 0.18 s (detector: lift >= 0.100 m held >= 1.00 s)
pick_side_table(cube_green): attached to the left hand, then released at lift 0.034 m (lift phase; not attached at the end, no detector drop); max lift 0.034 m, held 0.00 s (detector: lift >= 0.100 m held >= 1.00 s)
pick_side_table(cube_green): attached to the left hand, then released at lift 0.085 m (lift phase; not attached at the end, no detector drop); max lift 0.085 m, held 0.00 s (detector: lift >= 0.100 m held >= 1.00 s)
no transit over the table edge: closest variant pitched_-60 (fewest keep-out frames within the IK limit), IK 21.3 mm, 11 keep-out frames (accepted: IK <= 25.0 mm and 0 keep-out frames; 7 variants tried)
no transit over the table edge: no variant met IK <= 1.0 mm; smallest IK error level_first, IK 21.3 mm, 14 keep-out frames (accepted: IK <= 1.0 mm and 0 keep-out frames; 7 variants tried)
```

(no attach forced with the left shoulder pitch capped at -0.2 rad, `KinematicPickRuntime(q_cap=...)`; drop / releases
with `KinematicPickRuntime(drop_at_lift_m=0.12 / 0.03 / 0.08)`, which releases the attached object that far above its
attach height: the detector reports `dropped` only for 0.12 (it counts a drop only after its `lift_m` 0.10), the
per-step attach state gives `released` and `release_lift_m` 0.1219 / 0.0335 / 0.0853 m; `ik_transit` (status `ERROR`,
`TARGET_UNREACHABLE`) forced with `reference.keepout_margin_z_m` 0.5 (every variant crosses the keep-out box), the last
line also with `reference.transit_max_err_m` 0.001.)

`ik_transit` (plan): the message and detail name the variant the transit search's fallback ranks first: among the
variants with IK error <= `reference.transit_max_err_m`, the fewest keep-out frames, then the smallest IK error; if no
variant meets that IK limit, the variant with the smallest IK error, and the message says no variant met the limit
(`closest_met_ik_limit` false). Its own IK error and keep-out frames are reported (`closest_variant`,
`closest_ik_err_mm`, `closest_keepout_frames`, `closest_met_ik_limit`, `transit_max_err_mm`, `n_variants`; `tried`
keeps every variant in the error detail, the agent gets the scalars). The
earlier message combined the smallest IK error of one variant with the fewest keep-out frames of another. A successful
pick's transit variant stays in `provenance.extra.pick_block.transit.variant`.

## Place: release correction (wave4 place-correction, measured diagnosis)

**Symptom.** Scripted sort baseline (`runs/orchestrator/sort/base_v2_L*`, clifford, 2026-12-09, 17 finished places):
8 succeeded, 9 were refused `out_of_reach` with the cube held 64-432 mm off the plan. Back sites (robot_base x -0.2,
behind the shoulder line) failed 8 of 9 (L3 s1 green succeeded at the same site where L3 s0 green failed); front sites
failed 1 of 8 (L4 s0 green: 52.1 mm over the opening -> 158.0 -> 116.0 mm off it, refused).

**Reconstruction** (telemetry `q`, `q_ref`, `palm`, `wrist_quat`, `obj_pos` at the end of each check segment, the arm
FK of `motiongen.ik.arm_chain`; scripts were read-only CPU analysis of those directories):
* Frame / pelvis drift is not it: cube minus FK of the MEASURED joints at the measured pelvis (upright, yaw only) is
  <= 5 mm in xy at every check of every place (L3 s0 green 8.2 mm; z up to 33 mm where the pelvis tilts). The whole
  error (`tracking_err_mm`, cube minus FK of the COMMANDED joints, up to 432 mm) is arm joint tracking.
* Swing is not it: the cube moved 0.5-4.3 mm in the last 0.1 s before a check (L0 s0, L2 s0, L4 s0).
* Sign / gain are not it: L4 check 0 had +43 mm y error, the command was pre-compensated by -43 mm (right sign).
* **The correction jumped arm branches (the divergence).** Re-solving the IK (24 random restarts, weak orientation)
  for "plan - tracking error" changes the command either a little or by 142-243 deg in some joint (L4 s0: wrist yaw
  70.9 -> -71.1 -> 83.0 deg, shoulder yaw -83.9 -> -36.2 -> -121.6). All 7 corrections that moved the command <= 49 deg
  converged in one move (88.6 -> 18.7, 166.4 -> 25.1, 59.0 -> 13.8, 56.9 -> 13.2, 50.4 -> 13.6, 45.9 -> 3.4,
  41.6 -> 17.5 mm). None of the 10 that moved it 142-243 deg reached the 30 mm gate (6 grew the error, e.g. L4 s0
  52.1 -> 158.0, L2 s0 117.1 -> 218.1; final 73.7-218.1 mm): the tracking error of the new branch has nothing to do with
  the measured one. L2 s1 alternated between two branches and its error with them (64.5 -> 98.1 -> 73.7 mm: the error
  repeats with the command, which the keep-inside revert relies on).
* **Zero corrections** (L0 s0, L0 s1, L1 s0 blue, L3 s0 green; L2 s0's second): the pre-compensated point had no IK
  (`ik_place`) and the loop stopped with the cube off the opening. At L0 s0 and L2 s0 the 3-D pre-compensation put the
  cube 12 / 19 cm LOWER (z tracking error +121 / +192 mm): residual 52.2 / 177.4 mm > `search_max_err_m` 50 mm, the
  same points at the planned z 0.0 / 7.6 mm. (The other three started 216-432 mm off; not re-solved offline.)
* **Why back sites are worse: commands SONIC does not track.** Steady state over the first 9 place telemetries: right
  shoulder yaw commands of -60..-90 deg end at -48..+22 deg (median error +43 deg; within +-40 deg: median 1-6 deg); left
  -90..-180 deg end at -80..-65; wrist pitch stops near +-23 deg (right; commands of -40..-90 deg: error 31-55 deg);
  wrist roll commands beyond +-90 deg end at 55-101 deg. 16 of 17 place plans commanded |shoulder yaw| 82-147 deg
  (measured 27-77), and the plans flip the wrist roll from one limit to the other (L3 s0 / s1 green: -110 -> +110 and
  +110 -> -110 deg from the carry pose). Where the commanded pose is outside the tracked range the result is a lottery:
  the same back site with such a command ended 431.9 mm (L3 s0) and 6.2 mm (L3 s1) off. Front sites start 41.6-105.4 mm
  off and converge when the correction stays on the branch; back sites start 64.5-431.9 mm off (6.2 once).
  Kinematically there is an exact pose inside |shoulder yaw| <= 45, |wrist pitch| <= 23, |wrist roll| <= 90 deg for
  all 17 stored targets (0-9.1 mm, as without the box), front and back.
* The wrist pitch command has no effect there: L1 s0 green moved it -43.7 -> -33.3 deg, measured 1.7 -> 1.9 deg.

**On the kinematic fake** (scripted sort, `q_cap` = shoulder yaw +-48, wrist pitch +-23 deg, clifford CPU): the earlier
config sorted 1/3 cubes in L0 and L4 (L4 blue 148.8 -> 220.6 -> 99.7 mm with a 212.9 deg command jump, refused; L0
blue 70.5 -> 94.3 -> 162.6 mm, jump 160.7 deg); with this fix 3/3 in both; the local correction alone (box off, so the
caps bite) also 3/3 (L4 blue 148.8 -> 12.2 mm, L0 blue 70.5 -> 35.7 -> 6.0 mm, jumps 10-34 deg); with caps tighter than
the box (yaw +-35, pitch +-15 deg) plus a 0.05 rad shoulder bias: earlier config 0/3 (L4) and 1/3 (L0), fix 3/3 and 3/3.

**Fix** (`place_correct.py`, `place_exec.py`, `configs/orchestrator_pick.yaml` `place:`):
* `ik_joint_limits_deg` (shoulder yaw +-45, wrist pitch +-23, wrist roll +-90 deg) narrows every place IK to the range SONIC tracks
  (`solve_hand_pose(..., limits=)` via `place_reference`).
* `correction_mode: local`: the correction is a damped least-squares joint step computed on the MEASURED arm (Jacobian
  of the held-cube point) for `gain x (planned - measured)`, added to the command, each joint <= 0.6 rad, no restarts,
  `correction_frozen_joints: [wrist_pitch]`. `resolve` keeps the earlier re-solve for comparison runs.
* `correction_lower_z: false`: a correction never commands the cube below the planned release height.
* `release_keep_inside: true`: a check over the opening is never corrected out of it: once the error grows past the best
  over-the-opening check the loop stops (`release_correction_stop: error_grew`), and if the cube ended off the opening
  the arm goes back to that check's command (`release_reverted_to`, one more check recorded with `revert_to`). It is
  released only if the last check is over the opening (`release_outside_opening: false` unchanged).
* Each check records `arm_cmd_deg`, `arm_track_err_deg` and `cmd_jump_deg`; the fake has `q_cap` (SONIC-like joint
  stops) so the CPU tests reproduce a configuration-dependent tracking error.

Unverified on SONIC: whether the box removes most of the initial error (elbow and wrist yaw also missed by 10-50 deg at
those poses), whether SONIC's error stays close enough under a local step at back sites, and whether a revert reproduces
the earlier position. The GPU check is the baseline rerun (`sort_run.py`, layouts 0, 2,
4, seeds 0-1) on this branch, compared on `release_corrections[*].err_xy_mm`, `cmd_jump_deg` and `arm_track_err_deg`.

## Stance steps (`shift_stance`): what the walk bank can do, and the design for lateral / turn steps

**Measured failure (t200_sort L0 s0, agent run, clifford, 2026-12-09).** The place into `bucket_green` was refused
(`out_of_reach`, cube 194 mm off the opening). Claude then called `shift_stance(dx 0, dy +0.15, dyaw 0)`:
`no_matching_walk`, match cost 0.1181 m > `max_match_cost_m` 0.10. Then `shift_stance(0, 0, dyaw +25)`:
`below_min_step`, a bug: the step size counted only dx, dy. Fixed here (`corrective.min_turn_deg` 5: a turn is a step);
with the fix the 25 deg turn is `no_matching_walk` (cost 0.112 m), since the bank has no in-place turn. The turn rule
applies to `shift_stance` only: the pick approach (`approach_corrective`, reference selection) calls
`corrective_step(..., turn_is_step=False)` and keeps the earlier rule (a residual under `min_step_m` in dx, dy is no
step, whatever its yaw), because a turn step during the pick approach (on this bank a ~4 cm forward + ~12 deg left-turn
prefix) has never been run on SONIC.

**Coverage map** (`scripts/orchestrator/stance_step_coverage.py`, CPU; full tables
[docs/investigations/stance_step_coverage.md](../../../../docs/investigations/stance_step_coverage.md), map
[docs/investigations/stance_step_coverage.png](../../../../docs/investigations/stance_step_coverage.png)): `corrective_step` over dx -0.20..0.25 x
dy -0.20..0.20 (0.05 m) x dyaw -30..30 (15 deg), shipped bank (96 DreamControl walk-up clips) and config:

| request | backward: false (shipped) | backward: true |
|---|---|---|
| all 450 requests | walk 129, no_matching_walk 140, too_close_no_backward_step 180, below_min_step 1 | walk 217, no_matching_walk 232, below_min_step 1 |
| pure left dy +0.05 / +0.10 | walk (both the same prefix 69_n@20, reference move dx +0.01 dy +0.04) | same |
| pure left dy +0.15 / +0.20 | no_matching_walk (0.118 / 0.168) | same |
| pure right dy -0.05 .. -0.20 | no_matching_walk (0.106-0.211): 0/4 | same |
| \|dy\| >= 0.15 with dx 0 or 0.05 (any yaw) | walk 1/40 | |
| pure turn +15 deg | walk (88_n@20: dx +0.04 dy +0.02, yaw +12) | same |
| pure turn -15 / +30 / -30 deg | no_matching_walk (0.135 / 0.114 / 0.189) | same |
| pure backward | refused (disabled) | walk for -0.05..-0.20 with \|dy\| <= 0.10 (time-reversed prefixes) |

So the sideways failure is confirmed: the bank holds forward walks only (matched forward prefixes move at most 0.093 m
left / 0.115 m right, always with a forward component; 0.126 m left only with `backward: true`, a time-reversed prefix
that moves backward), pure right steps and in-place turns do not exist. And "walk" cells are
REFERENCE moves: of the 67 distinct prefixes the grid selects, only 8_n@24 was ever executed by SONIC (n 16, commanded
0.24 m, moved +0.003 m forward / -0.026 m lateral). Every SONIC-executed prefix commanding <= 0.27 m (5 prefixes,
30 executions, `walk_sonic_calibration.json`) moved the pelvis <= 0.043 m. Short bank prefixes barely move SONIC.

**What a refused step tells the agent now.** `error.detail` (scalars only, the agent's tool result drops nested values):
`reason`, `why`, `match_cost_m` / `max_match_cost_m`, `min_step_m`, `min_turn_deg`, `backward_enabled`, the requested
step, `available_directions` and `available` (`stance.step_directions`: per direction the largest probe of
`probe_steps_m` / `probe_turns_deg` that matches AND whose prefix moves at least `probe_min_progress` of it that way).
On the shipped bank: `forward up to 0.25 m; backward none; left up to 0.05 m (recorded step moves dx +0.01 dy +0.04 m);
right none; turn_left up to 20 deg (recorded step moves dx +0.04 dy +0.02 m, yaw +12 deg); turn_right none`.

**Options in the repo for lateral / backward / turn steps** (measured numbers only):

| option | can do | measured | effort to wire into shift_stance | GPU to validate |
|---|---|---|---|---|
| walk-bank prefixes (today) | forward 0.05-0.25 m; left <= 0.05 m; turn left ~12 deg with a 4 cm step | short prefixes: SONIC moved <= 0.043 m for commands <= 0.27 m (30 runs); long walks cover 30-100 % | done | yes: none of the selected short prefixes except 8_n@24 was executed |
| time-reversed prefixes (`corrective.backward`) | backward 0.05-0.20 m, \|dy\| <= 0.10 | never executed on SONIC | flag only | yes |
| `MirroredWalkBank` (left-hand walk-ups) | the bank's mirror: right drift instead of left | none for short steps | small (choose bank by sign of dy) | yes; still no pure sideways / in-place turn |
| `walk_to` (`orchestrator/walk.py`, SONIC deploy planner over zmq) | strafe + forward (same heading), real G1 / MuJoCo sim gate | not run in the sim gate or on the robot (`docs/real_robot.md`); Isaac runtime returns `runtime_cannot_walk` | large: needs the deploy binary in the loop | yes |
| M0d `planner_sonic.onnx` rollout (`orchestrator/walk_sim.py`, `probe_planner_walk.py`) | by its interface: strafe, backward, in-place turn (`movement_direction` / `facing_direction`; `specific_target_positions` + `specific_target_headings` = a dx, dy, dyaw target) | planned, never built: the files do not exist on any branch, no `planner_sonic.onnx` under `assets/` or `submodules/` on clifford or bluesclues, `onnxruntime` not in `.envs/sonic` | medium-large: download the model (`nvidia/GEAR-SONIC`), add onnxruntime, rollout + 30->50 Hz + CanonicalMotion | yes (M0d protocol) |
| OmniControl free text (M0e) | "steps to the left and then back to the right" | 3/4 adapter-valid, 2/2 tracked without a fall; fidelity / distance not measured. "turns around in place": 0/4 valid, 0/2 (fell) | medium: trajgen env + GPU per request, distance uncontrolled without a pelvis hint | yes |
| decoupled WBC `GR00T-WholeBodyControl-Walk.onnx` (in the submodule) | velocity-commanded locomotion | not used anywhere in this repo | large: a second controller swapped in mid-episode | yes |

**Recommendation: the SONIC kinematic planner as the step source (`shift_stance` source `planner`, plan ticket M0d).**
It is the only option built for lateral, backward and in-place turn steps, it takes the request directly as a target
(`has_specific_target`, root position + heading in world frame), and its output is the motion SONIC is deployed to
track. The bank cannot be extended to sideways steps or turns (it has none), and its short prefixes measurably do not
move SONIC. Design:
* `orchestrator/walk_sim.py` `planner_step(context_qpos, target_xy_yaw, cfg) -> CanonicalMotion`: 4 measured qpos
  frames as context (36-D MuJoCo qpos, root wxyz, world frame), `mode` slowWalk/idle, target = start robot_base @
  (dx, dy, dyaw); repeat tokens until the predicted root is within tolerance, append a stand hold, resample to the
  CanonicalMotion rate, joints already in MuJoCo/SDK order; configs in `configs/walk.yaml` `sim:`.
* `approach.corrective.step_source: bank | planner` (default `bank`); `planner` makes `corrective_step` call
  `planner_step` for any request (forward included); `step_directions` then reports every direction. The held object
  stays on the attachment driver; `shift_stance` keeps reporting the MEASURED move.
* Not CPU-implementable now: the model file is not on the clusters and onnxruntime is not in the sonic env, so nothing
  can be run or tested; stopped at this design.

GPU validation needed (Isaac, clifford): per request left/right 0.10 and 0.15 m, back 0.10 m, turns +-15 and +-25
deg, each empty-handed and holding a cube, 3 seeds: measured xy / yaw error against the request, falls, cube
retention. Go if |xy error| <= 0.05 m and |yaw error| <= 5 deg (the reach map's robustness box) with no falls. Also
worth one run with today's bank: `shift_stance` forward 0.10 / 0.25, left 0.05, turn +15 to measure what the
matched short prefixes actually move.

## Pre-pick posture and sort standoff (wave4 posture fix)

**Diagnosis (Isaac telemetry, 18 sort episodes, 28 picks).** Before the first pick the holds (`object_settle`,
`generation_hold`) tracked `CanonicalMotion.standing` (all joints zero): `IsaacPickRuntime._static` fell back to it while
nothing had executed. SONIC does not reach that pose (hip pitch -0.23, knee +0.23, ankle -0.08 rad error; pelvis 1.2-1.6
cm behind the feet midpoint, pitch +0.081 rad). Every pick-bank clip starts from and keeps one leg posture (hip pitch
-0.20, knee 0.42, ankle -0.23 rad; frame 0 identical over all 30 entries of bank v1, spread 0 rad), so the first clip's
0.5 s lead-in moved the pelvis +3.2 cm (3.16-3.33 cm, 19/19 first picks) forward over the planted feet, and afterwards it
stayed 2.0-4.3 cm in front of the feet. Pick 1 was planned from a posture it did not run in, and later picks ran nearer the
table: relative to the spawn the planning pelvis of the 19 first picks of the recorded runs stood -16.6..-13.1 mm, that of
the 19 later picks a median +29.6 mm (one recount: +29.2; median difference 44.8 mm). About 15 mm of that difference is
the standing-posture setback of the first picks, which the fix removes; it is not all lean. At that distance the left-hand
IK transit of the third cube had no solution (CPU replay: 31/38 recorded picks plan). These "before" numbers come from
the `base_v2` / `integ_v1` runs of older commits, not from a run of this branch with `execution.settle_pose=standing`.

**Fix.**
1. `execution.settle_pose: bank_frame0` (`posture.py`): while nothing has executed, the holds track frame 0 of the first
   `pick_side_table` bank entry of `motion_source.variant` (legs, waist, arms, root height), in `IsaacPickRuntime`,
   in the CPU fake (`KinematicPickRuntime`: `settle_lean_m` pelvis move, `execution.fake_settle_lean_m` 0.024 by
   default = the mean of the measured first-pick moves +22.3 / +24.5 / +25.3 mm below, only when the held pose is
   pick-bank frame 0) and in `return_to_ready` without a reference. The lean happens
   in `object_settle` / `generation_hold`, before the pelvis is measured for planning. Every task's pre-pick hold uses it
   (`standing` restores the earlier behaviour). Measured at `24482cc` (Isaac, L0 s0, runs posture_a / b / c below):
   `object_settle` moved the pelvis x 0.2801 -> 0.3050 (+24.9 mm, a), 0.2351 -> 0.2619 (+26.8, b), 0.2501 -> 0.2768
   (+26.7, c); `generation_hold` moved it about -2.5 mm. SONIC does not reach the bank legs exactly: at the end of the
   holds knee 0.296-0.304 rad (reference 0.42), hip pitch -0.122..-0.125 rad (reference -0.20).
   **Lead-in** (measured on clifford CPU over the 96 walk clips, 3756 stops forward and 3756 backward): the executed
   walk (`WalkBank.motion` with the stand blend; `reverse_walk` for backward steps) ends exactly on pick-bank frame 0
   (all 29 joints and root z: difference 0.0), and walk-clip frame 0 equals pick-bank frame 0 in all 96 clips. Only the
   pelvis pitch differs after a forward step (`approach.stand_tilt: false`): -11.1..+13.0 deg, median -1.1 deg,
   |pitch| > 1 deg at 73% of stops; backward steps end at 0 deg. So the pick clip's 0.5 s lead-in is a no-op in joints
   and root height with or without a preceding walk, and in pelvis pitch only when no forward step preceded it.
2. `sort.standoff_back_m: 0.0` (the robot spawns at `sort.stance_xy_yaw`). The setting stays: a value > 0 spawns the
   sort robot that far behind `sort.stance_xy_yaw` (`scenes.sort_spawn_xy_yaw`; `sort_run.py` / `pick_run.py` take the
   nominal spawn from `task_spawn_xy_yaw`; a sort task may not set its own `spawn_xy_yaw`), while buckets, cubes and
   table stay where `sort.stance_xy_yaw` puts them: the bucket sites were chosen (reach map) for a pelvis AT the stance.
   Why a standoff was tried: before the fix the later picks stood a median +29.6 mm ahead of the spawn (one recount
   +29.2; median later-minus-first difference 44.8 mm, of which about 15 mm was the standing-posture setback of the first
   picks, -16.6..-13.1 mm, that fix 1 removes). Measured with fix 1 (Isaac, `24482cc`, L0 s0): the first-pick planning
   pelvis stands +22.3 mm (standoff 0), +24.5 mm (0.045) and +25.3 mm (0.03) ahead of the spawn, i.e. +22.3 mm, -20.5
   mm and -4.7 mm from `sort.stance_xy_yaw`.
   **Outcome (Isaac A/B below):** standoff 0 sorted 3/3 cubes (6 calls, no failures); 0.03 and 0.045 each sorted 2/3,
   with one pick failing 4 times before the agent called `report_infeasible`. 0 is the only value measured 3/3, so it
   is the default. This is n = 1 per value on one layout and seed (L0 s0), not a rate. The CPU fake ranks the values
   differently (with lean 0.024: 0.03 best at 16/18 sorts, then 0.045 at 14/18, then 0 at 12/18) and does not
   reproduce Isaac: at L0 s0 it sorts 3/3 at all three values, where Isaac failed a pick at 0.03 and at 0.045.

**CPU evidence** (scratch replay of `_run_pick`'s align loop on the 38 recorded picks of `base_v2` L0-L5 s0-s2 and
`integ_v1` L0 s0 with their recorded API-1 clips; first picks shifted +32 mm by the posture fix, every pick shifted back
by the standoff; the replay predates the Isaac measurement of +22.3..+25.3 mm for the first-pick pelvis with fix 1):

| setup | plans | first picks | later picks | object x ahead (m) | full face alignment |
|---|---|---|---|---|---|
| recorded stances (before) | 31/38 | 19/19 | 12/19 | 0.250-0.376 | 24 |
| posture only | 31/38 | 19/19 | 12/19 | 0.250-0.352 | 24 |
| posture + standoff 0.030 | 38/38 | 19/19 | 19/19 | 0.280-0.382 | 29 |
| posture + standoff 0.045 | 38/38 | 19/19 | 19/19 | 0.295-0.397 | 31 |
| posture + standoff 0.060 | 38/38 | 19/19 | 19/19 | 0.310-0.412 (2 beyond `approach.band_x` 0.40) | 30 |

Place reach (`sort_reach_ik.evaluate_cell`, place IK box `place.ik_joint_limits_deg`, pelvis dx off the stance, buckets
fixed): all 18 sites of the 6 layouts are reached at the margin tier for dx -0.03..+0.02 m; at +0.03 m the back-left site
(-0.2, +0.346) @0.3 m drops to the detector tier (61 mm from the centre). The back sites are nearer the opening centre at
dx <= 0 (2-21 mm) than at dx >= +0.01 (38-61 mm).

CPU fake sort at `69df0cc` (`sort_run.py --fake`, 6 layouts x 3 seeds, walk gain 0.8; the fake follows references
exactly, so it had no lean unless `--fake-settle-lean-m` modelled SONIC's move onto the bank legs at the first settle; these
runs used 0.032, the before-fix lead-in move, not the +22.3..+25.3 mm measured since):

| run | full sorts | cubes | picks with an approach walk | failures |
|---|---|---|---|---|
| origin `96fad31` (before; no lean modelled: pelvis at the stance) | 18/18 | 54/54 | 1 | - |
| posture only, lean 0.032 | 12/18 | 43/54 | 0 | 5 `pick:ik`, 1 `pick:generation` |
| posture + standoff 0.045, lean 0.032 | 16/18 | 50/54 | 4 | L4 s0 (a `lateral` corrective step for the outer cube at \|y\| 0.2001 walked 8.8 cm forward: object 0.253 m ahead, too close), L4 s2 (`tracking`, cube at x 0.364 / \|y\| 0.244) |
| posture + standoff 0.030, lean 0.032 | 18/18 | 54/54 | 0 | - |
| posture + standoff 0.045, lean 0 | 13/18 | 48/54 | 13 | 3 `pick:ik`, 2 `pick:tracking` |

CPU fake sort with the measured lean (`execution.fake_settle_lean_m` 0.024 from the config; code of `7e50521` = `2d1ae7b`;
`sort_run.py --fake --set sort.standoff_back_m=<v>`, 6 layouts x 3 seeds, one process per layout, walk gain 0.8, clifford CPU):

| standoff | full sorts | cubes | picks with an approach walk | failures (episode: cubes not sorted) |
|---|---|---|---|---|
| 0 | 12/18 | 47/54 | 0 | 4 `pick_side_table:ik` (L1 s1, L3 s1, L4 s1, L5 s1: 2 cubes), 2 `pick_side_table:generation` (L0 s1, L2 s1) |
| 0.030 | 16/18 | 52/54 | 1 | `pick_side_table:ik` (L1 s1), `pick_side_table:tracking` (L4 s2) |
| 0.045 | 14/18 | 48/54 | 6 | 2 `pick_side_table:ik` (L4 s0, L5 s0: 2 cubes each), 2 `pick_side_table:tracking` (L0 s2, L4 s2) |

In the fake the pelvis lands where the standoff minus the modelled lean puts it, with no further creep. On SONIC with
fix 1 the first-pick planning pelvis stood +22.3..+25.3 mm ahead of the spawn (-4.7 mm from the stance at 0.030, -20.5 mm
at 0.045); before the fix the later picks ran a median +29.6 mm (23.7-42.7 mm) ahead of the spawn.
`sort.outer_y_abs` [0.195, 0.205] straddles the side_palm lateral band edge (0.20): on the fake (pelvis y exactly 0) half
of the outer cubes start `lateral`, and the only step the bank offers is a forward walk.

Isaac A/B at `24482cc` (`sort_run.py --agent claude_cli --limit 1` = L0 s0, n = 1 per value on one layout and seed,
Claude agent; what ran is posture_a / b / c only; the "before" numbers in this section are `base_v2` / `integ_v1` of
older commits). The last column is the CPU fake grid above (lean 0.024) at the same episode:

| run | `sort.standoff_back_m` | first-pick planning pelvis vs spawn / vs stance (mm) | Isaac outcome | CPU fake, L0 s0 |
|---|---|---|---|---|
| posture_a | 0.0 (posture only; the default now) | +22.3 / +22.3 | **3/3 cubes**, 6 calls, no failures | 3/3 |
| posture_b | 0.045 (the yaml default at `24482cc`) | +24.5 / -20.5 | 2/3: the green pick failed 4 times (palm never in range), then the agent called `report_infeasible` | 3/3 |
| posture_c | 0.03 | +25.3 / -4.7 | 2/3: red and green sorted (the green place needed a `shift_stance` and `near_edge`); the blue pick failed 4 times, then the agent called `report_infeasible` | 3/3 |

n = 1 per value: this separates the values at L0 s0 only, it is not a success rate. The CPU fake does not reproduce
it (it sorts this episode 3/3 at every value, and over the grid ranks 0.03 > 0.045 > 0); the default follows the Isaac
measurement. Commands at the current default: no `--set` = posture only (standoff 0);
`--set sort.standoff_back_m=0.03` / `=0.045` = posture + standoff; `--set execution.settle_pose=standing` = before the
fix (not run at this commit).

## Live DreamControl and the agent's `motion_prompt` (wave6)

By default the pick reach is the nearest clip of the pre-generated pick bank (`motion_source.mode: bank_only`). The sort
can instead generate it now, through API-1 on a GPU, and let the agent describe the motion:

```bash
services/motiongen_server/start_server.sh <idle gpu> 8790                     # API-1 service (trajgen env, warm models)
AH_ISOLATE=bwrap scripts/remote/clifford/run_job.sh <idle gpu> logs/sort_live.log env PYTHONPATH=src .envs/sonic/bin/python \
  scripts/orchestrator/sort_run.py --agent claude_cli --layouts 0 --limit 1 --events --no-video \
  --out runs/orchestrator/sort/live_v1 --hard-exit --run-timeout-s 3600 \
  --set motion_source.mode=live motion_source.transport=http motion_source.url=http://127.0.0.1:8790
```

The task is the default `t200_sort` (a sort scene: `t_sort_probe` has one basket and is refused with "a sort episode
needs a sort scene"). `--agent claude_cli` needs the `claude` CLI on `PATH` inside the job (`run_job.sh` does not
add it): put its directory first, e.g. `bash -c 'export PATH=<claude cli dir>:$PATH; exec env ... sort_run.py ...'`,
else the sort ends at once with `agent:provider_error` ("cannot run 'claude'").


| setting (`configs/orchestrator_pick.yaml`) | default | what it does |
|---|---|---|
| `motion_source.mode` | `bank_only` | `live` = DreamControl generates every pick reach; `cache_first` = exact-match cache hit at once, miss = live (then cached) |
| `motion_source.transport` | `library` | `http` = the API-1 service (`MotionGenClient.generate_motion`); `library` = in-process (sonic env: bank / cache hits only; a live request answers SERVICE_UNAVAILABLE) |
| `motion_source.fallback` | `none` | `bank_only` = ONE re-request from the pick bank when the live request fails with a code in `fallback_on`; later requests of that pick go to the bank too |
| `motion_source.per_skill.<skill>` | pick skills: `num_candidates: 2`, `timeout_s: 1800` | K of a live request and its deadline per skill (sent as `MotionRequest.timeout_s`, so the client and the server job share it) (live generation is slow on a loaded GPU; the bank ignores K) |
| `sort.agent.motion_prompt` | `auto` | `auto` = the agent's `pick_side_table` tool offers `motion_prompt` only when the pick is generated (`mode` live / cache_first); `true` / `false` force it |

What happens in a pick (`motion_source.py`, called from `execute.py` `_run_pick`):

1. `SkillRequest.options["motion_prompt"]` (the tool argument, declared in `configs/skills.yaml` `semantics.arguments`) is
   validated with API-1's rules (`motiongen.prompt.request_prompt`; INVALID_REQUEST `detail.field =
   options.motion_prompt` before any motion). With a live source it is sent as `MotionRequest.options.prompt`, which
   replaces the pick profile's text in the sampler (`motiongen/pick/pipeline.py` `PickEngine.run(text=...)`); WHERE the
   hand goes still comes from the target. With `bank_only` it is not sent and `provenance.extra.motion_prompt.applied`
   is false with the reason.
2. Each API-1 request is timed (`calls[i].s` client wall time incl. the HTTP queue, `calls[i].server_total_s` API-1's own
   total) and announced with `generation_status` events (`requested` -> `done` / `failed`: mode, source, the text
   DreamControl got, `prompt_source`).
3. `provenance.extra.api1` records `source` (`live` / `cache` / `bank`, from API-1), `requested_mode`, `transport`, `text`
   (the text the clip was sampled from; for a bank clip the profile text the bank was built with), `prompt_source`
   (`request` = the agent's text, `skill`), `prompt_sent`, `fallback` (None, or `{from_mode, to_mode, error, message,
   prompt_dropped}`), `calls`, `generation_calls_s`; `provenance.extra.motion_source` is one line, e.g. `API-1 http/live
   -> bank (FALLBACK after TIMEOUT; step-1 pick generation)`. Nothing falls back silently.
4. The agent's tool result carries `motion: {source, text, prompt_applied[, prompt_not_applied_reason, fallback_after]}`;
   the UI `skill_result.why` carries `motion_source`, `motion_mode`, `motion_text`, `motion_text_source`, `motion_prompt`,
   `motion_fallback`, `generation_s`; every sort step row has `motion_prompt` and `motion` (incl. per-request latency).

Only the pick reach is a DC-SONIC motion in the sort: the approach / `shift_stance` steps are recorded walk-bank clips,
`place` and `return_to_ready` are engineered IK references, so `motion_source` is the one switch.

**Measured (Isaac, clifford GPU 9, 2026-12-10; layout 0 seed 0; attach grasp, gt perception; `--set
motion_source.mode=live motion_source.transport=http`, `num_candidates=1`, `timeout_s=3000`; instruction "Sort the cubes
into the buckets by colour, and pick each cube up slowly and gently with one hand.").** Claude (`claude_cli`) passed a
`motion_prompt` on every pick (e.g. "a person stands in place, slowly and gently reaches out with the right hand, and
lifts the cube from the side with a soft, careful grip"); every pick clip was generated live from it (`source: live`,
`prompt_source: request`):

| step | live generation (s) | skill result | skill wall (s) |
|---|---|---|---|
| pick cube_red (right) | 597 | SUCCEEDED | 779 |
| place bucket_red | (IK, not generated) | SUCCEEDED | 79 |
| pick cube_green (left) | 374 | SUCCEEDED | 574 |
| place bucket_green | (IK) | SUCCEEDED | - |
| pick cube_blue (right) | 398 | SUCCEEDED | 604 |
| place bucket_blue | (IK) | 7 x TARGET_UNREACHABLE ("no hand pose over the container opening") | 9-39 each |

Sort run outcome: 2 of 3 cubes correct (red, green), blue held; Claude replanned after each failed place (a
`release_point: near_edge` retry, two `shift_stance` steps of dy +0.08 m, a `return_to_ready`) and ended with
`report_infeasible` after 2460 s. Load average during the run 64-90 (shared cluster); the API-1 warm-up for M14 on the
same cluster measured sample 130 s + retarget 323 s for one candidate, so the live latency above is dominated by load, not
by the request. Two place retries repeated the failed call unchanged: the agent has no retry cap or measured
hand-to-opening error yet (both are planned for the checkpointed pick / place harness).

Tests: `tests/unit/test_pick_live_motion.py` (stub API-1: prompt flow, bank-only refusal, explicit fallback, events, HTTP
transport), `tests/unit/test_motiongen_pick.py::test_request_prompt_reaches_the_pick_engine`.

## Tests / runs

```bash
CUDA_VISIBLE_DEVICES= .envs/sonic/bin/python -m pytest -q -o addopts="" tests/unit/test_orchestrator_pick.py tests/unit/test_orchestrator_pick_closed_loop.py tests/unit/test_pick_posture.py tests/unit/test_pick_failure_reason.py --doctest-modules src/agentic_humanoids/orchestrator/pick
scripts/remote/clifford/run_job.sh 2 logs/pick_t061_v1.log .envs/sonic/bin/python scripts/orchestrator/pick_run.py --task t061 --out runs/orchestrator/pick/t061_v1
```

Re-run: `scripts/orchestrator/pick_run.py` as above (tasks t061/t062, t082/t083 and t_sort_probe, its docstring lists each command);
`scripts/orchestrator/pick_report.py runs/orchestrator/pick/<run>` prints the numbers.

## M0b probe: cube pick -> place on today's code (`t_sort_probe`, 2026-12-09)

**Grasp = attachment abstraction** (fixed Dex3 fingers, weld within 4 cm; every row says `grasp_mode: attach`).
Privileged gt object poses, pick bank (`bank_only`), Isaac physics + SONIC on clifford (one RTX 3090; the pick bank
and walk calibration in `runs/` exist only on that host).

Setup: `configs/orchestrator_pick.yaml` task `t_sort_probe`: table + 3 cubes (`cube_red/green/blue`, 6 cm, 0.15 kg) in
the side-grasp strip + the single basket of 083. Every pair of cubes >= 0.23 m apart (`pick_run.grid_cfg`). Layout L
picks the L-th cube (red right hand, green left hand, blue right hand), seeds 0-2 perturb the robot spawn
(5 cm / 0.1 rad). Per episode: reset, API-2 `pick_side_table`, then API-2 `place` into the basket (attempted even
after a failed pick). `place` now uses `_held_radius` (largest half extent: 0.03 m for the cube; 0.05 m before).

| run (9 episodes each) | PickDetector | BasketDetector (strict) | cube at rest inside the basket (final pose) | place after a successful pick: detector / final pose | pick failures | place failures after a pick (row `failure_mode`) | wall s / episode, median (min-max) |
|---|---|---|---|---|---|---|---|
| `t_sort_probe_v1`: 6 cm cubes (as specified) | **4/9** (Wilson 95% 0.19-0.73) | **1/9** (0.02-0.44) | **2/9** (0.06-0.55) | 1/4 / 2/4 | drift 3, grasp_window 1, ik 1 | ik 2 (1 left hand, 1 right hand with the nearest reachable release 133 mm from the centre), drop 1 | 238.9 (71.8-315.9) |
| `t_sort_probe_tall10`: same layouts, 6 x 6 x 10 cm (`box_blue` footprint, `--set scenes.objects.cube_*.size=[0.06,0.06,0.10]`) | **7/9** (0.45-0.94) | **0/9** (0.00-0.30) | **3/9** (0.12-0.65) | 0/7 / 3/7 | drift 1, ik 1 | drop 4, ik 3 (all 3 left-hand picks) | 231.1 (67.7-283.6) |

Per hand, 6 cm: right 3/6 picks, 1/6 placed (detector); left 1/3 picks, 0/3 placed. 10 cm: right 4/6, 0/6; left 3/3, 0/3.

**Two place criteria.** *BasketDetector* (`sim/detectors/basket.py`, the 083/087 detector, strict): from the release
step on, every step for `window_s` = 2 s the object centre must stay inside the inner box shrunk by the held radius
r (`_held_radius`: 0.03 m for the 6 cm cube, 0.05 m for the 10 cm one) in x, y and at the floor (z >= floor top + r
- 3 mm), then move slower than 0.05 m/s. *Final pose* (`place.final_obj_in_aabb` in each row, now counted as
`final_rest_in_container` in `summary.json`): the held object's xy at the last telemetry step of `place` (about 3.5 s
after release) is inside the basket's inner walls (0.30 x 0.30 m around (0.36, -0.42)). In all 5 final-pose
successes the cube is at rest on the basket floor (centre z = floor top 0.012 m + a half extent; speed <= 0.021 m/s).

Per released cube (all 6 releases were right-hand; telemetry `place/telemetry.npz`, detector replayed offline on it
and matching the recorded result in all 6):

| run | release point (object centre, m) / from the opening centre | BasketDetector | first violation | final rest (m) / from the centre |
|---|---|---|---|---|
| 6 cm L2 s1 | (0.502, -0.311, 0.839) / 180 mm | fail | at release: x > 0.48 (shrunk box) | (0.465, -0.412, 0.042) on the floor / 105 mm |
| 6 cm L2 s2 | (0.442, -0.389, 0.861) / 88 mm | **success** | - | (0.458, -0.372, 0.042) on the floor / 109 mm |
| 10 cm L0 s0 | (0.500, -0.377, 0.829) / 146 mm | fail | at release: x > 0.46 | (0.406, -0.313, 0.062) upright on the floor / 116 mm |
| 10 cm L0 s1 | (0.298, -0.363, 0.731) / 84 mm | fail | 0.52 s after release, z 0.052 < 0.059: the cube tipped onto its side | (0.401, -0.306, 0.042) lying on the floor / 121 mm |
| 10 cm L0 s2 | (0.547, -0.244, 0.925) / 257 mm | fail | at release: x > 0.46 and y > -0.32 | (0.277, -0.409, 0.062) upright on the floor / 84 mm |
| 10 cm L2 s0 | (0.252, -0.262, 0.722) / 191 mm | fail | at release: x < 0.26 and y > -0.32 | (0.019, -0.350, 0.030) on the ground, **outside** the basket / 348 mm |

So the right hand put 5 of 6 released cubes in the basket; 4 of the 5 detector failures are cubes released outside
the shrunk box (the shrunk opening is +-0.12 m at 6 cm and +-0.10 m at 10 cm per axis; the releases were 84-257 mm
from the centre) that still fell in, and the fifth (10 cm L0 s1) was released inside the box and failed only because
the detector's floor bound uses r = the largest half extent, so a 10 cm cube lying on its side (centre 0.042 m) can
never count. Only 10 cm L2 s0 is a real miss. The release is 0.72-0.93 m above the ground (0.56-0.76 m above the
0.162 m rim; `release_heights_m` starts at 0.55 m), so a cube that is released anywhere over the opening falls a long
way and lands up to 0.27 m from its release xy.

`release_from_centre_mm` (the planned, FK-predicted release point vs the opening centre): 6 cm: 93.5, 106.8, 133.3
(the last from the place search; IK failed). 10 cm: 0.1, 1.3, 106.1, 104.6. Left-hand place IK failures have none (no
reachable point over the opening). The actual release (telemetry, object position at the release step) misses the
planned point by 84-206 mm (6 cm: 206.1, 141.6; 10 cm: 146.2, 84.4, 158.2, 89.8), so the actual release lands
84-257 mm from the centre.

Failure modes from the rows:
- **pick drift** (pelvis 130-202 mm off the planned pelvis at the contact frame, palm never within 4 cm). This is 3/9
  at 6 cm and 1/9 at 10 cm. The successful picks drifted 15-44 mm (one 6 cm success: 132 mm). At 6 cm the palm
  height is capped by `max_height_frac` (0.9 x 6 cm = 5.4 cm above the table, palm z 0.914 m, vs 6.9 cm / 0.929 m for
  the 10 cm cube), so the 8.8 cm hand plate passes about 1 cm above the table top. A plausible cause of the drift is
  table contact, but it is NOT measured (the planned table penetration is 0 mm in all but one plan).
- **pick grasp_window** (6 cm L0 s0: the cube was pushed 35.5 mm before attach).
- **pick ik** (`ik_path` / `ik_waypoint` after the approach left the cube outside the band: 1 per run).
- **place ik** (`TARGET_UNREACHABLE ik_place`): every left-hand pick that reached place (4 of 4). The right-hand 6 cm
  L2 s0 also failed here (nearest reachable release 133 mm from the centre). The basket at (0.36, -0.42) is on the
  right, and the left hand cannot reach over it from the pick stance.
- **place drop** (the row label for "released, BasketDetector failed"; 5 cases): 4 cubes were released outside the
  detector's shrunk box and 1 tipped onto its side, and all 4 + 1 came to rest on the basket floor; 1 (10 cm L2 s0)
  landed on the ground outside the basket (see the table above). "drop" here does NOT mean the cube missed.

**Decision: NO-GO for 6 cm cubes as specified (pick 4/9 < 6/9).** The 6 x 6 x 10 cm footprint passes the pick gate
(7/9) on the same layouts and seeds.

Place, by where the cube comes to rest: 2/9 (6 cm) and 3/9 (10 cm) overall, 2/4 and 3/7 after a successful pick, and
5/6 of the right-hand releases. By the strict BasketDetector: 1/9 and 0/9. The place bottleneck is therefore two
things, not the carry alone:
1. **Left-hand reach**: `ik_place` failed for all 4 left-hand picks that reached place (plus 1 right-hand). The single
   basket is on the right; M0a's per-hand containers address this.
2. **The detector's release-step criterion together with the release xy error**: the detector fails a cube released
   outside the shrunk box even when it lands inside, and the actual release is 84-206 mm off the plan (84-257 mm from
   the centre). Its floor bound also fails a 10 cm cube that tips onto its side.

**Main recommendation for M5: decide the place success criterion first.** Use a final-pose container detector (the
object at rest inside the container's inner walls, on its floor, with an orientation-aware floor bound, measured a
fixed time after release) as the success metric, and keep the strict BasketDetector as a secondary "clean drop"
number. With it, today's p_cube (pick and place) is 2/9 (6 cm) and 3/9 (10 cm); with the strict detector it is 1/9
and 0/9. Reducing the release error (a lower release height, which `release_heights_m` already orders 0.55 -> 0.35 m)
is second; it matters mostly for the strict detector and for the one real miss.

Re-run (clifford, the inputs `runs/motiongen/bank_pick`, `runs/orchestrator/pick/walk_sonic_calibration.json`,
`runs/orchestrator/bank`, `runs/import_dc/Button_Press` must exist in the checkout):

```bash
scripts/remote/clifford/run_job.sh <gpu> logs/m0b_sort_probe_v1.log .envs/sonic/bin/python scripts/orchestrator/pick_run.py --task t_sort_probe --out runs/orchestrator/pick/t_sort_probe_v1 --run-timeout-s 900 --resume
scripts/remote/clifford/run_job.sh <gpu> logs/m0b_sort_probe_tall10.log .envs/sonic/bin/python scripts/orchestrator/pick_run.py --task t_sort_probe --out runs/orchestrator/pick/t_sort_probe_tall10 --run-timeout-s 900 --resume --set "scenes.objects.cube_red.size=[0.06,0.06,0.10]" "scenes.objects.cube_green.size=[0.06,0.06,0.10]" "scenes.objects.cube_blue.size=[0.06,0.06,0.10]"
```

`summary.json` of a `t_sort_probe` run has `pick_detector`, `basket_detector`, `place_given_pick`,
`final_rest_in_container` (+ `_given_pick`; added after the two runs above, whose stored `summary.json` predates it:
their final-pose counts come from `pick_place_summary` applied to their `rows.jsonl`), the failure modes,
`by_side`, `release_from_centre_mm` and `wall_s_per_episode`.

## Place fix: palm grasp, table gate, closed-loop place, container detector (`t_sort_probe`, 2026-12-09)

**Grasp = attachment abstraction** (fixed Dex3 fingers; sim weld, now only inside the palm region, then a 0.3 s snap
to a canonical in-hand pose; every row has `attach_dist_mm`, `snap_mm`, `snap_deg`; every video frame while held says
`ATTACHED: <cube> (sim weld, not a physical grasp)`). Same 9 cells and seeds as M0b (`t_sort_probe`, layouts 0-2 x
seeds 0-2), 6 x 6 x 10 cm cubes, Isaac physics + SONIC, Isaac RTX world + close-up camera videos. Defaults of
`configs/orchestrator_pick.yaml` at the run's commit (`config_snapshot.json` in each run dir):

```bash
AH_ISOLATE=bwrap scripts/remote/clifford/run_job.sh <gpu> logs/t_sort_fix_v3_L<L>.log env PYTHONPATH=src .envs/sonic/bin/python \
  scripts/orchestrator/pick_run.py --task t_sort_probe --out runs/orchestrator/pick/t_sort_fix_v3/L<L> --layouts <L> \
  --run-timeout-s 900 --resume --hard-exit --set "scenes.objects.cube_red.size=[0.06,0.06,0.10]" \
  "scenes.objects.cube_green.size=[0.06,0.06,0.10]" "scenes.objects.cube_blue.size=[0.06,0.06,0.10]"
# basket on a 0.5 m stand: add "scenes.basket_stand_m=0.5" (run t_sort_fix_stand, layouts 0 and 2)
```

| run (cells) | pick (PickDetector) | placed = at rest in the basket (ContainerRestDetector) | full (pick and place) | strict BasketDetector (087), alongside | release height (cube's lowest point above the rim) | measured release error xy (after corrections) |
|---|---|---|---|---|---|---|
| M0b `t_sort_probe_tall10` (before, 9) | 7/9 | 0/9 by the detector of the time (3/9 final pose in the basket) | 0/9 | 0/9 | 0.6 m planned (centre), not measured | not measured (cube 84-162 mm off at release, investigation) |
| `t_sort_fix_v3` (9) | **9/9** (Wilson 95% 0.70-1.00) | **6/9** (0.35-0.88) | **6/9** | 3/9 | 0.42-0.62 m (median 0.51) | 13.9-23.8 mm (median 21.6) |
| `t_sort_fix_stand` (basket on a 0.5 m stand; right-hand layouts 0 and 2, 6) | 6/6 | 6/6 | 6/6 | 2/6 | **0.002-0.071 m** (median 0.06) | 16.4-114.1 mm (median 26.0) |

Per cell (`t_sort_fix_v3`; hand from `tasks.t_sort_probe.pick_hand: container` with the cross-body rule):

| cell | hand | pick | placed | 087 | failure | attach mm | snap mm / deg | release above rim m | release err xy mm: first -> released | corrections |
|---|---|---|---|---|---|---|---|---|---|---|
| L0 s0 | right | 1 | 1 | 0 | - | 114.3 | 65.2 / 41.2 | 0.424 | 47.6 -> 20.6 | 2 |
| L0 s1 | right | 1 | 1 | 0 | - | 93.0 | 57.1 / 30.2 | 0.513 | 43.1 -> 22.7 | 1 |
| L0 s2 | right | 1 | 1 | 1 | - | 86.7 | 28.0 / 39.0 | 0.516 | 49.6 -> 13.9 | 1 |
| L1 s0 | left | 1 | 0 | - | place: ik (no left-hand pose over the right-side basket) | 85.0 | 38.8 / 18.7 | - | - | - |
| L1 s1 | left | 1 | 0 | - | place: ik | 89.6 | 38.4 / 20.4 | - | - | - |
| L1 s2 | left | 1 | 0 | - | place: ik | 86.4 | 44.7 / 21.4 | - | - | - |
| L2 s0 | right | 1 | 1 | 0 | - | 87.1 | 43.3 / 34.9 | 0.621 | 91.1 -> 19.7 | 1 |
| L2 s1 | right | 1 | 1 | 1 | - | 81.7 | 32.6 / 18.4 | 0.511 | 64.0 -> 23.7 | 1 |
| L2 s2 | right | 1 | 1 | 1 | - | 93.1 | 41.1 / 13.7 | 0.513 | 48.1 -> 23.8 | 1 |

What the numbers say:
- **Pick 9/9.** All attaches passed the v3 palm-region rule (the looser box, no gap or snap limit). `attach_dist_mm`
  is the palm point to the cube's SURFACE (what the 4 cm surface rule tests), 81.7-114.3 mm: the cube was welded up to
  7 cm away from the palm surface. The snap then moved the cube by 28-65 mm and 14-41 deg (median 41 mm). The review
  fixes below (`t_sort_fix_v4`) tighten the region and refuse snaps over 5 cm / 30 deg.
- **Place 6/9.** Every right-hand place succeeded (6/6); every left-hand place failed in planning (3/3, `ik`: no left-hand
  pose over the right-side basket, the same reach limit M0b found: release points 0.52-0.55 m right of the pelvis). The left hand was used because the green cube is
  0.19 m to the left (`cross_body_max_m`): a forced right-hand cross-body pick failed `ik_transit` in `t_sort_fix_v1` L1 s0.
- **Closed loop.** The first measured release error was 43-91 mm (SONIC tracking plus pelvis drift, as in the
  investigation); 1-2 corrections brought it to 13.9-23.8 mm in all 6 floor-basket cells (gate 30 mm). On the stand 4 of
  6 ended within 30 mm; L0 s1 ended at 45.7 mm and L2 s0 at 114.1 mm after the 2 allowed corrections (released anyway,
  both came to rest inside).
- **Release height.** The goal "release just above the rim" is NOT met with the basket on the floor: the right hand
  reaches over the opening only 0.42-0.62 m above the rim (IK residual 389 mm at 0.06 m, 19.8 mm at 0.50 m in v2 L2 s0),
  so the cube is dropped; every v3 drop still came to rest inside (container detector). Only on a 0.5 m stand is the
  release 2-71 mm above the rim.
- **Strict BasketDetector** (087, kept alongside): 3/9 and 2/6, it fails cubes that land, bounce or tip inside.
- **3-colour sort**: not run. `t_sort_probe` has one basket; there is no three-bucket pick scene yet (`sort_bins.yaml`
  is only the M0a kinematic sweep).

### Review fixes (`t_sort_fix_v4`, `t_sort_fix_stand_v2`)

Changes after review: region box `[[0.04, 0.020, -0.044], [0.17, 0.12, 0.044]]` (palm frame) plus `region_max_gap_m`
0.025 (near face at most 2.5 cm from the palm surface), snap limit 5 cm / 30 deg (`snap_limit: refuse`), cylinder snaps
keep the turn about the axis, `snap_keep_z` (no vertical snap), `align_to_faces` (hand turned onto the nearest box face,
fallback 0.5 / 0 turn), `attach_dist_mm` = palm point to surface + `attach_centre_mm`, refusal counts per row, a hand
camera that follows the palm (`hand_camera.mp4`, Isaac RTX). Same command as above with `--out
runs/orchestrator/pick/t_sort_fix_v4/L<L>` (logs `t_sort_fix_v4_L<L>.log`) and, with `scenes.basket_stand_m=0.5`,
`runs/orchestrator/pick/t_sort_fix_stand_v2` (layouts 0 and 2, log `t_sort_fix_stand_v2.log`).

Like-for-like headline (9 cells, same seeds; final pose in the basket = `final_rest_in_container`, strict = 087
BasketDetector):

| run | pick | final pose in the basket | strict 087 | right-hand place | left-hand place |
|---|---|---|---|---|---|
| M0b `t_sort_probe_tall10` (before) | 7/9 | 3/9 | 0/9 | - | - |
| `t_sort_fix_v3` | 9/9 | 6/9 | 3/9 | 6/6 | 0/3 (`ik`) |
| `t_sort_fix_v4` (review fixes) | 8/9 | 4/9 | 2/9 | 4/6 (4/5 picked) | 0/3 (`ik`) |

The left-hand place (layout 1, green cube 0.19 m left) is structurally impossible under the current hand rule: no
left-hand pose reaches over the right-side basket (`place: ik` in v3 and v4). So at most 6/9 is reachable in this scene.

| cell | hand | pick | placed | 087 | failure | attach surface / centre mm | snap mm / deg | hand yaw deg (align frac) | release above rim m | release err xy mm | corrections |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L0 s0 | right | 1 | 0 | 0 | place: bounced_out | 67.1 / 111.2 | 9.9 / 11.8 | -31.6 (1.0) | 0.644 | 257.0 | 0 |
| L0 s1 | right | 1 | 1 | 0 | - | 69.4 / 114.5 | 18.0 / 9.0 | -31.6 (1.0) | 0.508 | 4.2 | 1 |
| L0 s2 | right | 1 | 1 | 1 | - | 59.2 / 102.7 | 15.3 / 8.3 | -31.6 (1.0) | 0.501 | 21.4 | 1 |
| L1 s0 | left | 1 | 0 | - | place: ik | 72.3 / 115.3 | 10.2 / 12.0 | -24.5 (1.0) | - | - | - |
| L1 s1 | left | 1 | 0 | - | place: ik | 65.8 / 110.2 | 5.0 / 11.5 | -24.5 (1.0) | - | - | - |
| L1 s2 | left | 1 | 0 | - | place: ik | 58.4 / 103.3 | 11.6 / 9.1 | -24.5 (1.0) | - | - | - |
| L2 s0 | right | 1 | 1 | 1 | - | 73.8 / 114.0 | 21.5 / 26.8 | 10.8 (0.5) | 0.505 | 14.0 | 1 |
| L2 s1 | right | 1 | 1 | 0 | - | 68.3 / 111.2 | 18.0 / 6.4 | 21.6 (1.0) | 0.475 | 32.2 (gate not met) | 2 |
| L2 s2 | right | 0 | 0 | - | pick: grasp_window | - | - | 10.8 (0.5) | - | - | - |

What changed and what did not:
- **Snap** 5.0-21.5 mm and 6.4-26.8 deg (v3: 28-65 mm, 14-41 deg). The cube is now welded 58-74 mm from the palm
  point to its surface (v3 82-114 mm). No region, speed or snap refusals in any v4 cell.
- **Two new failures**, both from the tighter hand pose, not from the attach rule. L0 s0: the closed-loop place measured
  the palm 185 mm forward and 239 mm above plan (SONIC tracking), the correction had no IK (`ik_place`), the cube was
  released 0.644 m above the rim 257 mm off and bounced out. L2 s2: the full face turn had no IK, the half turn
  (10.8 deg) knocked the cube over before the weld (moved 159 mm, tilted 106 deg), so the grasp window closed.
- **Release height** with the basket on the floor: 0.475-0.644 m above the rim (dropped, as in v3).
- **The release gate uses simulator ground truth** for the held object's pose (privileged state, not perception).
- Wall time 465-707 s per cell (median 615 s).

Basket on a 0.5 m stand (`t_sort_fix_stand_v2`): pick 4/6, placed 4/6 (4/4 picked), strict 087 2/6
(v3 `t_sort_fix_stand`: 6/6, 6/6, 2/6). Release 0.043-0.060 m above the rim, release error 6.4-25.5 mm (all 4 within the
30 mm gate after 0-2 corrections). The two failures are layout-2 picks where the snap limit refused the weld: L2 s0
`pick: drift` (align fallback down to no turn; 18 region- and 60 snap-refused steps, never attached), L2 s2
`pick: grasp_window` (16 region- and 66 snap-refused steps). In v4 (floor basket, same layout-2 cube poses) L2 s0
attached with a 26.8 deg snap, just under the limit: the layout-2 cubes are near the 30 deg snap limit. L0 s0 attached
after 34 region-refused steps.

Videos (Isaac RTX world, close-up, palm-following hand camera and composite, `<cell>/video/{world_camera,closeup_camera,
hand_camera,composite}.mp4`): success `runs/orchestrator/pick/t_sort_fix_v4/L2/t_sort_probe_L2_s0/` (cube against the
palm in the hand camera, `ATTACHED` banner, cube at rest in the basket at 37 s), failures
`runs/orchestrator/pick/t_sort_fix_v4/L0/t_sort_probe_L0_s0/` (bounced out),
`runs/orchestrator/pick/t_sort_fix_v4/L1/t_sort_probe_L1_s0/` (`place: ik`),
`runs/orchestrator/pick/t_sort_fix_v4/L2/t_sort_probe_L2_s2/` (cube knocked over).

Runs on the way (same commit family, not counted above): `t_sort_fix_v1` (pick_hand forced to the basket side, side_palm
`pre_out_m` 0.025; stopped after 4 cells: L0 s0 the fingertips knocked the cube over during the transit (SONIC yawed the
hand ~35 deg inward), L1 s0/s1 cross-body right-hand picks failed, L2 s0 the walk prefix `53_n@67` overshot 0.91 m vs
0.755 m calibrated), `t_sort_fix_v2` (stopped after 2 cells: both places `ik` with release clearances <= 0.50 m).

Videos (Isaac RTX, `<cell>/video/{world_camera,closeup_camera,composite}.mp4`): success
`runs/orchestrator/pick/t_sort_fix_v3/L0/t_sort_probe_L0_s0/` (cube against the palm at 19.4-21.5 s, released at 35.9 s,
on its side inside the basket at 40.5 s), failure `runs/orchestrator/pick/t_sort_fix_v3/L1/t_sort_probe_L1_s0/` (left hand
holds the green cube, `place(basket) ERROR (ik)`), low release `runs/orchestrator/pick/t_sort_fix_stand/L2/t_sort_probe_L2_s0/`.

**Hand-table collision in Isaac** (`scripts/orchestrator/table_collision_probe.py`, run `table_collision_probe_v3`): an
IK reference commands the right hand's plate 6 cm below the table top (palm commanded up to 113 mm above the top, then
down). Measured: no hand vertex went more than 0.8 mm into the 4 cm table-top slab (144 steps touching it); the palm stayed
at or below 33 mm under the top and ended 173 mm from its command, while the same motion 0.22 m in front of the table
(control) ended 49 mm from its command. Verdict: **the hand and the table collide** (PhysX stops the hand at the slab's
edge and underside). That trial never brought the hand over the table top (palm x <= 0.537 m), so
`table_collision_probe_v4` adds `table_top_down`: the hand moves over the top (pre waypoint 0.15 m inside the edge,
0.10 m above), then is commanded 118.6 mm below the top. Measured: 450 steps over the top, lowest hand vertex over the
table -0.4 mm, at most 0.4 mm into the slab: **the top surface stops the hand** (verdict `verdict_top_down`). The v4
edge trial repeated the v3 numbers (0.8 mm, 173 mm vs control 49 mm). The kinematic clearance gate (`clearance.gate: true`) therefore re-plans (up to 3 times, +1 cm) or
fails with `plan_collision` before execution; in `t_sort_fix_v3` no plan needed a re-plan (`clearance_replans` 0 in 9/9).

## Physics grasp: articulated Dex3 fingers, friction-only hold (wave 6, `grasp.mode: physics`)

Setup: `t_sort_probe` 3 layouts x 3 seeds on clifford (Isaac physics + SONIC, Isaac RTX video), the cubes set to the sort
cube (`--set scenes.objects.cube_{red,green,blue}.size=[0.06,0.06,0.10]`, 0.15 kg), privileged gt poses, pick bank.
Both modes ran the same code (`09c7d5b`), measured by `scripts/orchestrator/grasp_eval_report.py`
(`runs/orchestrator/pick/real_grasp_report_v5.json`). "Held" = cube >= 0.10 m above rest for >= 2 s with no weld (physics:
fingers closed by PD, gravity on, nothing written to the cube). Penetration = deepest hand-hull vertex / cube corner inside
the table-top slab over the whole cell. Joint error = mean |q - q_ref| over the 29 body joints and all pick steps.

| v5 (place fix on) | held >= 0.10 m, 2 s | pick | place | slip max | finger contact at lift | hand / cube into table (max) | joint error (mean) | falls |
|---|---|---|---|---|---|---|---|---|
| physics | 9/9 | 9/9 | 6/9 | 2.3 mm | 32-43 N | 0.5 / **0.0** mm | 4.82 deg | 0 |
| attach | 9/9 | 9/9 | 6/9 | 0 (weld) | - | 0.1 / **20.0** mm | 4.67 deg | 0 |

Physics per cell: lift 0.26-0.33 m, held 5.2-10.8 s, slip 0.1-2.3 mm. The 3 place failures in both modes are L1
(`ik_place`, below). Attach drives the welded cube up to 20 mm into the table (kinematic writes); the physics cube never
enters it.

**Place carry fix (before / after).** Before (v3, same grids, place without the table check): physics place 4/9, attach
6/9. Physics L0 s0 / s2 lost the cube on the table corner: the place carry (joint-space min-jerk from the lift pose to the
floor basket beside the table) swept the held cube 218 / 48.5 mm into the table (FK of the recorded plan; L0 s1, placed,
was clear). The attach cube went through the table unnoticed. `place.path_table_margin_m` (0.01) now checks every carry;
`place.retreat_margin_m` (0.04) re-plans a hitting carry in two stages (pull the held object straight back behind the
table edge at carry height, then the release move; `extra.place_carry`). Offline on the failing L0 s0 state the lowest
release went from 233 mm into the table to clear. v5: the retreat carry was used in 6 of 6 physics places that reached a
release (L0, L2) and 5 of 6 attach places (L2 s1's direct carry was clear); physics place 4/9 -> 6/9.

**Rim check (containers).** In the 3-bucket sort the physics cube was knocked off by the blue bucket's rim during the
place carry: the check above only knew the table. `place.path_container_margin_m` (0.03) extends it to every container
in `extras.containers` (`place_exec.container_walls`: inner footprint grown by the scene's `wall_m`, rim = inner top;
the target's opening is allowed): a carry frame whose held box overlaps a wall footprint below rim + margin is a
`path_rim` hit (`walls_violation`). A hitting carry gets a lift-first via point (`lift_point`: straight up until the
box bottom is margin above the highest rim; after the table retreat when that applies, `place_carry.mode`
`lift` / `retreat+lift`), and the combined carry is re-checked against table and rims. None clear -> the first
IK-feasible release, disclosed as `extra.path_rim_violation_mm` (or `path_table_violation_mm`). Not yet re-measured
in sim (physics vs attach sort run pending).

**Sort (t200_sort, layout 0, seeds 0-2, same code, mode read from each run's `config_snapshot.json`):**

| episode | physics (`grasp.mode=physics`) | attach (`grasp.mode=attach`) |
|---|---|---|
| L0 s0 | 0/3: green held, place `out_of_reach` (not released), sort stopped | 2/3: green, red correct; blue pick `grasp_window` |
| L0 s1 | 1/3: red correct; green pick `ik_transit`, blue `bank_miss` | 1/3: same steps and failures |
| L0 s2 | 0/3: green held, place `out_of_reach` (not released), sort stopped | 2/3: green, blue correct; red pick `grasp_window` |

Physics loses the green place (bucket behind-left, 0.3 m stand) every time: the held cube lands on the BLUE bucket's rim
(0.5 m stand at (0.40, 0.43)) on the way (cube at z 0.68 m stops descending, finger force 44 -> 57 N), the arm fights it
(tracking error 88-188 mm in x vs 0.5-15.5 mm in attach) and the release gate refuses. The attach cube passes through the
blue bucket. The carry check covers the table only; neighbouring containers are not checked yet (open).
Before the place fix (v2) the physics sort lost cubes on the table (0/3, 0/3 sorted, cubes dropped or swapped).

**Limits found.**
- **6 cm cube**: `grasp.palm_height: support_clearance` puts the palm point 0.069 m above the table (max 0.9 x object
  height), so on the 6 cm probe cube the hand's centre plane (thumb) is 2.4 cm above the cube's centre and the thumb closes
  over its top (v2 L0 s0 / s1: fingers closed to their targets at 0.9 N, lift 1-2 mm). It cannot go lower: the middle
  finger + clearance needs 0.044 m above the table. A level side-palm Dex3 grasp needs the 10 cm sort cube.
- **L1 `ik_place` (both modes)**: L1's cube lies > 0.05 m across the body, so `pick_hand: container` falls back to the
  cube's side (left hand) while the basket is on the right (inner box y -0.57..-0.27); the left arm inside
  `ik_joint_limits_deg` reaches only the near-inner corner at the top release height (10.2 mm vs `max_err_m` 10 mm), other
  candidates miss by 34-464 mm. Layout geometry, not the grasp.
- **Approach needs the walk calibration**: a fresh worktree lacks the git-ignored `walk_sonic_calibration.json`; the
  approach then fell back to short steps SONIC does not execute and stopped 0.24 m short (`out_of_workspace` at L0 in both
  modes). Now disclosed in `extra.walk_calibration` with a warning; `ah_remote.sh` links it into new worktrees.

Videos (clifford, Isaac RTX world / close-up / hand / composite, `<cell>/video/`): picks
`runs/orchestrator/pick/real_grasp_{physics,attach}_v5/t_sort_probe_L*_s*/`; sorts
`runs/orchestrator/sort/real_grasp_{physics,attach}_v4_L0/t200_sort_L0_s*/` (in the `wave6_real-grasp-test` checkout);
6 cm misses `runs/orchestrator/pick/real_grasp_physics_v2/t_sort_probe_L0_s{0,1}/`; sort before the fix
`runs/orchestrator/sort/real_grasp_physics_v2_L0/` (in `wave6_real-grasp`).
