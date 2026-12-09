# orchestrator.pick — picking and placing through SONIC (issues 061, 062, 082, 083)

**GRASP = ATTACHMENT ABSTRACTION.** SONIC's G1 asset has fixed Dex3 fingers. The simulator (sim 141) welds the object to
the palm point (`*_wrist_yaw_link` + `palm_offset_m`, DreamControl's `rubber_hand`) once that point is within 4 cm of the
object's surface with a relative speed < 0.25 m/s while the motion's grasp window is open. Fingers never close. Every
result says so (`provenance.extra.grasp_mode`).

Env: sonic (py3.11). The simulator part needs one GPU (headless); planning, fakes and tests are CPU.

## How it works

`execute_pick_skill(SkillRequest, runtime) -> ExecutionResult` (API-2; also reached through
`orchestrator.execute_skill.execute_skill`, which dispatches `PICK_SKILLS` here). Never raises.

| skill | profile | pipeline |
|---|---|---|
| `pick_side_table` (061, 082) | `table` | walk-bank approach until the object is in the stand pick band -> generation hold -> measure the simulator pelvis -> `side_back` grasp plan -> API-1 pick clip (step-1 generation, pick bank by default) -> generated reach kept until the hand would enter the table keep-out box, IK transit over the table edge, settle (pick servo), descent, stroke, dwell (window opens at contact), IK lift, hold -> SONIC + PickDetector |
| `pick_ground` (062) | `ground` | API-1 ground clip (walks + crouches) re-anchored on the robot -> `side_back_down` plan (fingers down beside the ball on a low stand) -> settle (servo), vertical stroke, dwell -> the clip's own stand-up carries the ball -> PickDetector |
| `place` (083) | `place` | needs a held object; IK carry so the held object hangs `release_height_m` over the container centre, release (window closes), BasketDetector. Engineering, not generated. |

Why `side_back` (measured on the hand mesh): the fixed thumb sticks 11 cm out of the palm, so a palm-facing approach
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
| `scenes.py` | seeded layouts: table (objects in the side-grasp strip), ground stand, ball + basket; spawn perturbation per seed |
| `grasp.py` | palm offset, `side_back` / `side_back_down` waypoints, hand-pose IK (position + fingers + palm normal + posture), kinematic clearance report |
| `reference.py` | executed reference from a generated clip (cut + transit / blend, block IK, clip retract), `resolve_block` (servo), `place_reference` |
| `servo.py` | `PickServo` on_step callback (settle hold only, `servo.mode: settle`); `remaining_pick` (window-aware hot-swap) |
| `grasp_servo.py` | `GraspServo` (closed-loop grasp, `servo.mode: grasp`), `replan_tail`, `make_pick_servo` |
| `stance.py` | approach correction (`approach.mode: corrective`): `stance_check`, `corrective_step`, `reverse_walk`, `approach_corrective` |
| `place_search.py` | 083 release-point search over the container opening (`place.fallback: closest_reachable`) |
| `sort_reach.py` | M0a sort reach map, pure part: `configs/sim/scenes/sort_bins.yaml` model, bucket AABB, robot / table keep-outs (robot box moved by a stance error), stance perturbations (`box_perturbations`, `to_perturbed_rb`, `perturbation_counts`), sweep cells, `sites_of` / `robust_of` / `candidates_robust`, `select_layouts` |
| `sort_reach_ik.py` | M0a sort reach map, kinematic part: held-cube pose after a standing side pick (`held_state`), one bucket cell through `closest_reachable_release` from the nominal or a perturbed stance (`evaluate_cell(..., delta=(dx, dy, dyaw_deg))`) |
| `metrics.py` | pure per-run numbers: palm-to-grasp-point distance at the grasp / at the window opening, Wilson text |
| `runtime.py` | `IsaacPickRuntime`: SONIC + props + attach driver + Pick/Basket detectors, sticky grasp window, telemetry |
| `fakes.py` | `KinematicPickRuntime` (CPU stand-in, same interface) |
| `execute.py` | API-2 pick / place, diagnostics, failure classification, run directories |
| `instruction.py` | API-3 perceivers, agent registry (place executable), `make_pick_instruction_runtime` |

Scripts: `scripts/orchestrator/pick_run.py` (seeded grids, rows.jsonl + summary.json with Wilson CIs; `--set` overrides
recreate earlier settings), `pick_report.py` (markdown tables), `pick_compare.py` (old-vs-new table, grasp-point errors
recomputed from telemetry), `pick_ground_workspace.py` (062: lowest palm reachable from the generated / executed crouch),
`pick_render_clip.py` (MuJoCo EGL clip from telemetry), `sort_reach_map.py` (M0a bucket reach map, below).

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

## Tests / runs

```bash
CUDA_VISIBLE_DEVICES= .envs/sonic/bin/python -m pytest -q -o addopts="" tests/unit/test_orchestrator_pick.py tests/unit/test_orchestrator_pick_closed_loop.py --doctest-modules src/agentic_humanoids/orchestrator/pick
scripts/remote/clifford/run_job.sh 2 logs/pick_t061_v1.log .envs/sonic/bin/python scripts/orchestrator/pick_run.py --task t061 --out runs/orchestrator/pick/t061_v1
```

Re-run: `scripts/orchestrator/pick_run.py` as above (tasks t061/t062 and t082/t083, its docstring lists each command);
`scripts/orchestrator/pick_report.py runs/orchestrator/pick/<run>` prints the numbers.
