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
| `metrics.py` | pure per-run numbers: palm-to-grasp-point distance at the grasp / at the window opening, Wilson text |
| `runtime.py` | `IsaacPickRuntime`: SONIC + props + attach driver + Pick/Basket detectors, sticky grasp window, telemetry |
| `fakes.py` | `KinematicPickRuntime` (CPU stand-in, same interface) |
| `execute.py` | API-2 pick / place, diagnostics, failure classification, run directories |
| `instruction.py` | API-3 perceivers, agent registry (place executable), `make_pick_instruction_runtime` |

Scripts: `scripts/orchestrator/pick_run.py` (seeded grids, rows.jsonl + summary.json with Wilson CIs; `--set` overrides
recreate earlier settings), `pick_report.py` (markdown tables), `pick_compare.py` (old-vs-new table, grasp-point errors
recomputed from telemetry), `pick_ground_workspace.py` (062: lowest palm reachable from the generated / executed crouch),
`pick_render_clip.py` (MuJoCo EGL clip from telemetry).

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

## Tests / runs

```bash
CUDA_VISIBLE_DEVICES= .envs/sonic/bin/python -m pytest -q -o addopts="" tests/unit/test_orchestrator_pick.py tests/unit/test_orchestrator_pick_closed_loop.py --doctest-modules src/agentic_humanoids/orchestrator/pick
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

| run (9 episodes each) | PickDetector | BasketDetector | place after a successful pick | pick failures | place failures after a pick | wall s / episode, median (min-max) |
|---|---|---|---|---|---|---|
| `t_sort_probe_v1`: 6 cm cubes (as specified) | **4/9** (Wilson 95% 0.19-0.73) | **1/9** (0.02-0.44) | 1/4 | drift 3, grasp_window 1, ik 1 | ik 2 (1 left hand, 1 right hand with the nearest reachable release 133 mm from the centre), drop 1 | 238.9 (71.8-315.9) |
| `t_sort_probe_tall10`: same layouts, 6 x 6 x 10 cm (`box_blue` footprint, `--set scenes.objects.cube_*.size=[0.06,0.06,0.10]`) | **7/9** (0.45-0.94) | **0/9** (0.00-0.30) | 0/7 | drift 1, ik 1 | drop 4, ik 3 (all 3 left-hand picks) | 231.1 (67.7-283.6) |

Per hand, 6 cm: right 3/6 picks, 1/6 placed; left 1/3 picks, 0/3 placed. 10 cm: right 4/6, 0/6; left 3/3, 0/3.

`release_from_centre_mm` (the planned, FK-predicted release point vs the opening centre): 6 cm: 93.5, 106.8, 133.3
(the last from the place search; IK failed). 10 cm: 0.1, 1.3, 106.1, 104.6. Left-hand place IK failures have none (no
reachable point over the opening). **The actual release
(telemetry, object position at the release step) misses the planned point by 84-206 mm** (6 cm: 206.1, 141.6;
10 cm: 146.2, 84.4, 158.2, 89.8), so the actual release lands 84-257 mm from the centre. Only one cube was released
inside the BasketDetector's shrunk opening and stayed (6 cm L2 s2: actual 88 mm from the centre). In 6 cm L2 s1 and
10 cm L0 s1 the cube ended on the basket floor (tipped 90 deg). The detector still failed them: the release point
was outside the shrunk opening (strict detector, it counts from the release step).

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
- **place drop**: the right hand released, but the cube was outside the shrunk opening at release or tumbled off the
  rim (see above).

**Decision: NO-GO for 6 cm cubes as specified (pick 4/9 < 6/9).** The 6 x 6 x 10 cm footprint passes the pick gate
(7/9) on the same layouts and seeds. Placing into the single right-hand basket fails for both sizes (1/9, 0/9): the
causes are left-hand reach (M0a) and an 84-206 mm execution error of the place carry. p_cube (pick and place) is
1/9 today. p_cube^3 is therefore not a useful ceiling until place is fixed (M5 / M0a).

Re-run (clifford, the inputs `runs/motiongen/bank_pick`, `runs/orchestrator/pick/walk_sonic_calibration.json`,
`runs/orchestrator/bank`, `runs/import_dc/Button_Press` must exist in the checkout):

```bash
scripts/remote/clifford/run_job.sh <gpu> logs/m0b_sort_probe_v1.log .envs/sonic/bin/python scripts/orchestrator/pick_run.py --task t_sort_probe --out runs/orchestrator/pick/t_sort_probe_v1 --run-timeout-s 900 --resume
scripts/remote/clifford/run_job.sh <gpu> logs/m0b_sort_probe_tall10.log .envs/sonic/bin/python scripts/orchestrator/pick_run.py --task t_sort_probe --out runs/orchestrator/pick/t_sort_probe_tall10 --run-timeout-s 900 --resume --set "scenes.objects.cube_red.size=[0.06,0.06,0.10]" "scenes.objects.cube_green.size=[0.06,0.06,0.10]" "scenes.objects.cube_blue.size=[0.06,0.06,0.10]"
```

`summary.json` of a `t_sort_probe` run has `pick_detector`, `basket_detector`, `place_given_pick`, the failure modes,
`by_side`, `release_from_centre_mm` and `wall_s_per_episode`.
