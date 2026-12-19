# sim: task scenes, attachment grasp, success detectors, ground truth, SONIC scene runner

Issues: 055 (scene injection), 064 (button wall) + button tiers, 085 (button detector), 060.1 (first open-loop sim),
141 (attachment grasp), 065 (tabletop), 066 (ball-and-basket, ball on a table first), 067.1 (kick), 067.2 (sit),
086 (pick detector), 087 (basket detector), 160 (punch scene + detector), 161 (squat detector); ground truth for perception's `gt`/`oracle` backends (ADR-14, 154).
Env: **sonic** (`.envs/sonic`, Isaac Lab 2.3.2) for everything that touches Isaac (`scene_builder`, `scene_handle`,
`grasp_isaac`, `sonic_runner`, `scene_runner`) and for `kinematics.py` (MuJoCo FK); `motion_prep.py` runs in
**trajgen**; everything else is pure numpy/pydantic and runs anywhere. Nothing under `submodules/` is edited.
Paths: the repo root is `$AH_ROOT` or derived from `__file__` (`paths.py`); no host-specific paths.

## How it works
1. **Scenes are specs.** `scenes/` builds a `SceneSpec` (objects with id, class, colour, primitive shape or compound
   parts, pose, physics, `instance_id`) from `configs/sim/scenes/<name>.yaml` + a seed. Tabletop/ball-basket sample object
   xy with seeded non-overlap rejection; kick/sit place the ball/chair from forward kinematics of a reference motion.
2. **Injection.** `scene_builder.install_scene_patch(button_cfg | None, props)` wraps SONIC's `MySceneCfg.__init__` after
   the app starts and appends `scene["button_scene"]` (wall + spring cap articulation) and/or `scene["prop_<name>"]` rigid
   props. The same prop set exists in every env; `scene_handle.PropSceneHandle.apply_layouts(specs)` writes each env's own
   layout before the first policy step.
3. **Runs.** `sonic_runner` executes SONIC's own `eval_agent_trl.py` unmodified (robot tracks a motion PKL) with our
   hooks: mode `clips` (open-loop button presses), `probe` (button verification, per-env spring), `scene` (`scene_runner`:
   task scenes + scripted kinematic probe + attachment grasp + telemetry + ground truth).
4. **Attachment grasp** (ADR-08; Dex3 fingers are fixed joints): `grasp.AttachGrasp` attaches the object nearest the palm
   point when the grasp window is open, the palm is within 4 cm of its surface and the relative speed is < 0.25 m/s, and
   detaches when the window closes. `grasp.attach_rule: region` (place-fix) attaches only when the object centre is
   inside a palm-frame box between the thumb and the finger plate (`region_palm_m`, mirrored for the left hand);
   `snap: true` then blends the object over `snap_blend_s` (smoothstep) to a canonical in-hand pose (axis-aligned with
   the palm, `snap_pocket_x_m` along the fingers, its face `snap_gap_m` off the palm surface). Each event records
   `rule`, `obj_in_palm_m`, `snap_m`, `snap_deg`, `snap_over_limit`. The region is bounded by the measured hand
   (`configs/sim/hand_collision_vertices.npz`, palm frame): x 0.04-0.17 m (past the thumb post, to the end of the finger
   plate), y from the palm surface (+0.020 m) with the object's palm-side face at most `region_max_gap_m` (2.5 cm) off
   it, |z| <= 0.044 m (the 8.8 cm plate). `max_snap_m` / `max_snap_deg` (0.05 m / 30 deg) bound the snap:
   `snap_limit: refuse` does not attach above them (the hand keeps moving and may attach later in the window), `flag`
   attaches and sets `snap_over_limit`. `snap_keep_z: true` keeps the attach-time position across the plate (no move
   across it). Steps on which an attach was refused are counted by reason in `AttachGrasp.refusals` (`region`: the
   object overlaps the region box but its centre is outside it; `speed`; `snap`). `GraspEvent.distance_m` is the palm
   point to the object's SURFACE (not its centre). `grasp_isaac.IsaacAttachDriver` turns gravity off for the attached object, writes its
   pose (`palm @ rel`) every control step and (robot hands) applies its weight to the hand body. Events carry
   `grasp_mode="attach"`; every result using it must say "attachment grasp".
4b. **Physics finger grasp** (wave 6; `configs/sim/grasp.yaml` `grasp_mode: physics`; the attachment above stays the
   selectable, disclosed fallback `grasp_mode: attach`). `dex3_hand.py` builds a variant of SONIC's own G1 URDF in which
   ONLY the 14 Dex3 finger joints are revolute (`build_dex3_urdf`, written to the git-ignored `assets/g1_dex3/<hash>/`;
   body masses, inertias and collision shapes unchanged; SONIC's `g1_29dof_with_hand.urdf` was not used because its body
   differs from the trained asset: torso 8.562 vs 6.78 kg, other foot / body collisions). `install_dex3_patch` (an app
   hook; tracking `hand_model: dex3`) wraps SONIC's `override_settings`: the robot spawns that URDF with a
   `dex3_fingers` implicit PD actuator (`configs/sim/dex3_hand.yaml`: stiffness 3 N m/rad, damping 0.1, effort limits
   2.45 / 1.4 N m from the URDF), the action term and every joint observation term are restricted to the 29 body joints
   by name (SONIC's policy input/output unchanged), `commands.motion.motion_lib_num_dof = 29` (SONIC's own motion-lib /
   robot DOF-mismatch path), and the self-collision pair palm-thumb_1 is filtered (the palm hull overlaps thumb_1 by
   7 mm at the open pose and jammed the thumb). `FingerDriver` ramps the finger PD targets between the `open` pose (= the
   fixed asset's pose) and the `close` pose; `finger_grasp.FingerGrasp` closes the grasping hand when the grasp window
   opens and opens it when the window closes; `grasp_isaac.IsaacFingerGraspDriver` runs it on the live hand. The object
   is never written, gravity stays on, no weight force: it is held only by finger contact + friction. "held" (detectors,
   `attached()`) = fingers closed, finger-link contact force >= `physics_contact_min_n` and the object centre in
   `physics_region_palm_m`. Events: `close`, `held`, `lost`, `open` with `grasp_mode="physics"`.
   `penetration.py` measures recorded hand-hull / cube-corner depth inside the table slab.
5. **Detectors** (pure, `update`/`result`, thresholds echoed): button (`detector.py`), pick / basket / kick / seated
   (`detectors/`). **Button = contact rule (085 amended, default `detector.require_contact: true`):** pressed iff the cap
   travel is >= the threshold for >= 3 consecutive 50 Hz steps AND on those steps a hand body pushes the cap with
   >= `contact_force_min_n` (0.5 N) AND no non-hand body pushes it with >= `non_hand_force_max_n` (0.5 N). The contact
   comes from a PhysX contact sensor on the cap link (`cap_contact.py`, `scene["button_cap_contact"]`): net force from any
   body + a force matrix filtered to `left/right_wrist_yaw_link` (each carries its merged Dex3 palm + fingers); every
   contact point is attributed to the Dex3 link whose collision hull (`dex3_hulls.py`, 64-vertex hulls like PhysX) is
   nearest, which gives `activating_link` (e.g. `right_hand_index_1_link`). The detector reads the live
   `ButtonSceneHandle`'s sensor itself when the caller passes no `SimState.contact` (that is how the orchestrator runtime
   gets it). The legacy proximity rule (nearest body is a hand within 15 cm) is kept (`require_contact: false`) and its
   verdict is always reported (`success_legacy`). Without any contact data (kinematic fakes, CPU replays) the result
   falls back to the legacy verdict, flagged `rule: proximity_fallback_no_contact_data` (`missing_contact: fail` turns
   that off); a live scene without the sensor never falls back. Recorded runs without sensor data are checked
   geometrically by `contact_offline.verify_press_offline` (Dex3 hulls at the recorded wrist pose must reach the moved
   cap face inside the footprint for 3 consecutive steps; non-hand bodies via MuJoCo FK). `scene_analysis.py` replays them over recorded telemetry. The kick is measured in the horizontal
   plane along the horizontal part of the scene's kick direction (a nudged floating ball that falls is not a kick); the
   seated test checks the pelvis against the seat rectangle in the seat's own frame and a height limit derived from the
   reference Sit motion (reference pelvis origin above the seat + 3 cm).
6. **Ground truth** (`ground_truth.py`): `SceneGroundTruth` (`sim_gt/1` JSON) = per object id, class, colour,
   `instance_id` (scene-spec index 1..N, not an Isaac segmentation id), rigid-body prim paths (props
   `/World/envs/env_<e>/Prop_<name>`, button `/World/envs/env_<e>/ButtonScene/button_cap`), pose / centroid / AABB in world
   (env-local) and `robot_base`, plus pelvis pose and extras; `.to_scene_graph()` = the exact `SceneGraph` a perfect
   perception backend returns; `.object_for_prim(path)` labels a segmentation prim path (prefix match).

### Inspire RH56DFTP hands (tracking `hand_model: inspire`; not yet validated on GPU)

`inspire_hand.py` (pure) + `inspire_isaac.py` (sonic env) + `inspire_sim_hand.py`, config `configs/sim/inspire_hand.yaml`.
The asset is SONIC's `main.urdf` with the merged Dex3 hand below each `*_wrist_yaw_link` replaced by the Inspire subtree of
Unitree's `g1_29dof_rev_1_0_with_inspire_hand_FTP.urdf` (`graft_inspire`, `build_inspire_urdf`; fetch the URDF + 60 meshes
once with `scripts/setup/fetch_inspire_hand.sh`, pinned commit, sha256 checked against
`configs/real/inspire_hand_model.yaml`). The 29-DoF body is untouched; SONIC commands only the 29 body joints (same patch
points as `dex3_hand.py`). Per hand 6 actuated joints in register order (pinky, ring, middle, index, thumb_bend, thumb_rot ->
`little_1, ring_1, middle_1, index_1, thumb_2, thumb_1`) and 6 mimic joints, `<mimic>` stripped and PD-driven to
`multiplier x parent target`. Registers: `q = upper - r/1000 (upper - lower)` (1000 open; thumb_rot 0 = opposed).
`InspireFingerDriver` has the Dex3 `FingerDriver` API (physics grasp drives it unchanged) and is the plant of
`SimInspireHand`, which answers `read(field)`/`write(field, v)` (as `scripts/real/robot/inspire_hand.py` `Hand`) and
`read(addr, n)`/`write(addr, v)` (as `real.gripper.InspireHand`'s transport), so the real grasp library and contact stop run
on it; force registers = contact force on the finger links x `force_register_per_n` (assumed gram-force).
Hand mass in this sim vs SONIC's asset: SONIC's G1 carries the merged **Dex3** hand (0.697 kg at x 0.108 m), not the
0.17 kg rubber hand of the MuJoCo model, so the Inspire hand (0.878 kg at x 0.138-0.145 m) adds only 0.18 kg per wrist here
(+0.71 kg is vs the rubber hand of the real-robot model, `real.hand_weight`). Sanity run:
`scripts/sim/dex3_hand_probe.py --hand-model inspire` vs `--hand-model fixed`.
`inspire_mujoco.py`: the same grafted URDF as a MuJoCo model (`inspire_robot_spec()`: URDF importer with visual meshes
kept + a free joint on the pelvis; nq 60) for drawing and FK (the UI's 3D view, `ui.sim3d.RobotModel(hand_model="inspire")`).
MuJoCo numbers joints depth-first, so the finger joints sit between the arms' joints: address joints by name
(`joint_qpos_index`).

## Public interface (sample I/O in each docstring)
| call | what |
|---|---|
| `build_scene(name, seed=0, config_path=None, **kw) -> SceneSpec`; `SCENES` | `tabletop`, `ball_basket`, `kick` (`center`, `direction`), `sit` (`placement`), `punch` (`face_center`, `direction`) |
| `place_pad_from_wrist(wrist_path, direction=None, contact_offset_m=0.02) -> (face, dir)` | punch pad from the reference wrist path; `build_punch(...)` puts the detector's pad dict in `extras["pad"]` |
| `kick_placement_from_motion(load_canonical_npz(p))`, `sit_placement_from_motion(...)` | ball / chair from reference FK |
| `compute_ground_truth(spec, poses_w, pelvis_w) -> SceneGroundTruth`; `.to_scene_graph()`, `.save_json()`, `.instance_map()`, `.object_for_prim(path)` | GT (pure) |
| `PropSceneHandle(scene, props, robot).ground_truth(env, spec)` | live GT inside Isaac |
| `button_scene_spec(face_center, yaw, r, protrusion)` | button as a GT object (normal toward the robot, cap-link prim path) |
| `tier_config("main"\|"stress", **overrides)`, `sweep_cells(tier)`, `press_command()` | button tiers + sweep grid |
| `ButtonSceneHandle(scene).set_spring(env_ids, k, c)`; `.button_contact_force()` (estimate k*x + c*v), `.button_joint_force_physx()` (PhysX) | per-env spring at run time, cap force |
| `AttachGrasp(cfg, objects, side="right").update(step, active, palm_pose, palm_vel, obj_poses, obj_vels) -> [GraspEvent]`; `in_region(obj_in_palm, side, region, half_y=None, palm_surface_m=0.02, max_gap_m=None)`, `canonical_rel(shape, size, rel0, side, cfg)`, `snap_size(rel0, rel1)`, `blend_pose(a, b, w)` | grasp state machine (surface or palm-region rule, optional snap) |
| `ContainerRestDetector(inner_aabb, half_extents, cfg=None, dt_s=0.02).update(ContainerState(step, pos, quat, vel, attached))`; `.result()` -> `success, reason (inside / bounced_out / rim_resting / still_moving / not_released / pending), release_time_s, settle_time_s, inside_at_release, ever_inside, final` | container place detector (place-fix): object at rest inside the inner volume, shape- and orientation-aware (`detectors/container.py`, `configs/sim/detectors.yaml` `container`) |
| `SortDetector(containers, objects, cfg=None, container_cfg=None, dt_s=0.02).update(step, poses, vels, held)`; `.result()` -> `success, n_correct, n_objects, counts, per_object {status, container, moved_m}, thresholds` | colour sort (plan M5): status per object `correct / swapped / on_rim / dropped / held / moving / not_placed` (`detectors/sort.py`, `configs/sim/detectors.yaml` `sort`) |
| `PickDetector`, `BasketDetector`, `KickDetector(direction)`, `SeatedDetector(seat_box)` / `SeatedDetector.from_spec(spec)`, `ButtonDetector` | detectors |
| `SquatDetector(cfg=None, dt_s=0.02, standing_z=None).update(step, pelvis_pos)`; `PunchDetector(pad, cfg=None, dt_s=0.02).update(step, hand_pos, hand_vel, pad_pos=None)` | squat (161) and punch (160) detectors, thresholds in `configs/sim/detectors.yaml` `squat` / `punch` (proposals) |
| `check_probe_run(tel, settle=500, cfg=None)` | button probe-run verdicts (gravity / press / return time) |
| `plan_env(scene, env_rc)`, `run_props(plans, scene)` | per-env plan of a scene smoke run (`scene_plan.py`) |
| `build_button_urdf(cfg)`, `write_button_urdf(cfg, out_dir)` | button-wall URDF (`button_urdf.py`) |
| `load_hand_vertices(side)`, `build_hand_vertices(side)` | merged-hand collision vertices (`hand_geometry.py`) |
| `Dex3HandConfig.from_yaml()`, `build_dex3_urdf()`, `unfix_finger_joints(text)`, `hand_pose(cfg, side, closure)`, `install_dex3_patch()`, `patch_env_cfg(env_cfg, cfg, urdf)`, `FingerDriver(robot, cfg).set(side, closure)` / `.step()` / `.q(side)` | articulated Dex3 hands (`dex3_hand.py`) |
| `InspireHandConfig.from_yaml()`, `registers_to_radians` / `radians_to_registers`, `full_targets`, `graft_inspire`, `build_inspire_urdf()`, `inspire_frames()`; `install_inspire_patch()`, `InspireFingerDriver`; `SimInspireHand(plant, side, cfg)` | Inspire hands (`inspire_hand.py`, `inspire_isaac.py`, `inspire_sim_hand.py`) |
| `FingerGrasp(cfg, objects, side).update(step, active, palm_pose, obj_poses, finger_contact_n) -> (events, command)`; `IsaacFingerGraspDriver(handle, objects, cfg, fingers, contact_sensor, side).step(step, active, palm_pose)` | physics finger grasp (`finger_grasp.py`, `grasp_isaac.py`) |
| `SceneConfig` (box ~2 m away outside the head camera's view, `box_*` size / mass / friction / condim / priority, `table*`, `cone` / `impratio`: default elliptic / 10, the user's choice 2026-12-18 from the contact-settings table in `scripts/real/sim/README.md`), `build_scene_spec(sonic_root, cfg)`, `build_scene(...)`, `add_hand_physics`, `add_box`, `add_table`, `box_rest_z` | the sim robot's MuJoCo scene (`sim_robot_scene.py`; CLI `--table`, `--cone`, `--impratio`) |
| `measure_hand_geometry()`, `write_geometry_yaml(g)`, `build_rig_spec(scene, side, ...)`, `run_trial(scene, plan, cfg, video=)`, `RigConfig.from_yaml()` | grasp physics TEST RIG (`grasp_rig.py`, `configs/sim/grasp_rig.yaml`): measured Inspire opening -> `configs/sim/inspire_grasp_geometry.yaml`; a GraspPlan executed with the sim robot's hand / box / register path |
| `slab_depth(points, lo, hi)`, `box_corners(c, q, size)`, `table_slab(...)`, `hand_hulls(body_names)`, `hand_penetration(...)` | measured interpenetration (`penetration.py`) |
| `ButtonDetector(cfg, env_id=0).update(SimState(..., contact=CapContact or None))`; `.result()` adds `rule, contact_data, success_contact, success_legacy, activating_link, peak_hand_force_n, peak_total_force_n, peak_non_hand_push_n, hand_contact_steps, uncontacted_travel_steps`; `.contact_trace()` | contact-verified button rule |
| `ButtonSceneHandle(scene).cap_contact(env_id) -> CapContact`, `.cap_contact_arrays(env_ids)`, `.has_contact_sensor` | live cap contact (PhysX) |
| `CapContact(hand_push_n, total_push_n, total_force_n, non_hand_push_n, non_hand_force_n, hand_body_push_n, link_force_n)`, `contact_from_forces`, `attribute_links`, `contact_arrays` | contact record (pure) |
| `verify_press_offline(tel, cfg=None, radius_m=None, check_non_hand=True, non_hand=None) -> {contact_verified_offline, activating_link, depth_mm, travel_mm, gap_mm, max_gap_mm, reason, ...}` | geometric verifier for recorded runs |
| `load_link_hulls()`, `nearest_link(pts_wrist, side)`, `HAND_LINKS` | Dex3 per-link hulls (wrist frame) |
| `analyze_env(dir)`, `analyze_probe_env(dir, thr, settle)`, `analyze_run(tel, target, det_cfg=None)` | offline analysis |
| `SmokeConfig.from_yaml()` (`.scripted`, `.acceptance`) | smoke-run probe/proxy numbers and verdict thresholds |

```python
>>> from agentic_humanoids.sim.scenes import build_scene
>>> from agentic_humanoids.sim.ground_truth import compute_ground_truth
>>> from agentic_humanoids.frames import Pose
>>> s = build_scene("tabletop", seed=0)
>>> gt = compute_ground_truth(s, {}, Pose([0, 0, 0.79]))
>>> gt.get("box_blue").instance_id, [round(v, 3) for v in gt.get("box_blue").centroid_rb]
(3, [0.682, -0.346, 0.911])
>>> gt.to_scene_graph(exclude_classes=("table",)).ids()
['mug_red', 'box_blue', 'ball_green']
```

## Grasp rig (`grasp_rig.py`): physics proof of the box grasp

A TEST RIG, NOT THE ROBOT: the sim robot's own Inspire hand (meshes, finger actuators, gains, force clamp, friction:
`sim_robot_scene.add_hand_physics`) on a free wrist welded (soft equality) to a mocap target, the sim robot's box and
floor, gravity on, no weld on the box. Fingers are driven through `SimInspireHand` over `sim_robot.py`'s
`MujocoInspirePlant` (same `force_act` the loop's C3-C5 gates read). A trial: pre-shape in the air, approach
`standoff_m` along the hand's x, close, lift the wrist 0.15 m, hold 3 s. The close is the loop's own path
(`close_mode: driver_squeeze`): the unchanged `real.gripper.InspireHand` driver (jaw close, contact stop at
`contact_force` 150) on the rig's clock, then the plan's `force_set_registers` and `grasp_plan.squeeze_targets`
(contact angle - `squeeze_registers`). `SimInspireHand` now models the RH56 force stop: a closing finger whose
`force_act` reached `force_set` stops at its angle then (latched) and backs off above it; opening clears it.

```
MUJOCO_GL=egl python -m agentic_humanoids.sim.grasp_rig geometry            # measure the hand -> configs/sim/inspire_grasp_geometry.yaml
MUJOCO_GL=egl python -m agentic_humanoids.sim.grasp_rig squeeze --cone elliptic --impratio 10 --out sq.jsonl   # closure -> grip
MUJOCO_GL=egl python -m agentic_humanoids.sim.grasp_rig sweep --approach side [--cone elliptic --impratio 10] --workers 6 --out sw.jsonl
MUJOCO_GL=egl python -m agentic_humanoids.sim.grasp_rig montage --out grasp_rig.mp4    # cases: grasp_rig.yaml montage
```

Measured 2026-12-18 on the Legion (driver + squeeze close, side pinch, box yaw 15 deg; the planner gets NO mass, as in
the loop, and plans for `assumed_mass_kg` 0.3 -> needs 5.89 N -> FORCE_SET 601; held = rise >= 0.135 m and slip
< 1 cm relative to the wrist in the 3 s hold; grip = min over the hold of min(thumb, sum of the fingers)):

* **squeeze closure -> grip** (5.5 cm, 0.15 kg, FORCE_SET 1000, min over mu 0.3 / 0.45 / 0.6 / 0.8 and both solvers):
  0.06 -> 0 N (a mu 0.3 box fell out; pyramidal slid 1.2-2.2 cm at mu 0.45-0.8), 0.12 -> 4.99 N, 0.18 -> 8.45 N,
  0.24 -> 9.54 N, 0.30 -> 12.98 N. The driver's contact stop alone leaves the thumb at 0-0.84 N (32 of 32 trials), so
  the squeeze is needed. `squeeze_closure` 0.18 (8.45 N >= 5.89 N needed) is the plan's; FORCE_SET 601 caps it: thumb
  min over the hold 5.28-5.89 N at 5.0-6.0 cm (max 7.3 N);
* **contact solver** (the 32 planned grasps 4.5-6.0 cm x mu 0.3-0.8 x 0.15 / 0.3 kg): `cone=elliptic, impratio=10`
  held **29 of 32** (all 24 at 5.0-6.0 cm, slip <= 4.1 mm; 5.5 cm: slip 0.3-1.6 mm, rise 0.143-0.146 m); the 3 misses are
  4.5 cm / 0.3 kg at mu 0.45-0.8 (rise 0.1339-0.1342 m, 1 mm under the criterion; grip 9-12 N). SONIC's stock options
  (pyramidal, impratio 1) held **3 of 32**: at the same 5.9 N squeeze the box creeps 4-20 mm (0.15 kg) or drops (0.3 kg
  at 5.0-6.0 cm, mu 0.3-0.6: slid 12-15 cm) although friction capacity 2 x mu x 5.9 N is 1.2-3.2 x the weight. With
  FORCE_SET at 1000 and squeeze 0.18-0.24, pyramidal holds the 0.15 kg box with 3-7 mm creep. Elliptic / 10 is
  MuJoCo's recommended setting for grasping; it is a whole-scene option (`SceneConfig.cone` / `impratio`, scene CLI
  `--cone elliptic --impratio 10`), default still SONIC's until the standing check of the sim robot with it passes;
* **planner refusals, run anyway** (forced side pinch): 4.0 cm (`min_width_m`): elliptic held 8 of 8 but pushed the box
  0.8-1.9 cm while closing; pyramidal 1 of 8 (with the plan's registers written directly, 7 of 8 were pushed and not
  pinched) - kept as a refusal. 6.5 / 7.0 cm (open hand passes < 2 mm from the box): elliptic held 7 / 5 of 8,
  pyramidal 0 of 16. 9.0 cm: wider than the measured opening, not run;
* **top grasp** of a floor box (fingers down): the hand reaches 0.093 m below its pinch centre, so the pinch cannot get
  below 0.101 m - above a 5.5 cm box (refused; forced, the fingers stop on the box top, rise -1 mm);
* worst box-hand penetration 2.4 mm, hand-floor 0 mm; box pushed 2.7-8.6 mm while the fingers close (elliptic, planned);
* earlier finding: a mocap-parented hand has zero velocity (teleported) and the fingers slid up the box with no friction
  force -> the rig wrist is a welded free body.

Video `grasp_rig.py montage` (`sim_shots/grasp_rig.mp4`): the planned grasp of the demo box with elliptic / 10, the same
with SONIC's stock solver, the refused top grasp, a 0.3 kg box with the stock solver and with elliptic / 10.

## Scene YAML (`configs/sim/scenes/tabletop.yaml`, excerpt)
```yaml
table: {center_xy: [0.85, 0.0], top_size: [0.60, 1.00], height_m: 0.86}
objects:
  - {object_id: box_blue, class_name: box, color_name: blue, shape: box, size: [0.06, 0.06, 0.10], mass_kg: 0.20, graspable: true}
region: {lo: [-0.22, -0.40], hi: [0.10, 0.40]}   # relative to the table centre
```
GT output (`gt_step0000.json`, one object):
`{"object_id": "box_blue", "class_name": "box", "instance_id": 3, "prim_paths": ["/World/envs/env_0/Prop_box_blue"],
"pos_w": [...], "quat_w": [...], "centroid_w": [...], "aabb_w": [[...], [...]], "extents": [0.06, 0.06, 0.1],
"pos_rb": [...], "centroid_rb": [...], "normal_w": null, ...}`.

## Configs
`configs/scenes/button.yaml` (button base = main tier), `configs/sim/button_tiers.yaml` (main r 40 mm / travel 10 mm /
threshold 5 mm; stress r 15 mm (10-19) / travel 2.5 mm (2-3) / threshold 1.5 mm; command 15-20 mm, 0.3-0.5 s; stiffness
grids), `configs/sim/scenes/*.yaml`, `configs/sim/grasp.yaml` (`grasp_mode`, attach and physics keys), `configs/sim/dex3_hand.yaml`
(finger actuators, open / close poses, filtered pairs), `configs/sim/detectors.yaml` (`dt_s`, `pick`, `basket`, `container`, `kick`, `sit`, `squat`, `punch`), `configs/sim/m3a_smoke.yaml`
(smoke runs + clip), `configs/sim/hand_collision_vertices.npz`, `configs/sim/dex3_link_hulls.npz` (per-link 64-vertex
Dex3 hulls, built by `scripts/sim/build_dex3_link_hulls.py`). Contact rule + sensor keys: `configs/scenes/button.yaml`
`detector.{require_contact, contact_force_min_n, non_hand_force_max_n, missing_contact, live_contact, offline_depth_tol_m}`
and `contact.{enabled, robot_prim, hand_bodies, max_contacts_per_body}`. `m3a_smoke.yaml` also holds the `scripted` block (probe / pelvis-proxy size,
mass, park pose, drop height, script defaults) and the `acceptance` block (settle step, settle / penetration / ball-speed /
follow-error thresholds, basket stay time) read by `smoke_config.py`.

## Files
`analysis.py` (open-loop clip metrics), `button_tiers.py`, `button_urdf.py` (button-wall URDF), `cameras/` (world-fixed
UI camera: Isaac RTX + MuJoCo EGL replica, ticket M0c; [README](cameras/README.md)), `cap_contact.py`,
`config.py` (button scene + detector config), `contact_offline.py`, `detector.py` (button), `detectors/` (pick, basket,
kick/seated, squat, punch; [README](detectors/README.md)), `dex3_hand.py` (articulated Dex3 hands), `dex3_hulls.py`,
`finger_grasp.py` (physics grasp state machine), `grasp.py`, `grasp_isaac.py`, `penetration.py`,
`ground_truth.py`, `hand_geometry.py`, `kinematics.py`, `motion_prep.py`, `paths.py`, `placement.py`,
`probe_check.py` (button probe verdicts), `scene_analysis.py`, `scene_builder.py`, `scene_handle.py`, `scene_plan.py`
(per-env smoke plan), `scene_runner.py`, `scenes/` (tabletop, ball_basket, kick, sit, punch; [README](scenes/README.md)),
`scripted.py`, `smoke_config.py`, `sonic_runner.py`.

Scripts (`scripts/sim/`, see its README): `analyze_m3a.py`, `build_dex3_link_hulls.py`, `build_hand_geometry.py`
(trajgen), `contact_probe_sim.py` (Isaac contact probe), `make_m3a_configs.py`, `measure_kick_placements.py`,
`prepare_open_loop_clips.py` (trajgen), `render_m3a_clip.py`, `reverify_press_contact.py`, `run_m3a_smoke.sh`,
`run_sim_eval.sh` (SONIC + button scene launcher used by the smoke runs), `smoke_test_isaacsim.py` (headless Isaac
boot test), `summarize_open_loop.py`.

## Run
```bash
# unit tests + doctests (no GPU)
.envs/sonic/bin/python -m pytest tests/unit/test_sim_detector_placement.py tests/unit/test_detector_pick_basket.py \
  tests/unit/test_detector_kick_sit.py tests/unit/test_grasp_attach.py tests/unit/test_scene_specs.py \
  tests/unit/test_sim_doctest_data.py --doctest-modules src/agentic_humanoids/sim
# kick placement statistics over all imported Kick clips (MuJoCo FK)
.envs/sonic/bin/python scripts/sim/measure_kick_placements.py > logs/sim_kick68_measure.log
# M3A scene smoke runs (one Isaac launch per run, ~2.5 min each) + analysis, then the clip
scripts/remote/clifford/run_job.sh 7 logs/sim_m3a_smoke.log scripts/sim/run_m3a_smoke.sh
scripts/remote/clifford/run_job.sh 7 logs/sim_m3a_clip.log .envs/sonic/bin/python scripts/sim/render_m3a_clip.py
# sim tests on the produced runs (re-runs missing ones); run_m3a_smoke.sh exits non-zero if any run fails or writes
# fewer telemetry files than it has envs
scripts/remote/clifford/run_job.sh 7 logs/sim_scenes_test.log .envs/sonic/bin/python -m pytest tests/sim/test_scenes_sim.py tests/sim/test_button_scene_sim.py -m sim -q
# first open-loop DreamControl -> SONIC button sim (060.1)
scripts/integration/run_open_loop_button.sh open_loop_v1
# contact rule: CPU unit tests, the Isaac probe (hand / forearm / box near the hand / untouched), re-verification of runs
.envs/sonic/bin/python -m pytest tests/unit/test_sim_contact_rule.py tests/unit/test_tracking_cap_contact.py -q
scripts/remote/clifford/run_job.sh <gpu> logs/sim_contact_test.log .envs/sonic/bin/python -m pytest tests/sim/test_button_contact_sim.py -m sim -q
.envs/sonic/bin/python scripts/sim/reverify_press_contact.py --out runs/sim/contact_reverify      # CPU, all recorded press sets
# open-loop summary of a recorded run
.envs/sonic/bin/python -I scripts/sim/summarize_open_loop.py runs/sim/open_loop_v1 runs/sim/clips_v1/targets.json
```
Contact rule numbers: the contact-rule commands above (re-verification output in `runs/sim/contact_reverify`).
The M3A smoke runs above re-run the scene, grasp and detector checks; the first open-loop sim's result is in
`docs/results.md` (button press table).

## Telemetry
Button runs (`<run>/<clip>/telemetry.npz`, 50 Hz, env-local): `t, q_ref, q` (29, MuJoCo order), `root_pos, root_quat`
(wxyz), `bodies_pos, bodies_quat` (30 bodies), `ref_bodies_pos/quat` (14), `button_travel, button_force` (estimate k*x + c*v),
`button_force_physx` (PhysX slide-joint force), with the cap sensor `cap_hand_force_n` (N,2 press-axis [left, right]),
`cap_total_force_n`, `cap_non_hand_force_n`, `cap_non_hand_push_n`, `cap_link_force_n` (18, columns `dex3_hulls.HAND_LINKS`), `frame, valid,
terminated, button_pos, button_yaw, button_stiffness, button_damping, alignment_json` + `gt_step0000.json`.
Scene runs (`<run>/env<e>/`): `telemetry.npz` (`t, q, root_pos, root_quat, bodies_pos, body_names, prop_<name>_pos/_quat/_vel`
for dynamic props, `prop_probe_*`, `grasp_active`, `attached` (object index + 1, map in `object_index_json`), `terminated`),
`events.json`, `gt_step0000.json`, `gt_step0099.json`, `gt_final.json`, `plan.json`.

## Extending this module
- **New scene:** add `scenes/<name>.py` (a pydantic `<Name>Config.from_yaml()` + `build_<name>(cfg, ...) -> SceneSpec`),
  `configs/sim/scenes/<name>.yaml`, a branch in `scenes/__init__.py::build_scene` and its name in `SCENES`. Keep it pure
  numpy (placement from reference FK goes through `kinematics.py`). Objects need a unique `object_id`, `class_name`,
  `instance_id` (1..N) so `ground_truth.py` / perception work unchanged. To run it in Isaac, add a script type in
  `scene_plan.py` / `scripted.py` and a run block in `configs/sim/m3a_smoke.yaml`. Tests: a spec test like
  `tests/unit/test_sim_punch_scene.py`, plus `tests/sim/test_scenes_sim.py` for the live run.
- **New detector:** add `detectors/<name>.py` with `reset()`, `update(step, ...) -> dict`, `result() -> dict` (thresholds
  echoed, 50 Hz steps), its config model in `detectors/config.py` and a block in `configs/sim/detectors.yaml`; export
  it from `detectors/__init__.py`; add `tests/unit/test_sim_<name>_detector.py`. Detectors stay pure (no Isaac imports).
- Contracts: scene specs and GT use world z-up, wxyz quaternions and the `robot_base` frame; any grasp result must
  say "attachment grasp".

## Known limits
- **Attachment grasp is the default, not a finger grasp**: in `grasp_mode: attach` the object is driven kinematically
  while attached (gravity off, pose written every 20 ms); disclose in every result. `grasp_mode: physics` (section 4b)
  holds by finger contact and friction only; it stays opt-in until its pick numbers match attach. Scripted smoke tests use a kinematic palm probe, not the robot hand.
- Kick: at the kick frame of the 68 shipped Kick_sim2 imports the right_ankle_roll_link origin is 0.29-0.87 m above the
  ground (lowest foot point 0.24-0.82 m; `scripts/sim/measure_kick_placements.py`), an aerial target, so the
  motion-placed ball floats (gravity off until first touch); the foot velocity points steeply down in 39/68 clips.
- Sit: one shipped trajectory; the sim seated test uses a 10 kg pelvis-sized proxy box, the robot demo is qualitative.
  Seat contact force is not measured, so "seated" is geometric: pelvis over the seat (5 cm margin, seat frame) and at
  most reference height + 3 cm above the seat top (0.197 m for Sit_sim2 0), still for 1 s.
- Button detector: contact-verified by default (PhysX cap sensor). The Dex3 link is attributed geometrically from the
  PhysX contact points (the hand is ONE PhysX body). The legacy proximity attribution is still available.
- The MuJoCo render model's hand is SONIC's short `rubber_hand` (front 173 mm ahead of the wrist) while the Isaac
  physics hand is the Dex3 (fingertips 217 mm ahead): videos show the hand ~44 mm short of the cap at a real press.
- Skipped doctests: 27 need a live Isaac app, 6 need the trajgen env (verified there), 6 need files under `runs/`
  (run with the skip removed by `tests/unit/test_sim_doctest_data.py`).
- Videos are MuJoCo kinematic replays of recorded Isaac states (ADR-07).
- **Done (place-fix): container detector.** `ContainerRestDetector` answers the request below; the strict
  `BasketDetector` is unchanged and still reported alongside. Measured on the 9-cell `t_sort_fix_v3` cube grid: 6/9
  at rest inside by `ContainerRestDetector`, 3/9 by the strict detector (it fails cubes that land, bounce or tip inside;
  stills confirm the cube on its side inside the basket in L0 s0). Tests: `tests/unit/test_container_detector.py`.
- *Earlier request from orchestrator M0b:* `BasketDetector` treats the held object as a
  ball of radius r. With a non-spherical object (r = largest half extent) it fails (a) an object released outside
  the box shrunk by r that still lands inside, and (b) a 6 x 6 x 10 cm cube that tips onto its side on the floor
  (centre z 0.042 m < floor bound 0.059 m). In M0b, 5 of the 6 released cubes came to rest on the basket floor; it
  passed 1. See `orchestrator/pick/README.md` (M0b). Request for M5: a final-pose container detector (object at
  rest inside the inner walls, orientation-aware floor bound) next to the strict one.
