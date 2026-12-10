# sim: task scenes, attachment grasp, success detectors, ground truth

`src/agentic_humanoids/sim/`. **Env:** `.envs/sonic` for anything that touches Isaac (`scene_builder`,
`scene_handle`, `grasp_isaac`, `sonic_runner`, `scene_runner`) and for `kinematics.py` (MuJoCo FK).
`motion_prep.py` runs in trajgen. Everything else is pure numpy/pydantic and runs anywhere. The repo root is
`$AH_ROOT`, or else it is derived from `__file__` (`paths.py`).

## Purpose

This module provides the simulated tasks: a parameterised button wall, tabletop, ball-and-basket, kick, sit and punch
scenes; the **attachment grasp** that replaces finger grasping; pure success detectors; and the ground truth that
perception's `gt` and `oracle` backends use.

## How it works

1. **Scenes are specs.** `build_scene(name, seed)` builds a `SceneSpec` from `configs/sim/scenes/<name>.yaml`.
   Each object has an id, class, colour, shape, pose, physics and `instance_id`. Tabletop and ball-basket layouts
   are sampled with seeded non-overlap rejection. Kick and sit place the ball or chair from the FK of a reference
   motion; punch places a pad from the reference right-wrist path (`place_pad_from_wrist`).
2. **Injection.** `scene_builder.install_scene_patch(button_cfg, props)` wraps SONIC's scene config after the app
   starts, appending the button wall (a spring-loaded cap articulation) and rigid props. SONIC itself is not
   modified.
3. **Attachment grasp.** Dex3 fingers are fixed joints in SONIC's asset. `AttachGrasp` attaches the object
   nearest the palm when the grasp window is open, the palm is within 4 cm of the object's surface, and the
   relative speed is below 0.25 m/s (`attach_rule: surface`). With `attach_rule: region` it attaches only when the
   object centre is inside a palm-frame box between thumb and fingers (bounded by the measured hand plate; the object's
   palm-side face at most 2.5 cm off the palm), and `snap: true` blends it to a canonical in-hand pose over 0.3 s;
   `max_snap_m` / `max_snap_deg` refuse (or flag) an attach whose snap would exceed 0.05 m / 30 deg. Events report the
   attach offset (palm point to object surface), the object centre in the palm frame and the snap displacement;
   `AttachGrasp.refusals` counts refused attach steps by reason. While attached, gravity is off for the object and its pose is written every
   control step. Every result that uses it must say "attachment grasp".
4. **Detectors** are pure `update` / `result` state machines that echo their thresholds: button (**contact rule**, the
   default: cap travel at least the threshold for 3 consecutive steps while a PhysX contact sensor on the cap reports
   the robot's hand pushing it with at least 0.5 N and no other body pushing it; the legacy proximity rule, nearest
   body is a hand within 15 cm, stays selectable with `detector.require_contact: false`), pick, basket, kick (horizontal displacement along the kick
   direction), seated (pelvis over the seat, geometric), squat (pelvis drop then recovery) and punch (hand
   into the pad face, or pad pushed). Squat and punch thresholds in `configs/sim/detectors.yaml` are proposals.
5. **Ground truth** (`sim_gt/1` JSON) records each object's id, class, colour, prim paths, pose, centroid and AABB
   in world and in `robot_base`. `.to_scene_graph()` returns the exact `SceneGraph` a perfect perception backend
   would.

## Public interface

| Call | What |
|---|---|
| `build_scene(name, seed=0, config_path=None, **kw) -> SceneSpec` | `tabletop`, `ball_basket`, `kick`, `sit`, `punch` (names in `SCENES`) |
| `compute_ground_truth(spec, poses_w, pelvis_w) -> SceneGroundTruth` | `.to_scene_graph()`, `.save_json()`, `.instance_map()`, `.object_for_prim(path)` |
| `PropSceneHandle(...).ground_truth(env, spec)` | live ground truth inside Isaac |
| `button_scene_spec(face_center, yaw, r, protrusion)` | the button as a ground-truth object |
| `tier_config("main" | "stress", **overrides)`, `sweep_cells(tier)`, `press_command()` | button tiers and sweep grid |
| `ButtonSceneHandle(scene).set_spring(env_ids, k, c)`, `.button_contact_force()` | per-env spring, cap force |
| `AttachGrasp(cfg, objects, side="right").update(step, active, palm_pose, palm_vel, obj_poses, obj_vels) -> [GraspEvent]` | grasp state machine (surface or palm-region rule, optional snap) |
| `SortDetector(containers, objects, cfg, container_cfg, dt_s).update(step, poses, vels, held)` | colour sort (plan M5): per object `correct` (at rest inside the container of its colour) / `swapped` / `on_rim` / `dropped` / `held` / `moving` / `not_placed`; `n_correct`, `success` |
| `ContainerRestDetector(inner_aabb, half_extents, cfg, dt_s).update(ContainerState(...))` | container place: at rest inside the inner volume, any orientation, bounces allowed (reasons `inside`, `bounced_out`, `rim_resting`, `still_moving`, `not_released`) |
| `ButtonDetector`, `PickDetector`, `BasketDetector`, `KickDetector(direction)`, `SeatedDetector.from_spec(spec)`, `SquatDetector(cfg, dt_s, standing_z)`, `PunchDetector(pad, cfg, dt_s)` | detectors |
| `ButtonDetector.result()` keys `rule`, `contact_data`, `success_contact`, `success_legacy`, `activating_link`, `peak_hand_force_n` (added; `success` follows the configured rule) | contact-verified button press |
| `ButtonSceneHandle(scene).cap_contact(env_id)` -> `CapContact` (hand / total / non-hand force, force per Dex3 link) | live cap contact sensor |
| `verify_press_offline(tel, cfg=None, radius_m=None, check_non_hand=True)` -> `contact_verified_offline`, `activating_link`, depth numbers | geometric check of recorded runs |
| `analyze_env(dir)`, `analyze_probe_env(dir, threshold_m, settle)`, `analyze_run(tel, target)`, `check_probe_run(tel, settle)` | offline analysis of recorded telemetry |
| `sim.cameras`: `load_video_config()`, `look_at_quat(eye, target)`, `project(cfg, pts)`, `mujoco_orbit(eye, target)`, `world_camera_app_hook(cfg)` (for `SonicTracker(app_hooks=...)`), `WorldCameraRecorder(camera, out, every_n)`, `RenderGate(sim)`, `assemble_mp4(dir, out, fps)`, `render_replica(tel, vc, out, every_n)`, `timing.condition_schedule(names, repeats)` / `timing.paired_costs(rows, baseline)` (probe run order and same-round cost) | world-fixed third-person UI camera (`configs/ui.yaml` `video`; ticket M0c, [README](../../src/agentic_humanoids/sim/cameras/README.md)) |
| `sim.cameras` run videos: `VideoSession(vc, preset, closeup, record, gate_ok=True, apply_rtx=True)` (`tracker_overrides()`, `app_hooks()`, `attach(tracker)`, `start(out_dir, state_fn, replica_objects, labels) -> recorder`, `stop(extra) -> {mp4, fps, frames, source, errors, provenance}`), `camera_set(vc, preset)`, `cameras_app_hook(cams)`, `RunVideoRecorder(cameras, out, every_n, record, gate=...)` (+ `labels`, `add_overlay_hook(fn)`), `finalize_run_video(out, rec, source=, reason=)`, `resolve_source(vc)` / `rtx_available(rtx)`, `burn_banner` (wraps to the panel width via `wrap_lines`; shrinks only the automatic font, an explicit `font_px` is kept), `attached_text`, `StreamWriter`, `decode_mp4` | every Isaac run's video: Isaac RTX world + workspace close-up cameras, 1280x720 at 25 fps (sim real time), H.264 CRF 16, banner (sim time, skill/phase, `ATTACHED: <obj> (sim weld, not a physical grasp)`), `provenance.json`; MuJoCo replica labelled `KINEMATIC REPLAY - no physics` where RTX cannot render (`configs/ui.yaml` `video.record` / `video.rtx` / `video.presets`). Frames are deleted after a clean encode unless `video.record.keep_frames`; runtimes with perception's torso camera record only with `video.record.with_perception` (ungated, Kit render settings untouched) |

```python
>>> from agentic_humanoids.sim.scenes import build_scene
>>> from agentic_humanoids.sim.ground_truth import compute_ground_truth
>>> from agentic_humanoids.frames import Pose
>>> gt = compute_ground_truth(build_scene("tabletop", seed=0), {}, Pose([0, 0, 0.79]))
>>> gt.get("box_blue").instance_id, [round(v, 3) for v in gt.get("box_blue").centroid_rb]
(3, [0.682, -0.346, 0.911])
>>> gt.to_scene_graph(exclude_classes=("table",)).ids()
['mug_red', 'box_blue', 'ball_green']
```

Button tiers: **main** (radius 40 mm, travel 10 mm, press threshold 5 mm) and **stress** (radius 10-19 mm,
travel 2-3 mm). The commanded press goes 15-20 mm past the face with a 0.3-0.5 s dwell.

## Inspire RH56DFTP hands (tracking `hand_model: inspire`; not yet validated on GPU)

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

## Configs read

`configs/scenes/button.yaml` (button base = main tier), `configs/sim/button_tiers.yaml`,
`configs/sim/scenes/*.yaml`, `configs/sim/grasp.yaml`, `configs/sim/detectors.yaml` (`pick`, `basket`, `container`, `sort`, `kick`, `sit`, `squat`, `punch`), `configs/sim/m3a_smoke.yaml`
(smoke runs, scripted probe, acceptance thresholds), `configs/sim/hand_collision_vertices.npz`,
`configs/sim/dex3_link_hulls.npz` (per-link Dex3 hulls for contact attribution and the offline verifier).

## Tests and runs

```bash
.envs/sonic/bin/python -m pytest tests/unit/test_sim_detector_placement.py tests/unit/test_detector_pick_basket.py \
  tests/unit/test_detector_kick_sit.py tests/unit/test_grasp_attach.py tests/unit/test_scene_specs.py \
  tests/unit/test_sim_squat_detector.py tests/unit/test_sim_punch_detector.py tests/unit/test_sim_punch_scene.py \
  --doctest-modules src/agentic_humanoids/sim -q                                  # CPU
scripts/remote/clifford/run_job.sh <gpu> logs/sim_m3a_smoke.log scripts/sim/run_m3a_smoke.sh   # 8 Isaac launches (6 scene + 2 button-tier runs) + analysis
scripts/remote/clifford/run_job.sh <gpu> logs/sim_scenes_test.log .envs/sonic/bin/python -m pytest \
  tests/sim/test_scenes_sim.py tests/sim/test_button_scene_sim.py -m sim -q
scripts/integration/run_open_loop_button.sh open_loop_v1                         # first open-loop DreamControl -> SONIC button sim
.envs/sonic/bin/python -m pytest tests/unit/test_sim_contact_rule.py -q                       # contact rule (CPU)
scripts/remote/clifford/run_job.sh <gpu> logs/sim_contact_test.log .envs/sonic/bin/python -m pytest \
  tests/sim/test_button_contact_sim.py -m sim -q                                  # hand / forearm / box / untouched in PhysX
.envs/sonic/bin/python scripts/sim/reverify_press_contact.py --out runs/sim/contact_reverify   # re-check recorded presses offline
```

The smoke runs read imported DreamControl clips from `runs/import_dc/{Kick,Sit}`
([getting_started](../getting_started.md#3-local-data-some-modules-read-built-from-the-submodules)).

## Limitations

* **Attachment grasp, not a finger grasp.** The object is driven kinematically while attached. The scripted smoke
  tests use a kinematic palm probe, not the robot hand.
* Kick: at the kick frame of the 68 shipped Kick clips the foot is 0.24-0.82 m above the ground (measured), so a
  motion-placed ball floats (gravity off until first touch).
* Sit: there is one shipped trajectory. The seated test uses a 10 kg pelvis-sized proxy box, and "seated" is
  geometric because seat contact force is not measured.
* The button press is contact-verified (PhysX cap sensor); the finger link is attributed from the contact points,
  because SONIC's asset merges the Dex3 hand into one PhysX body per side.
* Videos use the MuJoCo render model, whose hand is shorter than the Isaac physics hand (about 44 mm), so a real
  press looks short in a clip.
* Some doctests are skipped because they need a live Isaac app, the trajgen env, or files under `runs/`.
* Videos are MuJoCo kinematic replays of recorded Isaac states.
