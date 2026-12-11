# perception: torso RGB-D camera -> 3D targets -> scene graph (pluggable backends)

Issues 018.1 (RTX variant), 018.2, 068 (incl. the 30 deg waist-yaw case), 069, 070, 071 (tabletop), 143, 154, and the
C3p perceived-pelvis estimator. ADR-14. Research: R5, R6.
Status: **built, awaiting approval**. Results and numbers: `docs/results.md` (Perception: buttons and
backends, 071 tabletop, 068 waist yaw, C3p perceived pelvis); teammate-API
interop (`interop/`, RANSAC planes, HSV grounder): `docs/modules/perception.md`.

## Purpose
Turn what the robot's torso camera sees into a compact **scene graph** (`schemas.scene.SceneGraph`, frame `robot_base`)
that the agent picks objects from, plus world-frame targets for re-grounding. The perception method is a **backend chosen
by config** (`configs/perception.yaml: backend`), so the same pipeline runs with ground truth, oracle sensing, learned
models or a mix, and their 3D errors can be compared against simulator ground truth.

## How it works
1. **Images.** Primary: a real **Isaac RTX camera** (640x480, fx=fy=615, cx=320, cy=240) mounted on `torso_link` inside the
   SONIC/Isaac Lab sim (`capture/`): `SonicTracker` runs SONIC unmodified; before its `AppLauncher` starts we force
   `enable_cameras`, inject the sim module's button wall and an Isaac Lab `CameraCfg` child prim of `Robot/torso_link`
   (RGB, `distance_to_image_plane`, `normals`, `instance_id_segmentation_fast`), plus two static, collision-free box props
   (`block_1`, `block_2`) through the sim module's `PropSpec`. The robot stands under the SONIC policy while the button
   (and props) are placed for every cell of `capture/grid.capture_plan`: **grid** (33 cells in the reachable band
   z 0.9-1.3 m, frames `fNNN`), **proposal** (30 seeded cells on 070's proposal grid z 1.0-1.5 m, y +-0.4 m, standoff
   1.25-1.5 m, frames `pNNN`) and **cases** (`c_visible`, `c_half_out_of_view`, `c_out_of_view`, `c_occluded_half`,
   `c_three_objects`). Each placement is saved as a `PerceptionFrame` `.npz`. Fallback / cross-check: the **MuJoCo EGL
   twin** (`render_twin.py`) renders the same state with the **same camera config and the same configured appearance**
   (cap / wall / prop colours sRGB-encoded, key light direction, `twin` light levels).
2. **Extrinsics** are recomputed every capture: `T_world_cam = T_world_pelvis(sim) * FK_waist(q) * T_torso_cam(config)`
   (`kinematics.py`, `camera.py`). Frame chain:
   ```
   pixel (col+0.5, row+0.5), z-depth --K^-1--> camera (OpenCV: x right, y down, z fwd)
     --T_torso_cam (mount_pos, pitch_deg; LINK_FROM_CV)--> torso_link
     --FK waist yaw/roll/pitch (main.urdf: Rz(yaw) T(-0.0039635,0,0.044) Rx(roll) Ry(pitch))--> pelvis
     --simulator pelvis pose (C3; perceived pelvis = C3p ablation)--> world
     --yaw-only at pelvis xy, z=0--> robot_base   (scene graph frame)
   ```
3. **Backends** (`backends/`) all implement `observe(sim_state, query=None) -> SceneGraph`:

   | backend | mask from | depth from | notes |
   |---|---|---|---|
   | `gt` | simulator object poses | - | reference, no sensing |
   | `oracle` | renderer segmentation ids (**oracle segmentation**) | sensor (RTX/MuJoCo z-depth) | upper bound of sensing |
   | `hybrid` | OWLv2 (or Grounding DINO) box -> SAM 2.1 mask | sensor | learned 2D error only (default cell) |
   | `learned` | OWLv2 -> SAM 2.1 | Depth-Anything-V2 Metric-Indoor (monocular) | no simulator depth at all |
   | `hybrid` with `hybrid.mask_source=oracle, depth_source=mono` | oracle | monocular | depth error only |
   | `hsv_ransac` (opt-in, not in `available_backends()`) | HSV colour mask | sensor + RANSAC plane | see the opt-in section below |

   R5's 2x2 "who supplies the mask / who supplies the depth" factorial = oracle, hybrid, oracle_mask+mono_depth, learned.
4. **Localization** (`localize.py`, 070): MAD depth rejection, back-project pixel centres, iterative plane fit on the
   eroded mask, normal toward the camera, centroid of the full-mask plane inliers (button: cap-face centre; box prop:
   front-face centre). Too few pixels -> `PERCEPTION_FAILED`. `visible_fraction` = face pixels / expected pixel area of
   the full face (metadata size `objects.<id>.extents` + `shape` at the estimated pose); `truncated` = mask touches the
   image border. Either below `localize.min_visible_fraction` / truncated adds a **warning** to `PerceptionResult.errors`
   (the centroid is then biased toward the visible part).
5. **Scene graph** (`scene_graph.py`, 143): objects sorted by id, centroid / normal in `robot_base`, horizontal
   `distance_m`, `bearing_deg = atan2(y, x)`, colour (metadata for oracle, RGB median for learned), `visible_fraction`,
   JSON <= 2 KB. **`extents` = axis-aligned box size in robot_base for every backend**: `gt` rotates the object-frame box
   (x into the object along -normal, y lateral, z up; sim's GT convention) with `localize.object_aabb`; sensing backends
   take the robot_base spread of the visible face points, so along the viewing direction they report the visible
   thickness (about 0), not the object depth (button: 15 mm, blocks: 60 mm). World-frame targets + diagnostics stay in
   `PerceptionResult.objects`.
6. **Tabletop objects** (`localize_tabletop.py`, 071): the backend's masks + depth -> table plane (dominant height mode
   of the table mask, plane fit) -> per-object centre by class rule (`objects.<id>.shape`: box = minimum-area rectangle
   of the top face, extended to the known size away from the camera; cylinder = top-disk centre refined by a known-radius
   circle fit to the side wall; sphere = sphere fit) -> grasp targets: side grasp at `table + 0.55 x height` on the
   object axis, approach horizontal from the pick stance (box: snapped to its nearest face normal), top grasp at the
   top-face centre; 037 `is_reachable` flag from the pick stance. `tabletop.raised_support` (off by default, on for
   the real robot): an object whose own lowest points are more than `raised_min_gap_m` above the table rests on a
   stand, so its centre and height are measured from that bottom (`GraspTarget.support_z`; `table_z` stays the table).
   The GT rule (same rules on simulator poses) is the
   evaluation reference. Capture: `capture/tabletop_capture.py` (sim's `build_scene("tabletop", seed)` props, robot
   0.5 m behind the sim spawn so the whole table is in view, frames `tNNN` with `extra["sim_gt"]`).
7. **Perceived pelvis for C3p** (`pelvis_pose.py`): a landmark with a known world pose (a 12 cm yellow fiducial
   `marker_1` flat on the button wall, 0.20 m left of the button at 1.2 m height, or the button cap) is localized by a
   sensing backend; its face centre + normal in the camera frame, waist FK + mount, and the IMU's roll/pitch give the
   pelvis yaw and xyz. `make_pelvis_pose_provider(...)` is the orchestrator's `perception_pose` (`() -> Pose`).
   At the orchestrator's press stance the button is outside the 55 deg view; the marker is in the image centre.
8. **068 after a waist yaw**: capture sets `calib_stand` (`sNNN`) and `calib_yaw` (`yNNN`, SONIC holds a constant
   standing reference with the waist turned; the command is raised until the MEASURED yaw is within 1 deg of 30 deg),
   button placed in the camera-view frame; extrinsics are FK from the measured joints and checked against Isaac's camera.
9. **File-in/file-out batch step**: `python -m agentic_humanoids.perception --perception <backend> --frames DIR --out DIR
   [--query CLASS] [--set key=value ...] [--compare]` (separate sonic-env process) writes one `PerceptionResult` JSON per frame, `errors.jsonl` (3D error vs GT, split into
   depth-along-optical-axis and lateral), `summary.json`. `--compare` runs all variants.

## Public interface
```python
from agentic_humanoids.perception import load_perception_config, make_backend, PerceptionFrame, require_object
cfg = load_perception_config(["backend=oracle"])          # dotted overrides
frame = PerceptionFrame.load("runs/perception/m3b/rtx/frames/f004.npz")   # sim_state
graph = make_backend(cfg).observe(frame, query="button")  # SceneGraph (robot_base)
btn = require_object(graph, "button_1")                   # raises AHError(PERCEPTION_FAILED) if not perceived
result = make_backend(cfg, "hybrid").observe_detailed(frame)   # + world targets, errors, timings
```
| name | signature | notes |
|---|---|---|
| `PerceptionBackend` | `observe(sim_state, query=None) -> SceneGraph`, `observe_detailed(...) -> PerceptionResult` | protocol |
| `make_backend` | `(cfg, name=None) -> BackendBase` | registry; unknown name or `pelvis_source=perceived` -> `INVALID_REQUEST` (C3p = `pelvis_pose`) |
| `register_backend(name)` / `available_backends()` / `backends.base.optional_backends()` | class decorator / sorted public names (`_`-prefixed hidden) / opt-in names | `backends/base.py` |
| `backend.describe()` | `-> str` | tier label from the real mask/depth sources, e.g. `hybrid (owlv2 + SAM 2.1 mask + simulator depth)` |
| `PerceptionFrame` | `.save(path) / .load(path)`, fields `obs` (SceneObservation), `robot`, `gt_objects`, `labels`, `source`, `extra` | file contract |
| `estimate_from_mask` | `(mask, depth, K, T_world_cam, cfg: LocalizeConfig, object_id="obj_1", class_name="object", T_base_world=None, face_area_m2=None) -> TargetEstimate` | 070 |
| `localize.object_aabb` | `(extents_obj, normal_w, R_frame_world=None) -> (3,)` | object box -> AABB size in a frame |
| `build_scene_graph` | `(estimates, pelvis_w, stamp_s, *, reachability=True) -> SceneGraph` | 143 |
| `summarize` / `to_json` | `(graph) -> str` / `(graph, max_bytes=2048) -> str` | |
| `camera_pose_world` | `(pelvis_w, q29, CameraConfig) -> Pose` | 068 chain |
| `runner.run_backend / compare_backends` | batch + harness | 154 |
| `perceiver.BackendPerceiver` | `(backend, frame_source, query=None).perceive() -> SceneGraph`, `.from_config(cfg, frame_source, query=None)`, `.tier` (= `describe()`) | orchestrator API-3 |
| `perceiver.frames_from_dir` | `(path) -> () -> PerceptionFrame` | replay frame source |
| `capture.live.LiveTorsoCamera` | `(tracker, cfg).grab(frame_id, gt, cell=None) -> PerceptionFrame` | live frames; per-frame 068 guard in `extra["extrinsics_dev"]` |
| `backends.base.guard_warnings / visibility_warnings` | `-> list[ErrorInfo]` | non-fatal warnings (`detail.severity="warning"`) |
| `calibration.calibration_report` | FK-vs-sim extrinsics, wall-plane and cap-face back-projection, normals | 068 |
| `render_twin.MujocoTwin` | `.render_frame(frame) -> PerceptionFrame` | 018.2 |
| `capture.grid.capture_plan` | `(CaptureConfig) -> list[cell]` | grid / proposal / cases |
| `capture.rtx_capture.RtxCapture` | `.run(capture_plan(cfg.capture))`, `.set_waist_yaw(deg)` | 018.1 (RTX), 068 waist-yaw set, C3p sets |
| `localize_tabletop.localize_tabletop` | `(frame, cfg, backend=None) -> TabletopResult` (`table`, `targets: {id: GraspTarget}`, `scene_graph`, `errors`) | 071 |
| `GraspTarget` | `grasp_point_w`, `approach_dir_w`, `top_grasp_point_w`, `center_w`, `height_m`, `reachable`; `.grounded_target(frame_pose)` | 071 |
| `localize_tabletop.tabletop_errors / aggregate_tabletop` | errors vs the GT rule | 071 evaluation |
| `capture.tabletop_capture.TabletopCapture` | `.run(seeds)` | 071 RTX capture |
| `pelvis_pose.estimate_pelvis_pose` | `(frame, landmarks, cfg, backend=None) -> PelvisEstimate` | C3p |
| `pelvis_pose.make_pelvis_pose_provider` | `(frame_source, landmark_source, cfg=None, backend=None, on_estimate=None) -> () -> Pose` | C3p, orchestrator `perception_pose` |
| `pelvis_pose.button_landmarks / marker_landmark`, `capture.isaac_scene.place_marker` | known landmark poses; put the fiducial on the wall (optional `lateral_m` / `height_m` override of the configured offset) | C3p |
| `pelvis_pose.marker_offset_for_view` | wall offset of the fiducial that keeps it in the camera's view from a stance (+0.20 / -0.20 / 0 m lateral or 0.10 m higher, clear of the cap; the configured +0.20 m is out of view for buttons on the robot's left); used by `orchestrator.live_perception.make_c3p_runtime` (`c3p.marker_placement: view`) | C3p |
| `synthetic.render / synthetic_frame` | exact numpy RGB-D of primitives | tests / doctests |
| `plane_ransac.ransac_plane` | `(points, threshold_m=0.004, iterations=300, axis=(0,0,1), max_tilt_deg=15.0, axis_mode="parallel", band=None, ..., seed=0) -> RansacPlane` | RANSAC option (not a default) |
| `interop.PipelineTargetLocator` | `(backend, frame_source, cfg=None, icfg=None, base=None, mode=None, target=None, min_confidence=None).locate(query, SkillSpec) -> TargetResult` (unset args come from `interop.yaml`) | teammate API |
| `interop.SimFrameSource / HsvGrounder / OpenVocabGrounder / MaskPlaneLifter / TablePlaneEstimator` | their `FrameSource` / `Grounder` / `Lifter` / `PlaneEstimator` Protocols | teammate API |
| `interop.GrounderBackend / make_grounder_backend` | any `Grounder` as our mask source (not registered) | teammate API |
| `interop.to_rgbd_frame / from_rgbd_frame / to_api` | `PerceptionFrame` <-> their `RGBDFrame`; our copy <-> their classes | teammate API |
| `instances.instance_id / nms / is_multi_instance` | `(class, colour, taken) -> id` / box NMS / config check | P1 multi-instance ids |
| `tools.locate / tools.inspect` | `(frame, phrase, cfg, grounder=None, known=None, taken=None) -> dict` / `(frame, question, point_w, cfg, vlm=...) -> dict` | P1 agent perception tools |
| `localize_tabletop.size_check / reach_stance` | detection plausibility vs class metadata / stance of the reach check | P1 |
| `HsvRansacBackend.tabletop_backend()` | `-> GrounderBackend` (HSV + RANSAC table) | P1: `localize_tabletop(frame, cfg, "hsv_ransac")` |
| `make_backend(cfg, "hsv_ransac")` / `backend=hsv_ransac` | opt-in backend (`interop/hsv_ransac.py`), same contract as every backend | `backends.base.optional_backends()`; not in `available_backends()` |
| `interop.hsv_ransac.RansacPlaneLifter` | their `Lifter`: mask + depth -> 3D points -> RANSAC plane -> inlier centroid; `.last` keeps the intermediates | `configs/perception/hsv_ransac.yaml` |
| `steps.StepRecorder(backend)` + `steps.save_steps(dir, frame, result, recorder)` | 5 step images (raw RGB, detection, depth, 3D points + plane, target) + `steps.json` / `steps.npz` for any backend | `configs/perception/steps.yaml` |
| `render_twin.MujocoTwin(cfg, button_cfg, hand=None)`, `.render_state(pelvis_pos, pelvis_quat, q, T_world_cam, face_w, yaw, cap_travel_m)` | twin with the render module's hand (`dex3`) and a frame-free render from telemetry | demo replays; `hand=None` = unchanged |

Failure semantics: an object that is not visible/detected is **absent** from the graph (an oracle object with zero
pixels is simply out of view; a learned miss or a too-small mask is explained in `PerceptionResult.errors`); downstream
calls `require_object` -> `PERCEPTION_FAILED`. A backend that cannot run (models missing, no RGB) raises
`AHError(PERCEPTION_FAILED)` (never a raw exception). `errors` may also contain **non-fatal warnings**
(`detail.severity == "warning"`): `extrinsics_guard` (FK camera vs the simulator's camera beyond
`capture.max_extrinsic_dev_*`) and `partial_visibility` (occluded / cut by the image border).

## Teammate API interop (`interop/`, humanoid_skill_execution c14f5de)
The teammate repo `submodules/humanoid_skill_execution` defines a perception skill API:
`FrameSource -> Grounder -> Lifter -> T_base_cam -> SkillSpec -> TargetResult`. `interop/` implements all five of its
Protocols on our components and converts between their schema and ours. Their repo is **read-only and never imported at
runtime**: `interop/hse_schema.py` is a vendored, field-identical copy, and `interop/hse_reference.py` loads their original
code only for the parity tests and `scripts/perception/eval_hse_interop.py`. Importing `interop` registers nothing, so
`available_backends()` is unchanged.

```python
from agentic_humanoids.perception.interop import PipelineTargetLocator, make_grounder_backend, load_interop_config
from agentic_humanoids.perception.perceiver import frames_from_dir
from agentic_humanoids.perception.config import load_perception_config
cfg, icfg = load_perception_config(), load_interop_config()
loc = PipelineTargetLocator("oracle", frames_from_dir("runs/perception/tabletop/rtx/frames"), cfg, icfg)
r = loc.locate("red mug", icfg.skill_spec("any"))        # pelvis base (DreamControl's), tabletop centroid
r.status.value, r.to_target_loc()                       # ('ok', [1.3071, -0.1448, 0.1625, 1.0, 0.0, 0.0, 0.0]) on t000
hsv = make_grounder_backend(cfg)                         # HSV colour masks as a backend (any Grounder works)
```
- **Conventions handled by `interop/convert.py`:** depth 0 -> NaN; their pixels use integer centres, so
  `cx_api = cx - 0.5` (skipping the shift gives a 1.3 mm bias); and an explicit base frame (`pelvis` | `robot_base` | `world`).
- **Status rule:** no detection -> NOT_FOUND; too few valid depth px or no plane inliers -> NO_DEPTH; score below
  `locator.min_confidence` -> LOW_CONFIDENCE; outside `SkillSpec.bounds` -> OUT_OF_DISTRIBUTION (with `target_base`).
- **Planes:** our table fit stays the default. RANSAC (`plane_ransac.py`, with a height band) is used only when there
  is no mask. Their estimator as written returns the floor in 20 / 20 tabletop captures.
- **Their head camera:** their `T_base_cam` is the real-robot D435. It sits 30 mm and 42.6 deg from our `torso_cam`
  and must never be applied to our frames.

## Opt-in backend `hsv_ransac` and perception step images
`hsv_ransac` runs the adapted external perception API end to end on our frames, using their Protocols built from our
components: `SimFrameSource -> HsvGrounder` (colour mask) `-> RansacPlaneLifter` (mask pixels + simulated depth -> 3D
points, depth MAD outliers dropped, `plane_ransac.ransac_plane` with a gravity gate for a wall face, centroid of the
plane inliers) `-> T_base_cam -> ComposedTargetLocator -> TargetResult`, which becomes a `TargetEstimate` and the usual
`SceneGraph`. The backend is opt-in: `make_backend(cfg, "hsv_ransac")` or `backend=hsv_ransac` (it is in
`config.BackendName`) resolve it lazily through `backends.base.OPTIONAL_BACKENDS`. `available_backends()`, the sweeps and
every default stay as they were.

The button 3D error against the simulator ground truth was measured on saved Isaac RTX frames with
`scripts/demo_e2e/eval_hsv_ransac.py`, CPU, giving `runs/demo/hsv_ransac_eval.json`. Each backend sees the same pixels.

| frames | hsv_ransac | oracle (ids mask + LSQ plane) | HSV mask + LSQ plane |
|---|---|---|---|
| M3B RTX set, 68 frames, detection rate | 67/68 | 67/68 | 67/68 |
| median / p95 / max error (mm) | 0.29 / 0.80 / 16.71 | 0.29 / 0.80 / 16.71 | 0.30 / 0.80 / 16.71 |
| grid + proposal frames only (63) median / p95 / max (mm) | 0.29 / 0.72 / 1.23 | same | same |
| demo run frame `20261123T193008Z` `frame_001` (mm) | 0.45 | 0.45 | 0.45 |

- The miss is the `c_out_of_view` case.
- The 16.7 mm maximum comes from the `c_half_out_of_view` and `c_occluded_half` cases. Every backend flags them with a
  `partial_visibility` warning.
- The median normal error is 0.03 deg.

`steps.py` saves what any backend did on one frame as five images plus data: raw RGB, detection (mask tint and box),
depth with the mask outline, 3D points with the fitted plane and normal (robot_base axes), and the target with the
ground truth marked. `StepRecorder` hooks the masks and depth of one backend **instance**, so the class and its results
are unchanged. `hsv_ransac` exposes its exact RANSAC intermediates. For mask-plane backends the 3D step re-runs the
estimator's own plane fit, and `refit_vs_estimate_mm` reports the gap: 0.05 mm on the demo frame for `oracle` and for
`hybrid`. `scripts/demo_e2e/run_e2e.py --save-steps` writes the steps of every capture to `perception/steps_<n>/`.

## P1: camera-only grounding of the sort (multi-instance ids, head camera, `locate` / `inspect`)
Plan `docs/plan_generalist_mvp.md` sections 4b and 6. The agent decides **what** to look for and **when**; configuration
decides **how** (`perception.backend`, `tools.locate.grounder`, `tools.inspect.provider`). Downstream code never names a
backend: it reads the SceneGraph and the perceiver's world targets.

- **Head camera preset** (`camera_presets.g1_head_d435`, selected with `camera_preset=g1_head_d435`): the real G1's
  head D435 mount (47.6 deg nose-down, `interop.extrinsics.hse_mount_override`; a unit test checks the numbers), colour
  stream 848x480 (fx 615, 69 deg horizontal FOV). The default `camera` (5 deg torso camera, user decision for the
  button wall) is unchanged; at the sort stance it cannot see the cubes (they project about 420 px below the image).
  The 640x480 mode of the same mount cut the cubes at |y| 0.2 m by the image border (oracle error 12-57 mm on those in
  the first captures), so the preset uses 848x480. `load_perception_config` applies the preset before the caller's
  `camera.*` overrides: `["camera_preset=g1_head_d435", "camera.width=640"]` gives width 640 with the preset's mount.
- **Multi-instance ids** (`instances.py`, `learned.multi_instance_classes: [cube]`, `max_instances`, `nms_iou`): in the
  learned / hybrid masks (`SensingBackend`), any `Grounder` (`GrounderBackend`, HSV included) and `hsv_ransac`, every
  detection of a listed class (after box NMS) is its own object `<class>_<colour>` (`cube_red`; `_2` for a repeat,
  `<class>_<k>` without a colour). The colour is read from the mask (`color.dominant_color_name`: the median hue of the
  saturated pixels, thresholds `learned.instance_color`; an HSV mask uses the hue bin it was found with), never looked up in the scene. Other classes keep
  `<class>_1` (button and marker pipelines unchanged). HSV queries a multi-instance class once per
  `interop.yaml hsv.instance_colors` colour; the `hsv_ransac` face path (button wall) returns one object per colour query.
- **`hsv_ransac` on a tabletop**: `localize_tabletop` uses `HsvRansacBackend.tabletop_backend()` = HSV masks + sensor
  depth, the table from the RANSAC support plane (HSV finds no unsaturated table), then the 071 class rules.
- **Size check** (`tabletop.size_gate`, `size_tol_frac`, `size_footprint_pct`): a detection whose height above the
  table or footprint radius does not fit its class metadata is dropped with a typed `implausible_size` entry in `errors`. HSV and OWLv2 masks also
  cover the robot's yellow hands and white / grey arm parts. Off by default (callers whose metadata does not describe
  their objects, e.g. `real`'s box, keep the old behaviour); the sort turns it on in `sort.perception.set`.
- **Tabletop `reachable`**: the scene graph carries the 037 flag of each tabletop object's side-grasp point;
  `tabletop.reach_from: frame` checks it from the frame's own robot_base (live sort) instead of `pick_stance_xy_yaw`.
  The orchestrator's pick perceivers replace it with their approach-inclusive `pick_reachable` (the pick walks up first).
- **Agent tools** (`tools.py`; served by `orchestrator.agent_env.SkillToolEnv`, offered by the loop when
  `tools.perception_tools` lists them and the environment has a camera):
  `locate(phrase)` = the configured grounder (`tools.locate.grounder`: OWLv2 / Grounding DINO + SAM 2.1, or HSV) on a
  fresh frame, mask + sensor depth -> a 3D point + the detector confidence. For a class in `tabletop.graspable_classes`
  with `objects` metadata (the sort's `cube`) the point is the tabletop class-rule centre (`estimate_grasp_target`,
  table height from the object's lowest points, box yaw in `yaw_rad`; `"point": "tabletop_centre"`); otherwise, or when
  that fails (`point_note`), it is the median of the visible-surface points (`"point": "visible_surface_median"`: on the
  surface facing the camera, not the centre). A point within `merge_radius_m` of a known or earlier located object of the
  same class returns that id. `inspect(object_id, question)` = a crop around the object sent to a VLM (`tools.inspect`:
  the local `claude -p`, image as a base64 content block) -> yes / no / unsure + reason, never coordinates; an object
  with no position, behind the camera or projecting off the image gets the whole frame (`"crop": "frame_fallback"` +
  `crop_note`); the crop's object size is `tools.inspect.object_size_m`.

Measured on the sort scene (Isaac RTX, head preset 848x480, SONIC standing at each seed's spawn after the objects
settle; 6 layouts x 3 seeds = 18 static captures, 54 cubes; error = estimated cube centre vs the simulator's):

| backend | cubes with the right id | centroid error p50 / p95 / max (mm) | false objects |
|---|---|---|---|
| oracle (renderer segmentation ids + sensor depth) | 54 / 54 | 0.53 / 0.57 / 0.59 | 0 |
| hsv_ransac (HSV colour mask + sensor depth + RANSAC table) | 54 / 54 | 0.55 / 0.92 / 0.94 | 0 |
| learned (OWLv2 + SAM 2.1 + Depth Anything V2 metric), size check on | 0 / 54 | - | 0 |
| learned, size check off | 54 / 54 | 922 / 1588 / 1730 | 48 |

The learned backend's monocular depth is about 1 m off at this 0.45 m range, so the size check rejects every cube.
Without it, 48 hand / arm blobs are also reported as cubes. Before the colour fix, `hsv_ransac` named 9 blue cubes
`cube_white` (pale lit top faces). Every capture had the robot standing (pelvis 0.787-0.788 m).

Claude sort runs with the camera (`sort_run.py --agent claude_cli --perception hsv_ransac`, seed 0, one sort run per
layout; code: this branch merged with the posture fix of `wave4/posture-fix`, size check on):

| layout | cubes correct | what happened | pick target error vs simulator (mm) |
|---|---|---|---|
| L0 | 2 / 3 | green picked and placed; blue: 1 drift failure, then 2 `ik_transit` errors, yet the checker counted blue in its bucket (not placed by a skill; not diagnosed); red: 3 `grasp_window` failures, then a fall | 4.37-5.11 |
| L1 | 0 / 3 | the robot fell on the first pick (red, left hand); the agent then reported infeasible | 4.74 |
| L2 | 2 / 3 | green (place out of reach once, then 3 `shift_stance` and placed) and blue placed; red: 3 `bank_miss` generation errors | 3.76-5.11 |

For comparison, the only gt-perception (privileged) records on the posture-fix branch: Claude L0 seed 0 3 / 3
(`posture_a_L0`), and the scripted agent on L1 / L2 3 / 3 (another spawn, other pick order). The per-pick target error in
the sort runs (3.8-5.1 mm) is larger than the static captures' 0.55 / 0.92 mm (p50 / p95). `locate` was called once (L0,
"the small blue cube": not found); `inspect` was not called.

```bash
AH_ISOLATE=bwrap scripts/remote/clifford/run_job.sh <gpu> logs/p1_capture.log bash -c 'for L in 0 1 2 3 4 5; do env PYTHONPATH=src .envs/sonic/bin/python scripts/perception/capture_sort_frames.py --out runs/perception/sort/rtx --layout $L --hard-exit || exit 1; done'
scripts/remote/clifford/run_job.sh <gpu> logs/p1_eval.log env PYTHONPATH=src .envs/sonic/bin/python scripts/perception/eval_sort_frames.py --frames runs/perception/sort/rtx/frames --out runs/perception/sort/eval --backends oracle hsv_ransac learned
```

## wave6: perception traces and the camera completion check (`trace.py`, `container_check.py`)

The agent sort in Isaac perceives with the camera (`sort.perception.backend: hsv_ransac` in
`configs/orchestrator_pick.yaml`; any backend is accepted, nothing below depends on which one made the masks).

**Per-call trace** (`trace.write_perception_trace(frame, result, out_dir, source=..., rel_to=...)`): for one frame and its
`TabletopResult` (which now keeps the `masks` and the `depth` image it used; not serialised) it writes `frame.jpg`,
`depth.jpg`, `overlay.jpg` (all masks), `mask_<object_id>.jpg` (mask tint, mask centroid = yellow, estimate projected =
cyan, true centre = green, evaluation only) and `trace.json`. Per object (`trace.object_trace`): `pixel_centroid_uv`,
`depth_at_centroid_m`, `median_depth_m`, `centroid_ray_point` (centroid pixel back-projected at the median depth) and
`estimate` (the backend's class-rule centre, what the skills target) each in `camera` / `world` / `robot_base`, `grasp`
(point, approach, yaw, n_points, sources), and `evaluation` (`evaluation_only: true`: true centre and error in mm, only
when the frame carries `extra["sim_gt"]`). The record also holds `K`, `T_world_cam`, `T_robot_base_cam` and the frame's
`robot_base` pose.

**Completion check** (`container_check.check_placed(rgb, depth, K, T_world_cam, object_color, container_color, cfg)`,
settings `tools.verify_placed`): HSV mask of the container colour (largest component) -> world points -> rim (99th
percentile z), outer rectangle of the points just below the rim (minimum-area rectangle, 1-99 % extents) shrunk by the
wall thickness = opening, floor (5th percentile inside) -> object-colour points inside the opening (15 mm in from the inner
walls) between floor and rim + 2 cm (same colour as the container: only points >= 25 mm above the floor) -> `inside`
(>= 15 points), `not_inside` (the object seen elsewhere; its median point is given) or `unsure` (not visible).
`check_overlay` draws the evidence (container cyan, opening white, object points inside yellow / elsewhere magenta).
`synthetic_bucket_frame()` is the analytic top-down test frame.

**Workspace camera** (`workspace_camera` in `configs/perception.yaml`, off by default; the sort turns it on): the head
D435 cannot see the buckets from the sort stance (projection check over the 6 layouts: no bucket opening lands in the
head image at waist yaw 0; 60-90 deg of waist yaw would be needed, the back sites not even then). The check therefore looks
through a world-fixed RGB-D camera 2.4 m above the stance looking straight down (848 x 480, 69 deg horizontal FOV;
every bucket opening of the 6 layouts projects 70-80 px wide inside the image). Isaac: `capture.isaac_scene.
install_capture_patches(..., workspace=ws)` adds it (`scene["perception_workspace_camera"]`, RGB + depth),
`capture.live.LiveWorkspaceCamera` places it after launch and grabs `{rgb, depth, K, T_world_cam, extra}` (the rendered
pose vs the configured one in `extra["extrinsics_dev"]`). This is an eye-to-hand camera, not the robot's own sensor.

## Example I/O
Input: `runs/perception/m3b/rtx/frames/f004.npz` (button 1.0 m ahead, y=0, z=1.1 m). Output of `oracle` (`to_json(graph)`, 361 B):
```json
{"schema_version":"1","stamp_s":3.2,"frame":"robot_base","objects":[{"object_id":"button_1","class":"button",
 "color_name":"red","centroid":[1.0002,-0.0023,1.1002],"extents":[0.0002,0.0749,0.0742],"normal":[-1.0,0.0025,0.0],
 "distance_m":1.0002,"bearing_deg":-0.13,"reachable":true,"visible_fraction":0.94}],
 "robot":{"pelvis_height":0.7614,"heading_rad":-0.0112}}
```
`summarize(graph)` -> `button_1: red button, 1.00 m away, bearing -0 deg, height 1.10 m`. The same frame through `gt` gives
`extents` `[0.0152, 0.08, 0.08]` (the 15 mm protrusion is not visible from one view).
Three-object case `c_three_objects.npz` (oracle, 825 B JSON) -> `summarize`:
```
block_1: blue block, 1.19 m away, bearing 16 deg, height 1.00 m
block_2: green block, 1.19 m away, bearing -16 deg, height 1.25 m
button_1: red button, 1.25 m away, bearing 0 deg, height 1.15 m
```

## Configs read
`configs/perception.yaml` (`config.PerceptionConfig`, strict): `backend` (`gt | oracle | learned | hybrid | hsv_ransac`),
`pelvis_source` (`sim` only; `perceived` is rejected), `camera`, `capture`, `objects`, `localize`, `learned`, `hybrid`
(`mask_source`, `depth_source`), `twin`, `tabletop`, `pelvis_estimator`, `scene_graph`. Opt-in files:
`configs/perception/interop.yaml`, `configs/perception/hsv_ransac.yaml`, `configs/perception/steps.yaml`.

## Environment
- Core (camera, FK, localize, scene graph, gt/oracle backends, runner, calibration): pure numpy + pydantic, any env.
- RTX capture: `.envs/sonic` + one GPU **inside the bwrap namespace** (`AH_ISOLATE=bwrap scripts/remote/clifford/run_job.sh`).
- Learned backends: `.envs/sonic` (transformers 5.17), models from `HF_HOME=$HOME/.cache/hf`, offline (`HF_HUB_OFFLINE=1`,
  set automatically). Twin: `MUJOCO_GL=egl` + GPU.

## Run
```bash
# unit tests + doctests (CPU)
.envs/sonic/bin/python -m pytest tests/unit/test_perception_*.py --doctest-modules src/agentic_humanoids/perception -q
# MuJoCo twin test (GPU)
scripts/remote/clifford/run_job.sh <gpu> logs/perception/test_twin.log .envs/sonic/bin/python -m pytest tests/gpu/test_perception_twin.py -m gpu -q
# RTX capture test: the 5 capture cases (GPU, bwrap, ~2 min)
AH_ISOLATE=bwrap scripts/remote/clifford/run_job.sh <gpu> logs/perception/test_rtx.log .envs/sonic/bin/python -m pytest tests/sim/test_perception_rtx.py -m sim -q
# whole M3B spike (capture 68 frames, twin, all backends, numbers, clip; about 7 min on one idle GPU)
scripts/perception/run_m3b.sh <gpu>
# 071 tabletop + 068 waist yaw + C3p pelvis estimator (2 RTX captures, all backends, tables)
scripts/perception/run_m3b_tabletop.sh <gpu>
# tabletop RTX test (2 seeds, oracle 071 check)
AH_ISOLATE=bwrap scripts/remote/clifford/run_job.sh <gpu> logs/perception/test_tabletop_rtx.log .envs/sonic/bin/python -m pytest tests/sim/test_perception_tabletop_rtx.py -m sim -q
```
Unit tests of 071 / C3p (CPU): `tests/unit/test_perception_tabletop.py`, `tests/unit/test_perception_pelvis.py`; interop:
`tests/unit/test_perception_interop.py` (some tests skip without the submodule); `hsv_ransac` / steps:
`tests/unit/test_perception_hsv_ransac.py`, `tests/unit/test_perception_hsv_ransac_steps.py`; scene-graph reach:
`tests/unit/test_perception_scene_graph_reach.py`. Interop measurements (CPU, ~4 min):
`.envs/sonic/bin/python scripts/perception/eval_hse_interop.py --out runs/perception/interop`.

## Files
| file | purpose |
|---|---|
| `config.py` | pydantic models of `configs/perception.yaml` |
| `camera.py` | pinhole model, (back)projection, torso mount, `camera_pose_world` |
| `kinematics.py` | waist FK (torso_link in pelvis) from SONIC's URDF constants |
| `types.py` | `PerceptionFrame` (file contract), `GTObject`, `RobotState` |
| `localize.py` | robust 3D point + plane-normal estimate from mask + depth |
| `scene_graph.py` | `SceneGraph` builder, summary text, JSON bound, `require_object` |
| `color.py` | colour names from RGB |
| `backends/base.py` | protocol, `PerceptionResult`, registry |
| `backends/gt.py`, `backends/sensing.py` | `gt`; `oracle`/`hybrid`/`learned` = mask source x depth source |
| `models/{hub,detector,segmenter,mono_depth}.py` | lazy offline OWLv2 / Grounding DINO / SAM 2.1 / Depth Anything V2 |
| `evaluate.py` | per-object 3D/depth/lateral/normal error vs GT, aggregation |
| `calibration.py` | 068 checks |
| `runner.py`, `__main__.py` | file-in/file-out batch step + comparison harness, CLI |
| `render_twin.py` | MuJoCo EGL twin (+ third-person view for clips) |
| `perceiver.py` | orchestrator `Perceiver` adapter (`tier`, `perceive()`), replay frame source |
| `visualize.py` | overlays for clips |
| `localize_tabletop.py` | 071: table plane, class-rule centres, side / top grasp targets, GT rule, errors |
| `pelvis_pose.py` | C3p: landmarks (marker / button), pelvis estimate, orchestrator provider |
| `synthetic.py` | numpy ray caster (boxes, cylinders, spheres) for exact synthetic frames in tests |
| `capture/tabletop_capture.py` | 071 RTX capture of seeded tabletop layouts |
| `plane_ransac.py` | vectorized seeded RANSAC plane (tilt gate parallel / perpendicular, height band, MAD refit) |
| `interop/{hse_schema,hse_reference,config,convert,grounders,lifter,planes,locator,backend,extrinsics}.py` | teammate-API interop (section above; `configs/perception/interop.yaml`) |
| `interop/hsv_ransac.py` | opt-in `hsv_ransac` backend + `RansacPlaneLifter` (`configs/perception/hsv_ransac.yaml`) |
| `steps.py` | perception step images + data for any backend (`configs/perception/steps.yaml`) |
| `capture/{isaac_scene,live,rtx_capture,grid,labels}.py` | Isaac patches (camera, key light, materials, props), live grab from a SonicTracker (+ per-frame guard, normals), capture loop, capture plan + case geometry, segmentation labels |
Scripts: `scripts/perception/{capture_rtx_frames.py, render_twin_frames.py, make_m3b_report.py, make_m3b_clip.py, run_m3b.sh}`;
071 / 068 / C3p: `scripts/perception/{capture_tabletop_frames.py, eval_tabletop.py, eval_calib_pelvis.py, make_tabletop_report.py, run_m3b_tabletop.sh}`;
interop: `scripts/perception/{eval_hse_interop.py, run_external_grounder.py}` (CPU, existing captures).

## Caveats (read before using numbers)
- `oracle` = **oracle segmentation** (renderer instance ids) + exact sim depth: an upper bound, not a perception result.
- Learned results are "detector on Isaac RTX / MuJoCo renders of a simple scene", not real-world claims.
- Isaac's URDF import drops the button URDF colours (cap rendered wall-grey); the capture binds a red cap / light wall
  material and adds a frontal key light (`capture.*` in the config). Request filed with `sim`.
- Extrinsics guard (068): in two early spike runs (before the capture edited the stage after env creation) the rendered
  torso camera differed from the FK mount by 0.6 deg / 3.2 mm (run with a 2nd overview camera) and 0.018 deg / 0.48 mm
  (single camera). Button captures now agree to 0.000 deg / 0.012 mm. The tabletop capture (no stage edit after creation)
  shows 0.017 deg / 0.464 mm again, inside the guard, which biases the table height by 0.8 mm (0.01 mm with Isaac's own
  camera pose). Not root-caused, so the check runs on **every
  frame** in `LiveTorsoCamera.grab` (`extra["extrinsics_dev"] = {pos_mm, rot_deg, ok}`, capture log warning, summary
  `extrinsics_flagged`), and every camera-using backend adds an `extrinsics_guard` warning to `PerceptionResult.errors`
  when the frame exceeds `capture.max_extrinsic_dev_{deg,mm}` (recomputed from `sim_camera_w` for older frames).
- Normals: Isaac's `normals` annotator returns world-frame normals (verified against GT: median 0.001 deg); `live.grab`
  stores them in the camera frame (`SceneObservation.normals`). The twin has no normals.
- Only one instance per class is returned by learned masks. Learned prompts cover button, marker, mug, box, ball and
  table; without a query only `learned.default_classes` (button) are detected, so the `block` props are found by
  `gt`/`oracle` only.
- `reachable` for buttons is the 037 verdict after the standard forward approach (issue 143,
  `scene_graph.button_reach_after_approach`); other classes stay `None`. 071 tabletop targets carry the 037 verdict
  (`GraspTarget.reachable`). All tabletop objects are out of 037 reach from the sim's spawn.
- Monocular depth (`learned`) misses 071 (grasp p95 131 mm) and C3p (pelvis error 0.5-1.8 m).
- The twin's RGB matches RTX in mean colour but not in shading detail (no RTX global illumination / tone mapping).

## Robot sensors (`sensors/`): one registry, REAL first, SIM twin

`library/sensors.yaml` is the single source of every G1 sensor (all but the microphone): tool text, arguments, rate,
thresholds, the real transport, the automatic checks and the real planner's sensor list (`agent_real`). It is the
skill library's `sensor` category (`library/README.md`): each sensor also carries `version`, `status`,
`calibration_status` and `backend_status`, and `@register(name, mode)` also registers the reader in
`library.registry` (so `library.derive_tools` offers `read_<name>` where a backend is built).
Interface: `SensorSuite(SensorContext(mode="real"|"sim", ...)).get(name).read(**args) -> SensorReading`
(`summary` for the LLM, small `data` for tools and checks, `values` / `images` for the UI card, `simulated` and `notes`
saying what is a stand-in, `error_code` on failure; never raises). Checks: `run_check(name, suite)` (`passed` None
when a sensor is missing: never a silent pass). `SensorSuite.names()` leaves out sensors whose backend for the mode is
declared `new`; the real planner offers `SensorsConfig.real_agent_sensors()` (also without the Inspire hand sensors
while `agent_real.connect_hands` is false). Every sensor is also callable as a library entry by its tool name through
`library.call_entry` (`call_entry("read_imu", "real", ctx)`).

| sensor | REAL (first-class) | SIM twin |
|---|---|---|
| `camera` | live D435i from PC2's `rs_stream_server.py` (TCP, `rs_stream_source`; pose from lowstate when connected, else the stance, stated) or a robot capture (`real.capture.frame_from_capture`) | camera perceiver `fresh_frame` (none with gt) |
| `lidar` | Livox MID-360 (`lidar.real` of `library/sensors.yaml`): its UDP point packets (Livox SDK2 format, port 56301) parsed in pure Python by `sensors/livox.py`, receive-only (nothing is sent to the LiDAR). Route `auto`: bind on this computer, else `livox_dump.py` (stdlib only) streamed over ssh to `AH_ROBOT_PC2`. Points go to `robot_base` by torso FK on the measured joints + pelvis IMU and the mount (URDF xyz / pitch + roll pi, **not measured**); own body box dropped. Reading: per-sector nearest obstacle, walk corridor ahead (`nearest_surface_ahead_m`, `table_edge_ahead_m` / `table_top_z_m`, obstacles), `floor_z_m` (about 0 when the transform is right; noted otherwise), points/s, top-down plot. **Not yet read on the robot** (backend still `new` for the real planner) | Isaac `lidar_points()` if the runtime has it, else rays cast from the URDF head mount (not measured) on the scene boxes; nearest obstacle per 45 deg sector + top-down plot |
| `imu` | `rt/lowstate` pelvis IMU + `rt/secondary_imu` torso (else waist FK) | root pose + FK; gyro from `root_angvel` when tracked |
| `joint_encoders` | `rt/lowstate` q / dq / tau_est / temperature; palms by `adapter.fk` (pelvis z from config) | `robot_state()`; torques only if exposed; temperature nominal (simulated) |
| `odometry` | `real.leg_odometry.LegOdometry` on `rt/lowstate` joints + pelvis IMU (stance-foot anchoring; drifts), kept in the context so successive reads integrate | root pose (exact) relative to the first read |
| `hand_force` | Inspire `FORCE_ACT` via `real.gripper.InspireHand.forces` (no palm channel; counts/N not measured; read-only probe 2026-12-10: open idle hands read -24..236 counts, hence `contact_n` 3 N) | Inspire fingertip links from `configs/real/inspire_hand_model.yaml` when the runtime has `hand_contact_forces()`; until the Inspire asset lands, the current hand's wrist contact as palm, fingers None (said in `notes`) |
| `hand_angles` | Inspire `ANGLE_ACT` + `real.gripper.width_of` | `hand_joint_closing()` if present, else fixed fingers (None) |
| `battery` | the lowstate source's `battery` block (not subscribed yet: `SENSOR_NOT_CONNECTED`) | nominal values, all simulated |
| `speaker` | output only, injected `real["speaker"](text)` | text recorded |

Real sources (`sensors/real.py`): `real_sensor_context(capture, iface=..., hands=...)` builds them from a capture
(the planner's existing transport), live DDS read like `scripts/real/robot/capture_lowstate.py`
(`unitree_lowstate_source`, `unitree_secondary_imu_source`; robot-side python only, not run in tests) and
`real.gripper.InspireHand` (reused, not duplicated); `real_sensor_context(lidar=True)` adds the head LiDAR
(`livox_lidar_source`; helpers `lidar.torso_pose_rb`, `sensor_to_base`, `drop_self`, `floor_height`, `corridor_ahead`).
Live check of the LiDAR (read-only): `.envs/sonic/bin/python scripts/real/lidar_probe.py --reads 5 [--lowstate]`
prints points/s, the floor height for the configured mount and for roll 0, and the corridor. Users: the sim agent loop (`read_<name>` tools,
`agent.loop` + `orchestrator.agent_env.SkillToolEnv.read_sensor`), the real planner (`real.claude_agent`), the UI
(`orchestrator.sensor_calls.reading_sensor_call`: force bars, IMU level, LiDAR plot).

## Requests from other modules

- **UI sensor cards** (`orchestrator/sensor_calls.py`, `sensor_call` events; wave6/ui-pipeline-design): the chat draws
  each perception call's masks and boxes over the camera image. Two small additions would let a live run show the
  backend's own masks instead of the projected 3D estimates: (1) `localize_tabletop` keeping each candidate's mask
  and detector box (e.g. `TabletopResult.masks: {object_id: bool array}`, `boxes: {object_id: [u0, v0, u1, v1]}`),
  exposed by the perceiver as `last_stage_info["masks"]`; (2) `tools.locate` returning the chosen detection's `bbox`
  (and `_mask`, underscore = not sent to the model). The UI reads both when present and needs no other change.

## Extending this module
- **New backend.** Subclass `backends.base.BackendBase` (or `backends.sensing.SensingBackend` for a new mask/depth
  source) and implement `observe_detailed(sim_state, query=None) -> PerceptionResult` and `describe()`; `observe` comes
  from the base class. Register it with `@register_backend("<name>")` in a module imported by `backends/__init__.py`
  (then it appears in `available_backends()` and in the comparison sweeps), or add it to
  `backends.base.OPTIONAL_BACKENDS` as `"module:factory"` to keep it opt-in. Add the name to `config.BackendName`,
  put its tunables in `configs/perception.yaml` (or a file under `configs/perception/`) with a pydantic model, and add a
  test in `tests/unit/test_perception_backends.py` style on `PerceptionFrame.synthetic_example()` /
  `synthetic.synthetic_frame`. `tests/unit/test_perception_contract.py` checks the shared contract.
- **Contract to keep.** Return a `SceneGraph` in `robot_base` (objects sorted by id, JSON <= 2 KB); a missed object is
  absent, never a guess; a backend that cannot run raises `AHError(PERCEPTION_FAILED)`; non-fatal issues go to
  `PerceptionResult.errors` with `detail.severity="warning"` (use `guard_warnings` / `visibility_warnings`).
  Downstream code (agent, orchestrator) must not depend on a specific backend.
- **New learned model.** Add a lazy loader under `models/` (offline via `models/hub.py`), its model id in
  `learned.*`, and prompts for new classes in `learned.prompts` (plus `objects.<id>` metadata for colour/shape/extents).
- **New Grounder for the teammate API.** Implement their `Grounder` Protocol in `interop/grounders.py` and wrap it with
  `interop.make_grounder_backend(cfg, grounder)`; tests go in `tests/unit/test_perception_interop.py`.
