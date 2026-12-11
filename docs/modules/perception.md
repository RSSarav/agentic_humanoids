# perception: torso RGB-D camera -> 3D targets -> scene graph

`src/agentic_humanoids/perception/`. **Env:** the core (camera model, waist FK, localization, scene graph, `gt`
and `oracle` backends, runner, calibration) is pure numpy + pydantic and runs in any env. Isaac RTX capture needs
`.envs/sonic` plus one GPU inside the one-GPU bubblewrap namespace (`AH_ISOLATE=bwrap`). The learned backends
need `.envs/sonic` (transformers) and models under `HF_HOME`, loaded offline. The MuJoCo twin needs
`MUJOCO_GL=egl` plus a GPU.

## Purpose

This module turns what the robot's torso camera sees into a compact **scene graph** (`schemas.scene.SceneGraph`,
frame `robot_base`) that the agent picks objects from, plus world-frame targets for re-grounding. The method is a
**backend chosen by config** (`configs/perception.yaml: backend`), so the same pipeline runs on ground truth,
oracle sensing, learned models or a mix, and each is compared against simulator ground truth.

## How it works

1. **Images.** The primary source is an Isaac RTX camera on `torso_link`: 640x480, fx = fy = 615, cx = 320,
   cy = 240, mounted at (0.08, 0, 0.42) m and pitched 5 deg down. It produces RGB, z-depth, normals and instance
   segmentation. The fallback is a MuJoCo EGL twin with the same camera config and appearance.
2. **Extrinsics** are recomputed for every capture as
   `T_world_cam = T_world_pelvis(sim) * FK_waist(q) * T_torso_cam(config)`. A per-frame guard compares this with
   Isaac's rendered camera pose.
3. **Backends.** Each implements `observe(sim_state, query=None) -> SceneGraph`:

   | backend | mask from | depth from |
   |---|---|---|
   | `gt` | simulator object poses (no sensing) | - |
   | `oracle` | renderer segmentation ids (an upper bound) | sensor z-depth |
   | `hybrid` | OWLv2 (or Grounding DINO) box -> SAM 2.1 mask | sensor z-depth |
   | `learned` | OWLv2 -> SAM 2.1 | Depth-Anything-V2 Metric-Indoor (monocular) |
   | `hsv_ransac` (opt-in) | HSV colour mask (teammate-API pipeline) | sensor z-depth + RANSAC plane |

   `available_backends()` lists the first four; `hsv_ransac` is selected only by name (`backends.base.OPTIONAL_BACKENDS`).

4. **Localization** (`localize.py`): reject depth outliers (MAD), back-project the mask pixels, fit a plane
   iteratively, and orient the normal toward the camera. The centroid is the face centre. Too few pixels gives
   `PERCEPTION_FAILED`. Partial visibility and truncation add **warnings**.
5. **Scene graph**: objects sorted by id, with centroid and normal in `robot_base`, horizontal `distance_m`,
   `bearing_deg`, colour, `visible_fraction` and an AABB `extents`. The JSON is at most 2 KB.
6. **Tabletop** (`localize_tabletop.py`): table plane, class-rule centres (box, cylinder, sphere), and side and top
   grasp targets with a reachability flag. With `tabletop.raised_support`, an object on a stand is measured from its
   own bottom (`GraspTarget.support_z`, also in `to_dict()`), not from the table.
7. **Perceived pelvis** (`pelvis_pose.py`, condition C3p): estimates the pelvis from a landmark with a known pose
   (a wall fiducial or the button cap) and feeds the orchestrator's `perception_pose`.
8. **Camera-only grounding of the sort** (P1): a head-camera preset (`camera_preset=g1_head_d435`, the real G1 D435
   mount, 848x480), multi-instance ids `<class>_<colour>` in the learned, grounder and `hsv_ransac` mask sources
   (`instances.py`), `hsv_ransac` on tabletops (HSV masks + RANSAC table + the 071 rules), a size check (opt-in, on for the sort) that drops
   robot-hand blobs, `reachable` in the tabletop scene graph, and the agent tools `locate(phrase)` / `inspect(object_id,
   question)` (`tools.py`). Measured: 54 / 54 cubes, centroid p95 0.57 mm (oracle) and 0.92 mm (hsv_ransac) on 18
   captures; learned 0 / 54 (monocular depth about 1 m off). Details: the module README, section P1.

## Public interface

```python
from agentic_humanoids.perception import load_perception_config, make_backend, PerceptionFrame, require_object
cfg = load_perception_config(["backend=oracle"])          # load_perception_config(overrides: list[str] | None = None)
# P1: load_perception_config(["camera_preset=g1_head_d435"]); perception.tools.locate(frame, phrase, cfg) -> dict;
#     perception.tools.inspect(frame, question, point_w, cfg, vlm=...) -> {"answer", "reason", ...}
# wave6: perception.trace.write_perception_trace(frame, tabletop_result, out_dir, source="perceive", rel_to=run_dir) -> record
#        (frame / depth / overlay / mask_<id> JPEGs + trace.json: pixel centroid, depth, 3D point in camera / world /
#        robot_base, grasp, evaluation-only error); perception.container_check.check_placed(rgb, depth, K, T_world_cam,
#        object_color, container_color, cfg.tools.verify_placed) -> {"verdict": "inside" | "not_inside" | "unsure", ...};
#        cfg.workspace_camera (world-fixed RGB-D camera of the check; capture.live.LiveWorkspaceCamera in Isaac)
frame = PerceptionFrame.load("runs/perception/m3b/rtx/frames/f004.npz")   # a captured frame (sim_state)
graph = make_backend(cfg).observe(frame, query="button")  # make_backend(cfg, name: str | None = None) -> SceneGraph
btn = require_object(graph, "button_1")                   # raises AHError(PERCEPTION_FAILED) if not perceived
result = make_backend(cfg, "hybrid").observe_detailed(frame)   # + world targets, errors/warnings, timings
```

Example output (`oracle`, button 1.0 m ahead at z 1.1 m, 361 B JSON):

```json
{"schema_version":"1","stamp_s":3.2,"frame":"robot_base","objects":[{"object_id":"button_1","class":"button",
 "color_name":"red","centroid":[1.0002,-0.0023,1.1002],"extents":[0.0002,0.0749,0.0742],"normal":[-1.0,0.0025,0.0],
 "distance_m":1.0002,"bearing_deg":-0.13,"reachable":true,"visible_fraction":0.94}],"robot":{"pelvis_height":0.7614,"heading_rad":-0.0112}}
```

Other entry points: `estimate_from_mask(mask, depth, K, T_world_cam, LocalizeConfig, ...) -> TargetEstimate`,
`build_scene_graph(estimates, pelvis_w, stamp_s)`, `camera_pose_world(pelvis_w, q29, CameraConfig) -> Pose`,
`perceiver.BackendPerceiver(backend, frame_source, query=None).perceive()` (used by API-3), `capture.live.LiveTorsoCamera`,
`localize_tabletop.localize_tabletop(frame, cfg, backend)`, `pelvis_pose.make_pelvis_pose_provider(...)`,
`render_twin.MujocoTwin`, and `synthetic.synthetic_frame` (exact numpy RGB-D for tests).

Teammate perception API (`perception.interop`; their repo `submodules/humanoid_skill_execution`, commit c14f5de, is
read-only and never imported at runtime). It provides their `FrameSource`, `Grounder`, `Lifter`, `PlaneEstimator` and
`TargetLocator` on our components, plus converters to and from their `RGBDFrame` / `TargetResult`:

```python
from agentic_humanoids.perception.interop import PipelineTargetLocator, load_interop_config
icfg = load_interop_config()                                  # configs/perception/interop.yaml
loc = PipelineTargetLocator("oracle", lambda: frame, cfg, icfg)   # base frame from interop.yaml: pelvis (DreamControl's)
r = loc.locate("button", icfg.skill_spec("button_press"))      # TargetResult; never raises for perception failures
r.status.value, r.to_target_loc(allow_out_of_distribution=True)   # ('out_of_distribution', [x, y, z, 1, 0, 0, 0])
```

`interop.HsvGrounder` (model-free colour masks) and `interop.OpenVocabGrounder` (OWLv2 / Grounding DINO + SAM 2.1) are
Grounders. `interop.make_grounder_backend(cfg, grounder)` turns any Grounder into a mask source for our backends; it is
not registered, so `available_backends()` is unchanged. `plane_ransac.ransac_plane` is a seeded RANSAC plane fit
(tilt gate, height band). It is an option only: the table fit with a mask stays the default.

Batch step (file in, file out, a separate sonic-env process):
`.envs/sonic/bin/python -m agentic_humanoids.perception --perception <backend> --frames DIR --out DIR [--query CLASS] [--set key=value ...]` writes one
`PerceptionResult` JSON per frame, `errors.jsonl` (3D error vs ground truth, split into depth and lateral parts)
and `summary.json`. `--compare` runs every variant.

Failure semantics: an object that is not detected is **absent** from the graph, and `require_object` then raises
`PERCEPTION_FAILED`. A backend that cannot run at all (missing models, no RGB) raises
`AHError(PERCEPTION_FAILED)`. Non-fatal warnings (`detail.severity == "warning"`) are `extrinsics_guard` and
`partial_visibility`.

## Configs read

`configs/perception.yaml`: `backend`, `camera` (intrinsics, mount), `camera_presets` / `camera_preset` (P1), `tools` (P1
`locate` / `inspect`), `localize`, `learned` (model ids: OWLv2
`google/owlv2-base-patch16-ensemble`, `IDEA-Research/grounding-dino-tiny`, `facebook/sam2.1-hiera-small`,
`depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf`), `hybrid`, `capture`, `objects`,
`twin`, `tabletop`, `pelvis_estimator`, `scene_graph`, and `pelvis_source` (`sim` only; `perceived` is rejected by
`make_backend`). `configs/perception/interop.yaml` (teammate-API interop only): base frame, grounder, locator, `ransac`,
`hsv`, `SkillSpec` presets. `configs/perception/hsv_ransac.yaml` (opt-in `hsv_ransac` backend) and
`configs/perception/steps.yaml` (step images, `steps.py`).

## Tests and runs

```bash
.envs/sonic/bin/python -m pytest tests/unit/test_perception_*.py --doctest-modules src/agentic_humanoids/perception -q   # CPU
scripts/remote/clifford/run_job.sh <gpu> logs/perception_twin.log .envs/sonic/bin/python -m pytest tests/gpu/test_perception_twin.py -m gpu -q
AH_ISOLATE=bwrap scripts/remote/clifford/run_job.sh <gpu> logs/perception_rtx.log .envs/sonic/bin/python -m pytest tests/sim/test_perception_rtx.py -m sim -q
scripts/perception/run_m3b.sh <gpu>            # capture 68 RTX frames + twin + all backends + numbers + clip (~8 min)
scripts/perception/run_m3b_tabletop.sh <gpu>   # tabletop, 30 deg waist-yaw calibration, perceived pelvis
.envs/sonic/bin/python scripts/perception/eval_hse_interop.py --out runs/perception/interop   # interop numbers (CPU)
```

## Limitations

* `oracle` uses renderer segmentation and exact simulator depth. It is an upper bound, not a perception result.
* Learned results come from a detector run on simulator renders of a simple scene. They make no real-world claim.
  Monocular depth (`learned`) is off by decimetres (button 3D error median 234 mm, measured).
* Learned masks return one instance per class except for `learned.multi_instance_classes` (P1: `cube`), and the
  default learned classes are buttons only. The `hsv_ransac` face path returns one object per colour query.
* P1 sort: the buckets stand beside and behind the robot, outside the head camera's view, so the sort takes them from
  the scene layout (`sort.perception.fixture_classes`). `locate` reports the tabletop class-rule centre for a graspable
  class with metadata (no table plane: the table height is the object's lowest visible points) and otherwise the median
  of the visible-surface points (biased toward the camera by up to half an object); `point` in its result says which.
* `camera_preset` is applied before the caller's `camera.*` overrides (an explicit camera field wins).
* Isaac's URDF import drops the button colours, so the capture binds materials and adds a key light. The MuJoCo
  twin matches mean colour but not RTX shading.
* `reachable` for buttons is the 037 verdict **after the standard forward approach** (tip at `benchmark.standoff_m`,
  same lateral offset and height), so a button far to the side reads unreachable. Other classes stay `None`;
  tabletop targets carry their own verdict.
* The teammate API's base frame is the pelvis and its pixel centres are integers, while ours are continuous
  (`cx_api = cx - 0.5`). Their head-camera `T_base_cam` is the real-robot D435, 30 mm and 42.6 deg from our `torso_cam`,
  and must not be applied to our frames.
* HSV grounding relies on the sim's clean, distinctive colours and has no notion of shape.
* A sub-millimetre extrinsics deviation (up to 0.017 deg / 0.46 mm) is not root-caused, so it is checked on
  every frame.
