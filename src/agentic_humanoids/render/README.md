# render — MuJoCo EGL offscreen replay

**Env:** `.envs/sonic` (mujoco 4.0.1, imageio-ffmpeg, Pillow). **GPU:** an idle GPU via `scripts/remote/clifford/run_job.sh` (`AH_ISOLATE=bwrap` so EGL sees only that GPU), `MUJOCO_GL=egl`
(OSMesa does not work on this host; no Isaac RTX rendering). Pure numpy interface; no physics (kinematic replay only).

## What it does
Sets the free-joint qpos (`root_pos`, `root_quat` wxyz) and 29 joint angles (MuJoCo order = `g1_29dof_rev_1_0.xml`
order = `CanonicalMotion.joint_names`) on the G1 MJCF, draws it with a tracking camera on the MJCF ground plane, adds optional
primitive scene objects, a time/label/phase text overlay, and encodes H.264 mp4 (imageio-ffmpeg; gif fallback only if no encoder).

**Debug / preview renderer, not the run video.** Videos of Isaac runs come from the Isaac RTX cameras
(`sim.cameras`, `<run>/video/`). Every frame rendered here carries a white-on-red label, top-right, saying what it is
(`render.overlay`, constants in `common.video_labels`): `KINEMATIC REPLAY - no physics` for replays of recorded runs
(`render_telemetry`, `render_compare`, `core.replay_frames`), `REFERENCE MOTION PREVIEW - not simulated` for references
before tracking (`core.preview_frames`), and `MuJoCo kinematic render - no physics` by default (`render_frames(...,
kind_label=...)`; `None` removes it).

## Public interface (`from agentic_humanoids.render import ...`)
| Function | Purpose |
|---|---|
| `render_motion(q, root_pos, root_quat, fps, out_path, scene_objects=None, camera=None, size=(320,240), *, label="", phases=None, out_fps=None, object_travel=None, title=None, bar=None, lookat=None, config=None) -> str` | one motion -> mp4 |
| `render_compare(ref, executed, out_path, scene_objects=None, camera=None, size=(320,240), *, ghost_root="ref"\|"executed", label, phases, out_fps, object_travel, bar, title, config) -> str` (`ref`/`executed` are `MotionArrays` or dicts) | executed robot + translucent green ghost of reference |
| `render_telemetry(npz_path, out_path, scene_objects=None, camera=None, size=(320,240), *, label="", out_fps=None, ghost=True, config=None) -> str` | reads `telemetry.npz` via `core.load_telemetry` (required `t, q, root_pos, root_quat`; optional `q_ref, bodies_pos, button_travel, joint_names` - `q`/`q_ref` are reordered to MuJoCo order by `joint_names`) |
| `render_frames(primary: MotionArrays, ghost=None, *, fps_out=None, scene_objects, object_travel, label, phases, title, bar, camera, size, lookat, show_time=True, config, kind_label=KINEMATIC_LABEL) -> (frames, fps)` | returns `(N,H,W,3)` uint8 frames + output fps; `core.preview_frames` / `core.replay_frames` = the same with the preview / replay label |
| `side_by_side(clips, out_path, fps, titles=None, crf=28, font_size=12) -> str` | horizontal concat of frame arrays |
| `fk_body_positions(q, root_pos, root_quat, body_names, cfg=None)` | MuJoCo FK of MJCF bodies, no rendering (model cached per config) |
| `scene.build_robot_spec(cfg)`, `scene.apply_hand(spec, cfg)`, `scene.dex3_hand_geoms(side)`, `scene.hand_points(model, side)` | robot MjSpec with the configured hand; Dex3 offsets from `main.urdf`; hand vertices in the wrist frame |
| `render_canonical(motion, out_path, scene_objects=None, label="", **kw) -> str` | convenience wrapper (phases overlay, target sphere) |
| `dc27_to_29`, `reorder_joints(q, src_names, dst_names=MJ_JOINT_ORDER)`, `MJ_JOINT_ORDER`, `quat_normalize`, `quat_xyzw_to_wxyz`, `quat_wxyz_to_xyzw`, `quat_slerp_resample`, `rotmat_to_quat_wxyz`, `quat_rotate`, `MotionArrays`, `write_video(frames, out_path, fps, crf=28)` | helpers (exported from the package) |
| `config.load_config(overrides: dict \| None = None)`, `config.mjcf_path(cfg)` | built-in defaults < `configs/render.yaml` < overrides (plain dict, not a pydantic model) |
| `scene.Scene`, `scene.hand_mode(cfg)`, `HAND_MODES`, `NQ_ROBOT` = 36 | MuJoCo scene used by the renderer |
| `tracking_plots.plot_tracking(tel, out_path, *, ee_body="right_wrist_yaw_link", title=None, vmax_deg=30.0, dpi=110) -> Path`, `tracking_plots.tracking_series(telemetry)` | issue 057: joint-error heat map, hand error (world vs pelvis-relative) and pelvis drift for one run (matplotlib, Agg); the series are pure numpy |

Scene object: `{"name","type": box|sphere|cylinder|capsule,"pos":[x,y,z],"size":[...],"rgba":[...],"quat":wxyz,"travel_axis":[...]}`.
`object_travel={"button": (T,) metres}` slides an object along its `travel_axis`; `render_telemetry` does this automatically
for an object named `button` using `button_travel`.

## Example
```python
import numpy as np
from agentic_humanoids.render import render_motion
T = 40; q = np.zeros((T, 29)); pos = np.tile([0, 0, 0.793], (T, 1)); quat = np.tile([1., 0, 0, 0], (T, 1))
render_motion(q, pos, quat, 20, "/tmp/stand.mp4", label="standing",
              scene_objects=[{"name": "wall", "type": "box", "pos": [0.8, 0, 1.0], "size": [0.02, 1, 1]}])
# -> '/tmp/stand.mp4'  (2 s at 25 fps, ~8 KB)
```

## Conventions / gotchas
- Quaternions wxyz (MuJoCo qpos order). SONIC motion-lib is xyzw: use `quat_xyzw_to_wxyz`.
- `traj.npz` files from the SONIC eval store `joint_names` in **IsaacLab order**, not MuJoCo order: always `reorder_joints`.
- DreamControl 27 -> 29: zeros at indices 13, 14 (`dc27_to_29`); the +0.035 m z fix is applied once by the adapter (`adapter.root.reground`, called by the importer), not by render; raw DC `*_n.pkl` arrays rendered directly are 0.035 m low.
- `render_telemetry` has no reference root, so the ghost is posed at the executed root (isolates joint tracking error).
- Different input / output fps: inputs are resampled by time (lerp + slerp); output fps defaults to 25 (cap 30).
- Config: `configs/render.yaml` (`mjcf`, `hand`, `dex3_urdf`, `dex3_rgba`, `size`, `out_fps`, `max_out_fps`, `crf`, `camera.{track,distance,azimuth,elevation,lookat_z,smooth_s}`, `ghost.{alpha,rgb}`, `overlay.{font_size,text_rgb}`, `max_clip_bytes`). Read by `config.load_config` as a plain dict; it has no `config_version`, and a missing or unreadable file silently falls back to built-in defaults.
- **Hand geometry (`hand: dex3 | rubber`, default `dex3`).** SONIC's Isaac G1 (`urdf/g1/main.urdf`) carries the Dex3 hand
  on fixed joints (visual = collision STLs); the MJCF ships a shorter "rubber hand". `dex3` uses MjSpec to delete
  `<side>_rubber_hand` on `<side>_wrist_yaw_link` and adds the 8 Dex3 STLs per side (palm, thumb_0-2, index_0-1,
  middle_0-1) as fixed visual-only geoms on that body with the URDF offsets. No bodies or joints are added (nq stays 36;
  do **not** use `g1_29dof_with_hand_rev_1_0.xml`, nq 50 scrambles the joint order), so FK body positions are
  identical for both modes. `rubber` = the MJCF as shipped (old behaviour, `load_config({"hand": "rubber"})`).
  Measured: fingertip extreme 0.217 m ahead of the wrist (rubber 0.1733 m, +43.6 mm); FK of the recorded demo run
  `runs/demo/e2e/20261123T193008Z` vs the Isaac `wrist_pos` max 0.028 mm, `wrist_quat` max 0.0002 deg; at the E3 peak
  (idx 1484, travel 10.0 mm) the Dex3 mesh reaches 11.0 mm past the rest face inside the cap footprint (still:
  `runs/demo/dex3_check_E3.png`). `dex3_rgba` overrides the URDF black.

## SMPL-22 skeleton of raw DreamControl samples (ticket 026.2)

`agentic_humanoids.render.smpl_skeleton` renders one OmniControl sample from a DreamControl `results.npy`
(HumanML3D frame, human scale) as a capsule skeleton (22 joints, 21 bones of the t2m chain) with the spatial hint targets
as red spheres, after the shared `frames.world_from_hml3d` transform (identical to DreamControl's retarget `rot_mat`).

| Function | Purpose |
|---|---|
| `load_dc_results(path, idx)` | `(joints (T,22,3), hint (T,22,3), hint_mask (T,22))` in the HumanML3D frame (the file is a pickle: only our own or shipped files) |
| `skeleton_world(points_hml)` | HumanML3D -> robot world |
| `render_skeleton_frames(joints_w, hint_w, hint_mask, fps, size)` | frames `(T,H,W,3)` uint8 |
| `render_skeleton(results_path, idx, out_path, size=(320, 240), fps=20.0)` | mp4 of the sample |
| `render_skeleton_vs_robot(results_path, idx, motion_npz, out_path, size=(320, 240))` | side by side: human sample, retargeted G1 `CanonicalMotion` |

```bash
CUDA_VISIBLE_DEVICES=<gpu> MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 .envs/sonic/bin/python -c "
from agentic_humanoids.render.smpl_skeleton import render_skeleton_vs_robot
render_skeleton_vs_robot('submodules/DreamControl/TrajGen/sample/Button_Press_sim/results.npy', 0,
                         'runs/adapter/shipped/Button_Press/0_n.npz', 'runs/render/skeleton_vs_g1.mp4')"
```
Measured: both clips of Button_Press sample 0 (215 frames, 320x240 per panel) in 6.8 s wall on one RTX 6000 Ada.
Known issue: the skeleton panel's ground plane does not show (cosmetic). Tests: `tests/unit/test_smpl_skeleton.py`
(chain shape, transform round trip, hint-marker transform within 1e-6 m on the shipped sample; EGL smoke test with `MUJOCO_GL=egl`).

## Tests / demo
```bash
.envs/sonic/bin/python -m pytest -m "not sim and not gpu" tests/unit/test_render_math.py tests/unit/test_render_dex3.py tests/unit/test_render_tracking_plots.py tests/unit/test_smpl_skeleton.py   # CPU
AH_ISOLATE=bwrap scripts/remote/clifford/run_job.sh <idle gpu> logs/test_render_gpu.log \
  .envs/sonic/bin/python -m pytest -q -m gpu tests/unit/test_render_smoke.py tests/unit/test_render_dex3.py        # EGL
.envs/sonic/bin/python -m pytest --doctest-modules src/agentic_humanoids/render
bash scripts/render/run_phase0_M1.sh 0        # -> internal/results/phase0_M1_completed.mp4 + runs/render/phase0_M1_numbers.json
```
`run_phase0_M1.sh` pins `CUDA_VISIBLE_DEVICES=8` itself (it does not go through `run_job.sh`), needs
`runs/trajgen/baseline/...` and `runs/compat_investigation/experiment/run4_raw_fixheight/traj.npz`, and writes its clip
into the git-ignored `internal/results/`. Other scripts in `scripts/render/`: `export_dc_motion.py <src.pkl> <dst.npz>`
(trajgen), `make_phase0_M1.py`, `make_phase0_M1_compare.py` (see `scripts/render/README.md`).

Files: `core.py` (API, `load_telemetry`), `canonical.py` (`render_canonical`), `scene.py` (MuJoCo scene, ghost, hand, FK),
`overlay.py` (`draw_overlay`), `video.py` (`write_video`), `joints.py`, `quat.py`, `config.py`, `smpl_skeleton.py`,
`tracking_plots.py`.

## Extending this module
- New drawing features go in `core.py` / `scene.py` / `overlay.py`; new defaults go in `configs/render.yaml` and the
  `_DEFAULT` dict in `config.py` (keep both in sync). Export new public functions from `__init__.py`.
- Tests: CPU maths in `tests/unit/test_render_math.py` (or a new `tests/unit/test_render_<topic>.py`), EGL rendering under
  the `gpu` marker (`tests/unit/test_render_smoke.py`), and a docstring example (mark GPU-only lines `# doctest: +SKIP`).
- Contracts: inputs are pure numpy in MuJoCo joint order with wxyz quaternions (convert xyzw and Isaac Lab order before
  calling); rendering is kinematic only and headless (`MUJOCO_GL=egl`, never a viewer); FK body positions must not
  depend on the `hand` mode (nq stays 36).
