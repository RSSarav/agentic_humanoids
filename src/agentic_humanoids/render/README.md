# render — MuJoCo EGL offscreen replay

**Env:** `.envs/sonic` (mujoco 4.0.1, imageio-ffmpeg, Pillow). **GPU:** an idle GPU via `scripts/remote/clifford/run_job.sh` (`AH_ISOLATE=bwrap` so EGL sees only that GPU), `MUJOCO_GL=egl`
(OSMesa does not work on this host; no Isaac RTX rendering). Pure numpy interface; no physics (kinematic replay only).

## What it does
Sets the free-joint qpos (`root_pos`, `root_quat` wxyz) and 29 joint angles (MuJoCo order = `g1_29dof_rev_1_0.xml`
order = `CanonicalMotion.joint_names`) on the G1 MJCF, draws it with a tracking camera on the MJCF ground plane, adds optional
primitive scene objects, a time/label/phase text overlay, and encodes H.264 mp4 (imageio-ffmpeg; gif fallback only if no encoder).

## Public interface (`from agentic_humanoids.render import ...`)
| Function | Purpose |
|---|---|
| `render_motion(q, root_pos, root_quat, fps, out_path, scene_objects=None, camera=None, size=(320,240), label, phases, out_fps, object_travel, bar)` | one motion -> mp4 |
| `render_compare(ref, executed, out_path, ghost_root="ref"/"executed", ...)` | executed robot + translucent green ghost of reference |
| `render_telemetry(npz_path, out_path, scene_objects=None, ...)` | reads `telemetry.npz` (keys `t,q_ref,q,root_pos,root_quat,bodies_pos,button_travel`) |
| `render_frames(primary, ghost=None, ...)` | same as above but returns `(N,H,W,3)` uint8 frames + fps |
| `side_by_side(clips, out_path, fps, titles)` | horizontal concat of frame arrays |
| `fk_body_positions(q, root_pos, root_quat, body_names, cfg=None)` | MuJoCo FK of MJCF bodies, no rendering (model cached per config) |
| `scene.build_robot_spec(cfg)`, `scene.apply_hand(spec, cfg)`, `scene.dex3_hand_geoms(side)`, `scene.hand_points(model, side)` | robot MjSpec with the configured hand; Dex3 offsets from `main.urdf`; hand vertices in the wrist frame |
| `render_canonical(CanonicalMotion, out_path)` | convenience wrapper (phases overlay, target sphere) |
| `dc27_to_29`, `reorder_joints`, `quat_*`, `MotionArrays`, `write_video` | helpers |
| `tracking_plots.plot_tracking(telemetry, out_png)`, `tracking_plots.tracking_series(telemetry)` | issue 057: joint-error heat map, hand error (world vs pelvis-relative) and pelvis drift for one run (matplotlib, Agg); the series are pure numpy |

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
- DreamControl 27 -> 29: zeros at indices 13, 14 (`dc27_to_29`); +0.035 m z fix is applied by the exporter, not by render.
- `render_telemetry` has no reference root, so the ghost is posed at the executed root (isolates joint tracking error).
- Different input / output fps: inputs are resampled by time (lerp + slerp); output fps defaults to 25 (cap 30).
- Config: `configs/render.yaml` (size, fps, crf, camera, ghost alpha/colour, overlay, hand).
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
| `render_skeleton(results_path, idx, out_path)` | mp4 of the sample |
| `render_skeleton_vs_robot(results_path, idx, motion_npz, out_path)` | side by side: human sample, retargeted G1 `CanonicalMotion` |

```bash
CUDA_VISIBLE_DEVICES=<gpu> MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 .envs/sonic/bin/python -c "
from agentic_humanoids.render.smpl_skeleton import render_skeleton_vs_robot
render_skeleton_vs_robot('submodules/DreamControl/TrajGen/sample/Button_Press_sim/results.npy', 0,
                         'runs/adapter/shipped/Button_Press/0_n.npz', 'internal/results/phase0_M1_skeleton_vs_g1_completed.mp4')"
```
Measured: both clips of Button_Press sample 0 (215 frames, 320x240 per panel) in 6.8 s wall on one RTX 6000 Ada.
Known issue: the skeleton panel's ground plane does not show (cosmetic). Tests: `tests/unit/test_smpl_skeleton.py`
(chain shape, transform round trip, hint-marker transform within 1e-6 m on the shipped sample; EGL smoke test with `MUJOCO_GL=egl`).

## Tests / demo
```bash
.envs/sonic/bin/python -m pytest -m "not sim and not gpu" tests/unit/test_render_math.py tests/unit/test_render_dex3.py   # CPU
AH_ISOLATE=bwrap scripts/remote/clifford/run_job.sh <idle gpu> logs/test_render_gpu.log \
  .envs/sonic/bin/python -m pytest -q -m gpu tests/unit/test_render_smoke.py tests/unit/test_render_dex3.py        # EGL
.envs/sonic/bin/python -m pytest --doctest-modules src/agentic_humanoids/render
bash scripts/render/run_phase0_M1.sh 0        # -> M1 comparison clip + runs/render/phase0_M1_numbers.json
```
Files: `core.py` (API), `scene.py` (MuJoCo scene, ghost, FK), `overlay.py`, `video.py`, `joints.py`, `quat.py`, `config.py`.
