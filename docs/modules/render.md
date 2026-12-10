# render: MuJoCo EGL offscreen replay

`src/agentic_humanoids/render/`. **Env:** `.envs/sonic` (mujoco, imageio-ffmpeg, Pillow) with a GPU for EGL:
`MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 CUDA_VISIBLE_DEVICES=<gpu>`. The job runner sets `MUJOCO_GL=egl`.
OSMesa did not work in our tests. The interface is pure numpy, and there is no physics: this is kinematic replay
only.

## Purpose

This module renders small headless mp4 clips of G1 motions for demos, failure analysis and eval videos. It can
show a translucent reference "ghost", primitive scene objects and text overlays. It is the debug / preview video
path; videos of Isaac runs are recorded by the Isaac RTX cameras (`sim.cameras`, see [sim.md](sim.md)).

## How it works

For each frame it sets the free-joint qpos (`root_pos`, `root_quat` wxyz) and the 29 joint angles (MuJoCo order)
on the G1 MJCF from SONIC's assets, runs `mj_kinematics` only, and draws the robot with a camera that follows the
smoothed root xy. Optional extras: a ghost robot (second copy, alpha 0.35, green), mocap scene objects, and a
time/label/phase overlay. Frames are encoded to H.264 mp4 at 25 fps by default (cap 30), with crf 28, which gives
clips of about 100-150 KB.

## Public interface (`from agentic_humanoids.render import ...`)

| Function | Purpose |
|---|---|
| `render_motion(q, root_pos, root_quat, fps, out_path, scene_objects=None, camera=None, size=(320, 240), *, label="", phases=None, out_fps=None, object_travel=None, title=None, bar=None, lookat=None, config=None) -> str` | one motion -> mp4 |
| `render_compare(ref, executed, out_path, scene_objects=None, camera=None, size=(320, 240), *, ghost_root="ref" \| "executed", label="", phases=None, out_fps=None, object_travel=None, bar=None, title=None, config=None) -> str` | executed robot + ghost of the reference |
| `render_telemetry(npz_path, out_path, scene_objects=None, camera=None, size=(320, 240), *, label="", out_fps=None, ghost=True, config=None) -> str` | replay a `telemetry.npz` (required `t, q, root_pos, root_quat`; optional `q_ref`, `bodies_pos`, `button_travel`, `joint_names`) |
| `render_canonical(motion, out_path, scene_objects=None, label="", **kw) -> str` | CanonicalMotion wrapper (phase overlay, target sphere) |
| `render_frames(primary, ghost=None, *, fps_out=None, ..., show_time=True, config=None) -> (frames, fps)`, `side_by_side(clips, out_path, fps, titles=None, crf=28, font_size=12)` | frame arrays, horizontal concatenation |
| `fk_body_positions(q, root_pos, root_quat, body_names, cfg=None)` | MuJoCo FK of MJCF bodies, no rendering |
| `scene.build_robot_spec(cfg)`, `scene.hand_points(model, side)`, `scene.dex3_hand_geoms(side)` | render robot with the configured hand; hand vertices in the wrist frame; Dex3 offsets from `main.urdf` |
| `dc27_to_29`, `reorder_joints`, `MJ_JOINT_ORDER`, `quat_*`, `MotionArrays`, `write_video` | helpers |
| `tracking_plots.plot_tracking(tel, out_path, *, ee_body=..., title=None, vmax_deg=30.0, dpi=110)`, `tracking_plots.tracking_series(tel)` | joint-error heat map, hand error and pelvis drift for one run (matplotlib Agg) |
| `smpl_skeleton.render_skeleton(...)`, `smpl_skeleton.render_skeleton_vs_robot(...)`, `load_dc_results`, `skeleton_world` | SMPL-22 skeleton of a raw DreamControl `results.npy` sample |
| `config.load_config(overrides=None)` | defaults < `configs/render.yaml` < overrides (plain dict) |

A scene object is a dict: `{"name", "type": box|sphere|cylinder|capsule, "pos", "size", "rgba", "quat" (wxyz),
"travel_axis"}`. `object_travel={"button": (T,) metres}` slides an object along its axis.
`render_telemetry` does this automatically for an object named `button`.

```python
import numpy as np
from agentic_humanoids.render import render_motion
T = 40; q = np.zeros((T, 29)); pos = np.tile([0, 0, 0.793], (T, 1)); quat = np.tile([1., 0, 0, 0], (T, 1))
render_motion(q, pos, quat, 20, "runs/render/stand.mp4", label="standing",
              scene_objects=[{"name": "wall", "type": "box", "pos": [0.8, 0, 1.0], "size": [0.02, 1, 1]}])
# -> 'runs/render/stand.mp4'  (2 s at 25 fps, about 8 KB)
```

## Configs read

`configs/render.yaml` (`mjcf`, `hand`, `dex3_urdf`, `dex3_rgba`, `size`, `out_fps`, `max_out_fps`, `crf`, `camera`, `ghost`,
`overlay`, `max_clip_bytes`). It is read as a plain dict (no `config_version`, no pydantic validation); if the file is
missing or unreadable the built-in defaults are used silently.

`hand: dex3` (default) draws the Dex3 hand that SONIC's Isaac G1 carries: the MJCF "rubber hand" on each
`<side>_wrist_yaw_link` is replaced by the 8 Dex3 link STLs as fixed visual geoms at the `urdf/g1/main.urdf` offsets.
No joints are added (nq stays 36), so FK body positions do not change. The Dex3 fingertip reaches 0.217 m ahead of the
wrist, 43.6 mm further than the rubber hand, so presses replayed with `rubber` look like misses. `hand: rubber` keeps
the MJCF as shipped.

## Tests

```bash
.envs/sonic/bin/python -m pytest -m "not sim and not gpu" tests/unit/test_render_math.py tests/unit/test_render_dex3.py \
  tests/unit/test_render_tracking_plots.py tests/unit/test_smpl_skeleton.py
AH_ISOLATE=bwrap scripts/remote/clifford/run_job.sh <idle gpu> logs/render_tests.log \
  .envs/sonic/bin/python -m pytest -q -m gpu tests/unit/test_render_smoke.py tests/unit/test_render_dex3.py
.envs/sonic/bin/python -m pytest --doctest-modules src/agentic_humanoids/render
```

## Scripts

`scripts/render/`: `export_dc_motion.py` (trajgen; DC `*_n.pkl` -> `.npz`), `make_phase0_M1.py`, `make_phase0_M1_compare.py`,
`run_phase0_M1.sh [index]` (see `scripts/render/README.md`).

## Limitations

* Kinematic replay only: the video shows exactly the recorded states, not a new simulation. Since wave 2 every frame
  says so (top-right label: `KINEMATIC REPLAY - no physics`, `REFERENCE MOTION PREVIEW - not simulated` or
  `MuJoCo kinematic render - no physics`; `render_frames(kind_label=...)`), and videos of Isaac runs come from the
  Isaac RTX cameras (`sim.cameras`, `<run>/video/`); this module is the debug / preview path.
* `traj.npz` files from SONIC's own eval store joints in **Isaac Lab order**, so always call `reorder_joints`.
* `render_telemetry` has no reference root, so the ghost is posed at the executed root. This isolates joint
  tracking error. Use `render_compare(ghost_root="ref")` to show drift.
* SONIC's motion library uses xyzw quaternions; convert with `quat_xyzw_to_wxyz`.
* A gif is written only if no mp4 encoder exists.
