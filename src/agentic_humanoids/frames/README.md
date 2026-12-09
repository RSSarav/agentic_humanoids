# frames — coordinate frames, wxyz quaternions, SE(3)

**Envs:** any (numpy only). **Issue:** 006. Quaternions are **wxyz** everywhere; the only xyzw boundary is the SONIC motion-lib exporter (`quat_wxyz_to_xyzw`).

## Frames
| `Frame` | Definition |
|---|---|
| `world` | Isaac Lab env origin, z-up, x-forward at spawn, metres |
| `robot_base` | yaw-only frame at the pelvis xy projected to z=0, x = pelvis heading, captured at request time (zero roll/pitch) |
| `pelvis` | full pose of the pelvis link |
| `camera` | OpenCV optical (x right, y down, z forward) — the API convention |
| `camera_usd` | Isaac/USD camera (looks along -z, y up); `p_cv = diag(1,-1,-1) p_usd` |
| `hml3d` | HumanML3D (y-up, z-forward); robot world = `[[0,0,1],[1,0,0],[0,1,0]] @ hml3d` (DC `retarget.py:62-64`) |
| `dc_gen` | DreamControl generation world; defaults to `robot_base` at segment start |

```
 top view (z out of page)           hml3d -> world:  x_w = z_h (forward)
        world y                                       y_w = x_h
          ^   robot_base x (heading)                  z_w = y_h (up)
          |  /
          | /  pelvis = R
          +-----> world x
```

## Files
| File | Contents |
|---|---|
| `pose.py` | `Pose`, `IDENTITY_QUAT`, quaternion helpers |
| `transforms.py` | `Frame` enum, `FrameContext`, frame transforms, HML3D / USD-camera conversions |

## API
`Pose(pos=(0,0,0), quat=(1,0,0,0))` (attributes `.pos`, `.quat`, wxyz) with `@` (compose), `.inverse()`, `.apply(points)`, `.rotate(vectors)`, `.matrix()`, `.to_dict()` / `Pose.from_dict()` (`{"pos","quat_wxyz"}` = the `frame_pose_world` JSON form), `.almost_equal(other, tol=1e-9)`, `Pose.identity()`, `Pose.from_matrix(T)`, `Pose.from_rotation(R)`.
`FrameContext(pelvis_w=None, camera_w=None, robot_base_w=None, hml3d_origin_w=None, dc_gen_w=None)` (all `Pose | None`); `.robot_base()`; `.freeze_robot_base()` captures `robot_base` once at request time.
`transform_point(p, from_frame, to_frame, ctx=None)`, `transform_points`, `transform_vector`, `transform_pose` always go through world; `frame_pose_world(frame, ctx=None) -> Pose`. `make_robot_base(pelvis_w)`, `yaw_only(pose)`, `world_from_hml3d(points, origin_w=None)`, `hml3d_from_world(points, origin_w=None)`, `cv_from_usd_camera`, `usd_from_cv_camera`, `cv_pose_from_usd_pose`, constants `HML3D_TO_ROBOT`, `CV_FROM_USD`.
Quaternion helpers (all wxyz): `quat_normalize, quat_mul, quat_conj, quat_inv, quat_rotate, quat_to_mat, mat_to_quat, quat_from_axis_angle, quat_from_yaw, quat_yaw, quat_canonical, quat_angle, quat_wxyz_to_xyzw, quat_xyzw_to_wxyz`.

```python
import numpy as np
from agentic_humanoids.frames import Pose, FrameContext, transform_point, quat_from_yaw, world_from_hml3d
ctx = FrameContext(pelvis_w=Pose([1.0, 2.0, 0.8], quat_from_yaw(np.pi / 2)))     # robot at (1,2) facing +y
transform_point([0.5, 0, 1.0], "robot_base", "world", ctx)   # -> [1.0, 2.5, 1.0]  (0.5 m ahead of the robot)
world_from_hml3d([0, 1, 0])                                   # HML3D up -> [0, 0, 1]
```
Missing context (e.g. `camera` without `camera_w`) raises `AHError(INVALID_REQUEST)`. Quaternion double cover is handled by `quat_angle` / `Pose.almost_equal`.

## Tests
`.envs/sonic/bin/python -m pytest tests/unit/test_frames.py --doctest-modules src/agentic_humanoids/frames` — 1000 random round trips per frame pair (tol 1e-9), scipy cross-check of quaternion math, hml3d == DC `rot_mat` einsum, robot_base zero roll/pitch, USD -z -> CV +z.

## Example

```python
import numpy as np
from agentic_humanoids.frames import Pose, make_robot_base, quat_from_yaw

pelvis = Pose([1.0, 0.5, 0.78], quat_from_yaw(np.pi / 2))     # robot at (1, 0.5), facing +y
rb = make_robot_base(pelvis)                                    # yaw-only frame at the pelvis xy, z = 0 at the floor
rb.inverse().apply([1.0, 1.5, 1.0])                             # -> [1.0, 0.0, 1.0]: 1 m ahead, centred, 1 m high
```

## Configuration

None: `frames` has no config file. The conventions (world z-up / x forward, `robot_base` yaw-only, OpenCV camera,
quaternions wxyz, HumanML3D axes) are fixed by design and documented above; changing them would break every stored
`CanonicalMotion`.

## Extending this module
- New frame changes go in `transforms.py` (add a `Frame` member and resolve it in `frame_pose_world`, so every transform
  still goes through world); new rotation maths goes in `pose.py`. Keep the module numpy-only and export from `__init__.py`.
- Tests: add round-trip cases for the new frame pair to `tests/unit/test_frames.py` and a docstring example.
- Contracts: quaternions stay **wxyz** (xyzw only via `quat_wxyz_to_xyzw` at the SONIC boundary), world is z-up / x
  forward, `robot_base` is yaw-only and frozen at request time, `camera` is OpenCV optical, and the `{"pos","quat_wxyz"}`
  dict form of `Pose` is part of the API JSON.
