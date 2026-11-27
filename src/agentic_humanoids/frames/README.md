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

## API
`Pose(pos, quat_wxyz)` with `@` (compose), `.inverse()`, `.apply(points)`, `.rotate(vectors)`, `.matrix()`, `.to_dict()` (`{"pos","quat_wxyz"}` = the `frame_pose_world` JSON form).
`FrameContext(pelvis_w, camera_w, robot_base_w, hml3d_origin_w, dc_gen_w)`; `.freeze_robot_base()` captures `robot_base` once at request time.
`transform_point(s) / transform_vector / transform_pose(x, from_frame, to_frame, ctx)` always go through world. `world_from_hml3d`, `hml3d_from_world`, `cv_from_usd_camera`, `make_robot_base`, quaternion helpers (`quat_mul, quat_rotate, quat_from_yaw, quat_yaw, quat_angle, ...`).

```python
import numpy as np
from agentic_humanoids.frames import Pose, FrameContext, transform_point, quat_from_yaw, world_from_hml3d
ctx = FrameContext(pelvis_w=Pose([1.0, 2.0, 0.8], quat_from_yaw(np.pi / 2)))     # robot at (1,2) facing +y
transform_point([0.5, 0, 1.0], "robot_base", "world", ctx)   # -> [1.0, 2.5, 1.0]  (0.5 m ahead of the robot)
world_from_hml3d([0, 1, 0])                                   # HML3D up -> [0, 0, 1]
```
Missing context (e.g. `camera` without `camera_w`) raises `AHError(INVALID_REQUEST)`. Quaternion double cover is handled by `quat_angle` / `Pose.almost_equal`.

## Tests
`pytest tests/unit/test_frames.py` — 1000 random round trips per frame pair (tol 1e-9), scipy cross-check of quaternion math, hml3d == DC `rot_mat` einsum, robot_base zero roll/pitch, USD -z -> CV +z.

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
