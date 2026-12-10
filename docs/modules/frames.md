# frames: coordinate frames, wxyz quaternions, SE(3)

`src/agentic_humanoids/frames/`. **Env:** any (numpy only).

## Purpose

This module holds one implementation of every frame change in the system, so no module hand-rolls rotations.
Quaternions are **wxyz** everywhere. The only xyzw boundary is the SONIC motion-library exporter
(`quat_wxyz_to_xyzw`).

## Frames

| `Frame` | Definition |
|---|---|
| `world` | Isaac Lab env origin, z up, x forward at spawn, metres |
| `robot_base` | yaw-only frame at the pelvis xy projected to z = 0, x = pelvis heading, captured once at request time |
| `pelvis` | full pose of the pelvis link |
| `camera` | OpenCV optical (x right, y down, z forward), the API convention |
| `camera_usd` | Isaac/USD camera (looks along -z, y up); `p_cv = diag(1, -1, -1) p_usd` |
| `hml3d` | HumanML3D (y up, z forward); robot world = `[[0,0,1],[1,0,0],[0,1,0]] @ hml3d` |
| `dc_gen` | DreamControl generation world; defaults to `robot_base` at segment start |

```
 top view (z out of page)           hml3d -> world:  x_w = z_h (forward)
        world y                                       y_w = x_h
          ^   robot_base x (heading)                  z_w = y_h (up)
          |  /
          | /
          +-----> world x
```

## Public interface

* `Pose(pos=(0, 0, 0), quat=(1, 0, 0, 0))` (wxyz; `Pose.identity()`, `Pose.from_matrix()`, `Pose.from_rotation()`): `@` (compose), `.inverse()`, `.apply(points)`, `.rotate(vectors)`, `.matrix()`,
  `.to_dict()` / `Pose.from_dict()` (`{"pos", "quat_wxyz"}` is the `frame_pose_world` JSON form), `.almost_equal()`.
* `FrameContext(pelvis_w=None, camera_w=None, robot_base_w=None, hml3d_origin_w=None, dc_gen_w=None)`, `.robot_base()` and `.freeze_robot_base()`; `Frame` enum.
* `transform_point(p, from_frame, to_frame, ctx=None)`, `transform_points`, `transform_vector`,
  `transform_pose`, `frame_pose_world(frame, ctx=None)`. All of them go through world.
* `world_from_hml3d(points, origin_w=None)`, `hml3d_from_world`, `cv_from_usd_camera`, `usd_from_cv_camera`,
  `cv_pose_from_usd_pose`, `make_robot_base`, `yaw_only`, constants `HML3D_TO_ROBOT`, `CV_FROM_USD`, `IDENTITY_QUAT`.
* Quaternion helpers (wxyz): `quat_normalize`, `quat_mul`, `quat_conj`, `quat_inv`, `quat_rotate`, `quat_to_mat`,
  `mat_to_quat`, `quat_from_axis_angle`, `quat_from_yaw`, `quat_yaw`, `quat_canonical`, `quat_angle`,
  `quat_wxyz_to_xyzw`, `quat_xyzw_to_wxyz`.

```python
import numpy as np
from agentic_humanoids.frames import Pose, FrameContext, transform_point, quat_from_yaw, world_from_hml3d
ctx = FrameContext(pelvis_w=Pose([1.0, 2.0, 0.8], quat_from_yaw(np.pi / 2)))      # robot at (1, 2) facing +y
transform_point([0.5, 0, 1.0], "robot_base", "world", ctx)   # -> [1.0, 2.5, 1.0]  (0.5 m ahead of the robot)
world_from_hml3d([0, 1, 0])                                   # HumanML3D up -> [0, 0, 1]
```

A missing context, for example `camera` without `camera_w`, raises `AHError(INVALID_REQUEST)`.
`quat_angle` and `Pose.almost_equal` handle the quaternion double cover.

## Configs read

None.

## Tests

```bash
.envs/sonic/bin/python -m pytest tests/unit/test_frames.py --doctest-modules src/agentic_humanoids/frames -q
```

The tests run 1000 random round trips per frame pair (tolerance 1e-9), cross-check the quaternion math against
scipy, check hml3d against DreamControl's rotation matrix, check that robot_base has zero roll and pitch, and
check that USD -z maps to CV +z.

## Limitations

None known. The camera mount and waist kinematics belong to [perception](perception.md), not to this module.
