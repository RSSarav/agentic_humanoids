"""Left/right mirroring of G1-29 motions and targets (user decision: "mirror to the left hand for y > 0").

DreamControl only generates right-hand presses. For a target with ``y > 0`` (robot's left) the generator is asked for
the mirrored target ``(x, -y, z)`` with the right hand and the resulting motion is mirrored across the robot's sagittal
(x-z) plane: left/right joints are swapped, roll and yaw joints change sign (pitch joints and the knee/elbow keep their
sign), ``root_pos.y`` changes sign and the root quaternion is reflected (``(w, x, y, z) -> (w, -x, y, -z)``). The G1's
left and right chains are mirror images (WS-ik measured an IoU of 0.98 between the mirrored workspaces); the FK check in
``tests/unit/test_motiongen_pipeline_mirror.py`` verifies ``FK_left(mirror(q)) == reflect(FK_right(q))``.

The tables and ``mirror_motion`` are WS-ik's (:mod:`agentic_humanoids.motiongen.ik.mirror`, one implementation for the
whole package); this module re-exports them and adds the arm rule and a quaternion helper.

Pure numpy; any env.

Example:
    >>> import numpy as np
    >>> from agentic_humanoids.schemas import CanonicalMotion
    >>> m = CanonicalMotion.standing(3).copy(end_effector="right_rubber_hand", contact_frame=1)
    >>> m.q[:, 23] = 0.5                                  # right_shoulder_roll
    >>> mm = mirror_motion(m)
    >>> float(mm.q[0, 16]), mm.end_effector, mirror_motion(mm).q.tobytes() == m.q.tobytes()
    (-0.5, 'left_rubber_hand', True)
"""

from __future__ import annotations

import numpy as np

from .ik.mirror import MIRROR_PERM, MIRROR_SIGN, mirror_motion, mirror_point, mirror_q

__all__ = ["MIRROR_PERM", "MIRROR_SIGN", "mirror_q", "mirror_point", "mirror_quat_wxyz", "mirror_motion", "side_for_y"]


def side_for_y(y: float) -> str:
    """Benchmark arm rule (same as ``motiongen.ik.workspace.select_arm``): right for ``y <= 0``, left for ``y > 0``.

    Example:
        >>> side_for_y(-0.1), side_for_y(0.0), side_for_y(0.2)
        ('right', 'right', 'left')
    """
    return "left" if float(y) > 1e-9 else "right"


def mirror_quat_wxyz(q: np.ndarray) -> np.ndarray:
    """Reflect orientations across the x-z plane: ``(w, x, y, z) -> (w, -x, y, -z)`` (yaw and roll flip, pitch stays).

    Example:
        >>> mirror_quat_wxyz(np.array([0.9239, 0.0, 0.0, 0.3827])).round(4).tolist()    # +45 deg yaw -> -45 deg
        [0.9239, -0.0, 0.0, -0.3827]
    """
    q = np.array(q, dtype=np.float64)
    q[..., 1] *= -1.0
    q[..., 3] *= -1.0
    return q
