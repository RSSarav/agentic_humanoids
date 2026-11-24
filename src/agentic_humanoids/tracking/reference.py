"""Pure-numpy reference-motion preparation for the SONIC tracker (no torch / no Isaac).

Adapted from (not importing) ``submodules/GR00T-WholeBodyControl/gear_sonic/data_process/
convert_soma_csv_to_motion_lib.py`` (``DOF_AXIS``, ``convert_sequence``) and
``internal/Investigations/Incompatibilty_test/scripts/dreamcontrol_to_sonic_motionlib.py``
(``make_entry``).  Everything here is plain numpy/scipy so it is unit-testable without a GPU.

Conventions
-----------
* Joint order is MuJoCo / SDK order (29 joints, ``G1_JOINT_NAMES``), radians, absolute.
* World frame is z-up.  Root quaternions are **wxyz** here; the SONIC motion-lib boundary
  (``to_motionlib_entry``) converts to xyzw.
* The SONIC reference rate is 50 Hz (``TARGET_FPS``).

Example:
    >>> import numpy as np
    >>> ref = standing_reference(duration_s=1.0)
    >>> ref.q.shape, ref.fps
    ((50, 29), 50.0)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, RotationSpline, Slerp

TARGET_FPS = 50.0

#: 29 joint names in MuJoCo / SDK order (same as ``g1_29dof_rev_1_0.xml`` actuators).
G1_JOINT_NAMES = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]

#: Per-joint rotation axis (MuJoCo order); copied from the SONIC converter's ``DOF_AXIS``.
DOF_AXIS = np.array(
    [[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 0], [1, 0, 0]] * 2
    + [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    + [[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, 1, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]] * 2,
    dtype=np.float32,
)

#: Default standing pose in MuJoCo order (SONIC's Isaac Lab ``init_state`` for the G1:
#: hip_pitch -0.312, knee 0.669, ankle_pitch -0.363, elbow 0.6, shoulder pitch +-0.2 / roll +-0.2).
DEFAULT_STAND_Q = np.zeros(29, dtype=np.float64)
for _i, _n in enumerate(G1_JOINT_NAMES):
    if "hip_pitch" in _n:
        DEFAULT_STAND_Q[_i] = -0.312
    elif "knee" in _n:
        DEFAULT_STAND_Q[_i] = 0.669
    elif "ankle_pitch" in _n:
        DEFAULT_STAND_Q[_i] = -0.363
    elif "elbow" in _n:
        DEFAULT_STAND_Q[_i] = 0.6
    elif _n == "left_shoulder_pitch_joint":
        DEFAULT_STAND_Q[_i] = 0.2
    elif _n == "right_shoulder_pitch_joint":
        DEFAULT_STAND_Q[_i] = 0.2
    elif _n == "left_shoulder_roll_joint":
        DEFAULT_STAND_Q[_i] = 0.2
    elif _n == "right_shoulder_roll_joint":
        DEFAULT_STAND_Q[_i] = -0.2
DEFAULT_STAND_ROOT_Z = 0.76  # Isaac Lab G1 init_state pos z


@dataclass
class Reference:
    """A 50 Hz reference trajectory ready to be written into the SONIC motion library.

    Attributes:
        q: (N, 29) joint angles, MuJoCo order, rad.
        root_pos: (N, 3) pelvis position, world, m.
        root_quat: (N, 4) pelvis orientation, **wxyz**.
        fps: sample rate (always 50 after :func:`resample_reference`).
        qd: (N, 29) joint velocities (analytic, rad/s) or ``None``.
        root_vel: (N, 3) pelvis linear velocity (analytic) or ``None``.
        root_angvel: (N, 3) pelvis angular velocity, world frame (analytic) or ``None``.
        n_motion: number of frames that belong to the real motion (before the end-hold pad).
        n_lead_in: number of frames at the start that are a synthetic lead-in blend.
        meta: free-form provenance.

    Example:
        >>> import numpy as np
        >>> r = Reference(q=np.zeros((3, 29)), root_pos=np.zeros((3, 3)), root_quat=np.tile([1.0, 0, 0, 0], (3, 1)),
        ...               n_motion=3)
        >>> r.num_frames, r.fps, r.duration_s, r.qd is None
        (3, 50.0, 0.06, True)
    """

    q: np.ndarray
    root_pos: np.ndarray
    root_quat: np.ndarray
    fps: float = TARGET_FPS
    qd: np.ndarray | None = None
    root_vel: np.ndarray | None = None
    root_angvel: np.ndarray | None = None
    n_motion: int = 0
    n_lead_in: int = 0
    meta: dict = field(default_factory=dict)

    @property
    def num_frames(self) -> int:
        """Number of frames.

        Example:
            >>> standing_reference(1.0).num_frames
            50
        """
        return int(self.q.shape[0])

    @property
    def duration_s(self) -> float:
        """Duration in seconds (``num_frames / fps``).

        Example:
            >>> standing_reference(2.0).duration_s
            2.0
        """
        return self.num_frames / self.fps


def _check_inputs(q, root_pos, root_quat, fps):
    q = np.asarray(q, dtype=np.float64)
    root_pos = np.asarray(root_pos, dtype=np.float64)
    root_quat = np.asarray(root_quat, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != 29:
        raise ValueError(f"q must be (T,29), got {q.shape}")
    if root_pos.shape != (q.shape[0], 3):
        raise ValueError(f"root_pos must be (T,3), got {root_pos.shape}")
    if root_quat.shape != (q.shape[0], 4):
        raise ValueError(f"root_quat must be (T,4) wxyz, got {root_quat.shape}")
    if not fps > 0:
        raise ValueError("fps must be > 0")
    if q.shape[0] < 2:
        raise ValueError("need at least 2 frames")
    if not (np.isfinite(q).all() and np.isfinite(root_pos).all() and np.isfinite(root_quat).all()):
        raise ValueError("non-finite values in reference")
    n = np.linalg.norm(root_quat, axis=1, keepdims=True)
    if (n < 1e-6).any():
        raise ValueError("zero-norm root quaternion")
    return q, root_pos, root_quat / n


def resample_reference(q, root_pos, root_quat, fps, target_fps: float = TARGET_FPS) -> Reference:
    """Resample a reference to ``target_fps`` with smooth interpolation and analytic velocities.

    Joint angles and root position use a clamped cubic spline (zero end velocity, so a standing
    start/end stays still); the root orientation uses a ``RotationSpline`` (smooth, gives
    analytic angular velocity).  Sample times are ``k / target_fps`` for ``k = 0 .. N-1`` with
    ``N = floor((T-1)/fps*target_fps + 1e-9) + 1`` so the last sample never extrapolates.

    Args:
        q: (T, 29) joint angles, MuJoCo order, rad.
        root_pos: (T, 3) pelvis world position, m.
        root_quat: (T, 4) pelvis orientation, wxyz.
        fps: source frame rate (Hz).
        target_fps: output frame rate (default 50).

    Returns:
        A :class:`Reference` at ``target_fps`` with analytic ``qd``, ``root_vel``, ``root_angvel``.

    Example:
        >>> import numpy as np
        >>> t = np.linspace(0, 1, 21)                    # 20 Hz, 1 s
        >>> q = np.zeros((21, 29)); q[:, 3] = 0.5 * t   # knee ramps 0 -> 0.5 rad
        >>> pos = np.zeros((21, 3)); pos[:, 2] = 0.79
        >>> quat = np.tile([1.0, 0, 0, 0], (21, 1))
        >>> r = resample_reference(q, pos, quat, fps=20)
        >>> r.q.shape, round(float(r.qd[25, 3]), 3)      # knee velocity ~0.5 rad/s mid-ramp
        ((51, 29), 0.5)
    """
    q, root_pos, root_quat = _check_inputs(q, root_pos, root_quat, fps)
    T = q.shape[0]
    t_src = np.arange(T) / fps
    n_out = int(np.floor((T - 1) / fps * target_fps + 1e-9)) + 1
    t_out = np.arange(n_out) / target_fps
    t_out = np.minimum(t_out, t_src[-1])

    cs_q = CubicSpline(t_src, q, bc_type="clamped")
    cs_p = CubicSpline(t_src, root_pos, bc_type="clamped")
    rots = Rotation.from_quat(root_quat[:, [1, 2, 3, 0]])
    # make quaternion path continuous (shortest-arc) before building the spline
    xyzw = rots.as_quat()
    for i in range(1, T):
        if np.dot(xyzw[i], xyzw[i - 1]) < 0:
            xyzw[i] = -xyzw[i]
    rots = Rotation.from_quat(xyzw)
    rs = RotationSpline(t_src, rots)

    r_out = rs(t_out)
    quat_xyzw = r_out.as_quat()
    quat_wxyz = quat_xyzw[:, [3, 0, 1, 2]]
    return Reference(
        q=cs_q(t_out),
        root_pos=cs_p(t_out),
        root_quat=quat_wxyz,
        fps=float(target_fps),
        qd=cs_q(t_out, 1),
        root_vel=cs_p(t_out, 1),
        root_angvel=rs(t_out, 1),
        n_motion=n_out,
    )


def apply_ground_fix(ref: Reference, dz: float) -> Reference:
    """Return a copy of ``ref`` with ``dz`` metres added to the pelvis height.

    SONIC's motion library puts the pelvis at the height its training data used; DreamControl
    trajectories (foot-sole-at-z=0 convention in CanonicalMotion) need ``+0.035 m`` (0/14 survive
    without it, 14/14 with it; see ``internal/Investigations/Incompatibilty_test/evidence``).

    Args:
        ref: reference to shift.
        dz: metres to add to ``root_pos[:, 2]``.

    Example:
        >>> r = standing_reference(0.2); round(float(apply_ground_fix(r, 0.035).root_pos[0, 2]), 3)
        0.795
    """
    out = _copy(ref)
    out.root_pos = ref.root_pos + np.array([0.0, 0.0, dz])
    return out


def _copy(ref: Reference) -> Reference:
    return Reference(
        q=ref.q.copy(), root_pos=ref.root_pos.copy(), root_quat=ref.root_quat.copy(), fps=ref.fps,
        qd=None if ref.qd is None else ref.qd.copy(),
        root_vel=None if ref.root_vel is None else ref.root_vel.copy(),
        root_angvel=None if ref.root_angvel is None else ref.root_angvel.copy(),
        n_motion=ref.n_motion, n_lead_in=ref.n_lead_in, meta=dict(ref.meta),
    )


def yaw_of(quat_wxyz: np.ndarray) -> float:
    """Heading (rotation about world z) of a wxyz quaternion, radians.

    Example:
        >>> import numpy as np
        >>> round(yaw_of(np.array([np.cos(0.25), 0, 0, np.sin(0.25)])), 3)   # 0.5 rad yaw
        0.5
    """
    w, x, y, z = quat_wxyz
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def align_to_pose(ref: Reference, xy: np.ndarray, yaw: float) -> Reference:
    """Rigidly move ``ref`` (rotate about z, translate in xy) so its first pelvis frame sits at
    ``xy`` with heading ``yaw``.  Heights and joint angles are unchanged.

    This is the *re-grounding* step for chaining: SONIC's terminations compare the robot's pelvis
    to the reference pelvis in the world frame, so a new segment must start where the robot is.
    The motion's own shape (tilt, joint angles) is preserved; velocities are rotated consistently.

    Args:
        ref: reference to move.
        xy: (2,) target pelvis xy in world.
        yaw: target heading (rad) for the first frame.

    Example:
        >>> import numpy as np
        >>> r = standing_reference(0.2)
        >>> a = align_to_pose(r, np.array([1.0, 2.0]), 0.5)
        >>> np.round(a.root_pos[0, :2], 3).tolist(), round(yaw_of(a.root_quat[0]), 3)
        ([1.0, 2.0], 0.5)
    """
    dyaw = yaw - yaw_of(ref.root_quat[0])
    R = Rotation.from_euler("z", dyaw)
    out = _copy(ref)
    p0 = ref.root_pos[0, :2].copy()
    rel = (ref.root_pos - np.array([p0[0], p0[1], 0.0]))
    rel_rot = R.apply(rel)
    out.root_pos = rel_rot + np.array([xy[0], xy[1], 0.0])
    q_xyzw = ref.root_quat[:, [1, 2, 3, 0]]
    new = (R * Rotation.from_quat(q_xyzw)).as_quat()
    out.root_quat = new[:, [3, 0, 1, 2]]
    if ref.root_vel is not None:
        out.root_vel = R.apply(ref.root_vel)
    if ref.root_angvel is not None:
        out.root_angvel = R.apply(ref.root_angvel)
    return out


def _smoothstep(u: np.ndarray) -> np.ndarray:
    return u * u * u * (u * (6 * u - 15) + 10)


def blend_in(ref: Reference, q0: np.ndarray, root_pos0: np.ndarray, root_quat0: np.ndarray,
             duration_s: float) -> Reference:
    """Prepend a ``duration_s`` lead-in that interpolates (quintic smoothstep) from the given
    start state ``(q0, root_pos0, root_quat0)`` to the first frame of ``ref``.

    Used when chaining without reset: the robot's measured pose differs a little from the new
    segment's first frame, and a step in the command is the main source of boundary falls.

    Args:
        ref: the reference to blend into (50 Hz).
        q0: (29,) starting joint angles (MuJoCo order).
        root_pos0: (3,) starting pelvis position.
        root_quat0: (4,) starting pelvis orientation, wxyz.
        duration_s: lead-in length; ``<= 0`` returns a copy of ``ref`` unchanged.

    Example:
        >>> import numpy as np
        >>> r = standing_reference(1.0)
        >>> b = blend_in(r, r.q[0] + 0.1, r.root_pos[0], r.root_quat[0], 0.5)
        >>> b.num_frames, b.n_lead_in
        (75, 25)
    """
    n = int(round(duration_s * ref.fps))
    if n <= 0:
        return _copy(ref)
    u = _smoothstep(np.arange(1, n + 1) / (n + 1))[:, None]
    q = (1 - u) * q0[None] + u * ref.q[0][None]
    pos = (1 - u) * root_pos0[None] + u * ref.root_pos[0][None]
    r0 = Rotation.from_quat(np.asarray(root_quat0)[[1, 2, 3, 0]])
    r1 = Rotation.from_quat(ref.root_quat[0][[1, 2, 3, 0]])
    sl = Slerp([0.0, 1.0], Rotation.concatenate([r0, r1]))
    quat = sl(u[:, 0]).as_quat()[:, [3, 0, 1, 2]]
    out = Reference(
        q=np.concatenate([q, ref.q]), root_pos=np.concatenate([pos, ref.root_pos]),
        root_quat=np.concatenate([quat, ref.root_quat]), fps=ref.fps,
        n_motion=ref.n_motion + n, n_lead_in=n, meta=dict(ref.meta),
    )
    if ref.qd is not None:
        dt = 1.0 / ref.fps
        qd = np.gradient(out.q, dt, axis=0)
        out.qd = np.concatenate([qd[:n], ref.qd])
        out.root_vel = np.concatenate([np.gradient(out.root_pos, dt, axis=0)[:n], ref.root_vel])
        out.root_angvel = np.concatenate([np.zeros((n, 3)), ref.root_angvel])
    return out


def hold_pad(ref: Reference, seconds: float) -> Reference:
    """Append ``seconds`` of the last frame (zero velocity) so the env never hits the end of the
    library (which would trigger SONIC's reset-to-frame-0).  ``n_motion`` is left unchanged so the
    caller can still tell when the *real* motion ended.

    Example:
        >>> r = standing_reference(1.0); p = hold_pad(r, 2.0); p.num_frames, p.n_motion
        (150, 50)
    """
    n = int(round(seconds * ref.fps))
    if n <= 0:
        return _copy(ref)

    def pad(x, zero=False):
        if x is None:
            return None
        tail = np.zeros((n, x.shape[1])) if zero else np.repeat(x[-1:], n, axis=0)
        return np.concatenate([x, tail])

    return Reference(
        q=pad(ref.q), root_pos=pad(ref.root_pos), root_quat=pad(ref.root_quat), fps=ref.fps,
        qd=pad(ref.qd, True), root_vel=pad(ref.root_vel, True), root_angvel=pad(ref.root_angvel, True),
        n_motion=ref.n_motion, n_lead_in=ref.n_lead_in, meta=dict(ref.meta),
    )


def standing_reference(duration_s: float = 2.0, root_z: float = DEFAULT_STAND_ROOT_Z,
                       q: np.ndarray | None = None, fps: float = TARGET_FPS) -> Reference:
    """A constant standing reference (default Isaac Lab G1 pose, identity heading, origin).

    Example:
        >>> r = standing_reference(2.0)
        >>> r.num_frames, round(float(r.root_pos[0, 2]), 2), r.q[0, 3]   # knee bent 0.669 rad
        (100, 0.76, 0.669)
    """
    n = max(2, int(round(duration_s * fps)))
    qq = np.tile(DEFAULT_STAND_Q if q is None else np.asarray(q, dtype=np.float64), (n, 1))
    pos = np.zeros((n, 3))
    pos[:, 2] = root_z
    quat = np.tile([1.0, 0.0, 0.0, 0.0], (n, 1))
    return Reference(q=qq, root_pos=pos, root_quat=quat, fps=float(fps), qd=np.zeros((n, 29)),
                     root_vel=np.zeros((n, 3)), root_angvel=np.zeros((n, 3)), n_motion=n)


def to_motionlib_entry(ref: Reference) -> dict:
    """Convert a 50 Hz :class:`Reference` into one SONIC motion-lib entry dict.

    The loader (``MotionLibBase.load_motions``) only uses ``root_trans_offset``, ``pose_aa`` and
    ``fps``; it runs FK on ``pose_aa`` with the G1 MJCF and takes ``dof_pos = pose_aa.sum(-1)``.
    ``root_rot`` is xyzw (scipy convention) at this boundary.

    Returns:
        dict with keys ``root_trans_offset (T,3)``, ``pose_aa (T,30,3)``, ``dof (T,29)``,
        ``root_rot (T,4) xyzw``, ``smpl_joints (T,24,3)``, ``fps``.

    Example:
        >>> e = to_motionlib_entry(standing_reference(1.0))
        >>> e["pose_aa"].shape, e["root_rot"][0].tolist(), e["fps"]
        ((50, 30, 3), [0.0, 0.0, 0.0, 1.0], 50)
    """
    T = ref.num_frames
    pose_aa = np.zeros((T, 30, 3), dtype=np.float32)
    pose_aa[:, 1:, :] = DOF_AXIS[None] * ref.q[:, :, None].astype(np.float32)
    quat_xyzw = ref.root_quat[:, [1, 2, 3, 0]]
    pose_aa[:, 0, :] = Rotation.from_quat(quat_xyzw).as_rotvec().astype(np.float32)
    return {
        "root_trans_offset": ref.root_pos.astype(np.float32),
        "pose_aa": pose_aa,
        "dof": ref.q.astype(np.float32),
        "root_rot": quat_xyzw.astype(np.float32),
        "smpl_joints": np.zeros((T, 24, 3), dtype=np.float32),
        "fps": int(round(ref.fps)),
    }


def prepare_reference(q, root_pos, root_quat, fps, *, ground_fix_m: float = 0.035,
                      end_hold_s: float = 20.0) -> Reference:
    """Convenience: resample to 50 Hz, apply the ground fix and pad an end hold.

    Args:
        q: (T, 29) MuJoCo-order joints, rad.
        root_pos: (T, 3) world pelvis position.
        root_quat: (T, 4) wxyz.
        fps: source rate.
        ground_fix_m: metres added to pelvis z (0.035 for DreamControl-origin motions, 0 for native
            SONIC motions).
        end_hold_s: seconds of last-frame hold appended.

    Example:
        >>> import numpy as np
        >>> T = 21; pos = np.zeros((T, 3)); pos[:, 2] = 0.76
        >>> r = prepare_reference(np.tile(DEFAULT_STAND_Q, (T, 1)), pos,
        ...                       np.tile([1.0, 0, 0, 0], (T, 1)), fps=20, end_hold_s=1.0)
        >>> r.n_motion, r.num_frames, round(float(r.root_pos[0, 2]), 3)
        (51, 101, 0.795)
    """
    r = resample_reference(q, root_pos, root_quat, fps)
    if ground_fix_m:
        r = apply_ground_fix(r, ground_fix_m)
    return hold_pad(r, end_hold_s)


def constant_reference(q: np.ndarray, root_pos: np.ndarray, root_quat: np.ndarray, duration_s: float,
                       fps: float = TARGET_FPS) -> Reference:
    """A constant (hold) reference at one pose: used to freeze the command at the measured pose (guard
    ``on_trip: hold``) and to extend an end hold before SONIC's library runs out (long waits, issue 137).

    ``n_motion`` is 1, so a hold segment counts as "done" immediately.

    Args:
        q: (29,) joints, MuJoCo order.
        root_pos: (3,) pelvis position.
        root_quat: (4,) pelvis orientation, wxyz.
        duration_s: length (>= 2 frames).

    Example:
        >>> import numpy as np
        >>> r = constant_reference(DEFAULT_STAND_Q, np.array([0.3, 0.0, 0.76]), np.array([1.0, 0, 0, 0]), 1.0)
        >>> r.num_frames, r.n_motion, float(r.root_pos[-1, 0])
        (50, 1, 0.3)
    """
    n = max(2, int(round(duration_s * fps)))
    return Reference(
        q=np.tile(np.asarray(q, dtype=np.float64), (n, 1)),
        root_pos=np.tile(np.asarray(root_pos, dtype=np.float64), (n, 1)),
        root_quat=np.tile(np.asarray(root_quat, dtype=np.float64) / np.linalg.norm(root_quat), (n, 1)),
        fps=float(fps), qd=np.zeros((n, 29)), root_vel=np.zeros((n, 3)), root_angvel=np.zeros((n, 3)),
        n_motion=1,
    )


def check_height_convention(motion, tol_m: float = 0.02, n_frames: int = 5) -> float:
    """Lowest foot-sole height (m) over the first ``n_frames`` of a ``CanonicalMotion``; raise if below the floor.

    CanonicalMotion is sole-at-0 (= SONIC's convention).  Raw DreamControl output is about -0.036 m (ankle-origin
    convention) and must go through the adapter (+0.035 m at import) or be given ``ground_fix_m=0.035``.
    Uses the adapter's pure-numpy FK (``adapter.root.min_sole_z``).

    Raises:
        AHError: ``INVALID_REQUEST`` (with the height-convention hint) when the sole is more than ``tol_m`` below 0.

    Example:
        >>> from agentic_humanoids.schemas import CanonicalMotion
        >>> m = CanonicalMotion.standing(num_frames=5, pelvis_height_m=0.793)
        >>> round(check_height_convention(m), 3)
        0.001
        >>> sunk = m.copy(root_pos=m.root_pos - [0, 0, 0.036])
        >>> check_height_convention(sunk)
        Traceback (most recent call last):
        ...
        agentic_humanoids.common.errors.AHError: INVALID_REQUEST: reference feet are 35 mm below the floor at the start: CanonicalMotion must be sole-at-0 (run raw DreamControl output through the adapter, or pass ground_fix_m=0.035)
    """
    from agentic_humanoids.adapter.root import min_sole_z
    from agentic_humanoids.common.errors import AHError, invalid_request

    z = min_sole_z(motion, frames=slice(0, n_frames))
    if z < -tol_m:
        raise AHError(invalid_request(
            f"reference feet are {-z * 1000:.0f} mm below the floor at the start: CanonicalMotion must be "
            "sole-at-0 (run raw DreamControl output through the adapter, or pass ground_fix_m=0.035)",
            stage="tracking", detail={"min_sole_z_m": z}))
    return z
