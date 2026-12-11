"""Own IK correction (R4 HERO error estimation -> goal shift): a short arm-only motion that moves the **Inspire palm
point** of one hand by the HERO goal shift, from the pose the controller holds, standing posture kept.

HERO (``internal`` harness report, pattern R4): the measured error is ``error_rb = palm - palm goal`` (FK on measured
joints + the Inspire palm offset vs the intended palm goal = re-perceived target - approach x standoff, what C2 passes
to :func:`~agentic_humanoids.taskloop.interfaces.verify_palm`; never palm - object centre, which would push a palm
correctly parked at the standoff into the object); the
next goal is shifted opposite to it with a gain, ``shift_rb = -hero.shift_gain * error_rb`` (gain 1.6: SONIC tracks a
reach short, so the reference is moved further than the error). Inside the window ``hero.pass_m <= |error| <
hero.ik_max_m`` the shift is applied by IK on the reference the controller holds (no new DreamControl sample); at and
above ``ik_max_m`` the loop regenerates DreamControl with the shifted target instead (the user's 10 cm rule).

The solve is ``motiongen.ik.arm_chain.ArmChain.ik_position`` (numpy damped least squares on the SONIC MJCF chain; the
same arm IK motiongen's target correction is built on) with the tip set to the Inspire ``palm_centre_m``, the 7 arm
joints free inside the hard limits minus ``ik.joint_margin_rad``. The shift (``robot_base``, yaw-only) is rotated into
the held pelvis frame. Legs, waist, pelvis and the other arm do not move. The hand's extra mass can lift the goal by
``ik.gravity_sag_m_per_kg x wrist_extra_mass_kg`` (0 until measured) and is in the export's balance check.

Example (the palm stopped 3 cm beyond the target in x: the goal moves 4.8 cm back, opposite the error):
    >>> from agentic_humanoids.taskloop.config import TaskloopConfig
    >>> from agentic_humanoids.taskloop.motion.config import load_motion_config
    >>> from agentic_humanoids.taskloop.motion.export import PoseTracker
    >>> held = PoseTracker.controller_default().held
    >>> m, rep = ik_correction_motion(held, (0.03, 0.0, 0.0), "right", TaskloopConfig(), load_motion_config())
    >>> rep["ok"], [round(x, 3) for x in rep["shift_rb"]], rep["residual_m"] < 0.005, m.fps
    (True, [-0.048, 0.0, 0.0], True, 50.0)
    >>> import numpy as np; legs_still = bool(np.abs(m.q[:, :15] - m.q[0, :15]).max() == 0.0); legs_still
    True
"""

from __future__ import annotations

from typing import Any

import numpy as np

from agentic_humanoids.schemas import CanonicalMotion
from agentic_humanoids.taskloop.config import TaskloopConfig
from agentic_humanoids.taskloop.interfaces import Hand, Vec3
from agentic_humanoids.taskloop.motion.config import MotionTrackConfig
from agentic_humanoids.taskloop.motion.export import HeldPose
from agentic_humanoids.taskloop.motion.request import palm_offset_m

__all__ = ["ik_correction_motion", "palm_point_pelvis", "static_palm_ik"]


def _chain(hand: Hand, hand_model: str) -> Any:
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain

    return ArmChain(hand, tip=np.asarray(palm_offset_m(hand, hand_model)))


def palm_point_pelvis(q: Any, hand: Hand, hand_model: str = "configs/real/inspire_hand_model.yaml") -> np.ndarray:
    """Inspire palm point of ``hand`` in the pelvis frame for joint angles ``q`` (29, MuJoCo order).

    Example:
        >>> from agentic_humanoids.taskloop.motion.export import PoseTracker
        >>> [round(float(x), 2) for x in palm_point_pelvis(PoseTracker.controller_default().held.q, "right")]
        [0.21, -0.23, -0.14]
    """
    return _chain(hand, hand_model).tip_pos(np.asarray(q, float)[None])[0]


def static_palm_ik(q0: Any, target_pelvis: Any, hand: Hand, mc: MotionTrackConfig,
                   hand_model: str = "configs/real/inspire_hand_model.yaml") -> tuple[np.ndarray, float, bool]:  # fmt: skip
    """Solve the arm for a palm point ``target_pelvis`` from ``q0``: ``(q, residual_m, inside_margin)``.

    Example:
        >>> from agentic_humanoids.taskloop.motion.config import load_motion_config
        >>> from agentic_humanoids.taskloop.motion.export import PoseTracker
        >>> q0 = PoseTracker.controller_default().held.q
        >>> p = palm_point_pelvis(q0, "right") + [0.05, 0.0, 0.05]
        >>> q, res, ok = static_palm_ik(q0, p, "right", load_motion_config()); res < 1e-3, ok
        (True, True)
    """
    ch = _chain(hand, hand_model)
    mg = mc.ik.joint_margin_rad
    lo, hi = ch.lower + mg, ch.upper - mg
    q, err = ch.ik_position(np.asarray(q0, float)[None], np.asarray(target_pelvis, float)[None], lo, hi, iters=mc.ik.iters)
    x = q[0, ch.free_idx]
    inside = bool(np.all(x >= ch.lower + mg - 1e-9) and np.all(x <= ch.upper - mg + 1e-9))
    return q[0], float(err[0]), inside


def ik_correction_motion(held: HeldPose, error_rb: Vec3, hand: Hand, cfg: TaskloopConfig, mc: MotionTrackConfig, *,
                         wrist_extra_mass_kg: float = 0.0,
                         hand_model: str = "configs/real/inspire_hand_model.yaml") -> tuple[CanonicalMotion, dict[str, Any]]:  # fmt: skip
    """The correction motion (50 Hz, starts exactly at ``held``) and its report (``ok``, ``shift_rb``, ``residual_m``,
    ``target_pelvis``, ``max_dq_rad``, ``duration_s``, ``reason``). ``ok`` is False when the IK misses the goal by more
    than ``ik.residual_tol_m``; the motion is still returned (the export then refuses it).

    Example: see the module docstring.
    """
    from agentic_humanoids.frames import quat_to_mat
    from agentic_humanoids.real.capture import pelvis_pose_from_state

    g = cfg.hero.shift_gain
    shift = np.array([-g * float(e) for e in error_rb]) + 0.0
    shift[2] += mc.ik.gravity_sag_m_per_kg * wrist_extra_mass_kg
    R = quat_to_mat(np.asarray(held.root_quat, float))
    q0 = np.asarray(held.q, float)
    p0 = palm_point_pelvis(q0, hand, hand_model)
    target = p0 + R.T @ shift
    q1, res, inside = static_palm_ik(q0, target, hand, mc, hand_model)
    dq = float(np.abs(q1 - q0).max())
    dur = max(mc.ik.min_duration_s, dq / mc.ik.max_joint_speed_rad_s)
    n = int(round(dur * 50.0)) + 1
    s = np.linspace(0.0, 1.0, n)
    w = (10 * s**3 - 15 * s**4 + 6 * s**5)[:, None]
    q = q0 + w * (q1 - q0)
    rp0 = pelvis_pose_from_state(q0, [1.0, 0.0, 0.0, 0.0])[0].pos
    m = CanonicalMotion(q=q, root_pos=np.repeat(np.asarray(rp0, float)[None], n, 0),
                        root_quat=np.repeat(np.asarray(held.root_quat, float)[None], n, 0), fps=50.0,
                        provenance={"task": "ik_correction", "hand": hand, "shift_rb": shift.tolist()})  # fmt: skip
    ok = res <= mc.ik.residual_tol_m
    reason = "" if ok else f"IK misses the shifted palm goal by {res * 1000:.1f} mm (> {mc.ik.residual_tol_m * 1000:.0f} mm)"
    return m, {"ok": ok, "shift_rb": [round(float(x), 6) for x in shift], "residual_m": res, "inside_margin": inside,
               "target_pelvis": [round(float(x), 5) for x in target], "max_dq_rad": round(dq, 4),
               "duration_s": round(dur, 3), "reason": reason}  # fmt: skip
