"""Public IK entry point for callers (orchestrator closed-loop re-grounding 139, service/pipeline 047.1, eval 147).

:func:`correct_to_target` = frame conversion + arm choice (mirror rule) + :func:`~.correct.correct_motion` +
independent FK check. :func:`kinematic_target_error` is the G2A metric (FK contact point vs target, adapter FK).

Frames of ``target_xyz`` (all at the motion's contact frame):

* ``pelvis``: the pelvis frame (x fwd, y left, z up). **Use this for re-grounding**: express the world target in the
  *measured* sim pelvis frame and pass it here (or pass ``frame="world"`` + ``pelvis_pose_world``).
* ``robot_base``: yaw-only frame at the pelvis xy, z = 0 on the floor (what the reachable set uses).
* ``world``: the clip's world frame (``motion.root_pos``), or the sim world when ``pelvis_pose_world`` (the measured pelvis
  pose in that world) is given.

Arm rule (``arm="auto"``): right hand for pelvis-frame ``y <= 0``, left hand for ``y > 0``. When the chosen arm is not the
clip's effector arm, the clip is mirrored first (:func:`~.mirror.mirror_motion`; pelvis-frame coordinates are unchanged
by the mirror for an upright, yaw-zero stand clip at the origin -- the default reference).

Example:
    >>> import numpy as np
    >>> from agentic_humanoids.schemas import CanonicalMotion, Phase
    >>> m = CanonicalMotion.standing(60, pelvis_height_m=0.778)
    >>> m.q[:, 22] = -0.6 * np.sin(np.linspace(0, np.pi, 60)) ** 2; m.q[:, 25] = 0.8 * np.sin(np.linspace(0, np.pi, 60)) ** 2
    >>> m = m.copy(contact_frame=30, end_effector="right_rubber_hand",
    ...            phases=[Phase("reach", 10, 30), Phase("contact", 30, 31), Phase("retract", 31, 60)])
    >>> res = correct_to_target(m, [0.30, -0.15, 1.00], "robot_base")
    >>> res.ok, res.report["arm"], res.report["mirrored"], round(res.report["kinematic_err_m"] * 1000, 1)
    (True, 'right', False, 0.0)
    >>> res = correct_to_target(m, [0.30, 0.15, 1.00], "robot_base")          # y > 0 -> mirrored, left hand
    >>> res.ok, res.report["arm"], res.motion.end_effector
    (True, 'left', 'left_rubber_hand')
"""

from __future__ import annotations

from typing import Any

import numpy as np

from agentic_humanoids.common.errors import invalid_request
from agentic_humanoids.frames import Pose, make_robot_base
from agentic_humanoids.motiongen.ik.config import IKConfig, default_config
from agentic_humanoids.motiongen.ik.correct import IKResult, correct_motion
from agentic_humanoids.motiongen.ik.mirror import mirror_motion
from agentic_humanoids.motiongen.ik.workspace import select_arm
from agentic_humanoids.schemas import CanonicalMotion

__all__ = ["correct_to_target", "kinematic_target_error", "target_to_pelvis", "with_max_correction"]

_FRAMES = ("pelvis", "robot_base", "world")


def with_max_correction(cfg: IKConfig, max_correction_m: float) -> IKConfig:
    """Copy of ``cfg`` with ``ik.max_correction_m`` replaced (the correction-radius guard).

    Example:
        >>> with_max_correction(default_config(), 0.2).ik.max_correction_m, default_config().ik.max_correction_m
        (0.2, 0.3)
    """
    return cfg.model_copy(update={"ik": cfg.ik.model_copy(update={"max_correction_m": float(max_correction_m)})})


def _pelvis_pose(motion: CanonicalMotion, pelvis_pose_world: Pose | None) -> Pose:
    if pelvis_pose_world is not None:
        return pelvis_pose_world
    c = int(motion.contact_frame or 0)
    return Pose(motion.root_pos[c].astype(np.float64), motion.root_quat[c].astype(np.float64))


def target_to_pelvis(
    motion: CanonicalMotion, target_xyz: Any, frame: str = "pelvis", pelvis_pose_world: Pose | None = None
) -> np.ndarray:
    """Express ``target_xyz`` in the pelvis frame at the contact frame (see module docs for the three frames).

    Example:
        >>> m = CanonicalMotion.standing(10, pelvis_height_m=0.778).copy(contact_frame=5)
        >>> target_to_pelvis(m, [0.3, -0.1, 1.0], "robot_base").round(3).tolist()
        [0.3, -0.1, 0.222]
        >>> target_to_pelvis(m, [1.3, -0.1, 1.0], "world", Pose([1.0, 0.0, 0.778])).round(3).tolist()   # measured pelvis
        [0.3, -0.1, 0.222]
    """
    if frame not in _FRAMES:
        raise ValueError(f"frame must be one of {_FRAMES}, got {frame!r}")
    p = np.asarray(target_xyz, dtype=np.float64).reshape(3)
    if frame == "pelvis":
        return p
    pose = _pelvis_pose(motion, pelvis_pose_world)
    world = make_robot_base(pose).apply(p) if frame == "robot_base" else p
    return pose.inverse().apply(world)


def kinematic_target_error(motion: CanonicalMotion, target_pelvis: Any | None = None) -> float:
    """G2A metric: distance (m) between the FK effector point at ``contact_frame`` and the target.

    Uses the adapter's whole-body FK (independent of the IK chain) and ``motion.end_effector`` (``*_rubber_hand``).
    The target is ``target_pelvis`` (pelvis frame at contact) if given, else ``motion.target['world']``.

    Example:
        >>> m = CanonicalMotion.standing(4).copy(contact_frame=2, end_effector="right_rubber_hand")
        >>> from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
        >>> p = ArmChain("right").tip_pos(m.q[2:3])[0]
        >>> round(kinematic_target_error(m, p + [0.0, 0.0, 0.01]), 4)
        0.01
    """
    from agentic_humanoids.adapter.fk import effector_pos
    from agentic_humanoids.frames import quat_to_mat

    c = int(motion.contact_frame)
    q = motion.q[c : c + 1].astype(np.float64)
    rp = motion.root_pos[c : c + 1].astype(np.float64)
    rq = motion.root_quat[c : c + 1].astype(np.float64)
    ee = effector_pos(q, rp, rq, motion.end_effector or "right_rubber_hand")[0]
    if target_pelvis is not None:
        tw = quat_to_mat(rq[0]) @ np.asarray(target_pelvis, dtype=np.float64) + rp[0]
    else:
        tw = np.asarray(motion.target["world"], dtype=np.float64)
    return float(np.linalg.norm(ee - tw))


def _side_of(motion: CanonicalMotion) -> str | None:
    ee = motion.end_effector or ""
    return "right" if ee.startswith("right") else "left" if ee.startswith("left") else None


def correct_to_target(
    motion: CanonicalMotion, target_xyz: Any, frame: str = "pelvis", *, arm: str = "auto",
    pelvis_pose_world: Pose | None = None, cfg: IKConfig | None = None, max_correction_m: float | None = None,
    check_workspace: bool = True,
) -> IKResult:  # fmt: skip
    """Make the effector of ``motion`` hit ``target_xyz`` at ``contact_frame`` (pelvis/root/legs held; one arm changes).

    Args:
        motion: a generated reach/press CanonicalMotion with ``contact_frame`` and ``end_effector`` (right or left hand).
        target_xyz: ``(3,)`` m in ``frame`` (``pelvis`` | ``robot_base`` | ``world``).
        arm: ``auto`` (right for y <= 0, left for y > 0; mirrors the clip if needed) | ``right`` | ``left``.
        pelvis_pose_world: measured pelvis pose (sim world) used to convert ``world``/``robot_base`` targets; default: the
            clip's own root at the contact frame.
        cfg: :class:`IKConfig`; max_correction_m: override the correction-radius guard (default ``ik.max_correction_m``).
        check_workspace: consult the 037 map first (out-of-workspace -> ``TARGET_UNREACHABLE``, motion unchanged).

    Returns:
        :class:`IKResult` (errors returned, never raised). ``report`` adds ``frame, target_input, target_pelvis, mirrored,
        kinematic_err_m`` to the :func:`correct_motion` report. Error codes: ``INVALID_REQUEST`` (bad frame/arm/target),
        ``GENERATION_FAILED`` + ``detail.reason = TARGET_CORRECTION_TOO_LARGE`` (regenerate instead), ``TARGET_UNREACHABLE``
        (``out_of_workspace`` or ``ik_residual_above_tol``).

    Example:
        >>> m = CanonicalMotion.standing(5)
        >>> correct_to_target(m, [0.3, 0, 1.0], "camera").error.code.value
        'INVALID_REQUEST'
    """
    ic = cfg or default_config()
    if max_correction_m is not None:
        ic = with_max_correction(ic, max_correction_m)
    if frame not in _FRAMES or arm not in ("auto", "left", "right"):
        return IKResult(motion, {"status": "invalid_request"},
                        invalid_request(f"bad frame {frame!r} or arm {arm!r}", stage="ik_correct",
                                        detail={"reason": "bad_frame_or_arm"}))  # fmt: skip
    try:
        tp = target_to_pelvis(motion, target_xyz, frame, pelvis_pose_world)
    except (ValueError, TypeError) as e:
        return IKResult(motion, {"status": "invalid_request"},
                        invalid_request(f"bad target: {e}", stage="ik_correct", detail={"reason": "bad_target"}))  # fmt: skip
    side = select_arm(float(tp[1])) if arm == "auto" else arm
    src = _side_of(motion)
    mirrored = src is not None and src != side
    m = mirror_motion(motion) if mirrored else motion
    res = correct_motion(m, tp, cfg=ic, arm=side if src is not None else None, check_workspace=check_workspace)
    res.report.update(frame=frame, target_input=np.asarray(target_xyz, dtype=float).tolist(), target_pelvis=tp.tolist(),
                      mirrored=bool(mirrored), arm=side)  # fmt: skip
    if res.report.get("status") not in ("invalid_request",) and res.motion.contact_frame is not None:
        res.report["kinematic_err_m"] = kinematic_target_error(res.motion, tp)
    return res
