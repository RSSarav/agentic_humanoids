"""Release correction of the closed-loop ``place`` (:mod:`.place_exec`): SONIC-trackable joint box, local joint step.

Why (measured on clifford, ``runs/orchestrator/sort/base_v2_L*``, 2026-12-09; see the README place section): the held
cube's error at the release check is SONIC's ARM JOINT tracking error (cube minus forward kinematics of the MEASURED joints
at the measured pelvis: <= 4 mm xy at every check), not pelvis drift. SONIC stops the right shoulder yaw near -48 deg and
the wrist pitch near +-23 deg whatever is commanded beyond, and every place plan commanded shoulder yaw -83..-147 deg. The
earlier correction re-solved the arm IK (24 random restarts) for "planned point minus tracking error": it jumped to another
arm branch (command changes of 142-243 deg) whose tracking error had nothing to do with the measured one (L4 s0: 52 mm
-> 158 mm -> 116 mm), or the pre-compensated point went 12-19 cm down and had no IK (L0 s0: zero corrections). The two
places that converged moved the command 16 / 36 deg.

This module gives the place IK a joint box SONIC tracks (:func:`arm_limits`) and a LOCAL correction
(:func:`local_correction`): a damped least-squares step of the commanded arm joints, computed with the arm Jacobian at the
measured joints, bounded per joint, never moving joints SONIC does not track (the wrist pitch), so the tracking error of
the next check stays the one just measured.

Example:
    >>> import numpy as np
    >>> lo, hi = arm_limits("right", {"wrist_pitch": [-23.0, 23.0]})
    >>> round(float(np.degrees(hi[5])), 1), bool(lo[0] < -2.0)
    (23.0, True)
"""

from __future__ import annotations

from typing import Any

import numpy as np

from agentic_humanoids.frames import Pose, quat_to_mat

__all__ = ["arm_limits", "frozen_mask", "local_correction", "arm_move_reference"]


def _suffix_index(name: str) -> int:
    from agentic_humanoids.motiongen.ik.arm_chain import ARM_JOINT_SUFFIXES

    n = name if name.endswith("_joint") else f"{name}_joint"
    if n not in ARM_JOINT_SUFFIXES:
        raise ValueError(f"unknown arm joint {name!r} (one of {[s[:-6] for s in ARM_JOINT_SUFFIXES]})")
    return ARM_JOINT_SUFFIXES.index(n)


def arm_limits(side: str, limits_deg: dict[str, Any] | None) -> tuple[np.ndarray, np.ndarray]:
    """Box of the 7 arm joints of ``side`` (radians, ``ARM_JOINT_SUFFIXES`` order): the hard limits, narrowed by
    ``limits_deg`` = ``{joint suffix: [lo, hi] deg}`` (e.g. ``shoulder_yaw``, ``wrist_pitch``).

    Example:
        >>> lo, hi = arm_limits("left", {"shoulder_yaw": [-45, 45]}); np.degrees([lo[2], hi[2]]).round(1).tolist()
        [-45.0, 45.0]
    """
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain

    ch = ArmChain(side)
    lo, hi = ch.lower[:7].copy(), ch.upper[:7].copy()
    for name, (a, b) in (limits_deg or {}).items():
        j = _suffix_index(name)
        lo[j], hi[j] = max(lo[j], np.radians(float(a))), min(hi[j], np.radians(float(b)))
    return lo, hi


def frozen_mask(names) -> np.ndarray:
    """(7,) bool: arm joints the correction does not move (suffixes, ``wrist_pitch`` or ``wrist_pitch_joint``).

    Example:
        >>> frozen_mask(["wrist_pitch"]).astype(int).tolist()
        [0, 0, 0, 0, 0, 1, 0]
    """
    m = np.zeros(7, dtype=bool)
    for n in names or ():
        m[_suffix_index(str(n))] = True
    return m


def local_correction(q_meas, q_cmd, body: Pose, side: str, tip, dx_w, *, limits, frozen, damping: float, max_step_rad: float,
                     iters: int) -> tuple[np.ndarray, dict[str, Any]]:  # fmt: skip
    """New arm command ``q_cmd + dq``: ``dq`` moves the held object (IK tip ``tip``, wrist frame) by ``dx_w`` (world) on
    the arm as MEASURED (``q_meas``, body ``body``). Damped least squares (damping ``damping`` m) iterated ``iters`` times on
    the kinematic model, each joint within ``max_step_rad`` of its measured angle and inside ``limits``; ``frozen`` (7,)
    joints keep their command. No restarts: the arm stays on its branch, so SONIC's tracking error at the new command is
    close to the one just measured (the assumption the correction rests on).

    Returns ``(q (29,), info)`` with ``dq_deg`` (7), ``step_max_deg`` and ``model_residual_mm`` (model object vs the
    requested one; > 0 when the box or the step bound stopped it).

    Example:
        >>> from agentic_humanoids.orchestrator.pick.grasp import palm_offset
        >>> q = np.zeros(29); q[25] = 1.0
        >>> lim = arm_limits("right", None)
        >>> q2, info = local_correction(q, q, Pose([0, 0, 0.78]), "right", palm_offset("right"), [0.0, -0.03, 0.0], limits=lim,
        ...                             frozen=frozen_mask(["wrist_pitch"]), damping=0.02, max_step_rad=0.5, iters=30)
        >>> info["model_residual_mm"] < 1.0, bool(q2[27] == q[27])
        (True, True)
    """
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain

    ch = ArmChain(side, tuple(float(x) for x in np.asarray(tip, dtype=np.float64)))
    qm = np.asarray(q_meas, dtype=np.float64).reshape(1, 29).copy()
    idx = ch.free_idx
    x0 = qm[0, idx].copy()
    lo_l, hi_l = (np.asarray(v, dtype=np.float64) for v in limits)
    lo = np.maximum(lo_l, x0 - max_step_rad)
    hi = np.minimum(hi_l, x0 + max_step_rad)
    lo, hi = np.minimum(lo, x0), np.maximum(hi, x0)  # a measured joint outside the box may stay where it is
    fr = np.asarray(frozen, dtype=bool)
    lo[fr], hi[fr] = x0[fr], x0[fr]
    R = quat_to_mat(np.asarray(body.quat, dtype=np.float64))
    p0 = ch.tip_pos(qm)[0]
    tgt = p0 + R.T @ np.asarray(dx_w, dtype=np.float64)
    x = x0.copy()
    q = qm.copy()
    w = (~fr).astype(np.float64)
    for _ in range(max(1, int(iters))):
        p, J = ch.tip_pos_jac(q)
        r = tgt - p[0]
        if float(np.linalg.norm(r)) < 1e-5:
            break
        Jw = J[0] * w[None]
        dx = Jw.T @ np.linalg.solve(Jw @ Jw.T + damping**2 * np.eye(3), r)
        x = np.clip(x + dx, lo, hi)
        q[0, idx] = x
    res = float(np.linalg.norm(tgt - ch.tip_pos(q)[0]))
    dq = x - x0
    out = np.asarray(q_cmd, dtype=np.float64).reshape(29).copy()
    out[idx] = np.clip(out[idx] + dq, np.minimum(lo_l, out[idx]), np.maximum(hi_l, out[idx]))
    return out, {"dq_deg": np.round(np.degrees(dq), 1).tolist(), "step_max_deg": round(float(np.degrees(np.abs(dq).max())), 1),
                 "model_residual_mm": round(1000 * res, 1)}  # fmt: skip


def arm_move_reference(q0, q1, body: Pose, side: str, fps: float, move_s: float, hold_s: float, source: str):
    """Short reference: min-jerk arm move ``q0 -> q1`` of ``side`` in ``move_s``, then ``hold_s`` of hold, body fixed at
    ``body``, grasp window kept open (no release frame), like ``place_reference(..., release=False)``.

    Example:
        >>> m = arm_move_reference(np.zeros(29), np.full(29, 0.1), Pose([0, 0, 0.78]), "right", 20.0, 1.0, 0.6, "test")
        >>> m.num_frames, float(m.q[-1][22]), float(m.q[-1][15])
        (33, 0.10000000149011612, 0.0)
    """
    from agentic_humanoids.orchestrator.pick.reference import ARM_SLICE, min_jerk
    from agentic_humanoids.schemas import CanonicalMotion, Phase

    arm = ARM_SLICE[side]
    q0 = np.asarray(q0, dtype=np.float64).reshape(29)
    q1 = np.asarray(q1, dtype=np.float64).reshape(29)
    n_mv, n_hold = max(2, int(round(move_s * fps))), max(1, int(round(hold_s * fps)))
    q = np.repeat(q0[None], n_mv + n_hold + 1, 0)
    q[:n_mv, arm] = q0[arm] + min_jerk(n_mv)[:, None] * (q1[arm] - q0[arm])
    q[n_mv:, arm] = q1[arm]
    T = len(q)
    return CanonicalMotion(q=q.astype(np.float32), root_pos=np.repeat(np.asarray(body.pos, dtype=np.float32).reshape(1, 3), T, 0),
                           root_quat=np.repeat(np.asarray(body.quat, dtype=np.float32).reshape(1, 4), T, 0), fps=float(fps),
                           phases=[Phase("reach", 0, n_mv), Phase("contact", n_mv, T)], contact_frame=n_mv, end_effector=f"{side}_rubber_hand",
                           provenance={"source": source, "grasp_window": {"open_frame": None, "release_frame": None}})  # fmt: skip
