"""Target-correcting arm IK for picks: the 130 post-pass up to the end of the contact window, then the correction is
CARRIED through the lift (the grasped object is attached to the palm, so the hand must stay on the shifted path).

1. :func:`agentic_humanoids.motiongen.ik.correct.correct_motion` on the clip truncated at ``contact_end`` (end of the
   ``contact`` phase) with ``ik.hold_after_frames`` covering the contact window (``pick.yaml generation.ik_overrides``):
   approach blended in, grasp point exact at the contact frame, held through the window (workspace check, radius guard
   and error codes unchanged);
2. every later frame (lift + hold): warm-started damped-least-squares position IK
   (:meth:`agentic_humanoids.motiongen.ik.arm_chain.ArmChain.ik_position`) of the same arm to the ORIGINAL pelvis-frame
   tip path shifted by the contact-window correction, starting from the original joints plus the previous frame's joint
   correction (smooth, minimum-change; joint box = limits - ``ik.joint_margin_rad``, never tighter than the original).

Running the trajectory solver over the whole lift instead takes 50-110 s per candidate (measured, 1-8 BLAS threads) vs
~0.5 s + a few ms here. Pure numpy; any env.

Example:
    >>> import numpy as np
    >>> from agentic_humanoids.schemas import CanonicalMotion, Phase
    >>> from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
    >>> m = CanonicalMotion.standing(70)
    >>> m.q[:, 22] = -0.6 * np.sin(np.linspace(0, np.pi / 2, 70))           # right shoulder pitch: reach then lift
    >>> m = m.copy(contact_frame=30, end_effector="right_rubber_hand", phases=[Phase("reach", 10, 30),
    ...            Phase("contact", 30, 35), Phase("retract", 35, 70)])
    >>> p0 = ArmChain("right").tip_pos(m.q[30:31])[0]
    >>> r = correct_pick_motion(m, p0 + [0.03, -0.02, 0.04])
    >>> r.ok, r.report["carry_frames"], r.report["carry_residual_max_m"] < 1e-3
    (True, 35, True)
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from agentic_humanoids.schemas import CanonicalMotion
from agentic_humanoids.schemas.motion import Phase

__all__ = ["correct_pick_motion", "contact_end_of", "palm_down_rotation"]


def contact_end_of(m: CanonicalMotion) -> int:
    """End frame (exclusive) of the ``contact`` phase (``contact_frame + 1`` without one).

    Example:
        >>> from agentic_humanoids.schemas import CanonicalMotion, Phase
        >>> contact_end_of(CanonicalMotion.standing(20).copy(contact_frame=5, phases=[Phase("contact", 5, 9)]))
        9
    """
    ph = [p for p in m.phases if p.name == "contact"]
    return int(ph[0].end) if ph else int(m.contact_frame or 0) + 1


def palm_down_rotation(motion: CanonicalMotion, side: str | None = None) -> np.ndarray:
    """Palm-down hand rotation (pelvis frame, ``*_wrist_yaw_link``) at the contact frame for the 039 top-grasp fallback:
    palm normal (right hand +y / left hand -y) along world -z, fingers (hand x) = the original fingers direction made
    horizontal (keeps the natural yaw), as in upstream ``Pick_real1/refine_motions_top.py`` (palm down, fingers forward).

    Example:
        >>> from agentic_humanoids.schemas import CanonicalMotion
        >>> R = palm_down_rotation(CanonicalMotion.standing(5).copy(contact_frame=2, end_effector="right_rubber_hand"))
        >>> (np.round(R[:, 1], 3) + 0.0).tolist(), round(float(np.linalg.det(R)), 6)
        ([0.0, 0.0, -1.0], 1.0)
    """
    from agentic_humanoids.frames import quat_to_mat

    from ..ik.arm_chain import ArmChain
    from ..ik.correct import _arm_of

    side = side or _arm_of(motion, None)
    c = int(motion.contact_frame or 0)
    rc = ArmChain(side).tip_pos_rot(motion.q[c:c + 1].astype(np.float64))[1][0]
    zw = quat_to_mat(np.asarray(motion.root_quat[c], dtype=np.float64)).T @ np.array([0.0, 0.0, 1.0])  # world up, pelvis frame
    x = rc[:, 0] - float(rc[:, 0] @ zw) * zw
    x = x / max(float(np.linalg.norm(x)), 1e-9)
    y = -zw if side == "right" else zw
    return np.stack([x, y, np.cross(x, y)], axis=1)


def correct_pick_motion(motion: CanonicalMotion, target_pelvis, *, cfg: Any = None, carry_iters: int = 20,
                        check_workspace: bool = True, pad: int = 3, palm_down: bool = False,
                        w_rot_target: float | None = None) -> Any:  # fmt: skip
    """Pick IK post-pass (module docs). Same contract as ``correct_motion``: returns an ``IKResult`` (``error`` set and
    the motion unchanged when the contact-window solve fails); ``report`` adds ``carry_frames``,
    ``carry_residual_max_m`` (worst lift-frame distance to the shifted path) and ``carry_s``. The trajectory solve runs
    on ``pad`` frames beyond the contact window (its last frame is pulled toward zero correction by the smoothness
    terms) and the full correction is held up to ``contact_end + pad`` (``ik.hold_after_frames`` raised if needed).
    ``palm_down`` (039 fallback for ``pick_top_table``): the window solve also turns the hand palm-down
    (:func:`palm_down_rotation`, weight ``w_rot_target``); ``report`` then has ``rot_target_deg`` and the pre-IK
    ``palm_z_pre`` / ``fingers_z_pre`` (grasp classification before the IK).

    Example: see the module docs.
    """
    from ..ik.arm_chain import ArmChain
    from ..ik.config import default_config
    from ..ik.correct import IKResult, _arm_of, correct_motion

    c = cfg or default_config()
    T = motion.num_frames
    cf = int(motion.contact_frame or 0)
    ce = int(np.clip(contact_end_of(motion), cf + 1, T))
    he = min(T, ce + int(pad))
    need = he - cf
    if c.ik.hold_after_frames < need:
        c = c.model_copy(update={"ik": c.ik.model_copy(update={"hold_after_frames": need})})
    head = motion if he >= T else motion.copy(
        q=motion.q[:he], root_pos=motion.root_pos[:he], root_quat=motion.root_quat[:he],
        phases=[Phase(p.name, p.start, min(p.end, he)) for p in motion.phases if p.start < he])  # fmt: skip
    kw: dict[str, Any] = {}
    pre: dict[str, Any] = {}
    if palm_down:
        from .metrics import grasp_metrics

        g0 = grasp_metrics(motion)
        pre = {"palm_z_pre": g0["palm_z"], "fingers_z_pre": g0["fingers_z"]}
        kw = {"rot_target": palm_down_rotation(motion), "w_rot_target": w_rot_target}
    res = correct_motion(head, target_pelvis, cfg=c, check_workspace=check_workspace, **kw)
    if res.error is not None or he >= T:
        rep = dict(res.report, carry_frames=0, carry_residual_max_m=0.0, carry_s=0.0, **pre)
        out = motion if res.error is not None else res.motion
        return IKResult(out, rep, res.error)
    t0 = time.time()
    side = _arm_of(motion, None)
    tip = tuple(motion.ee_tip_offset_m) if motion.ee_tip_offset_m else "rubber_hand"
    ch = ArmChain(side, tip)
    q0 = motion.q.astype(np.float64)
    qh = res.motion.q.astype(np.float64)
    q = q0.copy()
    q[:ce] = qh[:ce]
    fi = ch.free_idx
    p_orig = ch.tip_pos(q0[ce - 1:])                    # pelvis-frame tip path from the last head frame on
    delta = ch.tip_pos(qh[ce - 1:ce])[0] - p_orig[0]
    margin = float(c.ik.joint_margin_rad)
    lo_h, hi_h = ch.lower + margin, ch.upper - margin
    d = qh[ce - 1, fi] - q0[ce - 1, fi]
    errs = []
    for t in range(ce, T):
        qi = q0[t].copy()
        qi[fi] = q0[t, fi] + d
        lo, hi = np.minimum(lo_h, q0[t, fi]), np.maximum(hi_h, q0[t, fi])
        qs, err = ch.ik_position(qi[None], (p_orig[t - ce + 1] + delta)[None], lower=lo, upper=hi, iters=int(carry_iters))
        q[t] = qs[0]
        d = qs[0, fi] - q0[t, fi]
        errs.append(float(err[0]))
    rep = dict(res.report, carry_frames=T - ce, carry_residual_max_m=float(max(errs)) if errs else 0.0,
               carry_s=time.time() - t0, **pre)  # fmt: skip
    prov = dict(res.motion.provenance)
    if isinstance(prov.get("ik_correction"), dict):
        prov["ik_correction"] = dict(prov["ik_correction"], carry_frames=rep["carry_frames"],
                                     carry_residual_max_m=rep["carry_residual_max_m"], mode="pick_carry",
                                     **({"palm_down": True, **pre} if palm_down else {}))  # fmt: skip
    m_out = motion.copy(q=q.astype(motion.q.dtype), target=res.motion.target, provenance=prov)
    return IKResult(m_out, rep, None)
