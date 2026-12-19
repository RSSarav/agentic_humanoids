"""Ground reach and rise: a live DreamControl ``pick_ground`` clip made playable with the feet planted, balanced,
IK-corrected onto the PLANNED grasp (palm point + palm orientation), cut at the grasp; and the stand-up holding the
object from the measured crouched pose.

Why this way (docs/real_robot.md "Ground pick"): DreamControl's ground pick walks in, crouches, grasps and stands up in
one clip. SONIC does not track where the pelvis ends up (0.22-0.37 m drift in the sim gate), and the clip is not
balanced at its grasp (CoM past the toes). So the clip's steps are removed and its pelvis is moved over the feet
(Shamak's ``real.planted.plant_feet`` + ``real.balance``), the reaching arm is re-solved (``motiongen.ik.correct``) so
the Inspire palm point sits at the grasp point with the planned palm orientation, the CoM is re-balanced after the
arm moved it (``balance_passes``), and the result is exported with the hard whole-body checks
(``safety.whole_body``: joint speed, pelvis speed, crouch depth, floor clearance, CoM inside the feet). A clip that is
too fast is slowed (``slow_down_factors``, tried in order); a threshold is never loosened.

* ``ground_reach`` = the planted clip from standing to the grasp frame, held ``plant.grasp_hold_s`` (fingers close
  there; the hand tool and the C3 / C4 gates decide the grasp).
* ``rise`` = the same clip from the grasp frame to standing (DreamControl's own stand-up with the object; the arm
  correction is carried through it), started from the measured crouched joints (feet planted, legs re-solved).

Frames: ``robot_base`` = the stance the robot stands on when the motion starts (feet midpoint on the floor, x forward,
z up), the same frame the planted clip is built in. The grasp point is where the Inspire PALM CENTRE goes
(``configs/real/inspire_hand_model.yaml`` ``palm_centre_m``), not the object centre.

Example (synthetic crouch clip, CPU, no DreamControl; the grasp point is a little off the clip's hand):
    >>> import numpy as np
    >>> from agentic_humanoids.taskloop.motion.config import GroundReachCfg
    >>> m = demo_dc_clip()
    >>> p0, R = planted_pose(m, "right")        # where the planted clip's palm is at its grasp frame, and its wrist
    >>> plan = plan_ground_clip(m, p0 + [0.02, 0.0, -0.03], "right", R, GroundReachCfg())
    >>> plan.report["ik_residual_m"] < 0.01, plan.report["min_com_margin_m"] > 0.02, plan.ok
    (True, True, True)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from agentic_humanoids.frames import mat_to_quat, quat_to_mat
from agentic_humanoids.schemas import CanonicalMotion
from agentic_humanoids.schemas.motion import Phase
from agentic_humanoids.taskloop.motion.config import GroundReachCfg

__all__ = ["wrist_rotation_rb", "mirror_clip", "planted_pose", "dc_aim_rb", "plan_ground_clip", "GroundPlan", "reach_part", "rise_part", "planted_palm",
           "palm_pose_rb", "com_margin", "demo_dc_clip", "export_slowed", "HAND_MODEL"]  # fmt: skip

HAND_MODEL = "configs/real/inspire_hand_model.yaml"


def _palm_tip(hand: str, hand_model: str = HAND_MODEL) -> tuple[float, float, float]:
    from agentic_humanoids.taskloop.motion.request import palm_offset_m

    return palm_offset_m(hand, hand_model)  # type: ignore[arg-type]


def wrist_rotation_rb(approach: str, palm_yaw_rad: float, approach_yaw_rad: float = 0.0) -> np.ndarray:
    """Planned ``*_wrist_yaw_link`` orientation (3x3, columns = wrist x / y / z in ``robot_base``) at the grasp, in the
    grasp planner's convention (``taskloop.grasp_plan``, ``sim.grasp_rig.wrist_rotation``): wrist y (closing axis /
    palm normal) horizontal at ``palm_yaw_rad``; wrist x (fingers) straight down for ``top``, horizontal at
    ``approach_yaw_rad`` for ``side``; z = x cross y. The grasp plan's ``wrist_rot_rb`` is used as is when given.

    Example (the side pinch the planner returns for a box straight ahead: fingers forward, palm y to the right):
        >>> R = wrist_rotation_rb("side", -np.pi / 2, 0.0); np.round(R, 3).tolist()
        [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]
        >>> np.round(wrist_rotation_rb("top", np.pi / 2)[:, 0], 3).tolist()      # fingers down
        [0.0, 0.0, -1.0]
    """
    y = np.array([np.cos(palm_yaw_rad), np.sin(palm_yaw_rad), 0.0])
    if approach == "top":
        x = np.array([0.0, 0.0, -1.0])
    elif approach == "side":
        x = np.array([np.cos(approach_yaw_rad), np.sin(approach_yaw_rad), 0.0])
    else:
        raise ValueError(f"approach must be 'top' or 'side', got {approach!r}")
    return np.stack([x, y, np.cross(x, y)], axis=1) + 0.0


def dc_aim_rb(grasp_rb: Any, hand: str, R_palm: np.ndarray, g: GroundReachCfg, dc_tip_m: float = 0.0415,
              hand_model: str = HAND_MODEL, tip: Any | None = None) -> tuple[np.ndarray, list[str]]:  # fmt: skip
    """The point DreamControl is asked to put its hand at (its rubber-hand origin, ``dc_tip_m`` along the wrist x),
    for the hand point ``tip`` (wrist frame; default the Inspire palm centre) at ``grasp_rb`` with wrist orientation
    ``R_palm``; raised to ``dc_min_aim_z_m`` and moved out to
    ``dc_min_aim_x_m`` (API-1's pick_ground gate) when inside them, with a note. The aim only conditions DreamControl:
    the planting drops the clip's walk-in, and the palm IK + balance decide where the palm ends up (``plan_ground_clip``
    reports how far that is from the clip's own palm, ``ik_delta_m``, capped by ``max_ik_correction_m``).

    Example:
        >>> from agentic_humanoids.taskloop.motion.config import GroundReachCfg
        >>> R, tip = wrist_rotation_rb("side", -np.pi / 2), (0.1953, 0.0486, 0.028)   # the planner's side pinch
        >>> a, notes = dc_aim_rb((0.45, -0.12, 0.30), "right", R, GroundReachCfg(), tip=tip)
        >>> np.round(a, 3).tolist(), notes
        ([0.296, -0.071, 0.328], [])
        >>> a, notes = dc_aim_rb((0.45, -0.12, 0.03), "right", R, GroundReachCfg(), tip=tip)
        >>> round(float(a[2]), 3), notes[0][:30]
        (0.25, 'aim z 0.058 m raised to 0.25 m')
        >>> a, notes = dc_aim_rb((0.30, -0.12, 0.30), "right", R, GroundReachCfg(), tip=tip)
        >>> round(float(a[0]), 3), notes[0][:31]
        (0.2, 'aim x 0.146 m moved out to 0.2 m')
    """
    t = np.asarray(tip if tip is not None else _palm_tip(hand, hand_model), float) - np.array([dc_tip_m, 0.0, 0.0])
    aim = np.asarray(grasp_rb, float) - R_palm @ t
    aim[0] += g.dc_aim_forward_m
    notes = []
    if aim[2] < g.dc_min_aim_z_m:
        notes.append(f"aim z {aim[2]:.3f} m raised to {g.dc_min_aim_z_m:g} m (API-1 pick_ground gate); the arm IK "
                     f"covers the {g.dc_min_aim_z_m - aim[2]:.3f} m")  # fmt: skip
        aim[2] = g.dc_min_aim_z_m
    if aim[0] < g.dc_min_aim_x_m:
        notes.append(f"aim x {aim[0]:.3f} m moved out to {g.dc_min_aim_x_m:g} m (API-1 pick_ground gate; the planting "
                     f"drops DreamControl's walk-in, so this only lengthens the walk it generates)")  # fmt: skip
        aim[0] = g.dc_min_aim_x_m
    return aim, notes


def palm_pose_rb(m: CanonicalMotion, k: int, hand: str, hand_model: str = HAND_MODEL,
                 tip: Any | None = None) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Hand point ``tip`` (wrist frame; default the Inspire palm centre) (3,) and wrist rotation (3, 3) of ``hand`` at
    frame ``k`` of ``m`` (robot_base / world of the clip).

    Example:
        >>> m = demo_dc_clip(); p, R = palm_pose_rb(m, 0, "right"); p.shape, round(float(np.linalg.det(R)), 6)
        ((3,), 1.0)
    """
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain

    ch = ArmChain(hand, np.asarray(tip if tip is not None else _palm_tip(hand, hand_model), float))
    tp, tr = ch.tip_pos_rot(np.asarray(m.q[k : k + 1], float))
    Rp = quat_to_mat(np.asarray(m.root_quat[k], float))
    return np.asarray(m.root_pos[k], float) + Rp @ tp[0], Rp @ tr[0]


def com_margin(m: CanonicalMotion, payload_kg: float = 0.0, hand: str = "right", hand_model: str = HAND_MODEL) -> np.ndarray:
    """Per frame, how far (m) the CoM sits inside the feet's support polygon (``real.balance``), with the Inspire hands'
    extra wrist mass (``safety.whole_body``) and ``payload_kg`` at the ``hand``'s palm centre (the object).

    Example:
        >>> m = demo_dc_clip(); a = com_margin(m); b = com_margin(m, 2.0)
        >>> a.shape == (m.num_frames,), bool(b.min() <= a.min() + 1e-9)
        (True, True)
    """
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
    from agentic_humanoids.real.balance import com_positions, support_margin
    from agentic_humanoids.real.config import load_real_config
    from agentic_humanoids.real.g1_mass import BODY_MASS

    w = load_real_config().safety.whole_body
    q, rp, rq = (np.asarray(x, float) for x in (m.q, m.root_pos, m.root_quat))
    com = com_positions(q, rp, rq, w.wrist_extra_mass_kg, w.wrist_extra_offset_m)
    if payload_kg > 0:
        mass = float(np.sum(BODY_MASS)) + 2 * w.wrist_extra_mass_kg
        tp = ArmChain(hand, np.asarray(_palm_tip(hand, hand_model), float)).tip_pos(q)
        palm = rp + np.einsum("tij,tj->ti", quat_to_mat(rq), tp)
        com = (com * mass + payload_kg * palm) / (mass + payload_kg)
    return support_margin(com, q, rp, rq)


@dataclass
class GroundPlan:
    """Result of :func:`plan_ground_clip`: the whole planted, balanced, IK-corrected clip (stand -> crouch -> grasp held
    -> stand), the grasp frame, the end of the grasp hold, ``ok`` / ``reasons`` and the measured ``report``.

    Example: see the module docstring.
    """

    motion: CanonicalMotion
    contact_frame: int
    hold_end: int
    ok: bool
    reasons: list[str] = field(default_factory=list)
    report: dict[str, Any] = field(default_factory=dict)


def _crouch_weight(m: CanonicalMotion) -> np.ndarray:
    z = np.asarray(m.root_pos[:, 2], float)
    c = int(m.contact_frame or 0)
    return np.clip((z[0] - z) / max(z[0] - z[c], 1e-6), 0.0, 1.0)


def _rebalance(m: CanonicalMotion, hand: str, plant_cfg: Any, wm: float, wo: float) -> tuple[CanonicalMotion, dict[str, Any]]:
    """Move the pelvis (back, height, pitch; ``real.planted.balance_offset``) at the grasp frame so the CoM is over
    the feet again after the arm IK, scaled by the crouch depth over the clip; legs re-solved (feet fixed)."""
    from agentic_humanoids.real.planted import _feet, _pitch_about, _stance_frame, balance_offset, solve_legs

    q, rp, rq = (np.array(x, float) for x in (m.q, m.root_pos, m.root_quat))
    fp, fr = _feet(q[:1], rp[:1], rq[:1])
    o_s, S_s = _stance_frame(fp[0])
    c = int(m.contact_frame or 0)
    bal = balance_offset(q[c], rp[c], quat_to_mat(rq[c]), o_s, S_s, fp[0], fr[0], f"{hand}_rubber_hand", plant_cfg, wm, wo)
    w = _crouch_weight(m)
    for i, wi in enumerate(w):
        rp[i] = rp[i] + wi * (S_s @ np.array([bal["dx_m"], 0.0, bal["dz_m"]]))
        rq[i] = mat_to_quat(_pitch_about(S_s, wi * bal["pitch_rad"]) @ quat_to_mat(rq[i]))
    q, err = solve_legs(q, rp, rq, fp[0], fr[0], plant_cfg)
    bal["leg_error_m"] = round(err, 6)
    return m.copy(q=q.astype(np.float32), root_pos=rp, root_quat=rq), bal


def plan_ground_clip(m_dc: CanonicalMotion, grasp_rb: Any, hand: str, R_palm: np.ndarray, g: GroundReachCfg, *,
                     time_scale: float = 2.0, hand_model: str = HAND_MODEL, plant_cfg: Any = None,
                     tip: Any | None = None) -> GroundPlan:  # fmt: skip
    """Plant + balance + arm IK (position and orientation) of a DreamControl ground-pick clip so the hand point ``tip``
    (``*_wrist_yaw_link`` frame; default the Inspire palm centre; the grasp plan's pinch point) is at ``grasp_rb``
    with the wrist orientation ``R_palm``. A left-hand plan needs a left-hand clip (``mirror_clip``).

    ``report``: ``ik_delta_m`` (how far the IK moved the palm from where the balanced clip had it), ``ik_residual_m``
    (palm centre vs grasp point at the grasp frame), ``rot_err_deg`` (wrist vs planned orientation),
    ``min_com_margin_m`` (with the hands' extra mass), ``min_pelvis_z_m``, ``max_foot_error_m``, ``balance`` (each pass).
    ``ok`` only when the IK is within ``ik_tol_m`` / ``rot_tol_deg``, the correction within ``max_ik_correction_m`` and
    the CoM inside the feet by ``safety.whole_body.min_com_support_margin_m``; never raises for a miss.

    Example: see the module docstring.
    """
    from agentic_humanoids.motiongen.ik.config import load_ik_config
    from agentic_humanoids.motiongen.ik.correct import correct_motion
    from agentic_humanoids.real.config import load_real_config
    from agentic_humanoids.real.planted import plant_feet

    rc = load_real_config()
    w = rc.safety.whole_body
    pc = plant_cfg or rc.ground_pick.plant
    if not (m_dc.end_effector or "").startswith(hand):
        return GroundPlan(m_dc, int(m_dc.contact_frame or 0), int(m_dc.contact_frame or 0), False,
                          [f"clip reaches with {m_dc.end_effector}, grasp planned for the {hand} hand"])  # fmt: skip
    P = plant_feet(m_dc, pc, rc.export.controller_default_q_mj, time_scale=time_scale, wrist_extra_mass_kg=w.wrist_extra_mass_kg,
                   wrist_extra_offset_m=w.wrist_extra_offset_m)  # fmt: skip
    c = int(P.contact_frame)
    hold = int(P.provenance["planted"]["grasp_hold_frames"])
    n_after = P.num_frames - (c + hold + 1)
    ikc = load_ik_config([f"ik.max_correction_m={g.max_ik_correction_m}", f"ik.hold_after_frames={hold + 1}",
                          f"ik.ramp_out_frames={max(1, n_after)}"])  # fmt: skip
    tip = tuple(float(v) for v in (tip if tip is not None else _palm_tip(hand, hand_model)))
    goal = np.asarray(grasp_rb, float)
    p_before, _ = palm_pose_rb(P, c, hand, hand_model, tip)
    rep: dict[str, Any] = {"grasp_rb": goal.round(4).tolist(), "palm_before_ik_rb": p_before.round(4).tolist(),
                           "ik_delta_m": round(float(np.linalg.norm(goal - p_before)), 4), "balance": [P.provenance["planted"]["balance"]],
                           "planted": {k: v for k, v in P.provenance["planted"].items() if k != "balance"}}  # fmt: skip
    reasons: list[str] = []
    for k in range(g.balance_passes):
        Rc = quat_to_mat(np.asarray(P.root_quat[c], float))
        tgt = Rc.T @ (goal - np.asarray(P.root_pos[c], float))
        res = correct_motion(P, tgt, cfg=ikc, arm=hand, tip=tip, check_workspace=False, rot_target=Rc.T @ R_palm,
                             w_rot_target=g.w_rot_target)  # fmt: skip
        if res.error is not None and res.report.get("status") == "correction_rejected":
            reasons.append(f"IK: palm {res.report.get('delta_m', 0):.3f} m from the grasp point > max_ik_correction_m "
                           f"{g.max_ik_correction_m:g}")  # fmt: skip
            break
        P = res.motion
        marg = com_margin(P, hand=hand, hand_model=hand_model)
        if marg.min() >= w.min_com_support_margin_m or k == g.balance_passes - 1:
            break
        P, bal = _rebalance(P, hand, pc, w.wrist_extra_mass_kg, w.wrist_extra_offset_m)
        rep["balance"].append(bal)
    p, Rw = palm_pose_rb(P, c, hand, hand_model, tip)
    resid = float(np.linalg.norm(p - goal))
    cosang = np.clip((np.trace(R_palm.T @ Rw) - 1.0) / 2.0, -1.0, 1.0)
    rot = float(np.degrees(np.arccos(cosang)))
    marg = com_margin(P, hand=hand, hand_model=hand_model)
    from agentic_humanoids.real.planted import _feet

    fp, _ = _feet(np.asarray(P.q, float), np.asarray(P.root_pos, float), np.asarray(P.root_quat, float))
    foot_err = float(np.abs(fp - fp[:1]).max())
    rep.update({"ik_residual_m": round(resid, 4), "palm_rb": p.round(4).tolist(), "rot_err_deg": round(rot, 2),
                "min_com_margin_m": round(float(marg.min()), 4), "com_margin_at_grasp_m": round(float(marg[c]), 4),
                "min_pelvis_z_m": round(float(np.asarray(P.root_pos)[:, 2].min()), 4), "max_foot_error_m": round(foot_err, 5),
                "contact_frame": c, "hold_frames": hold, "fps": float(P.fps), "tip_in_wrist_m": list(tip)})  # fmt: skip
    if foot_err > g.max_foot_error_m:
        reasons.append(f"planting: the feet move {foot_err * 1000:.0f} mm (> {g.max_foot_error_m * 1000:g} mm): the legs cannot "
                       "follow this clip's crouch with both feet at the stance")  # fmt: skip
    if resid > g.ik_tol_m:
        reasons.append(f"IK: palm misses the grasp point by {resid * 1000:.0f} mm (> {g.ik_tol_m * 1000:.0f} mm)")
    if rot > g.rot_tol_deg:
        reasons.append(f"IK: palm orientation {rot:.0f} deg from the planned one (> {g.rot_tol_deg:g} deg)")
    if marg.min() < w.min_com_support_margin_m:
        reasons.append(f"balance: CoM {marg.min():.3f} m inside the feet (< {w.min_com_support_margin_m})")
    return GroundPlan(P, c, c + hold, not reasons, reasons, rep)


def _slice(m: CanonicalMotion, a: int, b: int, contact: int | None) -> CanonicalMotion:
    phases = [Phase(p.name, max(p.start, a) - a, min(p.end, b) - a) for p in m.phases if p.end > a and p.start < b]
    return m.copy(q=np.asarray(m.q[a:b]), root_pos=np.asarray(m.root_pos[a:b]), root_quat=np.asarray(m.root_quat[a:b]),
                  phases=phases, contact_frame=contact)  # fmt: skip


def reach_part(plan: GroundPlan) -> CanonicalMotion:
    """``ground_reach``: stand -> crouch -> palm at the grasp, held to the end of the grasp hold (contact frame kept).

    Example:
        >>> m = demo_dc_clip(); plan = plan_ground_clip(m, planted_palm(m, "right"), "right", planted_pose(m, "right")[1], GroundReachCfg())
        >>> r = reach_part(plan); r.num_frames == plan.hold_end + 1, r.contact_frame == plan.contact_frame
        (True, True)
    """
    return _slice(plan.motion, 0, plan.hold_end + 1, plan.contact_frame)


def rise_part(plan: GroundPlan, start_q: Any | None = None, blend_s: float = 0.5) -> tuple[CanonicalMotion, dict[str, Any]]:
    """``rise``: from the grasp (end of the hold) back to standing, the arm correction carried through. With
    ``start_q`` (the MEASURED crouched joints) the clip starts there: the pelvis pose follows from the planted feet
    (feet flat at the stance), then blends over ``blend_s`` (clip time) to the clip's grasp-hold pose, legs re-solved
    every frame. Returns the motion and a report (``start_dev_rad``: measured vs planned joints, ``start_palm_dev_m``).

    Example:
        >>> m = demo_dc_clip(); plan = plan_ground_clip(m, planted_palm(m, "right"), "right", planted_pose(m, "right")[1], GroundReachCfg())
        >>> r, rep = rise_part(plan, start_q=plan.motion.q[plan.hold_end] + 0.01)
        >>> bool(np.allclose(r.q[0], plan.motion.q[plan.hold_end] + 0.01, atol=1e-5)), rep["start_dev_rad"]
        (True, 0.01)
    """
    from agentic_humanoids.real.planted import _feet, solve_legs

    M = plan.motion
    k = plan.hold_end
    r = _slice(M, k, M.num_frames, 0)
    rep: dict[str, Any] = {"from_frame": int(k), "frames": int(r.num_frames), "start": "planned grasp pose"}
    if start_q is None:
        return r, rep
    q_s = np.asarray(start_q, float).reshape(29)
    q0, rp0, rq0 = (np.asarray(x, float) for x in (M.q[:1], M.root_pos[:1], M.root_quat[:1]))
    fp, fr = _feet(q0, rp0, rq0)  # the planted stance (the robot never stepped)
    # pelvis pose of the measured joints with the left foot at its planted pose: T_pelvis = T_foot * T_foot_in_pelvis^-1
    lp, lr = _feet(q_s[None], np.zeros((1, 3)), np.array([[1.0, 0.0, 0.0, 0.0]]))
    Rp = fr[0, 0] @ lr[0, 0].T
    pp = fp[0, 0] - Rp @ lp[0, 0]
    n = max(2, int(round(blend_s * float(M.fps))))
    s = np.linspace(0.0, 1.0, n)
    b = 10 * s**3 - 15 * s**4 + 6 * s**5
    qk, pk, Rk = np.asarray(M.q[k], float), np.asarray(M.root_pos[k], float), quat_to_mat(np.asarray(M.root_quat[k], float))
    from agentic_humanoids.real.planted import _slerp_R

    qb = q_s[None] + b[:, None] * (qk - q_s)[None]
    pb = pp[None] + b[:, None] * (pk - pp)[None]
    rb = np.stack([mat_to_quat(_slerp_R(Rp, Rk, float(x))) for x in b])
    qb_solved, err = solve_legs(qb.copy(), pb, rb, fp[0], fr[0])
    qb_solved[0] = q_s  # the measured pose itself is the first frame (its legs already put the feet where they are)
    out = r.copy(q=np.concatenate([qb_solved, np.asarray(r.q[1:], float)]).astype(np.float32),
                 root_pos=np.concatenate([pb, np.asarray(r.root_pos[1:], float)]),
                 root_quat=np.concatenate([rb, np.asarray(r.root_quat[1:], float)]),
                 phases=[Phase("blend", 0, n), Phase("retract", n, n + r.num_frames - 1)], contact_frame=0)  # fmt: skip
    hand = (M.end_effector or "right").split("_")[0]
    p_meas, _ = palm_pose_rb(out, 0, hand)
    p_plan, _ = palm_pose_rb(M, k, hand)
    rep.update({"start": "measured joints", "blend_frames": n, "leg_error_m": round(err, 6),
                "start_dev_rad": round(float(np.abs(q_s - qk).max()), 4),
                "start_palm_dev_m": round(float(np.linalg.norm(p_meas - p_plan)), 4)})  # fmt: skip
    return out, rep


def export_slowed(m: CanonicalMotion, held: Any, kind: str, out_dir: Any, motion_id: str, mc: Any, *,
                  hosts: dict[str, str] | None = None, extra_meta: dict[str, Any] | None = None,
                  writer: str | None = None) -> tuple[Any, float, list[str]]:  # fmt: skip
    """``export.export_motion`` with the hard checks, slowed by the first of ``ground_reach.slow_down_factors`` whose
    export passes the joint-speed / pelvis-speed checks (a slower clip, never a looser check). Returns
    ``(Exported, factor, notes)``; the last try is returned when none passes (``checks.ok`` False).

    Example:
        >>> import tempfile
        >>> from agentic_humanoids.taskloop.motion.config import load_motion_config
        >>> from agentic_humanoids.taskloop.motion.export import PoseTracker
        >>> mc = load_motion_config(); m = demo_dc_clip()
        >>> plan = plan_ground_clip(m, planted_palm(m, "right"), "right", planted_pose(m, "right")[1], mc.ground_reach)
        >>> ex, f, notes = export_slowed(reach_part(plan), PoseTracker.controller_default().held, "ground_reach",
        ...                              tempfile.mkdtemp(), "g0", mc, writer="builtin")
        >>> ex.meta["whole_body"], f in mc.ground_reach.slow_down_factors
        (True, True)
    """
    from agentic_humanoids.taskloop.motion.export import export_motion

    notes: list[str] = []
    ex, f = None, 0.0
    for f in mc.ground_reach.slow_down_factors:
        mcf = mc.model_copy(update={"export": mc.export.model_copy(update={"slow_down_factor": float(f)})})
        ex = export_motion(m, held, kind, out_dir, motion_id, mcf, hosts=hosts, writer=writer,
                           extra_meta={**(extra_meta or {}), "slow_down_factor": float(f)})  # fmt: skip
        if ex.checks.ok:
            break
        speed = [x for x in ex.checks.messages if "speed" in x]
        notes.append(f"slow-down {f:g}: {'; '.join(ex.checks.messages)[:300]}")
        if len(speed) < len(ex.checks.messages):  # something other than speed failed: slower does not help
            break
    return ex, float(f), notes


def planted_palm(m_dc: CanonicalMotion, hand: str, time_scale: float = 2.0) -> np.ndarray:
    """Palm centre of ``hand`` at the grasp frame of the planted, balanced clip (before any arm IK).

    Example:
        >>> planted_palm(demo_dc_clip(), "right").shape
        (3,)
    """
    return planted_pose(m_dc, hand, time_scale)[0]


def planted_pose(m_dc: CanonicalMotion, hand: str, time_scale: float = 2.0, tip: Any | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Hand point ``tip`` (default palm centre) and wrist rotation of ``hand`` at the grasp frame of the planted,
    balanced clip (before any arm IK): where DreamControl's crouch puts the hand once its steps are removed.

    Example:
        >>> p, R = planted_pose(demo_dc_clip(), "right"); p.shape, R.shape
        ((3,), (3, 3))
    """
    from agentic_humanoids.real.config import load_real_config
    from agentic_humanoids.real.planted import plant_feet

    rc = load_real_config()
    w = rc.safety.whole_body
    P = plant_feet(m_dc, rc.ground_pick.plant, rc.export.controller_default_q_mj, time_scale=time_scale,
                   wrist_extra_mass_kg=w.wrist_extra_mass_kg, wrist_extra_offset_m=w.wrist_extra_offset_m)  # fmt: skip
    return palm_pose_rb(P, int(P.contact_frame), hand, tip=tip)


def mirror_clip(m: CanonicalMotion) -> CanonicalMotion:
    """DreamControl's ground pick is right-handed: a left-hand grasp plays its mirror image about the robot's x-z plane
    (``motiongen.ik.mirror.mirror_motion``: left/right joints swapped, roll/yaw negated; G1-29 is symmetric). The
    request's aim is mirrored the same way (y negated) before generation.

    Example:
        >>> mirror_clip(demo_dc_clip()).end_effector
        'left_rubber_hand'
    """
    from agentic_humanoids.motiongen.ik.mirror import mirror_motion

    return mirror_motion(m)


def demo_dc_clip() -> CanonicalMotion:
    """A synthetic stand-in for a DreamControl ground pick (tests / docs): ``real.planted._demo_clip`` with the right
    arm reaching forward and down at the crouch (shoulder pitch forward, elbow straightened).

    Example:
        >>> m = demo_dc_clip(); m.contact_frame, m.end_effector, m.num_frames
        (40, 'right_rubber_hand', 80)
    """
    from agentic_humanoids.real.planted import _demo_clip

    m = _demo_clip()
    q = np.array(m.q, float)
    s = np.sin(np.linspace(0, np.pi, m.num_frames))
    q[:, 22] += -0.9 * s  # right shoulder pitch: arm forward
    q[:, 25] += -0.6 * s  # right elbow: straighter
    return m.copy(q=q.astype(np.float32))
