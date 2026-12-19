"""Ground reach and rise: a live DreamControl ``pick_ground`` clip made playable with the feet planted and balanced,
its reaching arm solved onto the PLANNED grasp (hand point + wrist orientation), cut at the grasp; and the stand-up
holding the object from the measured crouched pose.

Why this way (docs/real_robot.md "Ground pick"): DreamControl's ground pick walks in, crouches, grasps and stands up in
one clip. SONIC does not track where the pelvis ends up (0.22-0.37 m drift in the sim gate), and the clip is not
balanced at its grasp (CoM past the toes, heels up). So the clip's steps are removed and its pelvis is moved over the
feet (Shamak's ``real.planted.plant_feet`` + ``real.balance``). That balanced crouch leaves DreamControl's hand
between the knees (measured: hand point 0.02-0.15 m ahead of the feet, 0.33-0.52 m from a grasp point 0.25-0.50 m
ahead, wrist 100-177 deg from a side pinch), so the arm is re-solved: a static pose IK of the grasp from that crouch
(``pose_ik.arm_pose_ik``, multi-start, inside the joint limits), a straight final approach along the fingers
(``pose_ik.line_ik``), and DreamControl's own arm motion blended onto them over the crouch. The CoM is re-balanced
after the arm moved it (``balance_passes``), and the result is exported with the hard whole-body checks
(``safety.whole_body``: joint speed, pelvis speed, crouch depth, floor clearance, CoM inside the feet). A clip that is
too fast is slowed (``slow_down_factors``, tried in order); a threshold is never loosened.

* ``ground_reach`` = the planted clip from standing to the grasp: crouch, hand to the pre-grasp point, straight in,
  held ``contact_hold_s`` (the hand tool closes the fingers after it; the C3 / C4 gates decide the grasp).
* ``rise`` = the same clip from the grasp back to standing (DreamControl's own stand-up; the arm returns to its
  motion over it), started from the measured crouched joints (feet planted, legs re-solved).

Frames: ``robot_base`` = the stance the robot stands on when the motion starts (feet midpoint on the floor, x forward,
z up), the same frame the planted clip is built in. The grasp point is where the hand point ``tip`` goes (wrist
frame; the grasp plan's pinch centre, :func:`ground_spec_fields`; default the Inspire palm centre,
``configs/real/inspire_hand_model.yaml`` ``palm_centre_m``), not the object centre unless the plan says so.

Example (synthetic crouch clip, CPU, no DreamControl; the grasp point is a little off the clip's hand):
    >>> import numpy as np
    >>> from agentic_humanoids.taskloop.motion.config import GroundReachCfg
    >>> m = demo_dc_clip()
    >>> p0, R = planted_pose(m, "right")        # where the planted clip's palm is at its grasp frame, and its wrist
    >>> plan = plan_ground_clip(m, p0 + [0.02, 0.0, -0.03], "right", R, GroundReachCfg())
    >>> plan.report["ik_residual_m"] < 0.005, plan.report["min_com_margin_m"] > 0.02, plan.ok
    (True, True, True)
    >>> plan.report["approach_m"], plan.contact_frame > plan.report["pregrasp_frame"]     # straight in over the last 8 cm
    (0.08, True)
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
           "palm_pose_rb", "com_margin", "demo_dc_clip", "export_slowed", "ground_spec_fields", "load_arm_collision", "HAND_MODEL"]  # fmt: skip

HAND_MODEL = "configs/real/inspire_hand_model.yaml"
_WAIST_YAW = 12  # index of waist_yaw_joint in the 29 joints (MuJoCo order)


def _palm_tip(hand: str, hand_model: str = HAND_MODEL) -> tuple[float, float, float]:
    from agentic_humanoids.taskloop.motion.request import palm_offset_m

    return palm_offset_m(hand, hand_model)  # type: ignore[arg-type]


def ground_spec_fields(plan: Any) -> dict[str, Any]:
    """The ``DCMotionSpec`` fields of a ``ground_reach`` for a grasp plan (``taskloop.grasp_plan.GraspPlan``, read by
    attribute): ``target_rb`` = its grasp point, ``hand``, ``wrist_rot_rb`` = the planned ``*_wrist_yaw_link``
    orientation, ``grasp_tip_m`` = the hand point that goes to the grasp point, in the wrist frame
    (``wrist_rot_rb^T (grasp_point_rb - wrist_pos_rb)``: the plan's measured pinch centre), ``standoff_m`` = the
    straight final approach along the fingers, plus ``approach`` / ``palm_yaw_rad`` / ``approach_yaw_rad`` /
    ``grasp_type``. Without these the generator puts the Inspire PALM CENTRE at ``target_rb`` (several cm from the
    pinch centre) with an orientation rebuilt from ``approach`` / ``palm_yaw_rad``.

    Example (a side pinch: fingers forward, closing axis to the right, wrist 0.195 m behind the box centre):
        >>> from types import SimpleNamespace
        >>> plan = SimpleNamespace(grasp_point_rb=(0.45, -0.12, 0.33), hand="right", approach="side", palm_yaw_rad=-1.5708,
        ...                        approach_yaw_rad=0.0, standoff_m=0.08, grasp_type="pinch", wrist_pos_rb=(0.2547, -0.0714, 0.358),
        ...                        wrist_rot_rb=[[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
        >>> f = ground_spec_fields(plan); f["grasp_tip_m"], f["standoff_m"], f["wrist_rot_rb"][1]
        ((0.1953, 0.0486, 0.028), 0.08, (0.0, -1.0, 0.0))
    """
    R = np.asarray(plan.wrist_rot_rb, float).reshape(3, 3)
    gp = np.asarray(plan.grasp_point_rb, float)
    tip = R.T @ (gp - np.asarray(plan.wrist_pos_rb, float))
    out: dict[str, Any] = {"target_rb": tuple(float(v) for v in gp), "hand": str(plan.hand),
                           "wrist_rot_rb": tuple(tuple(float(v) for v in row) for row in R),
                           "grasp_tip_m": tuple(round(float(v), 5) for v in tip)}  # fmt: skip
    for k in ("standoff_m", "approach", "palm_yaw_rad", "approach_yaw_rad", "grasp_type"):
        v = getattr(plan, k, None)
        if v is not None:
            out[k] = v
    return out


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
    the planting drops the clip's walk-in, and the arm IK + balance decide where the hand ends up (``plan_ground_clip``
    reports how far that is from the clip's own hand, ``ik_delta_m``, capped by ``max_ik_correction_m``).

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


def _depth(col: Any, q: np.ndarray, P: CanonicalMotion, idx: np.ndarray, arm: np.ndarray, frames: np.ndarray, hand: str) -> tuple[float, Any]:
    """Deepest penetration of ``hand``'s arm into the rest of the robot over ``frames`` of ``P`` with joints ``idx``
    replaced by ``arm`` (rows = ``frames``); ``(0.0, None)`` for no frames."""
    if len(frames) == 0:
        return 0.0, None
    qf = q[frames].copy()
    qf[:, idx] = arm
    d, worst = col.depth(qf, np.asarray(P.root_pos, float)[frames], np.asarray(P.root_quat, float)[frames], hand)
    return float(d.max()), (None if worst is None else (*worst[:3], int(frames[worst[3]])))


def _transits(arm0: np.ndarray, c: int, hold: int, start: int, q_pre: np.ndarray, q_g: np.ndarray,
              fracs: list[float]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:  # fmt: skip
    """Candidate arm paths INTO the pre-grasp joints ``q_pre`` (rows = frames 0 .. c - 1) and OUT of the grasp joints
    ``q_g`` (rows = frames c + hold + 1 .. T - 1), by name, the plain one first:

    * ``offset``: DreamControl's arm motion ``arm0`` plus the correction, faded in / out with the envelope;
    * ``blend@f``: DreamControl's arm motion faded INTO the fixed joints, which are reached after the fraction ``f``
      of the crouch (``f`` < 1: the arm is in its pre-grasp shape early and the crouch carries it down; on the way
      out it keeps the grasp shape for the first ``1 - f`` of the stand-up);
    * ``direct@f``: straight in joint space from the arm's pose at the start of the reach (out: to its last pose).

    Example:
        >>> a0 = np.zeros((20, 2)); i, o = _transits(a0, 10, 2, 2, np.ones(2), np.ones(2), [1.0, 0.5])
        >>> list(i), i["offset"].shape, o["offset"].shape, i["blend@0.5"][6:].round(2).tolist()
        (['offset', 'blend@1', 'direct@1', 'blend@0.5', 'direct@0.5'], (10, 2), (7, 2), [[1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0]])
    """
    from agentic_humanoids.motiongen.ik.correct import envelope

    T = len(arm0)
    k0, n_out = c + hold + 1, max(1, T - (c + hold + 1))
    start = min(start, c - 1)
    w = envelope(T, c, start, 0, hold, n_out)[:, None]
    ins = {"offset": arm0[:c] + w[:c] * (q_pre - arm0[c])}
    outs = {"offset": arm0[k0:] + w[k0:] * (q_g - arm0[c + hold])}
    held = arm0[np.minimum(np.arange(T), start)]  # the arm's pose at the start of the reach, kept
    for f in fracs:
        e = max(start + 1, int(round(start + f * (c - start))))  # the arm is at q_pre from this frame on
        lag = int(round((1.0 - f) * n_out))  # ... and keeps q_g this long into the stand-up
        wf = envelope(T, e, start, 0, (c - e) + hold + lag, max(1, n_out - lag))[:, None]
        ins[f"blend@{f:g}"] = (1.0 - wf[:c]) * arm0[:c] + wf[:c] * q_pre
        ins[f"direct@{f:g}"] = (1.0 - wf[:c]) * held[:c] + wf[:c] * q_pre
        outs[f"blend@{f:g}"] = (1.0 - wf[k0:]) * arm0[k0:] + wf[k0:] * q_g
        outs[f"direct@{f:g}"] = (1.0 - wf[k0:]) * arm0[-1] + wf[k0:] * q_g
    return ins, outs


def _clear_path(paths: dict[str, np.ndarray], depth: Any, tol: float) -> tuple[str, float, Any]:
    """The first of ``paths`` whose ``depth(path) -> (m, worst pair)`` is within ``tol``, else the shallowest."""
    best: tuple[str, float, Any] | None = None
    for name, a in paths.items():
        d, worst = depth(a)
        if best is None or d < best[1]:
            best = (name, d, worst)
        if d <= tol:
            break
    assert best is not None
    return best


def _arm_trajectory(P: CanonicalMotion, c: int, hold: int, n_app: int, hand: str, tip: tuple[float, float, float], goal: np.ndarray,
                    R_palm: np.ndarray, approach_m: float, g: GroundReachCfg, standing_q: Any,
                    col: Any = None) -> tuple[np.ndarray | None, dict[str, Any], list[str]]:  # fmt: skip
    """Arm joints (T, 7; + the waist yaw as an 8th column when ``waist_yaw_max_rad`` > 0) of ``hand`` over the
    planted clip ``P`` so the hand point ``tip`` is ``approach_m`` short of ``goal`` (back along the wrist x) at frame
    ``c``, moves straight onto it over ``n_app`` frames and stays there to ``c + hold``: static pose IK at
    the grasp (``pose_ik.arm_pose_ik``; the torso may turn up to ``waist_yaw_max_rad`` either way), the
    straight approach (``pose_ik.line_ik``), and DreamControl's own arm / waist motion blended onto those poses
    (:func:`_transits`). With a collision model ``col`` (``kincheck.ArmCollision``) the grasp pose and the two
    transits are the first ones that keep the arm out of the legs / torso (``max_arm_penetration_m``); a deeper
    overlap is a reason. Returns ``(joints or None, report, reasons)``; None = the hand cannot get there at all."""
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
    from agentic_humanoids.taskloop.motion.pose_ik import arm_pose_ik, line_ik

    ch = ArmChain(hand, np.asarray(tip, float), free_waist_yaw=g.waist_yaw_max_rad > 0)
    idx, arm_idx = ch.free_idx, ch.arm_idx  # the arm's 7 joints (+ the waist yaw, last, when it is free)
    q = np.asarray(P.q, float)
    T = len(q)
    Rc, pc = quat_to_mat(np.asarray(P.root_quat[c], float)), np.asarray(P.root_pos[c], float)
    qd = np.asarray(standing_q, float)
    stand = q[c].copy()
    stand[arm_idx] = qd[arm_idx]
    fwd = q[c].copy()
    fwd[arm_idx] = [-0.8, -0.1 if hand == "right" else 0.1, 0.0, 0.3, 0.0, 0.0, 0.0]  # a forward reach: an IK start only
    kw = {"joint_margin_rad": g.joint_margin_rad, "w_rot": g.ik_w_rot}
    sol = arm_pose_ik(q[c], hand, tip, Rc.T @ (goal - pc), Rc.T @ R_palm, starts=[q[c], stand, fwd], prefer=stand, iters=g.ik_iters,
                      n_random=g.ik_random_starts, pos_tol_m=g.ik_tol_m, rot_tol_deg=g.rot_tol_deg,
                      waist_yaw_max_rad=g.waist_yaw_max_rad, **kw)  # fmt: skip
    wy = int(_WAIST_YAW)
    rep: dict[str, Any] = {"ik_starts_converged": sol.n_ok, "ik_starts": sol.n_starts, "ik_at_joint_limit": sol.at_limit,
                           "ik_static_residual_m": round(sol.pos_res_m, 4), "ik_static_rot_deg": round(sol.rot_res_deg, 2),
                           "waist_yaw_rad": round(float(sol.q[wy]), 4), "waist_yaw_clip_rad": round(float(q[c, wy]), 4)}  # fmt: skip
    if not sol.ok:
        return None, rep, [f"IK: the {hand} hand cannot reach the grasp with the planned orientation from this crouch: best miss "
                           f"{sol.pos_res_m * 1000:.0f} mm, {sol.rot_res_deg:.0f} deg (limits {g.ik_tol_m * 1000:g} mm, {g.rot_tol_deg:g} deg; "
                           f"0 of {sol.n_starts} IK starts converged)"]  # fmt: skip
    tol = g.max_arm_penetration_m
    hold_frames = np.arange(c, c + hold + 1)
    with_app = n_app > 0 and approach_m > 0
    pre = goal - approach_m * R_palm[:, 0]
    best: tuple[float, float, int] | None = None  # the straight approach closest to its line
    pick: tuple[float, Any, np.ndarray, int] | None = None  # (depth, worst pair, hold joints, k) of the approach to use
    n_tried = 0
    for k, cand in enumerate(sol.candidates[: g.ik_approach_candidates]):  # preferred first: a reachable, clear approach
        n_tried += 1
        hold_arm = np.tile(cand[idx], (hold + 1, 1))  # frames c .. c + hold
        if with_app:
            line, ep, er = line_ik(cand, hand, tip, Rc.T @ (goal - pc), Rc.T @ (pre - pc), Rc.T @ R_palm, n_app + 1,
                                   waist_yaw_max_rad=g.waist_yaw_max_rad, **kw)  # fmt: skip
            if best is None or ep.max() < best[0]:
                best = (float(ep.max()), float(er.max()), k)
            if ep.max() > g.ik_tol_m or er.max() > g.rot_tol_deg:
                continue
            hold_arm[: n_app + 1] = line[::-1][:, idx]  # pre-grasp at c, the grasp at c + n_app
        d, worst = _depth(col, q, P, idx, hold_arm, hold_frames, hand) if col is not None else (0.0, None)
        if pick is None or d < pick[0]:
            pick = (d, worst, hold_arm, k)
        if d <= tol:
            break
    if with_app:
        rep.update({"approach_m": round(float(approach_m), 4), "approach_frames": int(n_app),
                    "approach_residual_m": round(best[0], 4), "approach_rot_deg": round(best[1], 2)})
    if pick is None:
        return None, rep, [f"IK: the straight approach ({approach_m * 100:.0f} cm back along the fingers) leaves the arm's reach from "
                           f"each of the {n_tried} grasp poses found: best miss {best[0] * 1000:.0f} mm, {best[1]:.0f} deg"]  # fmt: skip
    d_hold, worst_hold, hold_arm, k = pick
    q_pre, q_g = hold_arm[0], hold_arm[-1]
    rep.update({"approach_candidate": int(k), "grasp_poses_tried": int(n_tried), "waist_yaw_rad": round(float(sol.candidates[k][wy]), 4)})
    start = next((int(ph.start) for ph in P.phases if ph.name == "reach"), 1)
    arm0 = q[:, idx]
    ins, outs = _transits(arm0, c, hold, start, q_pre, q_g, g.arm_arrival_fractions)
    reasons: list[str] = []
    if col is None:
        n_in, n_out = "offset", "offset"
        rep["arm_collision"] = "not checked (no collision model: ground_reach.collision_scene)"
    else:
        f_in, f_out = np.arange(0, c), np.arange(c + hold + 1, T)
        n_in, d_in, worst_in = _clear_path(ins, lambda a: _depth(col, q, P, idx, a, f_in, hand), tol)
        n_out, d_out, worst_out = _clear_path(outs, lambda a: _depth(col, q, P, idx, a, f_out, hand), tol)
        rep["arm_collision"] = {"limit_m": tol, "at_grasp_m": round(d_hold, 4), "way_in_m": round(d_in, 4), "way_out_m": round(d_out, 4),
                                "way_in": n_in, "way_out": n_out, "worst": {"at_grasp": worst_hold, "way_in": worst_in, "way_out": worst_out}}  # fmt: skip
        for what, d, worst in (("at the grasp / its straight approach", d_hold, worst_hold), ("on the way to the pre-grasp", d_in, worst_in),
                               ("on the way back up", d_out, worst_out)):  # fmt: skip
            if d > tol:
                reasons.append(f"self-collision: the {hand} arm is {d * 1000:.0f} mm inside the body {what} "
                               f"({worst[0]} / {worst[1]}, frame {worst[3]}; limit {tol * 1000:g} mm)")  # fmt: skip
    arm = np.concatenate([ins[n_in], hold_arm, outs[n_out]])
    clipped = np.clip(arm, ch.lower, ch.upper)
    rep["arm_limit_clip_rad"] = round(float(np.abs(clipped - arm).max()), 4)
    return clipped, rep, reasons


def _off_arm(out: CanonicalMotion, c: int, hold: int, hand: str, g: GroundReachCfg, standing_q: Any, col: Any) -> tuple[np.ndarray | None, dict[str, Any], list[str]]:
    """The OTHER arm over the planted clip: DreamControl's own motion when it stays out of the legs / torso, else that
    motion faded (over the crouch, back over the stand-up) into the first of a few rest shapes that does: the standing
    arm, then the elbow moved out (shoulder roll) and the arm forward (shoulder pitch) in ``off_arm_steps_rad`` steps.
    Returns ``(joints (T, 7) or None for no change, report, reasons)``."""
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
    from agentic_humanoids.motiongen.ik.correct import envelope

    other = "left" if hand == "right" else "right"
    idx = ArmChain(other, np.zeros(3)).arm_idx
    q = np.asarray(out.q, float)
    T = len(q)
    frames = np.arange(T)
    tol = g.max_arm_penetration_m
    d0, worst0 = _depth(col, q, out, idx, q[:, idx], frames, other)
    rep: dict[str, Any] = {"limit_m": tol, "dreamcontrol_m": round(d0, 4), "worst": worst0, "path": "dreamcontrol"}
    if d0 <= tol:
        return None, rep, []
    start = min(next((int(ph.start) for ph in out.phases if ph.name == "reach"), 1), c - 1)
    w = envelope(T, c, start, 0, hold, max(1, T - (c + hold + 1)))[:, None]
    rest0 = np.asarray(standing_q, float)[idx]
    sgn = 1.0 if other == "left" else -1.0  # shoulder roll: + moves the left elbow out, - the right
    paths = {}
    for roll in g.off_arm_steps_rad:
        for pitch in g.off_arm_steps_rad:
            r = rest0.copy()
            r[0] -= pitch
            r[1] += sgn * roll
            paths[f"rest(roll {roll:g}, pitch {pitch:g})"] = (1.0 - w) * q[:, idx] + w * r
    name, d, worst = _clear_path(paths, lambda a: _depth(col, q, out, idx, a, frames, other), tol)
    rep.update({"path": name, "rest_m": round(d, 4), "worst": worst})
    why = [] if d <= tol else [f"self-collision: the {other} arm is {d * 1000:.0f} mm inside the body ({worst[0]} / {worst[1]}, frame "
                               f"{worst[3]}; limit {tol * 1000:g} mm) with each rest shape tried"]  # fmt: skip
    return paths[name], rep, why


def load_arm_collision(g: GroundReachCfg) -> Any:
    """The collision model of ``ground_reach.collision_scene`` (the newest built sim robot scene; standing pose =
    the controller's default joints as the baseline), or None when there is none / MuJoCo is missing (the planner then
    says the arm was not checked).

    Example:
        >>> load_arm_collision(GroundReachCfg(collision_scene=None)) is None
        True
    """
    from agentic_humanoids.taskloop.motion.kincheck import ArmCollision, find_scene

    scene = find_scene(g.collision_scene)
    if scene is None:
        return None
    try:
        from agentic_humanoids.real.config import load_real_config

        qd = np.asarray(load_real_config().export.controller_default_q_mj, float)
        return ArmCollision.from_scene(scene, standing=(qd, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0]))
    except ImportError:
        return None


def plan_ground_clip(m_dc: CanonicalMotion, grasp_rb: Any, hand: str, R_palm: np.ndarray, g: GroundReachCfg, *,
                     time_scale: float = 2.0, hand_model: str = HAND_MODEL, plant_cfg: Any = None,
                     tip: Any | None = None, approach_m: float | None = None, collision: Any = None) -> GroundPlan:  # fmt: skip
    """Plant + balance a DreamControl ground-pick clip and solve the reaching arm so the hand point ``tip``
    (``*_wrist_yaw_link`` frame; default the Inspire palm centre; the grasp plan's pinch point) ends at ``grasp_rb``
    with the wrist orientation ``R_palm``, arriving ``approach_m`` (default ``ground_reach.approach_m``; the grasp
    plan's standoff) short of it and moving straight in along the fingers (wrist x). A left-hand plan needs a
    left-hand clip (``mirror_clip``).

    The pelvis, legs and timing are DreamControl's crouch (planted + balanced, ``real.planted``); the arm is
    DreamControl's own motion blended onto a static pose IK of the grasp (``_arm_trajectory``) - the IK does the
    reaching, because the balanced crouch leaves DreamControl's hand between the knees (README "Ground reach").
    With ``collision`` (:func:`load_arm_collision`) both arms are kept out of the legs and the torso: the grasp pose
    and the arm's way in / out are chosen clear (``report["arm_collision"]``), the other arm is moved to a rest shape
    when DreamControl's motion puts it into a thigh (``report["off_arm_collision"]``), and an overlap deeper than
    ``max_arm_penetration_m`` is a reason.

    ``report``: ``ik_delta_m`` (how far the IK moves the hand point from where the balanced clip had it),
    ``ik_residual_m`` / ``rot_err_deg`` (hand point and wrist vs the plan at the grasp frame, by FK on the result),
    ``min_com_margin_m`` (with the hands' extra mass), ``min_pelvis_z_m``, ``max_foot_error_m``, ``balance`` (each
    pass), ``contact_frame`` (first frame AT the grasp), ``pregrasp_frame``. ``ok`` only when the feet stay planted,
    the IK is within ``ik_tol_m`` / ``rot_tol_deg``, the correction within ``max_ik_correction_m`` and the CoM inside
    the feet by ``safety.whole_body.min_com_support_margin_m``; never raises for a miss.

    Example: see the module docstring.
    """
    from agentic_humanoids.motiongen.ik.blas_threads import limit_blas_threads

    with limit_blas_threads(1):  # many small dense solves: OpenBLAS threads only thrash (motiongen.ik.blas_threads)
        return _plan_ground_clip(m_dc, grasp_rb, hand, R_palm, g, time_scale, hand_model, plant_cfg, tip, approach_m, collision)


def _plan_ground_clip(m_dc: CanonicalMotion, grasp_rb: Any, hand: str, R_palm: np.ndarray, g: GroundReachCfg, time_scale: float,
                      hand_model: str, plant_cfg: Any, tip: Any | None, approach_m: float | None, collision: Any) -> GroundPlan:  # fmt: skip
    """:func:`plan_ground_clip` without the BLAS thread cap."""
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
    from agentic_humanoids.real.config import load_real_config
    from agentic_humanoids.real.planted import _feet, plant_feet

    rc = load_real_config()
    w = rc.safety.whole_body
    app = float(g.approach_m if approach_m is None else approach_m)
    hold_s = g.contact_hold_s + (g.approach_s if app > 0 else 0.0)
    pc = (plant_cfg or rc.ground_pick.plant).model_copy(update={"grasp_hold_s": hold_s})
    if not (m_dc.end_effector or "").startswith(hand):
        return GroundPlan(m_dc, int(m_dc.contact_frame or 0), int(m_dc.contact_frame or 0), False,
                          [f"clip reaches with {m_dc.end_effector}, grasp planned for the {hand} hand"])  # fmt: skip
    qd = rc.export.controller_default_q_mj
    P = plant_feet(m_dc, pc, qd, time_scale=time_scale, wrist_extra_mass_kg=w.wrist_extra_mass_kg,
                   wrist_extra_offset_m=w.wrist_extra_offset_m)  # fmt: skip
    c = int(P.contact_frame)
    hold = int(P.provenance["planted"]["grasp_hold_frames"])
    n_app = min(max(hold - 1, 0), int(round(g.approach_s * float(P.fps) / max(time_scale, 1e-6)))) if app > 0 else 0
    tip = tuple(float(v) for v in (tip if tip is not None else _palm_tip(hand, hand_model)))
    goal = np.asarray(grasp_rb, float)
    p_before, _ = palm_pose_rb(P, c, hand, hand_model, tip)
    delta = float(np.linalg.norm(goal - p_before))
    rep: dict[str, Any] = {"grasp_rb": goal.round(4).tolist(), "palm_before_ik_rb": p_before.round(4).tolist(),
                           "ik_delta_m": round(delta, 4), "balance": [P.provenance["planted"]["balance"]],
                           "planted": {k: v for k, v in P.provenance["planted"].items() if k != "balance"}}  # fmt: skip
    reasons: list[str] = []
    idx = ArmChain(hand, np.asarray(tip, float), free_waist_yaw=g.waist_yaw_max_rad > 0).free_idx
    arm0 = np.asarray(P.q, float)[:, idx].copy()  # DreamControl's own arm (+ waist yaw) motion (planted)
    off_idx = ArmChain("left" if hand == "right" else "right", np.zeros(3)).arm_idx
    off0 = np.asarray(P.q, float)[:, off_idx].copy()
    out = P
    if delta > g.max_ik_correction_m:
        reasons.append(f"IK: hand point {delta:.3f} m from the grasp point > max_ik_correction_m {g.max_ik_correction_m:g}")
    col_why: list[str] = []
    for k in range(g.balance_passes if not reasons else 0):
        arm, arep, col_why = _arm_trajectory(P, c, hold, n_app, hand, tip, goal, R_palm, app, g, qd, collision)
        rep.update(arep)
        if arm is None:
            reasons += col_why
            col_why = []
            break
        qn = np.array(P.q, float)
        qn[:, idx] = arm
        out = P.copy(q=qn.astype(np.float32), contact_frame=c + n_app)
        if collision is not None:
            off, rep["off_arm_collision"], why = _off_arm(out, c, hold, hand, g, qd, collision)
            col_why = col_why + why
            if off is not None:
                qn[:, off_idx] = off
                out = out.copy(q=qn.astype(np.float32))
        marg = com_margin(out, hand=hand, hand_model=hand_model)
        if marg.min() >= w.min_com_support_margin_m or k == g.balance_passes - 1:
            break
        B, bal = _rebalance(out, hand, pc, w.wrist_extra_mass_kg, w.wrist_extra_offset_m)  # the reaching arm moved the CoM
        rep["balance"].append(bal)
        qb = np.array(B.q, float)
        qb[:, idx] = arm0
        qb[:, off_idx] = off0
        P = B.copy(q=qb.astype(np.float32), contact_frame=c)
    cg = int(out.contact_frame or c)
    p, Rw = palm_pose_rb(out, cg, hand, hand_model, tip)
    resid = float(np.linalg.norm(p - goal))
    cosang = np.clip((np.trace(R_palm.T @ Rw) - 1.0) / 2.0, -1.0, 1.0)
    rot = float(np.degrees(np.arccos(cosang)))
    marg = com_margin(out, hand=hand, hand_model=hand_model)
    fp, _ = _feet(np.asarray(out.q, float), np.asarray(out.root_pos, float), np.asarray(out.root_quat, float))
    foot_err = float(np.abs(fp - fp[:1]).max())
    rep.update({"ik_residual_m": round(resid, 4), "palm_rb": p.round(4).tolist(), "rot_err_deg": round(rot, 2),
                "min_com_margin_m": round(float(marg.min()), 4), "com_margin_at_grasp_m": round(float(marg[cg]), 4),
                "min_pelvis_z_m": round(float(np.asarray(out.root_pos)[:, 2].min()), 4), "max_foot_error_m": round(foot_err, 5),
                "contact_frame": cg, "pregrasp_frame": c, "hold_frames": hold, "fps": float(out.fps), "tip_in_wrist_m": list(tip)})  # fmt: skip
    if foot_err > g.max_foot_error_m:
        reasons.append(f"planting: the feet move {foot_err * 1000:.0f} mm (> {g.max_foot_error_m * 1000:g} mm): the legs cannot "
                       "follow this clip's crouch with both feet at the stance")  # fmt: skip
    if not reasons and resid > g.ik_tol_m:
        reasons.append(f"IK: hand point misses the grasp point by {resid * 1000:.0f} mm (> {g.ik_tol_m * 1000:g} mm)")
    if not reasons and rot > g.rot_tol_deg:
        reasons.append(f"IK: wrist orientation {rot:.0f} deg from the planned one (> {g.rot_tol_deg:g} deg)")
    reasons += col_why
    if marg.min() < w.min_com_support_margin_m:
        reasons.append(f"balance: CoM {marg.min():.3f} m inside the feet (< {w.min_com_support_margin_m})")
    return GroundPlan(out, cg, c + hold, not reasons, reasons, rep)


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
