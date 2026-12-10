"""Grasp geometry for the attachment-grasp picks: palm point, ``side_back`` waypoints, hand-pose IK, clearance check.

**ATTACHMENT GRASP** (sim 141): the sim welds the object to the palm point (``*_wrist_yaw_link`` @ ``palm_offset_m`` =
DreamControl's ``rubber_hand``) once that point is within 4 cm of the object's surface (relative speed < 0.25 m/s)
inside the grasp window. SONIC's G1 has FIXED Dex3 fingers, so where the palm point can go is set by the hand mesh
(``configs/sim/hand_collision_vertices.npz``, right hand, wrist frame): fingers along +x to 0.217 m in an 8.8 cm wide
plate, the back of the hand ~2.4 cm behind the palm point (-y), and the fixed THUMB sticking 11 cm out of the palm (+y)
at x 0.05-0.08. A palm-facing approach hits the object with the thumb; so the ``side_back`` style puts the hand plate
vertical with the fingers along the horizontal approach direction ``a`` and the BACK of the hand beside the object
(wrist x = ``a``, wrist y = left of ``a`` for both hands; the right hand passes on the object's left, the left hand on its
right). The palm point sits next to the object centre at ``support + support_clearance_m`` height, so its surface
distance is ``back_offset_m + lateral_gap_m`` (~2 cm < 4 cm).

Waypoints (world): ``hi`` (reach end, ``pre_up_m`` above ``pre``) -> ``pre`` (stroke start: ``pre_back_m`` behind,
``stroke_up_m`` above and ``pre_out_m`` laterally outside the grasp point) -> ``grasp`` -> ``lift`` (``reference.lift_m`` above). :func:`solve_hand_pose` is a Levenberg-Marquardt arm IK on position + finger
direction + palm normal (WS-ik ``ArmChain`` analytic Jacobians), warm-started and multi-started.

Example:
    >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
    >>> from agentic_humanoids.frames import Pose
    >>> from agentic_humanoids.orchestrator.pick.config import PRE_PLACE_FIX
    >>> cfg = load_pick_config(PRE_PLACE_FIX)               # side_back (the earlier default)
    >>> obj = {"object_id": "mug_red", "shape": "cylinder", "size": (0.04, 0.10, 0.0), "pos": (0.65, -0.15, 0.911), "yaw": 0.0}
    >>> g = plan_side_back(obj, Pose([0.31, 0.0, 0.0]), 0.86, cfg)
    >>> g.side, g.grasp_w.round(3).tolist(), round(g.surface_dist_m, 3)
    ('right', [0.67, -0.096, 0.929], 0.018)
    >>> g.pre_w.round(3).tolist(), g.hi_w.round(3).tolist()
    ([0.55, -0.071, 0.929], [0.55, -0.071, 1.009])
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np

from agentic_humanoids.frames import Pose, quat_from_yaw, quat_to_mat, quat_yaw

__all__ = ["GraspPlan", "plan_side_back", "face_aligned_approach", "palm_offset", "hand_axes_world", "solve_hand_pose", "to_pelvis_dir",
           "lateral_half_extent", "hand_points", "clearance_report", "obj_pose"]  # fmt: skip

_ARM = {"right": slice(22, 29), "left": slice(15, 22)}


def palm_offset(side: str) -> np.ndarray:
    """Palm point in the ``<side>_wrist_yaw_link`` frame (``configs/sim/grasp.yaml``; y mirrored for the left hand).
    The yaml is read once per process (the planners call this hundreds of times per pick).

    Example:
        >>> palm_offset("right").tolist(), palm_offset("left").tolist()
        ([0.0415, -0.003, 0.0], [0.0415, 0.003, 0.0])
    """
    p = np.asarray(_palm_offset_m(), dtype=np.float64).copy()
    if side == "left":
        p[1] = -p[1]
    return p + 0.0


@lru_cache(maxsize=1)
def _palm_offset_m() -> tuple[float, float, float]:
    from agentic_humanoids.sim.grasp import GraspConfig

    return tuple(float(x) for x in GraspConfig.from_yaml().palm_offset_m)  # type: ignore[return-value]


def obj_pose(obj: dict) -> Pose:
    """Object pose (centre, yaw only) of an object dict ``{pos, yaw}``.

    Example:
        >>> obj_pose({"pos": [1, 0, 0.9], "yaw": 0.0}).pos.tolist()
        [1.0, 0.0, 0.9]
    """
    return Pose(np.asarray(obj["pos"], dtype=np.float64), quat_from_yaw(float(obj.get("yaw", 0.0))))


def face_aligned_approach(approach_w, obj: dict, max_deg: float = 45.0) -> tuple[np.ndarray, float]:
    """Horizontal hand approach parallel to the box face nearest ``approach_w`` (the object's yaw + k * 90 deg closest
    to it), so a palm grasp lays the plate flat on a face; ``(approach, yaw change in rad)``. Spheres / cylinders, or a
    needed turn above ``max_deg``, keep ``approach_w``.

    Example:
        >>> a, d = face_aligned_approach([1.0, 0, 0], {"shape": "box", "size": (0.06, 0.06, 0.1), "yaw": -0.55})
        >>> a.round(3).tolist(), round(d, 2)
        ([0.853, -0.523, 0.0], -0.55)
        >>> face_aligned_approach([1.0, 0, 0], {"shape": "box", "size": (0.06, 0.06, 0.1), "yaw": 1.2})[1].__round__(3)
        -0.371
        >>> face_aligned_approach([1.0, 0, 0], {"shape": "sphere", "size": (0.04, 0, 0), "yaw": 0.5})[1]
        0.0
    """
    a = np.asarray(approach_w, dtype=np.float64).copy()
    a[2] = 0.0
    a /= max(np.linalg.norm(a), 1e-12)
    if obj.get("shape") != "box":
        return a, 0.0
    ya, yo = float(np.arctan2(a[1], a[0])), float(obj.get("yaw", 0.0))
    d = float((yo - ya + np.pi / 4) % (np.pi / 2) - np.pi / 4)  # nearest face direction, wrapped to [-45, 45) deg
    if abs(d) > np.radians(max_deg) + 1e-9:
        return a, 0.0
    return np.array([np.cos(ya + d), np.sin(ya + d), 0.0]), d


def lateral_half_extent(obj: dict, direction) -> float:
    """Half extent of the object's footprint along a horizontal unit ``direction`` (sphere/cylinder: radius).

    Example:
        >>> lateral_half_extent({"shape": "box", "size": (0.06, 0.06, 0.1), "yaw": np.pi / 4}, [0, 1, 0]).__round__(4)
        0.0424
    """
    s = np.asarray(obj["size"], dtype=np.float64)
    if obj["shape"] in ("sphere", "cylinder"):
        return float(s[0])
    d = np.asarray(direction, dtype=np.float64)
    yaw = float(obj.get("yaw", 0.0))
    ax, ay = np.array([np.cos(yaw), np.sin(yaw)]), np.array([-np.sin(yaw), np.cos(yaw)])
    return float(0.5 * s[0] * abs(d[:2] @ ax) + 0.5 * s[1] * abs(d[:2] @ ay))


def _height(obj: dict) -> float:
    s = np.asarray(obj["size"], dtype=np.float64)
    return float(2 * s[0] if obj["shape"] == "sphere" else (s[1] if obj["shape"] == "cylinder" else s[2]))


@dataclass
class GraspPlan:
    """World waypoints of one ``side_back`` grasp (see module docstring).

    Example:
        >>> GraspPlan("right", "m", *(np.zeros(3) for _ in range(5)), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), 0.86, 0.02).to_dict()["side"]
        'right'
    """

    side: str
    object_id: str
    center_w: np.ndarray
    grasp_w: np.ndarray
    pre_w: np.ndarray
    hi_w: np.ndarray
    lift_w: np.ndarray
    approach_w: np.ndarray
    left_w: np.ndarray
    support_top_z: float
    surface_dist_m: float
    extra: dict[str, Any] = field(default_factory=dict)

    def rot_target_w(self, pitch: float = 0.0) -> np.ndarray:
        """Target wrist rotation (world): x = approach (``side_back``) or down (``side_back_down``), y = left of the
        approach, z = x cross y; ``pitch`` (rad) tilts the fingers up about the palm normal (transit pose).

        Example:
            >>> g = GraspPlan("right", "m", *(np.zeros(3) for _ in range(5)), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), 0.86, 0.02)
            >>> g.rot_target_w().round(3).tolist()
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        """
        st = self.extra.get("style", "side_back")
        a = np.asarray(self.approach_w, dtype=np.float64)
        dy = float(self.extra.get("hand_yaw_rad", 0.0))  # side_palm align_to_faces: the hand turned onto the object's face
        if dy:
            c, s_ = np.cos(dy), np.sin(dy)
            a = np.array([c * a[0] - s_ * a[1], s_ * a[0] + c * a[1], 0.0])
        return hand_axes_world(a, fingers_down=st == "side_back_down", pitch=pitch, style=st, side=self.side)

    def to_dict(self) -> dict[str, Any]:
        """JSON view (mm-rounded).

        Example:
            >>> GraspPlan("left", "m", *(np.zeros(3) for _ in range(5)), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), 0.86, 0.02).to_dict()["object_id"]
            'm'
        """
        r = lambda v: np.round(np.asarray(v, dtype=float), 4).tolist()  # noqa: E731
        return {"side": self.side, "object_id": self.object_id, "center_w": r(self.center_w), "grasp_w": r(self.grasp_w),
                "pre_w": r(self.pre_w), "hi_w": r(self.hi_w), "lift_w": r(self.lift_w), "approach_w": r(self.approach_w),
                "left_w": r(self.left_w), "support_top_z": round(float(self.support_top_z), 4),
                "surface_dist_m": round(float(self.surface_dist_m), 4), **self.extra}  # fmt: skip


def hand_axes_world(approach, fingers_down: bool = False, pitch: float = 0.0, style: str = "side_back", side: str = "right") -> np.ndarray:
    """Wrist rotation matrix (columns x, y, z). ``side_back``: x along the horizontal ``approach`` (straight down when
    ``fingers_down``), y to the left of the approach. ``top_back``: x along the approach, y = palm normal UP for the right
    hand (down for the left: its palm is -y), so the BACK of the hand faces down onto the object. ``pitch`` (rad) tilts
    the fingers up about the lateral axis (transit pose).

    Example:
        >>> hand_axes_world([0, 1, 0]).round(3).tolist()
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
        >>> hand_axes_world([1, 0, 0], fingers_down=True).round(3).tolist()
        [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]
        >>> hand_axes_world([1, 0, 0], style="top_back").round(3).tolist()
        [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]
    """
    a = np.asarray(approach, dtype=np.float64).copy()
    a[2] = 0.0
    a /= max(np.linalg.norm(a), 1e-12)
    left = np.array([-a[1], a[0], 0.0]) + 0.0
    up = np.array([0.0, 0.0, 1.0])
    if style == "top_back":
        y = up if side == "right" else -up
        x = a
    else:
        y = left
        x = np.array([0.0, 0.0, -1.0]) if fingers_down else a
    R = np.stack([x, y, np.cross(x, y)], axis=1)
    if pitch:
        k = -left  # rotating about -left by +pitch lifts the fingers (x -> cos a + sin up)
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        Rk = np.eye(3) + np.sin(pitch) * K + (1 - np.cos(pitch)) * K @ K
        R = Rk @ R
    return R + 0.0


def plan_side_back(obj: dict, stance: Pose, support_top_z: float, cfg: Any, side: str | None = None, *,
                   lift_m: float | None = None, gc: Any = None, front_edge_w=None, approach_w=None, raise_m: float = 0.0,
                   align_frac: float = 1.0) -> GraspPlan:  # fmt: skip
    """``side_back`` / ``side_back_down`` waypoints for ``obj`` (``{object_id, shape, size, pos, yaw}``, world) from the
    robot_base ``stance`` (grasp config ``gc``, default ``cfg.grasp.for_profile(None)``; per profile: ``cfg.grasp.for_profile(p)``).

    The approach is ``approach_w`` (e.g. the table's front-face normal into the table) or the stance heading; the hand is
    ``side`` when given, else the right one when the object is at robot_base y <= ``side_split_y_m``. ``side_palm``
    puts the PALM toward the object (hand on the object's outboard side, the object ``pocket_x_m`` along the fingers,
    between the thumb and the fingertips); ``side_back`` the back of the hand. ``raise_m`` lifts the palm height (the
    clearance re-plan).
    With ``front_edge_w`` (a point on the support's front edge) the plan adds ``extra["transit_w"]``: the reach-end
    height, with the palm ``finger_len_m cos(transit_pitch) + transit_margin_m`` in front of the edge, fingers pitched up
    by ``transit_pitch_deg`` (the fingertips stay off the table while the hand rises in front of it;
    :func:`~.reference.build_pick_reference` goes there, then forward over the table while levelling the fingers).

    Example:
        >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
        >>> obj = {"object_id": "b", "shape": "sphere", "size": (0.04, 0, 0), "pos": (0.66, 0.12, 0.901), "yaw": 0.0}
        >>> from agentic_humanoids.orchestrator.pick.config import PRE_PLACE_FIX
        >>> g = plan_side_back(obj, Pose([0.3, 0.0, 0.0]), 0.86, load_pick_config(PRE_PLACE_FIX)); g.side, g.grasp_w.round(3).tolist()
        ('left', [0.68, 0.066, 0.929])
        >>> g = plan_side_back(obj, Pose([0.3, 0.0, 0.0]), 0.86, load_pick_config()); g.extra["style"], g.grasp_w.round(3).tolist()
        ('side_palm', [0.575, 0.192, 0.929])
    """
    from agentic_humanoids.sim.grasp import surface_distance

    gc = gc or cfg.grasp.for_profile(None)  # style_params of the configured style merged
    c = np.asarray(obj["pos"], dtype=np.float64)
    rb = Pose([stance.pos[0], stance.pos[1], 0.0], quat_from_yaw(float(quat_yaw(stance.quat))))
    if side is None:
        side = "right" if rb.inverse().apply(c)[1] <= gc.side_split_y_m else "left"
    a = quat_to_mat(rb.quat)[:, 0] if approach_w is None else np.asarray(approach_w, dtype=np.float64)
    a = np.array([a[0], a[1], 0.0]) / max(np.linalg.norm(a[:2]), 1e-12)
    left = np.array([-a[1], a[0], 0.0])
    s = 1.0 if side == "right" else -1.0
    palm_side = gc.style == "side_palm"  # palm (not the back) toward the object: hand on the object's outboard side
    ah, dyaw = (face_aligned_approach(a, obj, gc.align_max_deg) if palm_side and gc.align_to_faces else (a, 0.0))
    if dyaw and align_frac != 1.0:  # partial turn (fallback when the full turn has no arm pose)
        dyaw *= float(align_frac)
        ya = float(np.arctan2(a[1], a[0])) + dyaw
        ah = np.array([np.cos(ya), np.sin(ya), 0.0])
    lh = np.array([-ah[1], ah[0], 0.0])  # hand axes: fingers along ah, palm normal along lh (= a / left without alignment)
    d_lat = lateral_half_extent(obj, lh) + (gc.palm_surface_m if palm_side else gc.back_offset_m) + gc.lateral_gap_m
    if palm_side:
        s = -s  # right hand to the object's right (its palm, +y, faces the object), left hand to its left
    h = _height(obj)
    if gc.palm_height == "center":
        z = float(c[2])
    else:
        z = float(support_top_z) + min(gc.support_clearance_m, gc.max_height_frac * h)
    z += float(raise_m)
    x_rb = float(rb.inverse().apply(c)[0])
    short = float(np.clip(x_rb - gc.reach_x_m, 0.0, gc.max_short_m))  # object a little too far: grasp nearer its back side
    lead = gc.lead_m if gc.style in ("side_back", "top_back", "side_palm") else 0.0  # aim past the centre: SONIC stopped 2-3 cm short
    if palm_side:  # the object sits pocket_x_m along the fingers (between the thumb and the fingertips)
        lead -= gc.pocket_x_m
    if gc.style == "top_back":  # palm point above the object: back of the hand (back_offset below it) on the top surface
        top = float(c[2]) + h / 2
        grasp = np.array([c[0], c[1], top + gc.back_offset_m + gc.top_gap_m]) + (lead - short) * a
        d_lat = 0.0
    else:
        grasp = np.array([c[0], c[1], z]) + s * d_lat * lh + (lead * ah - short * a)
    pre = grasp - gc.pre_back_m * ah + np.array([0.0, 0.0, gc.stroke_up_m]) + (0.0 if gc.style == "top_back" else s * gc.pre_out_m) * lh
    hi = pre + np.array([0.0, 0.0, gc.pre_up_m])
    lift = grasp + np.array([0.0, 0.0, float(cfg.reference.lift_m if lift_m is None else lift_m)]) - gc.lift_back_m * a
    sd = surface_distance(grasp, obj["shape"], obj["size"], obj_pose(obj))
    ex: dict[str, Any] = {"style": gc.style, "lateral_offset_m": round(float(d_lat), 4), "short_m": round(short, 4), "lead_m": round(lead, 4),
                          "after_dwell": gc.after_dwell, "ik_tol_m": gc.ik.max_err_m, "hand_yaw_rad": round(dyaw, 6),
                          "align_frac": float(align_frac)}
    if getattr(gc, "window_open", "inherit") != "inherit":  # per-profile grasp window (else reference.window_open)
        ex["window_open"] = gc.window_open
    if front_edge_w is not None:
        pt = float(np.radians(gc.transit_pitch_deg))
        over = float((hi - np.asarray(front_edge_w, dtype=np.float64)) @ a) + gc.finger_len_m * np.cos(pt) + gc.transit_margin_m
        ex["transit_w"] = np.round(hi - max(0.0, over) * a, 6).tolist()
        ex["transit_pitch_rad"] = round(pt, 6)
    return GraspPlan(side, str(obj.get("object_id", "")), c, grasp, pre, hi, lift, a, left, float(support_top_z), float(sd), extra=ex)


def to_pelvis_dir(pelvis: Pose, d_world) -> np.ndarray:
    """World direction -> pelvis frame.

    Example:
        >>> to_pelvis_dir(Pose([1, 2, 3], quat_from_yaw(np.pi / 2)), [1, 0, 0]).round(3).tolist()
        [0.0, -1.0, 0.0]
    """
    return quat_to_mat(pelvis.quat).T @ np.asarray(d_world, dtype=np.float64)


def solve_hand_pose(side: str, q_init, target_pelvis, rot_target_pelvis=None, *, w_finger: float = 0.6, w_palm: float = 0.4,
                    iters: int = 200, restarts: int = 0, margin: float = 0.05, max_err_m: float = 0.01, seed: int = 0,
                    tip=None, q_nom=None, w_reg: float = 0.0, stop_rel: float = 0.0, limits=None) -> tuple[np.ndarray, dict[str, Any]]:  # fmt: skip
    """Arm IK (7 joints of ``side``): palm point on ``target_pelvis`` and wrist axes x / y toward the columns of
    ``rot_target_pelvis`` (weights ``w_finger`` / ``w_palm``; None = position only). Warm start ``q_init`` (29,), plus
    ``restarts`` uniform restarts (rng ``seed``) when the warm start's position error exceeds ``max_err_m``.

    ``q_nom`` (29,) + ``w_reg`` add a posture term pulling the 7 arm joints toward a nominal configuration (e.g. the
    generated clip's natural grasp posture), so the solver does not pick contorted branches SONIC cannot track.

    ``stop_rel`` > 0 ends the Levenberg-Marquardt loop early once every start has gone 4 iterations without lowering its
    cost by more than ``stop_rel`` (relative); 0 (default) runs all ``iters`` iterations.

    ``limits`` = ``(lower (7,), upper (7,))`` radians narrows the 7 arm joints' box (intersected with the hard limits minus
    ``margin``), e.g. to the range SONIC actually tracks (``place.ik_joint_limits_deg``).

    Returns ``(q (29,), info)`` with ``pos_err_m``, ``finger_err_rad``, ``palm_err_rad``, ``restart_used``.

    Example:
        >>> from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
        >>> q0 = np.zeros(29); q0[25] = 1.0
        >>> p0 = ArmChain("right", tuple(palm_offset("right"))).tip_pos(q0[None])[0]
        >>> q, info = solve_hand_pose("right", q0, p0 + [0.05, 0.02, 0.05], None)
        >>> info["pos_err_m"] < 1e-4
        True
        >>> lim = (np.full(7, -0.4), np.full(7, 0.4))
        >>> bool(np.abs(solve_hand_pose("right", q0, p0 + [0.0, 0.0, 0.02], None, limits=lim)[0][22:29]).max() <= 0.4)
        True
    """
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain

    tip = palm_offset(side) if tip is None else np.asarray(tip, dtype=np.float64)
    ch = ArmChain(side, tuple(float(x) for x in tip))
    lo, hi = ch.lower + margin, ch.upper - margin
    if limits is not None:
        lo, hi = np.maximum(lo, np.asarray(limits[0], dtype=np.float64)), np.minimum(hi, np.asarray(limits[1], dtype=np.float64))
    tgt = np.asarray(target_pelvis, dtype=np.float64).reshape(3)
    R_t = None if rot_target_pelvis is None else np.asarray(rot_target_pelvis, dtype=np.float64)
    q0 = np.asarray(q_init, dtype=np.float64).reshape(29)
    x_nom = None if q_nom is None else np.asarray(q_nom, dtype=np.float64).reshape(29)[ch.free_idx]

    def run(Q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        q = Q.copy()
        x = np.clip(q[:, ch.free_idx], lo, hi)
        q[:, ch.free_idx] = x

        def resid(qq):
            p, rot, jp, jr = ch.tip_pose_jac(qq)
            rs, js = [tgt[None] - p], [jp]
            if R_t is not None:
                j4 = jr.reshape(len(qq), 3, 3, -1)
                for col, w in ((0, w_finger), (1, w_palm)):
                    if w > 0:
                        rs.append(w * (R_t[:, col][None] - rot[:, :, col]))
                        js.append(w * j4[:, :, col, :])
            if x_nom is not None and w_reg > 0:
                rs.append(w_reg * (x_nom[None] - qq[:, ch.free_idx]))
                js.append(np.broadcast_to(w_reg * np.eye(ch.nv), (len(qq), ch.nv, ch.nv)))
            return np.concatenate(rs, axis=1), np.concatenate(js, axis=1)

        r, jac = resid(q)
        cost = np.sum(r**2, axis=1)
        lam = np.full(len(q), 0.05)
        m = r.shape[1]
        stall = np.zeros(len(q), dtype=np.int64)
        for _ in range(iters):
            jjt = jac @ np.transpose(jac, (0, 2, 1)) + (lam**2)[:, None, None] * np.eye(m)
            dx = np.einsum("nji,nj->ni", jac, np.linalg.solve(jjt, r[..., None])[..., 0])
            xn = np.clip(x + dx, lo, hi)
            qn = q.copy()
            qn[:, ch.free_idx] = xn
            rn, jn = resid(qn)
            cn = np.sum(rn**2, axis=1)
            ok = cn < cost
            if stop_rel > 0:
                stall = np.where(ok & (cost - cn > stop_rel * np.maximum(cost, 1e-300)), 0, stall + 1)
            x = np.where(ok[:, None], xn, x)
            q[:, ch.free_idx] = x
            r = np.where(ok[:, None], rn, r)
            jac = np.where(ok[:, None, None], jn, jac)
            cost = np.where(ok, cn, cost)
            lam = np.where(ok, np.maximum(lam * 0.5, 1e-4), np.minimum(lam * 4.0, 10.0))
            if stop_rel > 0 and bool((stall >= 4).all()):
                break
        p, rot = ch.tip_pos_rot(q)
        return q, np.linalg.norm(tgt[None] - p, axis=1), rot

    def score(err, rot, qs=None):
        reg = 0.0 if (x_nom is None or qs is None) else 0.01 * w_reg * np.sum((qs[:, ch.free_idx] - x_nom) ** 2, axis=1)
        if R_t is None:
            return err + reg, np.zeros_like(err), np.zeros_like(err)
        fe = np.arccos(np.clip(np.einsum("ni,i->n", rot[:, :, 0], R_t[:, 0]), -1, 1))
        pe = np.arccos(np.clip(np.einsum("ni,i->n", rot[:, :, 1], R_t[:, 1]), -1, 1))
        return err + 0.05 * (w_finger * fe + w_palm * pe) + reg, fe, pe

    Q = q0[None].copy()
    q, err, rot = run(Q)
    tot, fe, pe = score(err, rot, q)
    used = False
    if restarts > 0 and (err[0] > max_err_m or (R_t is not None and fe[0] + pe[0] > 0.5)):
        rng = np.random.default_rng(seed)
        Qr = np.repeat(q0[None], restarts, 0)
        Qr[:, ch.free_idx] = rng.uniform(lo, hi, (restarts, ch.nv))
        qr, er, rr = run(Qr)
        tr, fr, pr = score(er, rr, qr)
        i = int(np.argmin(tr))
        if tr[i] < tot[0]:
            q, err, fe, pe, used = qr[i : i + 1], er[i : i + 1], fr[i : i + 1], pr[i : i + 1], True
    if x_nom is not None and w_reg > 0:  # the posture term picks the branch; refine without it for an exact pose
        q2, e2 = solve_hand_pose(side, q[0], tgt, R_t, w_finger=w_finger, w_palm=w_palm, iters=iters, margin=margin, tip=tip,
                                 stop_rel=stop_rel, limits=limits)  # fmt: skip
        if e2["pos_err_m"] > max_err_m:  # the preferred branch cannot reach: feasibility first (no posture term)
            q3, e3 = solve_hand_pose(side, q0, tgt, R_t, w_finger=w_finger, w_palm=w_palm, iters=iters, restarts=restarts, margin=margin,
                                     max_err_m=max_err_m, seed=seed, tip=tip, stop_rel=stop_rel, limits=limits)  # fmt: skip
            if e3["pos_err_m"] < e2["pos_err_m"]:
                return q3, e3 | {"posture_refined": False}
        return q2, e2 | {"restart_used": used, "posture_refined": True}
    return q[0], {"pos_err_m": float(err[0]), "finger_err_rad": float(fe[0]), "palm_err_rad": float(pe[0]), "restart_used": used}


def hand_points(q, root_pos, root_quat, side: str, decimate: int = 25) -> np.ndarray:
    """World hand collision vertices ``(N, K, 3)`` for joint vectors ``q (N,29)`` and root poses (wxyz).

    Example:
        >>> hand_points(np.zeros((2, 29)), np.zeros((2, 3)), np.tile([1.0, 0, 0, 0], (2, 1)), "right", 200).shape[:2]
        (2, 425)
    """
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
    from agentic_humanoids.orchestrator.geometry import load_hand_vertices_cached

    v = load_hand_vertices_cached(side)[:: max(1, int(decimate))]
    wp, wr = ArmChain(side, (0.0, 0.0, 0.0)).tip_pos_rot(np.asarray(q, dtype=np.float64).reshape(-1, 29))
    pel = np.stack([quat_to_mat(np.asarray(x, dtype=np.float64)) for x in np.asarray(root_quat).reshape(-1, 4)])
    loc = np.einsum("nij,kj->nki", wr, v) + wp[:, None, :]
    return np.einsum("nij,nkj->nki", pel, loc) + np.asarray(root_pos, dtype=np.float64).reshape(-1, 1, 3)


def clearance_report(motion: Any, side: str, *, table: dict | None = None, obj: dict | None = None, window_frame: int | None = None,
                     start_frame: int = 0, decimate: int = 25) -> dict[str, Any]:  # fmt: skip
    """Kinematic check of a planned reference: hand vertices vs the table-top slab and vs the target object before the
    grasp window opens (the attach needs no contact; a pre-window contact pushes the object).

    Args:
        table: ``{center_xy, top_size, height_m, top_thickness_m}`` or None. obj: object dict or None.

    Example:
        >>> from agentic_humanoids.schemas import CanonicalMotion
        >>> r = clearance_report(CanonicalMotion.standing(5), "right", table={"center_xy": [0.85, 0], "top_size": [0.6, 1.0],
        ...                      "height_m": 0.86, "top_thickness_m": 0.04})
        >>> r["table_penetration_m"], r["table_frames"]
        (0.0, 0)
    """
    from agentic_humanoids.sim.grasp import surface_distance

    fr = np.arange(int(start_frame), motion.num_frames)
    pts = hand_points(np.asarray(motion.q)[fr], np.asarray(motion.root_pos)[fr], np.asarray(motion.root_quat)[fr], side, decimate)
    out: dict[str, Any] = {"table_penetration_m": 0.0, "table_frames": 0, "object_contact_frames": 0, "first_object_contact": None}
    if table is not None:
        cx, cy = table["center_xy"]
        sx, sy = table["top_size"]
        top, th = float(table["height_m"]), float(table.get("top_thickness_m", 0.04))
        inside = (np.abs(pts[..., 0] - cx) <= sx / 2) & (np.abs(pts[..., 1] - cy) <= sy / 2) & (pts[..., 2] < top) & (pts[..., 2] > top - th)
        depth = np.where(inside, top - pts[..., 2], 0.0)
        out["table_penetration_m"] = round(float(depth.max()), 4)
        out["table_frames"] = int(inside.any(axis=1).sum())
    if obj is not None:
        stop = len(fr) if window_frame is None else max(0, int(window_frame) - int(start_frame))
        pose = obj_pose(obj)
        hit = []
        for i in range(stop):
            sub = pts[i][:: 4]
            if np.min(np.linalg.norm(sub - pose.pos, axis=1)) > 0.25:
                continue
            if any(surface_distance(p, obj["shape"], obj["size"], pose) == 0.0 for p in sub):
                hit.append(i)
        out["object_contact_frames"] = len(hit)
        out["first_object_contact"] = None if not hit else int(fr[hit[0]])
    return out


