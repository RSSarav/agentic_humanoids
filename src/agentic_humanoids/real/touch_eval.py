"""Score one touch from the robot's TRUE trajectory against a box on a table: where the hand first met the object, how
far that is from the press point, and whether anything hit the table or the object before the touch.

The sim gate (``real.sim_gate``) measures the fist in the pelvis frame. A touch happens in the world: the pelvis leans
back while the arm is out, so the same arm angles put the hand somewhere else. This module works in the **motion
frame** of ``real.capture`` (feet-anchored: x = heading, origin where DreamControl's stance has the pelvis over these
feet, z = 0 at the soles), computed from the feet at the moment the plan is made (:func:`motion_frame`), and takes the
pelvis pose from the simulator (``scripts/real/sim/headless_sim.py --state-log``) or any other source of truth.

Geometry (all in the motion frame):

* :class:`TouchScene`: the object box (centre, ``[depth, width, height]``, yaw), the table top (height, near edge, y
  range) and the press point on the object's near face, with the face's outward normal.
* the **tool**: the points of the hand that are meant to touch (``tool_points_wrist``: the closed Inspire hand's front
  face, or a single fingertip), in the ``*_wrist_yaw_link`` frame; the **envelope**: every point of hand and forearm
  that must not touch anything before the tool does (``real.touch.TouchCfg``).

The **touch** is the first moment any envelope point enters the object box. It is valid when a tool point entered
through the near face; the contact point is that point where it crossed the face plane (interpolated between the
two ticks), and ``err_face_m`` is its offset from the press point in the face plane ([+left, +up], 2-D). Anything else
entering first is an object collision; any envelope point under the table top over the table before the touch is a
table collision.

Example (a hand moving straight at the face, 1 cm right of the press point; tool = one point on the hand axis):
    >>> scene = TouchScene(box_center=[0.40, -0.15, 0.95], box_extents=[0.10, 0.10, 0.10], table_z=0.88,
    ...                    table_near_x=0.30, press_point=[0.35, -0.15, 0.97])
    >>> t = np.linspace(0.0, 1.0, 51)
    >>> tool = np.stack([0.25 + 0.15 * t, np.full_like(t, -0.16), np.full_like(t, 0.97)], 1)
    >>> r = score_touch(t, {"tool": tool[:, None]}, {"tool": tool[:, None]}, scene)
    >>> r["touched"], r["valid"], np.round(r["err_face_m"], 4).tolist(), round(r["err_m"], 4)
    (True, True, [-0.01, 0.0], 0.01)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

__all__ = ["TouchScene", "motion_frame", "to_motion_frame", "tool_geometry", "arm_points", "score_touch", "evaluate_trajectory"]


@dataclass
class TouchScene:
    """Object box on a table, motion frame. ``box_extents`` = ``[depth (x), width (y), height (z)]`` before ``box_yaw``.

    ``press_point``: target on the object's near face (``executor.press_point``; the box's local -x face, so
    ``box_yaw`` within +-45 deg); ``table_near_x``: the table's edge
    toward the robot; ``table_y``: its ``[min, max]`` y; ``table_thickness``: the top's thickness (a slab: points under
it are free, points in it or passing through it between samples hit it). ``normal`` (computed): the near face's
outward normal.

    Example:
        >>> s = TouchScene([0.4, 0.0, 0.95], [0.1, 0.2, 0.1], 0.9, 0.3, [0.35, 0.0, 0.97])
        >>> s.normal.round(3).tolist(), round(s.face_x_local, 3)
        ([-1.0, 0.0, 0.0], -0.05)
    """

    box_center: list[float]
    box_extents: list[float]
    table_z: float
    table_near_x: float
    press_point: list[float]
    box_yaw: float = 0.0
    table_y: list[float] = field(default_factory=lambda: [-1.0, 1.0])
    table_thickness: float = 0.04  # the table is a slab: below it is free space (hands may hang under its edge)

    @property
    def R(self) -> np.ndarray:
        c, s = np.cos(self.box_yaw), np.sin(self.box_yaw)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    @property
    def normal(self) -> np.ndarray:
        return self.R @ np.array([-1.0, 0.0, 0.0])

    @property
    def face_x_local(self) -> float:
        return -0.5 * float(self.box_extents[0])

    def local(self, p: np.ndarray) -> np.ndarray:
        """Points ``(..., 3)`` in the box frame (origin at its centre, x along its depth)."""
        return (np.asarray(p, float) - np.asarray(self.box_center, float)) @ self.R

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def motion_frame(q29: np.ndarray, root_pos: np.ndarray, root_quat_wxyz: np.ndarray) -> tuple[np.ndarray, float]:
    """``(origin (3,), heading_rad)`` of the motion frame for a robot standing at this world pose (``real.capture``
    convention: origin where DreamControl's stance would have the pelvis over these feet, z at the soles).

    Example (the stance itself, pelvis 0.7784 m above the soles: origin under the pelvis):
        >>> from agentic_humanoids.real.capture import dc_stance_q29
        >>> o, yaw = motion_frame(dc_stance_q29(), [0.0, 0.0, 0.7784], [1.0, 0, 0, 0])
        >>> (np.round(o, 3) + 0.0).tolist(), round(yaw, 3)
        ([0.0, 0.0, 0.0], 0.0)
    """
    from agentic_humanoids.adapter import g1_kinematics as K
    from agentic_humanoids.adapter.fk import foot_sole_points
    from agentic_humanoids.frames import quat_to_mat
    from agentic_humanoids.real.capture import dc_stance_q29

    R = quat_to_mat(np.asarray(root_quat_wxyz, float))
    yaw = float(np.arctan2(R[1, 0], R[0, 0]))
    p = foot_sole_points(np.asarray(q29, float)[None], np.asarray(root_pos, float)[None], np.asarray(root_quat_wxyz, float)[None])
    soles = np.concatenate([p["left"][0], p["right"][0]])
    p0 = foot_sole_points(dc_stance_q29()[None], np.zeros((1, 3)), np.array([[1.0, 0.0, 0.0, 0.0]]))
    s0 = np.concatenate([p0["left"][0], p0["right"][0]])
    c, s = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[c, -s], [s, c]])
    xy = soles[:, :2].mean(0) - Rz @ s0[:, :2].mean(0)
    z = float(soles[:, 2].min()) - K.FOOT_SPHERES["left_ankle_roll_link"][1]
    return np.array([xy[0], xy[1], z]), yaw


def to_motion_frame(p_world: np.ndarray, origin: np.ndarray, yaw: float) -> np.ndarray:
    """World points ``(..., 3)`` -> motion frame.

    Example:
        >>> to_motion_frame(np.array([1.0, 1.0, 0.5]), np.array([1.0, 0.0, 0.0]), np.pi / 2).round(3).tolist()
        [1.0, 0.0, 0.5]
    """
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return (np.asarray(p_world, float) - np.asarray(origin, float)) @ R


def arm_points(q: np.ndarray, root_pos: np.ndarray, root_quat_wxyz: np.ndarray, side: str, tool_wrist: np.ndarray,
               hand_wrist: np.ndarray, forearm_samples: int = 3) -> dict[str, np.ndarray]:  # fmt: skip
    """World points of one arm over a trajectory: ``tool`` (T, Nt, 3), ``hand`` (T, Nh, 3) (both given in the
    ``<side>_wrist_yaw_link`` frame) and ``forearm`` (T, forearm_samples + 2, 3): elbow to wrist.

    Example:
        >>> pts = arm_points(np.zeros((2, 29)), np.tile([0, 0, 0.79], (2, 1)), np.tile([1.0, 0, 0, 0], (2, 1)),
        ...                  "right", np.array([[0.13, 0.0, 0.0]]), np.zeros((1, 3)))
        >>> pts["tool"].shape, pts["forearm"].shape
        ((2, 1, 3), (2, 5, 3))
    """
    from agentic_humanoids.adapter.fk import BODY_NAMES, fk_bodies

    pos, rot = fk_bodies(q, root_pos, root_quat_wxyz)
    w = BODY_NAMES.index(f"{side}_wrist_yaw_link")
    e = BODY_NAMES.index(f"{side}_elbow_link")
    tw = np.einsum("tij,nj->tni", rot[:, w], np.asarray(tool_wrist, float)) + pos[:, w][:, None]
    hw = np.einsum("tij,nj->tni", rot[:, w], np.asarray(hand_wrist, float)) + pos[:, w][:, None]
    a = np.linspace(0.0, 1.0, forearm_samples + 2)[None, :, None]
    fa = pos[:, e][:, None] * (1.0 - a) + pos[:, w][:, None] * a
    return {"tool": tw, "hand": hw, "forearm": fa}


def _inside(scene: TouchScene, p: np.ndarray, margin: float) -> np.ndarray:
    """Points ``(..., 3)`` inside the box grown by ``margin``."""
    loc = scene.local(p)
    half = 0.5 * np.asarray(scene.box_extents, float) + margin
    return np.all(np.abs(loc) <= half, axis=-1)


def _table_hits(scene: TouchScene, p: np.ndarray, clearance: float) -> np.ndarray:
    """Per sample ``(T,)``: any point of ``p`` ``(T, N, 3)`` in the table's slab (grown by ``clearance``), or crossing
    it since the previous sample (below its bottom one tick, above its top the next, or the other way)."""
    p = np.asarray(p, float)
    if len(p) == 0:
        return np.zeros(0, bool)
    over = (p[..., 0] >= scene.table_near_x) & (p[..., 1] >= scene.table_y[0]) & (p[..., 1] <= scene.table_y[1])
    top, bot = scene.table_z + clearance, scene.table_z - scene.table_thickness - clearance
    z = p[..., 2]
    hit = over & (z <= top) & (z >= bot)
    side = np.where(z > top, 1, np.where(z < bot, -1, 0))
    cross = np.zeros_like(hit)
    cross[1:] = over[1:] & over[:-1] & (side[1:] * side[:-1] < 0)
    return (hit | cross).any(axis=1)


def _table_clearance(scene: TouchScene, p: np.ndarray) -> float | None:
    """Lowest height above the table top of the points of ``p`` ``(T, N, 3)`` over the table and not below its slab
    (None if none is ever over it): how much sag a path can take before it meets the table."""
    p = np.asarray(p, float)
    if p.size == 0:
        return None
    over = (p[..., 0] >= scene.table_near_x) & (p[..., 1] >= scene.table_y[0]) & (p[..., 1] <= scene.table_y[1])
    over &= p[..., 2] >= scene.table_z - scene.table_thickness
    return float((p[..., 2] - scene.table_z)[over].min()) if over.any() else None


def score_touch(t: np.ndarray, tool_traj: dict[str, np.ndarray], envelope: dict[str, np.ndarray], scene: TouchScene,
                object_margin_m: float = 0.0, table_clearance_m: float = 0.0) -> dict[str, Any]:  # fmt: skip
    """Score one trajectory (motion frame). ``tool_traj``: ``{"tool": (T, Nt, 3)}``, the touching points;
    ``envelope``: named point sets ``(T, N, 3)`` that must not touch first (include the tool itself).
    ``object_margin_m`` grows the object for the "first entry" test of NON-tool points (a clearance requirement);
    ``table_clearance_m`` likewise for the table.

    Returns ``touched``, ``valid`` (touched by the tool through the near face, nothing earlier), ``t_touch_s``,
    ``contact`` (3), ``err_face_m`` ([left, up] in the face plane, contact - press point), ``err_m`` (its norm),
    ``min_table_clearance_m`` (lowest point over the table above its top before the touch; negative = in it),
    ``tool_center_err_face_m`` (the tool's centroid at the touch), ``first_entry`` (which set/face), ``collisions``
    (list of {"what", "t_s", "where"} before the touch), ``press_depth_m`` (deepest tool point past the face plane after
    the touch), and for no touch the ``shortfall_m`` (closest the tool got to the face plane) and the face-plane offset
    there.

    Example (the same hand, but the table 2 cm higher than the hand path: table collision first):
        >>> scene = TouchScene([0.40, -0.15, 0.95], [0.10, 0.10, 0.10], 0.98, 0.20, [0.35, -0.15, 0.97])
        >>> t = np.linspace(0.0, 1.0, 51)
        >>> tool = np.stack([0.25 + 0.15 * t, np.full_like(t, -0.15), np.full_like(t, 0.97)], 1)[:, None]
        >>> r = score_touch(t, {"tool": tool}, {"tool": tool}, scene)
        >>> r["valid"], r["collisions"][0]["what"]
        (False, 'table')
    """
    t = np.asarray(t, float)
    tool = np.asarray(tool_traj["tool"], float)
    n_hat = scene.normal
    press = np.asarray(scene.press_point, float)
    # face-plane axes: left (y rotated by yaw) and up
    left = scene.R @ np.array([0.0, 1.0, 0.0])
    up = np.array([0.0, 0.0, 1.0])
    T = len(t)
    first_k, first_what, first_name = None, None, None
    for name, pts in envelope.items():
        pts = np.asarray(pts, float)
        margin = 0.0 if name == "tool" else object_margin_m
        ins = _inside(scene, pts, margin).any(axis=1)
        k = int(np.argmax(ins)) if ins.any() else None
        if k is not None and (first_k is None or k < first_k):
            first_k, first_name = k, name
    out: dict[str, Any] = {"touched": False, "valid": False, "t_touch_s": None, "contact": None, "err_face_m": None,
                           "err_m": None, "tool_center_err_face_m": None, "first_entry": None, "collisions": [],
                           "press_depth_m": None, "shortfall_m": None}  # fmt: skip
    # table collisions before the touch (or over the whole trajectory without one)
    k_end = T if first_k is None else first_k
    for name, pts in envelope.items():
        under = _table_hits(scene, np.asarray(pts, float)[:k_end], table_clearance_m)
        if under.any():
            k = int(np.argmax(under))
            out["collisions"].append({"what": "table", "set": name, "t_s": round(float(t[k]), 3)})
    out["collisions"].sort(key=lambda c: c["t_s"])
    clr = [_table_clearance(scene, np.asarray(pts, float)[:k_end]) for pts in envelope.values()]
    clr = [c for c in clr if c is not None]
    out["min_table_clearance_m"] = round(float(min(clr)), 4) if clr else None
    face_d = lambda p: (np.asarray(p, float) - press) @ (-n_hat)  # depth past the face plane (+ = inside)
    if first_k is None:
        d = face_d(tool).max(axis=1)
        k = int(np.argmax(d))
        c = tool[k].mean(0)
        out.update(shortfall_m=round(float(-d[k]), 4), t_closest_s=round(float(t[k]), 3),
                   tool_center_err_face_m=np.round([(c - press) @ left, (c - press) @ up], 4).tolist())
        return out
    k = first_k
    out["touched"], out["t_touch_s"] = True, round(float(t[k]), 3)
    if first_name != "tool":
        pts = np.asarray(envelope[first_name], float)
        j = int(np.argmax(_inside(scene, pts[k], object_margin_m)))
        out["first_entry"] = {"set": first_name, "where": _entry_face(scene, pts[max(k - 1, 0), j], pts[k, j])}
        out["collisions"].append({"what": "object", "set": first_name, "t_s": round(float(t[k]), 3),
                                  "where": out["first_entry"]["where"]})  # fmt: skip
    ins = _inside(scene, tool[k], 0.0)
    j = int(np.argmax(ins)) if ins.any() else int(np.argmax(face_d(tool[k])))
    a, b = tool[max(k - 1, 0), j], tool[k, j]
    where = _entry_face(scene, a, b)
    if out["first_entry"] is None:
        out["first_entry"] = {"set": "tool", "where": where}
    da, db = face_d(a), face_d(b)
    f = 1.0 if db == da else float(np.clip(-da / (db - da), 0.0, 1.0))
    contact = a + f * (b - a)
    c_all = tool[max(k - 1, 0)] + f * (tool[k] - tool[max(k - 1, 0)])
    cc = c_all.mean(0)
    err = np.array([(contact - press) @ left, (contact - press) @ up])
    out.update(contact=np.round(contact, 4).tolist(), err_face_m=np.round(err, 4).tolist(), err_m=round(float(np.linalg.norm(err)), 4),
               tool_center_err_face_m=np.round([(cc - press) @ left, (cc - press) @ up], 4).tolist(),
               press_depth_m=round(float(face_d(tool[k:]).max()), 4))  # fmt: skip
    out["valid"] = where == "near" and not out["collisions"]
    return out


def _entry_face(scene: TouchScene, a: np.ndarray, b: np.ndarray) -> str:
    """Which face of the box the segment ``a -> b`` entered through: near / far / left / right / top / bottom."""
    la, lb = scene.local(a), scene.local(b)
    half = 0.5 * np.asarray(scene.box_extents, float)
    best, name = -np.inf, "near"
    names = {(0, -1): "near", (0, 1): "far", (1, 1): "left", (1, -1): "right", (2, 1): "top", (2, -1): "bottom"}
    for ax in range(3):
        for sgn in (-1, 1):
            ea = sgn * la[ax] - half[ax]  # > 0 outside this face's plane
            if ea > 0.0:  # a was outside along this face: the entry face is the last plane crossed
                eb = sgn * lb[ax] - half[ax]
                frac = ea / max(ea - eb, 1e-12)
                if frac > best:
                    best, name = frac, names[(ax, sgn)]
    return name


def tool_geometry(cfg: Any, side: str = "right") -> tuple[np.ndarray, np.ndarray]:
    """``(tool (Nt, 3), hand (Nh, 3))`` points in the ``<side>_wrist_yaw_link`` frame for ``cfg`` (a ``RealConfig``):
    the fist's front face (centre + 4 corners) at the same contact point the planner aims with
    (``executor.hand_target``), or the single ``touch.point_tool_wrist_m``; y mirrored for the left hand.

    Example (Inspire hands mounted: front 0.0415 + 0.09 m ahead of the wrist-yaw link):
        >>> from agentic_humanoids.real.config import load_real_config
        >>> tool, hand = tool_geometry(load_real_config())
        >>> tool.shape, tool[0].round(4).tolist(), hand.shape
        ((5, 3), [0.1315, -0.003, 0.0], (5, 3))
    """
    from agentic_humanoids.adapter.fk import RUBBER_HAND_OFFSET

    tc = cfg.touch
    mir = np.array([1.0, 1.0 if side == "right" else -1.0, 1.0])
    if tc.tool == "point":
        tool = (np.asarray(tc.point_tool_wrist_m, float) * mir)[None]
    else:
        off = cfg.gripper.press_contact_offset_m if cfg.gripper.enabled else cfg.executor.hand_contact_offset_m
        side_lu = np.asarray(cfg.gripper.press_contact_side_m, float) if cfg.gripper.enabled else np.zeros(2)
        c = RUBBER_HAND_OFFSET[side] + np.array([off, side_lu[0] * mir[1], side_lu[1]])
        hy, hz = tc.fist_half_size_m
        tool = c + np.array([[0.0, 0.0, 0.0], [0.0, -hy, -hz], [0.0, -hy, hz], [0.0, hy, -hz], [0.0, hy, hz]])
    return tool, np.asarray(tc.hand_points_wrist_m, float) * mir


def evaluate_trajectory(t: np.ndarray, q: np.ndarray, root_pos: np.ndarray, root_quat_wxyz: np.ndarray,
                        frame: tuple[np.ndarray, float], scene: TouchScene, cfg: Any, side: str = "right") -> dict[str, Any]:  # fmt: skip
    """World trajectory (``q`` MuJoCo order, pelvis pose) -> :func:`score_touch` with the tool / envelope of
    :func:`tool_geometry` (``cfg``: a ``RealConfig``), in the motion ``frame`` = :func:`motion_frame` at planning time.
    Both arms' hands and forearms are in the envelope (the other arm must not hit the table either).

    Example (standing still, nothing near the box: no touch, no collision):
        >>> from agentic_humanoids.real.capture import dc_stance_q29
        >>> from agentic_humanoids.real.config import load_real_config
        >>> q = np.tile(dc_stance_q29(), (5, 1)); rp = np.tile([0.0, 0.0, 0.7784], (5, 1)); rq = np.tile([1.0, 0, 0, 0], (5, 1))
        >>> scene = TouchScene([0.45, -0.15, 0.95], [0.1, 0.1, 0.1], 0.90, 0.35, [0.40, -0.15, 0.97])
        >>> r = evaluate_trajectory(np.arange(5) * 0.02, q, rp, rq, motion_frame(q[0], rp[0], rq[0]), scene, load_real_config())
        >>> r["touched"], r["collisions"], r["shortfall_m"] > 0.1
        (False, [], True)
    """
    origin, yaw = frame
    env: dict[str, np.ndarray] = {}
    tool = None
    for s in ("right", "left"):
        tw, hw = tool_geometry(cfg, s)
        pts = arm_points(q, root_pos, root_quat_wxyz, s, tw, hw, cfg.touch.forearm_samples)
        pts = {k: to_motion_frame(v, origin, yaw) for k, v in pts.items()}
        if s == side:
            tool = pts["tool"]
            env = {"tool": tool, **env, f"{s}_hand": pts["hand"], f"{s}_forearm": pts["forearm"]}
        else:
            env[f"{s}_hand"] = np.concatenate([pts["tool"], pts["hand"]], axis=1)
            env[f"{s}_forearm"] = pts["forearm"]
    return score_touch(t, {"tool": tool}, env, scene, cfg.touch.object_margin_m, cfg.touch.table_clearance_m)
