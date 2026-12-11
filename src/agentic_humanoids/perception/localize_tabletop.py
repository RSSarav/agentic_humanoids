"""Tabletop object localization (issue 071): table plane + grasp-ready targets per object. Pure numpy (any env).

Pipeline for one ``PerceptionFrame`` and one backend (``gt`` | ``oracle`` | ``hybrid`` | ``learned``; the backend
supplies the masks and the depth image, exactly as for buttons):

1. **Table plane**: table-mask points (object masks removed) -> the dominant height mode (the horizontal top, not the
   legs or the slab edge) -> plane fit within ``tabletop.table_band_m`` of it -> table height ``z_at(xy)``.
2. **Object centre by class rule** (``objects.<id>.shape``): ``box`` = centre of the minimum-area rectangle around the
   top-face points (gives the yaw too); ``cylinder`` = centre of the top-disk bounding box; ``sphere`` = least-squares
   sphere fit (falls back to the known radius). Centre height = middle of table and top; top = ``top_pct`` percentile.
   With ``tabletop.raised_support`` an object whose own bottom is clearly above the table (it rests on a stand) is
   measured from that bottom instead (``support_z``): centre = middle of bottom and top, height = top - bottom.
3. **Grasp targets**: side grasp at ``table + grasp_height_frac x height`` (spec: 0.5-0.6) on the object axis, approach
   horizontal from the pick stance (``tabletop.pick_stance_xy_yaw``) toward the object (a box: snapped to its face normal
   nearest that direction); top grasp at the top-face centre, approach straight down; 037 reachability of the side-grasp
   point from the pick stance (``motiongen.ik.workspace.is_reachable``).
4. **GT rule** (evaluation reference): the same rules applied to the simulator object poses (``frame.extra["sim_gt"]``,
   schema ``sim_gt/1``) and the simulator table top; ``tabletop_errors`` compares every backend with it.

Example (synthetic exact RGB-D of seeded layout 3):
    >>> from agentic_humanoids.perception.config import load_perception_config
    >>> cfg = load_perception_config(["camera.width=320", "camera.height=240", "camera.fx=307.5", "camera.fy=307.5",
    ...                               "camera.cx=160", "camera.cy=120", "tabletop.reachability=false"])
    >>> f = synthetic_tabletop_frame(3, cfg)
    >>> r = localize_tabletop(f, cfg, "oracle")
    >>> sorted(r.targets), round(r.table.height_m, 4)
    (['ball_green', 'box_blue', 'mug_red'], 0.86)
    >>> rows = tabletop_errors(r, f, cfg)
    >>> max(x["grasp_err_mm"] for x in rows) < 5.0
    True
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from agentic_humanoids.common.errors import AHError, ErrorInfo, invalid_request, perception_failed
from agentic_humanoids.frames import Pose, make_robot_base, quat_from_yaw, quat_to_mat, quat_yaw
from agentic_humanoids.perception.camera import CameraModel
from agentic_humanoids.perception.config import ObjectMeta, PerceptionConfig, TabletopConfig
from agentic_humanoids.perception.localize import TargetEstimate, fit_plane, object_aabb, robust_inliers
from agentic_humanoids.perception.scene_graph import build_scene_graph
from agentic_humanoids.perception.types import GTObject, PerceptionFrame
from agentic_humanoids.schemas.scene import SceneGraph

_SIM_SHAPE = {"box": "box", "cylinder": "cylinder", "sphere": "sphere"}


# ----------------------------------------------------------------------------- geometry pieces
def mask_points_w(mask, depth, K, T_world_cam: Pose, mad_k: float | None = None) -> np.ndarray:
    """World points (N,3) of the valid depth pixels under ``mask`` (pixel centres; optional MAD depth rejection).

    Example:
        >>> f = PerceptionFrame.synthetic_example()
        >>> p = mask_points_w(f.obs.instance_ids == 1, f.obs.depth, f.obs.K, f.obs.T_world_cam)
        >>> p.shape, round(float(p[:, 0].mean()), 3)
        ((36, 3), 0.99)
    """
    depth = np.asarray(depth, np.float64)
    m = np.asarray(mask, bool) & np.isfinite(depth) & (depth > 0)
    rows, cols = np.nonzero(m)
    d = depth[rows, cols]
    if mad_k is not None and len(d) > 3:
        keep = robust_inliers(d, mad_k)
        rows, cols, d = rows[keep], cols[keep], d[keep]
    if len(d) == 0:
        return np.zeros((0, 3))
    cam = CameraModel.from_K(K, depth.shape[1], depth.shape[0])
    return T_world_cam.apply(cam.backproject_pixels(rows, cols, d))


def near_median(points: np.ndarray, radius_m: float) -> np.ndarray:
    """Points within ``radius_m`` of the per-axis median point (drops leakage of a mask onto distant surfaces).

    Depth-based MAD rejection is NOT used for tabletop objects: seen from above, an object's depths are spread and
    skewed (front side + top face), and MAD trimmed the far half of the top face (centre error ~20 mm).

    Example:
        >>> p = np.r_[np.zeros((10, 3)), [[1.0, 0.0, 0.0]]]
        >>> len(near_median(p, 0.1))
        10
    """
    p = np.asarray(points, float).reshape(-1, 3)
    if len(p) == 0:
        return p
    return p[np.linalg.norm(p - np.median(p, axis=0), axis=1) <= radius_m]


@dataclass
class TablePlane:
    """Fitted table-top plane (world frame, normal pointing up).

    Example:
        >>> t = TablePlane(np.array([0.8, 0.0, 0.86]), np.array([0.0, 0.0, 1.0]), 1000, 0.0)
        >>> t.height_m, t.z_at([0.5, 0.2]), t.tilt_deg
        (0.86, 0.86, 0.0)
    """

    centroid_w: np.ndarray
    normal_w: np.ndarray
    n_points: int
    rms_m: float

    @property
    def height_m(self) -> float:
        """Plane height at its centroid (m).

        Example:
            >>> TablePlane(np.array([0, 0, 0.9]), np.array([0, 0, 1.0]), 3, 0.0).height_m
            0.9
        """
        return float(self.centroid_w[2])

    @property
    def tilt_deg(self) -> float:
        """Angle between the plane normal and world up (deg).

        Example:
            >>> round(TablePlane(np.zeros(3), np.array([0.0, np.sin(0.1), np.cos(0.1)]), 3, 0.0).tilt_deg, 3)
            5.73
        """
        return float(np.degrees(np.arccos(np.clip(self.normal_w[2], -1.0, 1.0))))

    def z_at(self, xy) -> float:
        """Plane height (m) above world point ``xy``.

        Example:
            >>> n = np.array([0.0, -0.1, 1.0]); n /= np.linalg.norm(n)
            >>> round(TablePlane(np.array([0.0, 0.0, 0.86]), n, 3, 0.0).z_at([0.0, 0.1]), 4)
            0.87
        """
        n, c = self.normal_w, self.centroid_w
        return float(c[2] - (n[0] * (xy[0] - c[0]) + n[1] * (xy[1] - c[1])) / n[2])

    def to_dict(self) -> dict:
        """JSON-friendly summary.

        Example:
            >>> TablePlane(np.array([0.8, 0.0, 0.86]), np.array([0.0, 0.0, 1.0]), 10, 0.0).to_dict()["height_m"]
            0.86
        """
        return {"height_m": round(self.height_m, 5), "centroid_w": [round(float(v), 5) for v in self.centroid_w],
                "normal_w": [round(float(v), 5) for v in self.normal_w], "tilt_deg": round(self.tilt_deg, 3),
                "n_points": self.n_points, "rms_m": round(self.rms_m, 6)}


def fit_table_plane(points_w: np.ndarray, cfg: TabletopConfig, tol_m: float = 0.002, iters: int = 3) -> TablePlane:
    """Table-top plane from table-mask points: dominant height mode (``table_bin_m`` histogram), points within
    ``table_band_m`` of it, iterative plane fit (``localize.fit_plane``), normal up.

    Raises:
        AHError: ``PERCEPTION_FAILED`` with fewer than ``cfg.min_points`` points.

    Example:
        >>> rng = np.random.default_rng(0)
        >>> top = np.c_[rng.uniform(0.6, 1.1, (500, 2)), np.full(500, 0.86)]
        >>> leg = np.c_[np.full((200, 2), 0.6), rng.uniform(0.0, 0.82, 200)]          # legs / slab edge: ignored
        >>> t = fit_table_plane(np.r_[top, leg], TabletopConfig())
        >>> round(t.height_m, 4), round(t.tilt_deg, 3), t.n_points
        (0.86, 0.0, 500)
    """
    pts = np.asarray(points_w, float).reshape(-1, 3)
    if len(pts) < cfg.min_points:
        raise AHError(perception_failed(f"table: {len(pts)} points < {cfg.min_points}", stage="perception",
                                        detail={"object_id": cfg.table_id, "valid_px": int(len(pts))}))
    z = pts[:, 2]
    nb = max(1, int(np.ceil((z.max() - z.min()) / cfg.table_bin_m)))
    hist, edges = np.histogram(z, bins=nb, range=(z.min(), z.max() + 1e-9))
    k = int(np.argmax(hist))
    z0 = float(np.median(z[(z >= edges[k]) & (z <= edges[k + 1])]))
    sel = pts[np.abs(z - z0) <= cfg.table_band_m]
    if len(sel) < 3:
        sel = pts
    c, n, inl, _ = fit_plane(sel, tol_m, iters)
    if n[2] < 0:
        n = -n
    inl_pts = sel[inl]
    rms = float(np.sqrt(np.mean(((inl_pts - c) @ n) ** 2))) if len(inl_pts) else 0.0
    return TablePlane(centroid_w=c, normal_w=n, n_points=int(len(inl_pts)), rms_m=rms)


def min_area_rect(xy: np.ndarray, step_deg: float = 0.5) -> tuple[np.ndarray, float, np.ndarray]:
    """Minimum-area bounding rectangle of 2D points by angle search: (centre (2,), yaw in [0, pi/2), size (2,)).

    Example:
        >>> a = np.radians(30.0); R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        >>> g = np.stack(np.meshgrid(np.linspace(-0.03, 0.03, 13), np.linspace(-0.03, 0.03, 13)), -1).reshape(-1, 2)
        >>> c, yaw, size = min_area_rect(g @ R.T + [0.8, -0.2])
        >>> np.round(c, 4).tolist(), round(float(np.degrees(yaw)), 1), np.round(size, 3).tolist()
        ([0.8, -0.2], 30.0, [0.06, 0.06])
    """
    xy = np.asarray(xy, float).reshape(-1, 2)
    best = None
    for a in np.radians(np.arange(0.0, 90.0, step_deg)):
        c, s = np.cos(a), np.sin(a)
        u = np.c_[c * xy[:, 0] + s * xy[:, 1], -s * xy[:, 0] + c * xy[:, 1]]
        lo, hi = u.min(axis=0), u.max(axis=0)
        area = float(np.prod(hi - lo))
        if best is None or area < best[0] - 1e-12:
            best = (area, a, lo, hi)
    _, a, lo, hi = best
    mid = (lo + hi) / 2
    c, s = np.cos(a), np.sin(a)
    return np.array([c * mid[0] - s * mid[1], s * mid[0] + c * mid[1]]), float(a), hi - lo


def far_edge_correction(center_xy, yaw: float, size, meta_xy, view_xy) -> np.ndarray:
    """Shift a top-face rectangle centre away from the camera by half the shortfall of each measured side versus the
    known box size (the near edges are crisp; the far edges are foreshortened). Sides are matched to the metadata
    sizes in the order that fits best; a side measured longer than its metadata size is left alone.

    Example:
        >>> far_edge_correction([0.8, 0.0], 0.0, [0.05, 0.06], [0.06, 0.06], [0.0, 0.0]).round(4).tolist()
        [0.805, 0.0]
    """
    c = np.asarray(center_xy, float)
    su, sv = float(size[0]), float(size[1])
    ex, ey = float(meta_xy[0]), float(meta_xy[1])
    if abs(su - ey) + abs(sv - ex) < abs(su - ex) + abs(sv - ey):
        ex, ey = ey, ex
    u = np.array([np.cos(yaw), np.sin(yaw)])
    v = np.array([-np.sin(yaw), np.cos(yaw)])
    away = c - np.asarray(view_xy, float)
    for axis, short in ((u, max(0.0, ex - su)), (v, max(0.0, ey - sv))):
        c = c + 0.5 * short * np.sign(float(axis @ away) or 1.0) * axis
    return c


def fit_circle_known_radius(xy: np.ndarray, radius: float, init, iters: int = 50) -> np.ndarray:
    """Centre of a circle of known ``radius`` through 2D points (fixed-point least squares from ``init``).

    Example:
        >>> a = np.linspace(-1.2, 1.2, 50)                     # a front arc only
        >>> pts = np.c_[0.8 - 0.04 * np.cos(a), 0.1 + 0.04 * np.sin(a)]
        >>> fit_circle_known_radius(pts, 0.04, [0.79, 0.1]).round(5).tolist()
        [0.8, 0.1]
    """
    q = np.asarray(xy, float).reshape(-1, 2)
    c = np.asarray(init, float).copy()
    for _ in range(iters):
        v = q - c
        d = np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
        c_new = (q - radius * v / d).mean(axis=0)
        if np.linalg.norm(c_new - c) < 1e-9:
            c = c_new
            break
        c = c_new
    return c


def fit_sphere(points: np.ndarray, radius_hint: float | None = None, iters: int = 30) -> tuple[np.ndarray, float]:
    """Least-squares sphere (algebraic); if the fitted radius is off the hint by more than 25 %, refit with the hint
    radius fixed (partial caps / noisy depth). Returns (centre, radius).

    Example:
        >>> rng = np.random.default_rng(1); v = rng.normal(size=(400, 3)); v[:, 0] = -np.abs(v[:, 0])   # front half
        >>> v /= np.linalg.norm(v, axis=1, keepdims=True)
        >>> c, r = fit_sphere(np.array([0.8, 0.1, 0.9]) + 0.04 * v, 0.04)
        >>> np.round(c, 5).tolist(), round(r, 5)
        ([0.8, 0.1, 0.9], 0.04)
    """
    p = np.asarray(points, float).reshape(-1, 3)
    A = np.c_[2.0 * p, np.ones(len(p))]
    sol, *_ = np.linalg.lstsq(A, (p ** 2).sum(axis=1), rcond=None)
    c = sol[:3]
    r2 = float(sol[3] + c @ c)
    r = float(np.sqrt(r2)) if r2 > 0 else float("nan")
    if radius_hint and (not np.isfinite(r) or abs(r - radius_hint) > 0.25 * radius_hint):
        c = c if np.all(np.isfinite(c)) else p.mean(axis=0)
        for _ in range(iters):
            v = p - c
            dist = np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
            c = (p - radius_hint * v / dist).mean(axis=0)
        r = float(radius_hint)
    return c, r


# ----------------------------------------------------------------------------- grasp targets
@dataclass
class GraspTarget:
    """Grasp-ready target of one tabletop object (world frame, env-local, metres).

    ``approach_dir_w`` is the hand's horizontal motion direction for the side grasp (from the robot side into the
    object); ``approach_normal`` for a ``TargetSpec`` is its negative (outward surface normal, the press convention).

    Example:
        >>> g = make_grasp_target("box_blue", "box", "box", [0.8, -0.2, 0.91], 0.96, 0.86, 0.1, TabletopConfig(
        ...     reachability=False), Pose())
        >>> np.round(g.grasp_point_w, 3).tolist(), np.round(g.approach_dir_w, 3).tolist(), g.height_m
        ([0.8, -0.2, 0.915], [0.995, 0.1, 0.0], 0.1)
    """

    object_id: str
    class_name: str
    shape: str
    center_w: np.ndarray
    top_z: float
    table_z: float
    yaw_rad: float | None
    grasp_point_w: np.ndarray
    approach_dir_w: np.ndarray
    top_grasp_point_w: np.ndarray
    color_name: str | None = None
    n_points: int = 0
    reachable: bool | None = None
    reach_margin_m: float | None = None
    reach_reason: str | None = None
    reach_arm: str | None = None
    sources: dict[str, str] = field(default_factory=dict)
    truncated: bool = False
    support_z: float | None = None   # bottom of an object resting on something raised (``tabletop.raised_support``)

    @property
    def height_m(self) -> float:
        """Object height (m): top minus the table, or minus ``support_z`` when the object rests on something raised.

        Example:
            >>> make_grasp_target("m", "mug", "cylinder", [0.8, 0, 0.91], 0.96, 0.86, None, TabletopConfig(
            ...     reachability=False), Pose()).height_m
            0.1
        """
        base = self.table_z if self.support_z is None else self.support_z
        return round(float(self.top_z - base), 9)

    def to_dict(self) -> dict:
        """JSON-friendly dict (0.1 mm rounding).

        Example:
            >>> d = make_grasp_target("m", "mug", "cylinder", [0.8, 0, 0.91], 0.96, 0.86, None, TabletopConfig(
            ...     reachability=False), Pose()).to_dict()
            >>> d["grasp_point_w"], d["top_grasp_point_w"], d["approach_dir_w"]
            ([0.8, 0.0, 0.915], [0.8, 0.0, 0.96], [1.0, 0.0, 0.0])
        """
        r = lambda a: [round(float(v), 4) for v in np.asarray(a).reshape(-1)]  # noqa: E731
        return {"object_id": self.object_id, "class_name": self.class_name, "shape": self.shape,
                "color_name": self.color_name, "center_w": r(self.center_w), "top_z": round(self.top_z, 4),
                "table_z": round(self.table_z, 4), "height_m": round(self.height_m, 4),
                "yaw_rad": None if self.yaw_rad is None else round(self.yaw_rad, 4),
                "grasp_point_w": r(self.grasp_point_w), "approach_dir_w": r(self.approach_dir_w),
                "top_grasp_point_w": r(self.top_grasp_point_w), "top_approach_dir_w": [0.0, 0.0, -1.0],
                "n_points": self.n_points, "reachable": self.reachable,
                "reach_margin_m": None if self.reach_margin_m is None else round(self.reach_margin_m, 4),
                "reach_reason": self.reach_reason, "reach_arm": self.reach_arm, "sources": self.sources,
                "truncated": self.truncated,
                "support_z": None if self.support_z is None else round(self.support_z, 4)}

    def grounded_target(self, frame_pose_world: Pose, top: bool = False):
        """``schemas.GroundedTarget`` (``TargetSpec`` in ``robot_base`` of ``frame_pose_world``) for the side (default)
        or top grasp; ``approach_normal`` = outward normal = minus the hand's approach direction.

        Example:
            >>> g = make_grasp_target("m", "mug", "cylinder", [0.8, 0, 0.91], 0.96, 0.86, None, TabletopConfig(
            ...     reachability=False), Pose())
            >>> t = g.grounded_target(Pose([-0.5, 0.0, 0.0])).target
            >>> t.frame, [round(v, 3) for v in t.position], [round(v, 3) for v in t.approach_normal]
            ('robot_base', [1.3, 0.0, 0.915], [-1.0, 0.0, 0.0])
        """
        from agentic_humanoids.schemas import GroundedTarget
        from agentic_humanoids.schemas.api import TargetSpec

        inv = frame_pose_world.inverse()
        p = self.top_grasp_point_w if top else self.grasp_point_w
        d = np.array([0.0, 0.0, -1.0]) if top else self.approach_dir_w
        spec = TargetSpec(position=[float(v) for v in inv.apply(p)], frame="robot_base",
                          frame_pose_world=frame_pose_world.to_dict(),
                          approach_normal=[float(v) for v in inv.rotate(-d)])
        return GroundedTarget(object_id=self.object_id, target=spec)


def stance_pose(xy_yaw) -> Pose:
    """robot_base-style pose (z = 0) from ``[x, y, yaw]``.

    Example:
        >>> stance_pose([0.5, 0.0, 0.0]).pos.tolist()
        [0.5, 0.0, 0.0]
    """
    return Pose([float(xy_yaw[0]), float(xy_yaw[1]), 0.0], quat_from_yaw(float(xy_yaw[2])))


def reach_stance(frame: PerceptionFrame, tc: TabletopConfig) -> Pose:
    """Stance of the 037 reach check: ``pick_stance_xy_yaw`` (``reach_from: config``) or the frame's own robot_base
    (``reach_from: frame``, P1: live perception from the stance the robot picks from).

    Example:
        >>> f = PerceptionFrame.synthetic_example()
        >>> reach_stance(f, TabletopConfig()).pos.tolist(), reach_stance(f, TabletopConfig(reach_from="frame")).pos.tolist()
        ([0.0, 0.0, 0.0], [-0.08, 0.0, 0.0])
    """
    if tc.reach_from == "frame":
        rb = frame.robot.robot_base_w()
        return Pose([float(rb.pos[0]), float(rb.pos[1]), 0.0], rb.quat)
    return stance_pose(tc.pick_stance_xy_yaw)


def reach_check(point_w, stance: Pose) -> tuple[bool | None, float | None, str, str | None]:
    """037 reachability (``motiongen.ik.workspace.is_reachable``, ``arm=auto``) of a world point from a stance.

    Returns ``(reachable, margin_m, reason, arm)``; ``(None, None, "unavailable: ...", None)`` if the IK package cannot load.

    Example:
        >>> ok, margin, why, arm = reach_check([0.4, -0.1, 1.1], Pose())
        >>> ok, why, arm
        (True, 'ok', 'right')
    """
    try:
        from agentic_humanoids.motiongen.ik.workspace import is_reachable
    except Exception as exc:  # noqa: BLE001  (optional dependency path; perception must still run)
        return None, None, f"unavailable: {type(exc).__name__}", None
    r = is_reachable(stance.inverse().apply(np.asarray(point_w, float)), "robot_base", "auto")
    return bool(r.reachable), float(r.margin_m), str(r.reason), str(r.arm)


def make_grasp_target(object_id: str, class_name: str, shape: str, center_w, top_z: float, table_z: float,
                      yaw: float | None, cfg: TabletopConfig, stance: Pose, support_z: float | None = None,
                      **kw: Any) -> GraspTarget:
    """Apply the grasp rules (module doc, step 3) to an object centre / top / table height. ``support_z`` (an object on
    a stand) replaces the table as the object's bottom for the side-grasp height.

    Example:
        >>> g = make_grasp_target("ball_green", "ball", "sphere", [0.7, 0.3, 0.9], 0.94, 0.86, None,
        ...                       TabletopConfig(reachability=False), Pose())
        >>> np.round(g.grasp_point_w, 3).tolist(), np.round(g.approach_dir_w, 3).tolist()
        ([0.7, 0.3, 0.904], [0.919, 0.394, 0.0])
    """
    c = np.asarray(center_w, float)
    base = float(table_z) if support_z is None else float(support_z)
    h = max(float(top_z - base), 0.0)
    gp = np.array([c[0], c[1], base + cfg.grasp_height_frac * h])
    d = c[:2] - stance.pos[:2]
    n = float(np.linalg.norm(d))
    d = d / n if n > 1e-9 else quat_to_mat(stance.quat)[:2, 0]
    if shape == "box" and yaw is not None:
        axes = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
        dots = axes @ d
        k = int(np.argmax(np.abs(dots)))
        d = axes[k] * np.sign(dots[k])
    approach = np.array([d[0], d[1], 0.0])
    g = GraspTarget(object_id=object_id, class_name=class_name, shape=shape, center_w=c, top_z=float(top_z),
                    table_z=float(table_z), yaw_rad=None if yaw is None else float(yaw), grasp_point_w=gp,
                    approach_dir_w=approach, top_grasp_point_w=np.array([c[0], c[1], float(top_z)]),
                    support_z=None if support_z is None else float(support_z), **kw)
    if cfg.reachability:
        g.reachable, g.reach_margin_m, g.reach_reason, g.reach_arm = reach_check(gp, stance)
    return g


def estimate_grasp_target(points_w: np.ndarray, object_id: str, class_name: str, meta: ObjectMeta | None,
                          table: TablePlane | None, cfg: TabletopConfig, stance: Pose, view_xy=None,
                          **kw: Any) -> GraspTarget:
    """Class-rule centre (module doc, step 2) from an object's world points, then :func:`make_grasp_target`.

    The far edge of a top face is foreshortened (sparsely sampled), so a box rectangle is extended to its metadata size
    away from the camera (``view_xy`` = camera xy; :func:`far_edge_correction`) and a cylinder centre is refined by a
    known-radius circle fit to its visible side wall (:func:`fit_circle_known_radius`). Without a table plane the table height falls back to the 1st percentile of the object's point heights (its visible
    bottom edge); the caller records a warning.

    Raises:
        AHError: ``PERCEPTION_FAILED`` with fewer than ``cfg.min_points`` points.

    Example:
        >>> rng = np.random.default_rng(0)
        >>> top = np.c_[rng.uniform(-0.03, 0.03, (300, 2)) + [0.8, -0.2], np.full(300, 0.96)]
        >>> side = np.c_[np.full(100, 0.77), rng.uniform(-0.23, -0.17, 100), rng.uniform(0.86, 0.96, 100)]
        >>> t = TablePlane(np.array([0.8, 0.0, 0.86]), np.array([0.0, 0.0, 1.0]), 100, 0.0)
        >>> g = estimate_grasp_target(np.r_[top, side], "box_blue", "box", ObjectMeta(class_name="box",
        ...     extents=[0.06, 0.06, 0.1]), t, TabletopConfig(reachability=False), Pose())
        >>> np.round(g.center_w, 3).tolist(), np.round(g.grasp_point_w, 3).tolist()
        ([0.8, -0.2, 0.91], [0.8, -0.2, 0.915])
    """
    p = np.asarray(points_w, float).reshape(-1, 3)
    if len(p) < cfg.min_points:
        raise AHError(perception_failed(f"{object_id}: {len(p)} points < {cfg.min_points}", stage="perception",
                                        detail={"object_id": object_id, "valid_px": int(len(p))}))
    shape = meta.shape if meta is not None else "box"
    yaw = None
    if shape == "sphere":
        r_hint = (meta.extents[2] / 2) if meta is not None else None
        c, r = fit_sphere(p, r_hint)
        top_z = float(c[2] + r)
        xy = c[:2]
    else:
        top_z = float(np.percentile(p[:, 2], cfg.top_pct))
        top = p[p[:, 2] >= top_z - cfg.top_band_m]
        if len(top) < 3:
            top = p
        if shape == "box":
            xy, yaw, size = min_area_rect(top[:, :2], cfg.box_yaw_step_deg)
            if meta is not None and view_xy is not None:
                xy = far_edge_correction(xy, yaw, size, meta.extents[:2], view_xy)
        else:  # cylinder: the top disk's bounding-box centre (independent of the pixel sampling density) ...
            xy = (top[:, :2].min(axis=0) + top[:, :2].max(axis=0)) / 2
    table_z = table.z_at(xy) if table is not None else float(np.percentile(p[:, 2], 1.0))
    support_z = raised_support_z(p, table_z, cfg) if shape != "sphere" else None
    base_z = table_z if support_z is None else support_z
    if shape == "cylinder" and meta is not None:  # ... refined by a known-radius circle fit to the visible side wall
        side = p[(p[:, 2] > base_z + cfg.top_band_m) & (p[:, 2] < top_z - cfg.top_band_m)]
        if len(side) >= max(3, cfg.min_points // 2):
            xy = fit_circle_known_radius(side[:, :2], meta.extents[0] / 2, xy)
    if shape == "sphere":
        center = c
    else:
        center = np.array([xy[0], xy[1], (top_z + base_z) / 2])
    return make_grasp_target(object_id, class_name, shape, center, top_z, table_z, yaw, cfg, stance,
                             support_z=support_z, n_points=int(len(p)), **kw)


def size_check(g: GraspTarget, points_w: np.ndarray, meta: ObjectMeta | None, cfg: TabletopConfig) -> str | None:
    """P1 plausibility gate of a detection against its class metadata (``tabletop.size_gate``): ``None`` when the
    measured height (top - table / support) is within ``size_tol_frac`` of the metadata height and the points' footprint
    radius (``size_footprint_pct`` percentile around the centre) is at most ``1 + size_tol_frac`` times the metadata half diagonal; else
    the reason. Masks of a mask source that is not the renderer's ids can cover the robot's own hands or arms.

    Example:
        >>> g = make_grasp_target("cube_red", "cube", "box", [0.6, 0.0, 0.91], 0.96, 0.86, 0.0, TabletopConfig(reachability=False), Pose())
        >>> m = ObjectMeta(class_name="cube", shape="box", extents=[0.06, 0.06, 0.1])
        >>> pts = np.c_[np.random.default_rng(0).uniform(-0.03, 0.03, (50, 2)) + [0.6, 0.0], np.full(50, 0.96)]
        >>> on = TabletopConfig(size_gate=True)
        >>> size_check(g, pts, m, on), size_check(g, pts * [1, 1, 0] + [0, 0, 0.86], m, on)
        (None, None)
        >>> low = make_grasp_target("x", "cube", "box", [0.6, 0.0, 0.86], 0.87, 0.86, 0.0, TabletopConfig(reachability=False), Pose())
        >>> size_check(low, pts, m, on), size_check(low, pts, m, TabletopConfig())  # off by default
        ('height 0.010 m vs 0.100 m', None)
    """
    if not cfg.size_gate or meta is None:
        return None
    tol = cfg.size_tol_frac
    base = g.table_z if g.support_z is None else g.support_z
    h, H = float(g.top_z - base), float(meta.extents[2])
    if abs(h - H) > tol * H:
        return f"height {h:.3f} m vs {H:.3f} m"
    p = np.asarray(points_w, float).reshape(-1, 3)
    if len(p):
        r = float(np.percentile(np.linalg.norm(p[:, :2] - np.asarray(g.center_w)[:2], axis=1), cfg.size_footprint_pct))
        rmax = (1.0 + tol) * 0.5 * float(np.linalg.norm(meta.extents[:2]))
        if r > rmax:
            return f"footprint radius {r:.3f} m > {rmax:.3f} m"
    return None


def raised_support_z(points_w: np.ndarray, table_z: float, cfg: TabletopConfig) -> float | None:
    """Bottom height of an object resting on something raised, or ``None`` when it stands on the table (or
    ``cfg.raised_support`` is off): the ``raised_bottom_pct`` percentile of its point heights, when that is more than
    ``raised_min_gap_m`` above ``table_z``.

    Example (a 4 cm thick level on an 18 cm stand; a 10 cm box on the table):
        >>> lvl = np.c_[np.zeros((50, 2)), np.linspace(0.873, 0.911, 50)]
        >>> box = np.c_[np.zeros((50, 2)), np.linspace(0.70, 0.79, 50)]
        >>> on = TabletopConfig(raised_support=True)
        >>> round(raised_support_z(lvl, 0.69, on), 3), raised_support_z(box, 0.69, on), raised_support_z(lvl, 0.69, TabletopConfig())
        (0.874, None, None)
    """
    if not cfg.raised_support:
        return None
    bottom = float(np.percentile(np.asarray(points_w, float).reshape(-1, 3)[:, 2], cfg.raised_bottom_pct))
    return bottom if bottom > float(table_z) + cfg.raised_min_gap_m else None


# ----------------------------------------------------------------------------- ground truth (sim_gt/1 in the frame)
def gt_objects_from_sim_gt(sim_gt: dict, cfg: PerceptionConfig) -> list[GTObject]:
    """``GTObject`` list (graspable classes) from a ``sim_gt/1`` dict: ``position_w`` = object centre, ``normal_w`` =
    minus the object-frame x axis (so ``localize.object_aabb`` rotates the box exactly), ``extents`` = object frame.

    Example:
        >>> from agentic_humanoids.frames import Pose
        >>> from agentic_humanoids.sim.ground_truth import compute_ground_truth
        >>> from agentic_humanoids.sim.scenes import build_scene
        >>> spec = build_scene("tabletop", seed=3)
        >>> gt = compute_ground_truth(spec, {o.object_id: o.pose() for o in spec.objects}, Pose([0, 0, 0.76]))
        >>> [(o.object_id, o.class_name) for o in gt_objects_from_sim_gt(gt.model_dump(), load_perception_config())]
        [('mug_red', 'mug'), ('box_blue', 'box'), ('ball_green', 'ball')]
    """
    out = []
    for o in sim_gt["objects"]:
        if o["class_name"] not in cfg.tabletop.graspable_classes:
            continue
        x_axis = quat_to_mat(np.asarray(o["quat_w"], float))[:, 0]
        out.append(GTObject(object_id=o["object_id"], class_name=o["class_name"], color_name=o.get("color_name"),
                            position_w=[float(v) for v in o["pos_w"]], normal_w=[float(v) for v in -x_axis],
                            extents=[float(v) for v in o["extents"]]))
    return out


def gt_table_height(sim_gt: dict, cfg: PerceptionConfig) -> float:
    """Simulator table-top height: max z of the table object's world AABB (fallback ``extras.table_top_z``).

    Example:
        >>> gt_table_height({"objects": [{"object_id": "table", "aabb_w": [[0, 0, 0], [1, 1, 0.86]]}], "extras": {}},
        ...                 load_perception_config())
        0.86
    """
    for o in sim_gt["objects"]:
        if o["object_id"] == cfg.tabletop.table_id:
            return float(o["aabb_w"][1][2])
    return float(sim_gt.get("extras", {})["table_top_z"])


def gt_grasp_targets(frame: PerceptionFrame, cfg: PerceptionConfig) -> tuple[float, dict[str, GraspTarget]]:
    """The GT rule: :func:`make_grasp_target` on simulator object poses + the simulator table top.

    Example:
        >>> cfg = load_perception_config(["tabletop.reachability=false"])
        >>> z, g = gt_grasp_targets(synthetic_tabletop_frame(3, cfg, render=False), cfg)
        >>> z, sorted(g), round(float(g["box_blue"].grasp_point_w[2]), 4)
        (0.86, ['ball_green', 'box_blue', 'mug_red'], 0.9156)
    """
    sim_gt = frame.extra.get("sim_gt")
    if not sim_gt:
        raise AHError(invalid_request(f"frame {frame.frame_id} has no sim_gt (not a tabletop capture)",
                                      stage="perception"))
    tc = cfg.tabletop
    stance = reach_stance(frame, tc)
    table_z = gt_table_height(sim_gt, cfg)
    out = {}
    for o in sim_gt["objects"]:
        if o["class_name"] not in tc.graspable_classes:
            continue
        shape = _SIM_SHAPE.get(o["shape"], "box")
        out[o["object_id"]] = make_grasp_target(
            o["object_id"], o["class_name"], shape, np.asarray(o["pos_w"], float), float(o["aabb_w"][1][2]), table_z,
            float(quat_yaw(np.asarray(o["quat_w"], float))) if shape == "box" else None, tc, stance,
            color_name=o.get("color_name"), sources={"mask": "gt", "depth": "gt"})
    return table_z, out


# ----------------------------------------------------------------------------- the localization step
@dataclass
class TabletopResult:
    """Tabletop localization of one frame by one backend.

    Example:
        >>> r = TabletopResult("oracle", "t000", None, {}, SceneGraph(stamp_s=0.0))
        >>> r.to_dict()["table"], r.to_dict()["targets"]
        (None, {})
    """

    backend: str
    frame_id: str
    table: TablePlane | None
    targets: dict[str, GraspTarget]
    scene_graph: SceneGraph
    errors: list[ErrorInfo] = field(default_factory=list)
    latency_ms: float = 0.0
    timings_ms: dict[str, float] = field(default_factory=dict)
    #: wave6: the mask (H, W bool) behind each kept target and the depth image the backend used (None for ``gt``);
    #: kept for the per-call artifacts (``perception.trace``), never serialised by :meth:`to_dict`
    masks: dict[str, np.ndarray] = field(default_factory=dict)
    depth: np.ndarray | None = None

    def to_dict(self) -> dict:
        """JSON-friendly dict (``scene_graph`` as its JSON dict).

        Example:
            >>> sorted(TabletopResult("gt", "t", None, {}, SceneGraph(stamp_s=0.0)).to_dict())[:3]
            ['backend', 'errors', 'frame_id']
        """
        return {"backend": self.backend, "frame_id": self.frame_id,
                "table": None if self.table is None else self.table.to_dict(),
                "targets": {k: v.to_dict() for k, v in sorted(self.targets.items())},
                "scene_graph": self.scene_graph.model_dump(mode="json", by_alias=True),
                "errors": [e.model_dump(mode="json") for e in self.errors],
                "latency_ms": round(self.latency_ms, 2), "timings_ms": {k: round(v, 2) for k, v in self.timings_ms.items()}}

    def grounded_targets(self, frame_pose_world: Pose, top: bool = False) -> list:
        """``GroundedTarget`` per object (sorted by id), in ``robot_base`` of ``frame_pose_world``.

        Example:
            >>> TabletopResult("gt", "t", None, {}, SceneGraph(stamp_s=0.0)).grounded_targets(Pose())
            []
        """
        return [self.targets[k].grounded_target(frame_pose_world, top) for k in sorted(self.targets)]


def _scene_graph(targets: dict[str, GraspTarget], cfg: PerceptionConfig, frame: PerceptionFrame) -> SceneGraph:
    R_bw = frame.robot.robot_base_w().inverse().matrix()[:3, :3]
    ests = []
    for t in targets.values():
        meta = cfg.meta_for(t.object_id, t.class_name)
        yaw = t.yaw_rad or 0.0
        ext = (object_aabb(meta.extents, [-np.cos(yaw), -np.sin(yaw), 0.0], R_bw) if meta is not None
               else np.zeros(3))
        ests.append(TargetEstimate(t.object_id, t.class_name, t.center_w, None, t.color_name, extents=ext,
                                   n_points=t.n_points, sources=t.sources, truncated=t.truncated))
    g = build_scene_graph(ests, frame.robot.pelvis_w, frame.obs.stamp_s)
    # P1 tabletop ``reachable``: the 037 flag of the side-grasp point (None when the check is off or unavailable)
    objs = [o.model_copy(update={"reachable": targets[o.object_id].reachable}) if o.object_id in targets else o
            for o in g.objects]  # fmt: skip
    return g.model_copy(update={"objects": objs})


def localize_tabletop(frame: PerceptionFrame, cfg: PerceptionConfig, backend=None) -> TabletopResult:
    """Table plane + grasp targets for one frame (module doc). ``backend`` = name (default ``cfg.backend``) or an instance.

    Per-object failures (too few points, learned misses) and a missing table are typed entries in ``errors``; the
    068 extrinsics guard and masks cut by the image border add warnings.

    Raises:
        AHError: ``INVALID_REQUEST`` for a backend that is neither ``gt`` nor a sensing backend; ``PERCEPTION_FAILED`` if
            the backend cannot run (e.g. no RGB for learned masks).

    Example:
        >>> cfg = load_perception_config(["camera.width=320", "camera.height=240", "camera.fx=307.5", "camera.fy=307.5",
        ...                               "camera.cx=160", "camera.cy=120", "tabletop.reachability=false"])
        >>> r = localize_tabletop(synthetic_tabletop_frame(3, cfg), cfg, "gt")
        >>> r.backend, r.table.height_m, r.scene_graph.ids()
        ('gt', 0.86, ['ball_green', 'box_blue', 'mug_red'])
    """
    from agentic_humanoids.perception.backends import make_backend
    from agentic_humanoids.perception.backends.base import guard_warnings, visibility_warnings
    from agentic_humanoids.perception.backends.sensing import SensingBackend

    t0 = time.perf_counter()
    tc = cfg.tabletop
    stance = reach_stance(frame, tc)
    name = backend if isinstance(backend, str) else (getattr(backend, "name", None) or cfg.backend)
    errors: list[ErrorInfo] = []
    timings: dict[str, float] = {}
    masks: dict[str, np.ndarray] = {}
    depth = None
    if name == "gt":
        table_z, targets = gt_grasp_targets(frame, cfg)
        tab = next(o for o in frame.extra["sim_gt"]["objects"] if o["object_id"] == tc.table_id) \
            if any(o["object_id"] == tc.table_id for o in frame.extra["sim_gt"]["objects"]) else None
        cxy = tab["pos_w"][:2] if tab else [0.0, 0.0]
        table = TablePlane(np.array([cxy[0], cxy[1], table_z]), np.array([0.0, 0.0, 1.0]), 0, 0.0)
    else:
        b = make_backend(cfg, name) if isinstance(backend, str) or backend is None else backend
        if not isinstance(b, SensingBackend) and callable(getattr(b, "tabletop_backend", None)):
            b = b.tabletop_backend()  # e.g. hsv_ransac: HSV masks + RANSAC support plane, then the class rules below
        if not isinstance(b, SensingBackend):
            raise AHError(invalid_request(f"backend {name!r} cannot localize tabletop objects", stage="perception"))
        errors.extend(guard_warnings(frame, cfg))
        depth = b.depth_image(frame, timings)
        o = frame.obs
        if b.mask_source == "oracle":
            cands = [c for c in b.candidates(frame, None, errors, timings) if c.class_name in tc.graspable_classes]
            ti = frame.label_index(tc.table_id)
            table_mask = (o.instance_ids == ti) if ti is not None else np.zeros(o.depth.shape, bool)
        else:
            cands = [c for cls in tc.graspable_classes for c in b.candidates(frame, cls, errors, timings)]
            tcand = b.candidates(frame, tc.table_class, errors, timings)
            table_mask = tcand[0].mask.copy() if tcand else np.zeros(o.depth.shape, bool)
        for c in cands:
            table_mask &= ~c.mask
        table = None
        try:
            table = fit_table_plane(mask_points_w(table_mask, depth, o.K, o.T_world_cam), tc, cfg.localize.plane_tol_m,
                                    cfg.localize.plane_iters)
        except AHError as exc:
            errors.append(exc.info)
        targets = {}
        for c in cands:
            meta = cfg.meta_for(c.object_id, c.class_name)
            pts = mask_points_w(c.mask, depth, o.K, o.T_world_cam)
            if meta is not None:  # drop mask leakage (table / floor / far background) far from the object's median point
                pts = near_median(pts, tc.leak_radius_frac * float(np.linalg.norm(meta.extents)))
            m = c.mask
            trunc = bool(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any())
            try:
                t = estimate_grasp_target(
                    pts, c.object_id, c.class_name, meta, table, tc, stance, view_xy=o.T_world_cam.pos[:2],
                    color_name=c.color_name,
                    sources={"mask": c.mask_kind, "depth": b.depth_source}, truncated=trunc)
            except AHError as exc:
                errors.append(exc.info)
                continue
            why = size_check(t, pts, meta, tc)
            if why is not None:  # e.g. a robot hand in a colour / open-vocabulary mask
                errors.append(perception_failed(f"{c.object_id}: implausible {c.class_name} ({why}); dropped", stage="perception",
                                                detail={"object_id": c.object_id, "kind": "implausible_size", "reason": why}))  # fmt: skip
                continue
            targets[c.object_id] = t
            masks[c.object_id] = c.mask
        if table is None and targets:
            errors.append(perception_failed("table plane not found: table height from each object's lowest points",
                                            stage="perception", detail={"kind": "no_table", "severity": "warning"}))
        errors.extend(visibility_warnings(
            [TargetEstimate(t.object_id, t.class_name, t.center_w, None, truncated=t.truncated)
             for t in targets.values()], 0.0))
    graph = _scene_graph(targets, cfg, frame)
    return TabletopResult(backend=name, frame_id=frame.frame_id, table=table, targets=targets, scene_graph=graph,
                          errors=errors, latency_ms=1000.0 * (time.perf_counter() - t0), timings_ms=timings, masks=masks,
                          depth=None if depth is None else np.asarray(depth, np.float32))


# ----------------------------------------------------------------------------- evaluation vs the GT rule
def _angle_deg(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    c = float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def _approach_err(e: GraspTarget, g: GraspTarget) -> float:
    """Approach-direction error (deg). Box: angle to the nearest TRUE face normal of the GT box (a box whose faces are
    about 45 deg off the robot bearing may be approached through either face; the face choice is reported separately
    as ``approach_face_flip``). Other shapes: angle to the GT rule's direction."""
    if g.shape == "box" and g.yaw_rad is not None:
        y = g.yaw_rad
        normals = [np.array([np.cos(y + k * np.pi / 2), np.sin(y + k * np.pi / 2), 0.0]) for k in range(4)]
        return min(_angle_deg(e.approach_dir_w, n) for n in normals)
    return _angle_deg(e.approach_dir_w, g.approach_dir_w)


def tabletop_errors(result: TabletopResult, frame: PerceptionFrame, cfg: PerceptionConfig) -> list[dict]:
    """One row per GT graspable object: detection (matched by class, nearest centre), errors vs the GT rule (mm / deg)
    of centre, side-grasp point, top-grasp point, height, table height under the object, approach direction (box: to
    the nearest true face normal; ``approach_face_flip`` = the estimate picked another face than the GT rule), and the
    037 verdicts (estimate vs GT rule).

    Example:
        >>> cfg = load_perception_config(["camera.width=320", "camera.height=240", "camera.fx=307.5", "camera.fy=307.5",
        ...                               "camera.cx=160", "camera.cy=120", "tabletop.reachability=false"])
        >>> f = synthetic_tabletop_frame(3, cfg)
        >>> rows = tabletop_errors(localize_tabletop(f, cfg, "gt"), f, cfg)
        >>> [(r["object_id"], r["detected"], r["grasp_err_mm"]) for r in rows]
        [('mug_red', True, 0.0), ('box_blue', True, 0.0), ('ball_green', True, 0.0)]
    """
    gt_z, gts = gt_grasp_targets(frame, cfg)
    rows = []
    for gid, g in gts.items():
        row: dict = {"frame_id": frame.frame_id, "backend": result.backend, "object_id": gid,
                     "class_name": g.class_name, "detected": False, "reach_gt": g.reachable,
                     "latency_ms": round(result.latency_ms, 2)}
        if result.table is not None:
            row["table_err_mm"] = round(1000.0 * (result.table.z_at(g.center_w[:2]) - gt_z), 3)
        cands = [t for t in result.targets.values() if t.class_name == g.class_name]
        if cands:
            e = min(cands, key=lambda t: float(np.linalg.norm(t.center_w - g.center_w)))
            mm = lambda a, b: round(1000.0 * float(np.linalg.norm(np.asarray(a) - np.asarray(b))), 3)  # noqa: E731
            row.update(detected=True, estimate_id=e.object_id, center_err_mm=mm(e.center_w, g.center_w),
                       grasp_err_mm=mm(e.grasp_point_w, g.grasp_point_w),
                       top_grasp_err_mm=mm(e.top_grasp_point_w, g.top_grasp_point_w),
                       height_err_mm=round(1000.0 * (e.height_m - g.height_m), 3),
                       object_table_err_mm=round(1000.0 * (e.table_z - g.table_z), 3),
                       approach_err_deg=round(_approach_err(e, g), 3),
                       approach_face_flip=bool(_angle_deg(e.approach_dir_w, g.approach_dir_w) > 45.0),
                       grasp_err_xyz_mm=[round(1000.0 * float(v), 2) for v in e.grasp_point_w - g.grasp_point_w],
                       reach_est=e.reachable, reach_agree=(e.reachable == g.reachable) if g.reachable is not None
                       else None, n_points=e.n_points, truncated=e.truncated)
        rows.append(row)
    return rows


def _stats(v: list[float]) -> dict:
    if not v:
        return {"n": 0}
    a = np.asarray(v, float)
    return {"n": int(len(a)), "median": round(float(np.median(a)), 2), "p95": round(float(np.percentile(a, 95)), 2),
            "max": round(float(a.max()), 2), "mean": round(float(a.mean()), 2)}


def aggregate_tabletop(rows: list[dict]) -> dict:
    """Detection rate, median / p95 / max of every error (absolute values), 037 agreement, per-class grasp error.

    Example:
        >>> a = aggregate_tabletop([{"class_name": "box", "detected": True, "grasp_err_mm": 2.0, "center_err_mm": 1.0,
        ...     "top_grasp_err_mm": 1.0, "height_err_mm": -1.0, "approach_err_deg": 0.5, "table_err_mm": 0.2,
        ...     "reach_agree": True, "frame_id": "t0"}, {"class_name": "mug", "detected": False, "frame_id": "t0"}])
        >>> a["detection_rate"], a["grasp_err_mm"]["p95"], a["per_class"]["box"]["grasp_err_mm"]["median"]
        (0.5, 2.0, 2.0)
    """
    det = [r for r in rows if r.get("detected")]
    tables: dict[str, float] = {}
    for r in rows:
        if "table_err_mm" in r:
            tables.setdefault(r["frame_id"], abs(r["table_err_mm"]))
    agree = [r["reach_agree"] for r in det if r.get("reach_agree") is not None]
    out = {"n_objects": len(rows), "detection_rate": round(len(det) / len(rows), 4) if rows else 0.0,
           "table_frames": len(tables)}
    for k in ("center_err_mm", "grasp_err_mm", "top_grasp_err_mm", "height_err_mm", "approach_err_deg",
              "object_table_err_mm"):
        out[k] = _stats([abs(r[k]) for r in det if k in r])
    out["table_err_mm"] = _stats(list(tables.values()))
    out["approach_face_flips"] = sum(1 for r in det if r.get("approach_face_flip"))
    out["reach_agreement"] = round(sum(agree) / len(agree), 4) if agree else None
    out["reach_gt_true"] = sum(1 for r in rows if r.get("reach_gt"))
    out["per_class"] = {c: {"detection_rate": round(np.mean([r.get("detected", False) for r in rows
                                                              if r["class_name"] == c]), 4),
                            "grasp_err_mm": _stats([r["grasp_err_mm"] for r in det if r["class_name"] == c]),
                            "center_err_mm": _stats([r["center_err_mm"] for r in det if r["class_name"] == c])}
                        for c in sorted({r["class_name"] for r in rows})}
    return out


# ----------------------------------------------------------------------------- synthetic frames (tests / doctests)
def synthetic_tabletop_frame(seed: int, cfg: PerceptionConfig, render: bool = True,
                             pelvis_w: Pose | None = None) -> PerceptionFrame:
    """Exact synthetic RGB-D frame of the sim's tabletop layout ``seed`` seen from ``tabletop.spawn_xy_yaw``
    (pelvis 0.76 m, standing joints = zeros), with ``extra["sim_gt"]`` and the GT objects like a real capture.
    ``render=False`` skips ray casting (empty images; enough for GT-only use).

    Example:
        >>> f = synthetic_tabletop_frame(0, load_perception_config(), render=False)
        >>> f.frame_id, [g.object_id for g in f.gt_objects], f.extra["sim_gt"]["scene"]
        ('syn_t000', ['mug_red', 'box_blue', 'ball_green'], 'tabletop')
    """
    from agentic_humanoids.perception.synthetic import prims_from_scene, synthetic_frame
    from agentic_humanoids.sim.ground_truth import compute_ground_truth
    from agentic_humanoids.sim.scenes import build_scene

    tc = cfg.tabletop
    spec = build_scene(tc.scene, seed=seed)
    sx, sy, syaw = tc.spawn_xy_yaw
    pelvis = pelvis_w or Pose([sx, sy, 0.76], quat_from_yaw(syaw))
    gt = compute_ground_truth(spec, {o.object_id: o.pose() for o in spec.objects}, pelvis)
    sim_gt = gt.model_dump(mode="json")
    prims = prims_from_scene(spec) if render else []
    f = synthetic_frame(prims, pelvis, np.zeros(29), cfg, gt_objects_from_sim_gt(sim_gt, cfg), f"syn_t{seed:03d}",
                        {"sim_gt": sim_gt, "cell": {"set": "tabletop", "seed": seed}})
    return f


def load_perception_config(overrides: list[str] | None = None) -> PerceptionConfig:
    """Re-export of ``perception.config.load_perception_config`` (doctest convenience).

    Example:
        >>> load_perception_config().tabletop.n_seeds
        20
    """
    from agentic_humanoids.perception.config import load_perception_config as _load

    return _load(overrides)


_ = make_robot_base  # frame helper re-exported for callers of this module
