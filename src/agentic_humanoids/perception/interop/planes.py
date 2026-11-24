"""``TablePlaneEstimator``: their ``PlaneEstimator`` Protocol on our table fit, with a RANSAC fallback. Pure numpy.

Adapted from humanoid_skill_execution@c14f5de (``perception/skills/plane_fitting.py:
RansacPlaneEstimator``). With a mask (method ``auto`` or ``table``) it is our ``localize_tabletop.fit_table_plane``
(dominant height mode + iterative MAD refit: -0.03 mm on exact synthetic depth); without a mask (or method ``ransac``)
it is ``plane_ransac.ransac_plane`` with the tilt gate **and** a height band (``interop.yaml: ransac.z_band_m``, heights
above the ground, shifted into the pelvis frame for ``base="pelvis"``) -- their estimator has no band and returns the
floor when the floor has more pixels than the table. The base frame must be gravity-aligned up to the pelvis tilt
(pelvis / robot_base / world all are, in our sim).

:func:`ransac_surface_mask` turns the RANSAC plane into a pixel mask (the ``GrounderBackend`` table fallback).

Example (synthetic tabletop layout 3, exact depth, no mask -> the table, not the floor):
    >>> from agentic_humanoids.perception.localize_tabletop import load_perception_config, synthetic_tabletop_frame
    >>> from agentic_humanoids.perception.interop.convert import to_rgbd_frame
    >>> cfg = load_perception_config(["camera.width=320", "camera.height=240", "camera.fx=307.5", "camera.fy=307.5",
    ...                               "camera.cx=160", "camera.cy=120"])
    >>> f = to_rgbd_frame(synthetic_tabletop_frame(3, cfg), "robot_base")
    >>> p = TablePlaneEstimator(base="robot_base").estimate(f)
    >>> round(p.height_at(0.8, 0.0), 3), (np.round(p.normal, 3) + 0.0).tolist()
    (0.86, [0.0, 0.0, 1.0])
"""

from __future__ import annotations

import numpy as np

from agentic_humanoids.common.errors import AHError
from agentic_humanoids.perception.config import TabletopConfig
from agentic_humanoids.perception.interop.config import RansacCfg
from agentic_humanoids.perception.interop.convert import ransac_to_estimate, table_plane_to_estimate
from agentic_humanoids.perception.interop.hse_schema import PlaneEstimate
from agentic_humanoids.perception.localize_tabletop import fit_table_plane, mask_points_w
from agentic_humanoids.perception.plane_ransac import RansacPlane, ransac_plane


def ransac_from_cfg(points, rc: RansacCfg, base: str = "world", band: bool = True, axis=(0.0, 0.0, 1.0)) -> RansacPlane:
    """``ransac_plane`` with the ``interop.yaml: ransac`` settings (band shifted into ``base``; ``band=False`` drops it).

    Example:
        >>> rng = np.random.default_rng(0)
        >>> P = np.r_[np.c_[rng.uniform(0, 1, (900, 2)), np.full(900, 0.8)], np.c_[rng.uniform(-2, 2, (3000, 2)), np.zeros(3000)]]
        >>> round(ransac_from_cfg(P, RansacCfg()).offset, 4), round(ransac_from_cfg(P, RansacCfg(), band=False).offset, 4) + 0.0
        (-0.8, 0.0)
    """
    return ransac_plane(points, rc.threshold_m, rc.iterations, axis, rc.max_tilt_deg, "parallel",
                        rc.band_in(base) if band else None, rc.max_points, rc.min_inliers, rc.seed, rc.refine_tol_m)


def ransac_surface_mask(depth, K, T_world_cam, rc: RansacCfg, exclude=None) -> tuple[np.ndarray, RansacPlane | None]:
    """(H, W) mask of the pixels on the RANSAC support plane (world frame, ground z = 0, height band of ``rc``), and the
    plane (None + empty mask when RANSAC fails). ``exclude`` = pixels never used (e.g. detected objects).

    Example:
        >>> from agentic_humanoids.perception.localize_tabletop import load_perception_config, synthetic_tabletop_frame
        >>> cfg = load_perception_config(["camera.width=320", "camera.height=240", "camera.fx=307.5", "camera.fy=307.5",
        ...                               "camera.cx=160", "camera.cy=120"])
        >>> f = synthetic_tabletop_frame(3, cfg)
        >>> m, plane = ransac_surface_mask(f.obs.depth, f.obs.K, f.obs.T_world_cam, RansacCfg())
        >>> ti = f.label_index("table")
        >>> round(float((f.obs.instance_ids[m] == ti).mean()), 3), round(plane.height_at(0.8, 0.0), 3)   # 17 object-rim px
        (0.998, 0.86)
    """
    d = np.asarray(depth, np.float64)
    valid = np.isfinite(d) & (d > 0)
    if exclude is not None:
        valid &= ~np.asarray(exclude, bool)
    pts = mask_points_w(valid, d, K, T_world_cam)
    out = np.zeros(d.shape, bool)
    try:
        plane = ransac_from_cfg(pts, rc, "world")
    except ValueError:
        return out, None
    rows, cols = np.nonzero(valid)
    out[rows[plane.inliers], cols[plane.inliers]] = True
    return out, plane


class TablePlaneEstimator:
    """Their ``PlaneEstimator`` (module doc). ``method``: ``auto`` (table fit with a mask, RANSAC without), ``table``
    (always the table fit; without a mask on all valid points) or ``ransac``. ``last_method`` records which ran.

    Example:
        >>> from agentic_humanoids.perception.interop.hse_schema import CameraIntrinsics, RGBDFrame
        >>> k = CameraIntrinsics(50.0, 50.0, 15.5, 11.5, 32, 24)
        >>> T = np.eye(4); T[:3, :3] = [[1, 0, 0], [0, -1, 0], [0, 0, -1]]; T[2, 3] = 1.5   # looking straight down
        >>> f = RGBDFrame(np.zeros((24, 32, 3), np.uint8), np.full((24, 32), 0.64, np.float32), k, T, 0.0)
        >>> e = TablePlaneEstimator(TabletopConfig(min_points=10), RansacCfg(min_inliers=10), base="robot_base")
        >>> p = e.estimate(f, np.ones((24, 32), bool))
        >>> e.last_method, round(p.height_at(0.0, 0.0), 4), p.num_inliers
        ('table', 0.86, 768)
    """

    def __init__(self, tabletop: TabletopConfig | None = None, ransac: RansacCfg | None = None, base: str = "pelvis",
                 method: str = "auto", plane_tol_m: float = 0.002, plane_iters: int = 3) -> None:
        if method not in ("auto", "table", "ransac"):
            raise ValueError(f"method must be auto | table | ransac, got {method!r}")
        self.tabletop, self.ransac = tabletop or TabletopConfig(), ransac or RansacCfg()
        self.base, self.method = base, method
        self.plane_tol_m, self.plane_iters = plane_tol_m, plane_iters
        self.last_method: str | None = None

    def estimate(self, frame, mask: np.ndarray | None = None) -> PlaneEstimate | None:
        """Plane in the frame's base frame, or None if no plane is supported.

        Example:
            >>> from agentic_humanoids.perception.interop.hse_schema import CameraIntrinsics, RGBDFrame
            >>> k = CameraIntrinsics(50.0, 50.0, 15.5, 11.5, 32, 24)
            >>> f = RGBDFrame(np.zeros((24, 32, 3), np.uint8), np.full((24, 32), np.nan), k, np.eye(4), 0.0)
            >>> TablePlaneEstimator().estimate(f) is None
            True
        """
        pts = frame.points_base(mask)
        use_table = self.method == "table" or (self.method == "auto" and mask is not None)
        if use_table:
            self.last_method = "table"
            try:
                tp = fit_table_plane(pts, self.tabletop, self.plane_tol_m, self.plane_iters)
            except AHError:
                return None
            return table_plane_to_estimate(tp, len(pts), float(frame.stamp))
        self.last_method = "ransac"
        try:
            r = ransac_from_cfg(pts, self.ransac, self.base)
        except ValueError:
            return None
        return ransac_to_estimate(r, float(frame.stamp))
