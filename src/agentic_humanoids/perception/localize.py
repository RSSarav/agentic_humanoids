"""Mask + depth -> 3D target point and surface normal (issue 070). Pure numpy (any env).

Steps: keep finite positive depths, reject depth outliers by MAD, back-project pixel centres, fit the dominant plane
(SVD, re-fit on inliers) on the **eroded** mask (drops edge pixels that may mix cap and wall), orient the normal toward
the camera, then take the centroid of the plane inliers of the **full** mask (for a button: the centre of the cap face).
Using the eroded mask for the centroid too biases it toward the optical axis (erosion trims only the far edge of an
off-axis face because the near edge borders the visible cap side wall): 1.6 -> 0.3 mm median on the RTX spike.
Results are expressed in world via ``T_world_cam``; ``scene_graph.py`` re-expresses them in ``robot_base``.

``extents`` is the axis-aligned bounding box of the face inliers in ``robot_base`` (pass ``T_base_world``; world axes
otherwise), between the ``extent_pct`` and ``100 - extent_pct`` percentiles. One view sees only the front face, so along
the viewing direction it is the visible thickness (about 0), not the object depth that ``gt`` reports
(``object_aabb``). ``visible_fraction`` = face inlier pixels / expected pixel area of the object's full front face
(scene metadata size at the estimated pose); ``truncated`` = the mask touches the image border.

Example:
    >>> import numpy as np
    >>> from agentic_humanoids.perception.types import PerceptionFrame
    >>> from agentic_humanoids.perception.config import LocalizeConfig
    >>> f = PerceptionFrame.synthetic_example()
    >>> est = estimate_from_mask(f.obs.instance_ids == 1, f.obs.depth, f.obs.K, f.obs.T_world_cam, LocalizeConfig(min_pixels=10))
    >>> np.round(est.position_w, 3).tolist(), np.round(est.normal_w, 3).tolist()
    ([0.99, 0.0, 1.0], [-1.0, 0.0, 0.0])
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from agentic_humanoids.common.errors import AHError, perception_failed
from agentic_humanoids.frames import Pose
from agentic_humanoids.perception.camera import CameraModel
from agentic_humanoids.perception.config import LocalizeConfig

MAD_TO_SIGMA = 1.4826


@dataclass
class TargetEstimate:
    """One localized object (world frame unless stated).

    Example:
        >>> TargetEstimate("button_1", "button", np.zeros(3), np.array([-1.0, 0, 0])).n_points
        0
    """

    object_id: str
    class_name: str
    position_w: np.ndarray
    normal_w: np.ndarray | None
    color_name: str | None = None
    extents: np.ndarray = field(default_factory=lambda: np.zeros(3))
    n_points: int = 0
    n_inliers: int = 0
    depth_std_m: float = 0.0
    plane_rms_m: float = 0.0
    confidence: float = 1.0
    mask_px: int = 0
    bbox: list[float] | None = None
    sources: dict[str, str] = field(default_factory=dict)
    visible_fraction: float = 1.0
    truncated: bool = False

    def to_dict(self) -> dict:
        """JSON-friendly dict (lists, rounded to 0.1 mm / 1e-4).

        Example:
            >>> TargetEstimate("b", "button", np.array([1.0, 0, 1]), None).to_dict()["position_w"]
            [1.0, 0.0, 1.0]
        """
        r = lambda a: None if a is None else [round(float(v), 4) for v in np.asarray(a).reshape(-1)]  # noqa: E731
        return {"object_id": self.object_id, "class_name": self.class_name, "color_name": self.color_name,
                "position_w": r(self.position_w), "normal_w": r(self.normal_w), "extents": r(self.extents),
                "n_points": self.n_points, "n_inliers": self.n_inliers, "depth_std_m": round(self.depth_std_m, 5),
                "plane_rms_m": round(self.plane_rms_m, 5), "confidence": round(float(self.confidence), 4),
                "mask_px": self.mask_px, "bbox": self.bbox, "sources": self.sources,
                "visible_fraction": round(float(self.visible_fraction), 4), "truncated": bool(self.truncated)}


def object_axes_w(normal_w) -> np.ndarray:
    """3x3 rotation whose columns are the object frame in world: x = ``-normal`` (into the object), z = world up
    made orthogonal to x (world x if the normal is vertical), y = z cross x.

    Example:
        >>> (object_axes_w([-1.0, 0.0, 0.0]).round(6) + 0.0).tolist()   # wall facing a robot looking along +x
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    """
    x = -np.asarray(normal_w, float)
    x = x / np.linalg.norm(x)
    up = np.array([0.0, 0.0, 1.0]) if abs(x[2]) < 0.99 else np.array([1.0, 0.0, 0.0])
    z = up - np.dot(up, x) * x
    z /= np.linalg.norm(z)
    return np.stack([x, np.cross(z, x), z], axis=1)


def object_aabb(extents_obj, normal_w, R_frame_world: np.ndarray | None = None) -> np.ndarray:
    """Axis-aligned size, in a target frame, of an object-frame box (``extents_obj``) oriented by ``normal_w``.

    Example:
        >>> from agentic_humanoids.frames import quat_from_yaw, quat_to_mat
        >>> object_aabb([0.015, 0.08, 0.08], [-1.0, 0.0, 0.0]).round(4).tolist()
        [0.015, 0.08, 0.08]
        >>> n = [-np.cos(np.radians(20)), -np.sin(np.radians(20)), 0.0]          # wall yawed 20 deg
        >>> object_aabb([0.015, 0.08, 0.08], n).round(4).tolist()
        [0.0415, 0.0803, 0.08]
    """
    R = object_axes_w(normal_w)
    if R_frame_world is not None:
        R = np.asarray(R_frame_world, float) @ R
    return np.abs(R) @ np.asarray(extents_obj, float)


def expected_face_pixels(face_area_m2: float, p_cam, n_cam, fx: float, fy: float) -> float:
    """Pixel area of a planar face of area ``A`` at camera point ``p`` with unit normal ``n``: ``A fx fy |n.p| / z^3``.

    Example:
        >>> round(expected_face_pixels(0.01, [0.0, 0.0, 1.0], [0.0, 0.0, -1.0], 615.0, 615.0), 1)   # 10 x 10 cm at 1 m
        3782.2
    """
    p = np.asarray(p_cam, float)
    return float(face_area_m2 * fx * fy * abs(float(np.dot(n_cam, p))) / max(p[2], 1e-6) ** 3)


def erode(mask: np.ndarray, px: int) -> np.ndarray:
    """Binary erosion with a (2px+1)^2 square (numpy only).

    Example:
        >>> m = np.zeros((5, 5), bool); m[1:4, 1:4] = True
        >>> int(erode(m, 1).sum())
        1
    """
    m = np.asarray(mask, bool)
    if px <= 0:
        return m.copy()
    out = m.copy()
    h, w = m.shape
    pad = np.pad(m, px, constant_values=False)
    for dy in range(-px, px + 1):
        for dx in range(-px, px + 1):
            out &= pad[px + dy: px + dy + h, px + dx: px + dx + w]
    return out


def robust_inliers(x: np.ndarray, k: float) -> np.ndarray:
    """Boolean inliers ``|x - median| <= k * 1.4826 * MAD`` (all True if MAD is 0).

    Example:
        >>> robust_inliers(np.array([1.0, 1.01, 0.99, 1.0, 5.0]), 3.5).tolist()
        [True, True, True, True, False]
    """
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    if mad <= 0:
        return np.abs(x - med) <= 1e-9 + 1e-6 * abs(med)
    return np.abs(x - med) <= k * MAD_TO_SIGMA * mad


def fit_plane(points: np.ndarray, tol_m: float, iters: int = 3, k: float = 3.0
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Least-squares plane with iterative inlier re-fit. Returns (centroid, unit normal, inlier mask, threshold m).

    Example:
        >>> rng = np.random.default_rng(0)
        >>> P = np.c_[rng.uniform(-1, 1, (200, 2)), np.zeros(200)]; P[:5, 2] = 0.5   # 5 outliers
        >>> c, n, inl, thr = fit_plane(P, 0.004)
        >>> np.round(np.abs(n), 6).tolist(), int(inl.sum())
        ([0.0, 0.0, 1.0], 195)
    """
    inl = np.ones(len(points), bool)
    c, n, thr = points.mean(axis=0), np.array([0.0, 0.0, 1.0]), float(tol_m)
    for _ in range(max(1, iters)):
        if inl.sum() < 3:
            break
        c = points[inl].mean(axis=0)
        _, _, vt = np.linalg.svd(points[inl] - c, full_matrices=False)
        n = vt[-1]
        res = np.abs((points - c) @ n)
        mad = np.median(np.abs(res[inl] - np.median(res[inl])))
        thr = max(tol_m, k * MAD_TO_SIGMA * mad)
        new = res <= thr
        if new.sum() < 3 or np.array_equal(new, inl):
            inl = new if new.sum() >= 3 else inl
            break
        inl = new
    c = points[inl].mean(axis=0)
    return c, n / np.linalg.norm(n), inl, float(thr)


def estimate_from_mask(mask, depth, K, T_world_cam: Pose, cfg: LocalizeConfig, object_id: str = "obj_1",
                       class_name: str = "object", T_base_world: Pose | None = None,
                       face_area_m2: float | None = None) -> TargetEstimate:
    """Robust 3D estimate of the visible surface under ``mask`` (see module doc).

    Args:
        T_base_world: frame for ``extents`` (robot_base from the simulator pelvis); world axes if None.
        face_area_m2: metadata front-face area for ``visible_fraction`` (left at 1.0 if None).

    Raises:
        AHError: ``PERCEPTION_FAILED`` if fewer than ``cfg.min_pixels`` valid pixels remain.

    Example:
        >>> from agentic_humanoids.perception.types import PerceptionFrame
        >>> f = PerceptionFrame.synthetic_example()
        >>> try:
        ...     estimate_from_mask(np.zeros_like(f.obs.depth, bool), f.obs.depth, f.obs.K, f.obs.T_world_cam, LocalizeConfig())
        ... except AHError as e:
        ...     e.code.value
        'PERCEPTION_FAILED'
    """
    depth = np.asarray(depth, np.float64)
    m0 = np.asarray(mask, bool) & np.isfinite(depth) & (depth > 0)
    if m0.sum() < cfg.min_pixels:
        raise AHError(perception_failed(f"{object_id}: {int(m0.sum())} valid pixels < {cfg.min_pixels}",
                                        stage="perception", detail={"object_id": object_id, "valid_px": int(m0.sum())}))
    H, W = depth.shape
    cam = CameraModel.from_K(K, W, H)
    rows, cols = np.nonzero(m0)
    d = depth[rows, cols]
    keep = robust_inliers(d, cfg.mad_k)
    rows, cols, d = rows[keep], cols[keep], d[keep]
    pts = cam.backproject_pixels(rows, cols, d)
    core = erode(m0, cfg.erode_px)[rows, cols]          # plane fit on interior pixels only
    if core.sum() < max(3, cfg.min_pixels // 2):
        core = np.ones(len(pts), bool)
    c, n, _, thr = fit_plane(pts[core], cfg.plane_tol_m, cfg.plane_iters)
    inl = np.abs((pts - c) @ n) <= thr                   # face points of the FULL mask (unbiased centroid)
    if inl.sum() < 3:
        raise AHError(perception_failed(f"{object_id}: no plane inliers", stage="perception",
                                        detail={"object_id": object_id}))
    c = pts[inl].mean(axis=0)
    if np.dot(n, c) > 0:  # orient toward the camera (camera at the origin of its own frame)
        n = -n
    rms = float(np.sqrt(np.mean(((pts[inl] - c) @ n) ** 2)))
    pts_f = T_world_cam.apply(pts[inl])
    if T_base_world is not None:
        pts_f = T_base_world.apply(pts_f)
    q = cfg.extent_pct
    ext = np.percentile(pts_f, 100.0 - q, axis=0) - np.percentile(pts_f, q, axis=0)
    vis = 1.0
    if face_area_m2:
        exp_px = expected_face_pixels(face_area_m2, c, n, cam.fx, cam.fy)
        vis = float(np.clip(inl.sum() / max(exp_px, 1.0), 0.0, 1.0))
    m = np.asarray(mask, bool)
    truncated = bool(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any())
    return TargetEstimate(object_id=object_id, class_name=class_name, position_w=T_world_cam.apply(c),
                          normal_w=T_world_cam.rotate(n), extents=ext, n_points=int(len(d)), n_inliers=int(inl.sum()),
                          depth_std_m=float(np.std(d[inl])), plane_rms_m=rms, mask_px=int(m.sum()),
                          visible_fraction=vis, truncated=truncated)
