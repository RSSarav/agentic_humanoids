"""``hsv_ransac``: the adapted external perception API pipeline as an opt-in perception backend. Pure numpy.

Adapted from humanoid_skill_execution@c14f5de (``perception/api/interfaces.py``: FrameSource, Grounder, Lifter,
TargetLocator; ``perception/skills/plane_fitting.py``: RANSAC plane). One frame runs through their Protocols, built
from our components:

    SimFrameSource -> HsvGrounder (colour mask) -> RansacPlaneLifter (mask pixels + depth -> 3D points -> RANSAC plane
    -> centroid of the plane inliers) -> T_base_cam -> ComposedTargetLocator -> TargetResult -> TargetEstimate -> SceneGraph

The result has the same contract as every other backend (``observe`` / ``observe_detailed``: SceneGraph in
``robot_base``, world-frame targets, typed errors). It is opt-in (``backends.base.OPTIONAL_BACKENDS``): selected by
``backend=hsv_ransac`` or ``make_backend(cfg, "hsv_ransac")``, never listed by ``available_backends()``, so sweeps and
defaults are unchanged. Settings: ``configs/perception/hsv_ransac.yaml`` (RANSAC, depth MAD, locator) and
``configs/perception/interop.yaml`` (``hsv`` thresholds, ``grounder`` mask fallbacks). ``last_steps`` keeps every
intermediate of the last frame (mask, box, 3D points, RANSAC inliers, plane, target) for ``perception.steps``.

Example (synthetic button frame, exact depth):
    >>> from agentic_humanoids.perception.config import load_perception_config
    >>> from agentic_humanoids.perception.types import PerceptionFrame
    >>> b = make_hsv_ransac_backend(load_perception_config(["localize.min_pixels=10"]))
    >>> r = b.observe_detailed(PerceptionFrame.synthetic_example(), "button")
    >>> o = r.objects["button_1"]
    >>> r.backend, r.scene_graph.ids(), [v + 0.0 for v in o["position_w"]], [v + 0.0 for v in o["normal_w"]]
    ('hsv_ransac', ['button_1'], [0.99, 0.0, 1.0], [-1.0, 0.0, 0.0])
    >>> o["sources"], b.describe()
    ({'mask': 'hsv:mask', 'depth': 'sensor', 'plane': 'ransac'}, 'hsv_ransac (HSV colour mask + simulator depth + RANSAC plane)')
"""

from __future__ import annotations

import time
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from agentic_humanoids.common.config import ConfigModel, load_config
from agentic_humanoids.common.errors import ErrorInfo, perception_failed
from agentic_humanoids.perception.backends.base import BackendBase
from agentic_humanoids.perception.color import color_name, dominant_color_name
from agentic_humanoids.perception.config import PerceptionConfig
from agentic_humanoids.perception.instances import instance_id, is_multi_instance
from agentic_humanoids.perception.interop.config import InteropConfig, load_interop_config
from agentic_humanoids.perception.interop.convert import detection2d_to_mask, uv_api_to_ours
from agentic_humanoids.perception.interop.hse_schema import LiftedPoint, TargetStatus
from agentic_humanoids.perception.localize import TargetEstimate, expected_face_pixels, robust_inliers
from agentic_humanoids.perception.plane_ransac import ransac_plane
from agentic_humanoids.perception.types import PerceptionFrame


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FaceRansacCfg(_Strict):
    """RANSAC settings of the lifter (``configs/perception/hsv_ransac.yaml: ransac``); ``axis_mode`` gates the plane
    normal against gravity (``perpendicular``: a face on a wall, ``parallel``: a table-like face, ``none``: no gate).

    Example:
        >>> FaceRansacCfg().axis_mode, FaceRansacCfg().threshold_m
        ('perpendicular', 0.002)
    """

    threshold_m: float = Field(0.002, gt=0.0)
    iterations: int = Field(300, ge=1)
    axis_mode: Literal["perpendicular", "parallel", "none"] = "perpendicular"
    max_tilt_deg: float = Field(20.0, gt=0.0, le=90.0)
    max_points: int = Field(20000, ge=3)
    min_inliers: int = Field(30, ge=3)
    seed: int = 0
    refine_tol_m: float = Field(0.002, gt=0.0)


class HsvRansacConfig(ConfigModel):
    """Root of ``configs/perception/hsv_ransac.yaml``.

    Example:
        >>> c = load_hsv_ransac_config()
        >>> c.base_frame, c.skill, c.ransac.min_inliers, c.depth_mad_k
        ('world', 'any', 30, 3.5)
    """

    base_frame: Literal["world", "robot_base", "pelvis"] = "world"
    skill: str = "any"
    min_confidence: float = Field(0.10, ge=0.0, le=1.0)
    min_pixels: int = Field(30, ge=3)
    depth_mad_k: float = Field(3.5, gt=0.0)
    ransac: FaceRansacCfg = Field(default_factory=FaceRansacCfg)


def load_hsv_ransac_config(overrides: list[str] | None = None) -> HsvRansacConfig:
    """Load ``configs/perception/hsv_ransac.yaml`` with dotted overrides.

    Example:
        >>> load_hsv_ransac_config(["ransac.threshold_m=0.003"]).ransac.threshold_m
        0.003
    """
    return load_config("perception/hsv_ransac", overrides, model=HsvRansacConfig)  # type: ignore[return-value]


class RansacPlaneLifter:
    """Their ``Lifter`` Protocol: a detection's mask pixels + depth -> camera-frame 3D points (depth MAD outliers
    dropped) -> RANSAC plane (gravity gate from ``T_base_cam``, normal toward the camera) -> the centroid of the plane
    inliers as the lifted point. Returns None (their "no depth") with fewer than ``min_pixels`` valid pixels or no
    plane. ``last`` keeps the pixels, points, inliers and plane of the last call (``perception.steps`` images).

    Example (a 20 x 20 px patch of a wall 2 m ahead; camera looking along base +x, so gravity is camera -y):
        >>> from agentic_humanoids.perception.interop.hse_schema import CameraIntrinsics, Detection2D, RGBDFrame
        >>> from agentic_humanoids.perception.camera import LINK_FROM_CV
        >>> k = CameraIntrinsics(100.0, 100.0, 15.5, 15.5, 32, 32)
        >>> T = np.eye(4); T[:3, :3] = LINK_FROM_CV
        >>> m = np.zeros((32, 32), bool); m[6:26, 6:26] = True
        >>> f = RGBDFrame(np.zeros((32, 32, 3), np.uint8), np.full((32, 32), 2.0, np.float32), k, T, 0.0)
        >>> lifter = RansacPlaneLifter()
        >>> p = lifter.lift(f, Detection2D((15.5, 15.5), 1.0, mask=m))
        >>> (np.round(p.p_cam, 4) + 0.0).tolist(), p.num_valid_px, (np.round(lifter.last["normal_cam"], 3) + 0.0).tolist()
        ([0.0, 0.0, 2.0], 400, [0.0, 0.0, -1.0])
    """

    def __init__(self, rc: FaceRansacCfg | None = None, min_pixels: int = 30, mad_k: float = 3.5,
                 mask_fallback: str = "box_inner", inner_crop: float = 0.5, disc_radius_px: int = 6) -> None:
        self.rc, self.min_pixels, self.mad_k = rc or FaceRansacCfg(), int(min_pixels), float(mad_k)
        self.mask_fallback, self.inner_crop, self.disc_radius_px = mask_fallback, inner_crop, disc_radius_px
        self.last: dict[str, Any] = {}

    def lift(self, frame, detection) -> LiftedPoint | None:
        """Camera-frame ``LiftedPoint`` (plane-inlier centroid) or None (class doc).

        Example:
            >>> from agentic_humanoids.perception.interop.hse_schema import CameraIntrinsics, Detection2D, RGBDFrame
            >>> k = CameraIntrinsics(100.0, 100.0, 15.5, 15.5, 32, 32)
            >>> f = RGBDFrame(np.zeros((32, 32, 3), np.uint8), np.full((32, 32), np.nan, np.float32), k, np.eye(4), 0.0)
            >>> l = RansacPlaneLifter(); l.lift(f, Detection2D((15.5, 15.5), 0.9)) is None, l.last["reason"]
            (True, 'valid_px 0 < 30')
        """
        t0 = time.perf_counter()
        depth = np.asarray(frame.depth_m, np.float64)
        mask, kind = detection2d_to_mask(detection, depth.shape, self.mask_fallback, self.inner_crop, self.disc_radius_px)
        valid = mask & np.isfinite(depth) & (depth > 0)
        self.last = {"mask": mask, "mask_kind": kind, "n_valid": int(valid.sum()), "reason": None}
        if valid.sum() < self.min_pixels:
            self.last["reason"] = f"valid_px {int(valid.sum())} < {self.min_pixels}"
            return None
        rows, cols = np.nonzero(valid)
        z = depth[rows, cols]
        keep = robust_inliers(z, self.mad_k)
        rows, cols, z = rows[keep], cols[keep], z[keep]
        k = frame.intrinsics
        pts = np.stack([(cols - k.cx) * z / k.fx, (rows - k.cy) * z / k.fy, z], axis=1)  # their integer pixel centres
        rc = self.rc
        axis = None if rc.axis_mode == "none" else np.asarray(frame.T_base_cam, np.float64)[:3, :3].T @ [0.0, 0.0, 1.0]
        try:
            plane = ransac_plane(pts, rc.threshold_m, rc.iterations, axis, rc.max_tilt_deg,
                                 "parallel" if rc.axis_mode == "none" else rc.axis_mode, None, rc.max_points,
                                 min(rc.min_inliers, len(pts)), rc.seed, rc.refine_tol_m, viewpoint=[0.0, 0.0, 0.0])
        except ValueError as exc:
            self.last.update(reason=f"ransac: {exc}", rows=rows, cols=cols, points_cam=pts)
            return None
        c = np.asarray(plane.centroid, np.float64)
        inl = plane.inliers
        self.last.update(rows=rows, cols=cols, points_cam=pts, inliers=inl, normal_cam=np.asarray(plane.normal, np.float64),
                         centroid_cam=c, rms_m=float(plane.rms_m), n_inliers=int(plane.n_inliers),
                         n_hypotheses=int(plane.n_hypotheses), lift_ms=1000.0 * (time.perf_counter() - t0))
        return LiftedPoint(p_cam=c, depth_m=float(c[2]), num_valid_px=int(len(pts)), depth_std_m=float(np.std(pts[inl, 2])))


class _TimedGrounder:
    """Grounder proxy that records the wall time of the last ``ground`` call (ms) and its detections."""

    def __init__(self, inner) -> None:
        self.inner, self.ms, self.detections = inner, 0.0, []
        self.name = getattr(inner, "name", type(inner).__name__)

    def ground(self, rgb, query):
        t0 = time.perf_counter()
        self.detections = list(self.inner.ground(rgb, query))
        self.ms = 1000.0 * (time.perf_counter() - t0)
        return self.detections


class HsvRansacBackend(BackendBase):
    """The ``hsv_ransac`` backend (module doc). ``grounder`` defaults to ``HsvGrounder.from_config(cfg, icfg)``; any
    object with ``ground(rgb, query) -> [Detection2D]`` works (tier label then names it).

    Example:
        >>> from agentic_humanoids.perception.config import load_perception_config
        >>> from agentic_humanoids.perception.types import PerceptionFrame
        >>> b = HsvRansacBackend(load_perception_config(["localize.min_pixels=10"]))
        >>> r = b.observe_detailed(PerceptionFrame.synthetic_example())
        >>> sorted(b.last_steps["button"]), r.objects["button_1"]["n_inliers"]
        (['box', 'centroid_w', 'class_name', 'inliers', 'mask', 'mask_kind', 'normal_w', 'object_id', 'plane_rms_m', 'points_w', 'query_text', 'status', 'target_w'], 36)
    """

    name = "hsv_ransac"

    def __init__(self, cfg: PerceptionConfig, hcfg: HsvRansacConfig | None = None, icfg: InteropConfig | None = None,
                 grounder=None) -> None:
        super().__init__(cfg)
        from agentic_humanoids.perception.interop.grounders import HsvGrounder

        self.hcfg = hcfg or load_hsv_ransac_config()
        self.icfg = icfg or load_interop_config()
        self.grounder = grounder if grounder is not None else HsvGrounder.from_config(cfg, self.icfg)
        gc = self.icfg.grounder
        mp = min(self.hcfg.min_pixels, cfg.localize.min_pixels)
        self.lifter = RansacPlaneLifter(self.hcfg.ransac, mp, self.hcfg.depth_mad_k, gc.mask_fallback, gc.inner_crop,
                                        gc.disc_radius_px)
        self.last_steps: dict[str, dict[str, Any]] = {}

    def describe(self) -> str:
        """Tier label.

        Example:
            >>> from agentic_humanoids.perception.config import load_perception_config
            >>> HsvRansacBackend(load_perception_config()).describe()
            'hsv_ransac (HSV colour mask + simulator depth + RANSAC plane)'
        """
        g = getattr(self.grounder, "name", None) or type(self.grounder).__name__
        g = "HSV colour" if g == "hsv" else g
        return f"{self.name} ({g} mask + simulator depth + RANSAC plane)"

    def tabletop_backend(self):
        """The tabletop form of this backend (P1, used by ``localize_tabletop``): the same HSV grounder as the mask source
        of a ``GrounderBackend`` with sensor depth, the table from the RANSAC support plane (HSV finds no unsaturated
        table: ``interop.yaml grounder.table_fallback``), then the 071 class rules (box / cylinder / sphere).

        Example:
            >>> from agentic_humanoids.perception.config import load_perception_config
            >>> t = HsvRansacBackend(load_perception_config()).tabletop_backend()
            >>> t.name, t.describe()
            ('hsv_ransac', 'hsv_ransac (hsv mask + simulator depth)')
        """
        from agentic_humanoids.perception.interop.backend import GrounderBackend

        return GrounderBackend(self.cfg, self.grounder, self.icfg, depth_source="sensor", name=self.name)

    def query_text(self, cls: str) -> str:
        """Grounder text of a class: first ``learned.prompts`` entry (its colour word drives the HSV mask), else the class.

        Example:
            >>> from agentic_humanoids.perception.config import load_perception_config
            >>> HsvRansacBackend(load_perception_config()).query_text("button")
            'a red round button'
        """
        p = self.cfg.learned.prompts.get(cls) if self.icfg.query_text == "prompt" else None
        return p[0] if p else cls

    def _estimate(self, frame: PerceptionFrame, query: str | None, errors: list[ErrorInfo],
                  timings: dict[str, float]) -> list[TargetEstimate]:
        from agentic_humanoids.perception.interop.locator import ComposedTargetLocator, SimFrameSource

        hc = self.hcfg
        skill = self.icfg.skill_spec(hc.skill)
        src = SimFrameSource(lambda: frame, base=hc.base_frame, camera_id=self.icfg.camera_id)
        grounder = _TimedGrounder(self.grounder)
        loc = ComposedTargetLocator(src, grounder, self.lifter, hc.min_confidence)
        from agentic_humanoids.perception.interop.convert import pose_of_base

        T_wb = pose_of_base(frame, hc.base_frame)
        T_wc, T_bw = frame.obs.T_world_cam, frame.robot.robot_base_w().inverse()
        self.last_steps = {}
        out: list[TargetEstimate] = []
        taken: set[str] = set()
        jobs = []
        for cls in ([query] if query else list(self.cfg.learned.default_classes)):
            multi = is_multi_instance(self.cfg, cls)  # P1: one query per colour, id <class>_<colour>
            texts = [f"a {c} {cls}" for c in self.icfg.hsv.instance_colors] if multi else [self.query_text(cls)]
            jobs += [(cls, text, multi) for text in texts]
        for cls, text, multi in jobs:
            self.lifter.last = {}
            t0 = time.perf_counter()
            r = loc.locate(text, skill)
            key = text if multi else cls
            timings[f"locate_{key}"] = 1000.0 * (time.perf_counter() - t0)
            timings[f"ground_{key}"] = grounder.ms
            if "lift_ms" in self.lifter.last:
                timings[f"lift_ransac_{key}"] = self.lifter.last["lift_ms"]
            lt = self.lifter.last
            m0 = lt.get("mask")
            rgb0 = frame.obs.rgb
            col0 = None
            if multi and r.detection is not None and getattr(r.detection, "label", None):
                col0 = str(r.detection.label)  # the hue bin of the HSV query
            elif multi and rgb0 is not None and m0 is not None and m0.any():
                col0 = dominant_color_name(rgb0[m0], self.cfg.learned.instance_color)
            if multi and r.status is TargetStatus.NOT_FOUND:
                continue  # an absent colour of a multi-instance class is not an error
            oid = instance_id(cls, col0, taken) if multi else f"{cls}_1"
            d = r.detection
            box = None if d is None or d.box is None else [round(float(v), 1) for v in
                                                           uv_api_to_ours(np.asarray(d.box, float).reshape(2, 2)).reshape(4)]
            st: dict[str, Any] = {"object_id": oid, "class_name": cls, "query_text": text, "status": r.status.value,
                                  "mask": lt.get("mask"), "mask_kind": lt.get("mask_kind"), "box": box}
            self.last_steps[oid if multi else cls] = st
            if r.status is TargetStatus.NOT_FOUND:
                errors.append(perception_failed(f"no {cls} detected (grounder {self.describe()})", stage="perception",
                                                detail={"class": cls, "query_text": text}))
                continue
            if r.status is TargetStatus.NO_DEPTH or "centroid_cam" not in lt:
                errors.append(perception_failed(f"{oid}: no RANSAC plane ({lt.get('reason')})", stage="perception",
                                                detail={"object_id": oid, "valid_px": lt.get("n_valid", 0)}))
                continue
            if r.status is TargetStatus.LOW_CONFIDENCE:
                errors.append(perception_failed(f"{oid}: grounder score {r.confidence:.2f} < {hc.min_confidence}",
                                                stage="perception", detail={"object_id": oid, "score": r.confidence}))
                continue
            pts_w = T_wc.apply(lt["points_cam"])
            inl = lt["inliers"]
            c_cam, n_cam = lt["centroid_cam"], lt["normal_cam"]
            pos_w = T_wb.apply(np.asarray(r.raw_base, np.float64))
            normal_w = T_wc.rotate(n_cam)
            pf = T_bw.apply(pts_w[inl])
            q = self.cfg.localize.extent_pct
            ext = np.percentile(pf, 100.0 - q, axis=0) - np.percentile(pf, q, axis=0)
            meta = self.cfg.meta_for(oid, cls)
            vis = 1.0
            if meta is not None:
                K = frame.obs.K
                exp_px = expected_face_pixels(meta.face_area_m2(), c_cam, n_cam, float(K[0, 0]), float(K[1, 1]))
                vis = float(np.clip(int(inl.sum()) / max(exp_px, 1.0), 0.0, 1.0))
            m = lt["mask"]
            rgb = frame.obs.rgb
            e = TargetEstimate(object_id=oid, class_name=cls, position_w=pos_w, normal_w=normal_w,
                               color_name=color_name(rgb[m]) if rgb is not None and m.any() else None, extents=ext,
                               n_points=int(len(lt["points_cam"])), n_inliers=int(inl.sum()),
                               depth_std_m=float(np.std(lt["points_cam"][inl, 2])), plane_rms_m=float(lt["rms_m"]),
                               confidence=float(r.confidence), mask_px=int(m.sum()), bbox=box,
                               sources={"mask": f"{grounder.name}:{lt['mask_kind']}", "depth": "sensor", "plane": "ransac"},
                               visible_fraction=vis,
                               truncated=bool(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any()))
            st.update(points_w=pts_w, inliers=inl, centroid_w=T_wc.apply(c_cam), normal_w=normal_w, target_w=pos_w,
                      plane_rms_m=float(lt["rms_m"]))
            out.append(e)
        return out


def make_hsv_ransac_backend(cfg: PerceptionConfig, **kw) -> HsvRansacBackend:
    """Factory used by ``make_backend(cfg, "hsv_ransac")`` (``backends.base.OPTIONAL_BACKENDS``).

    Example:
        >>> from agentic_humanoids.perception.config import load_perception_config
        >>> make_hsv_ransac_backend(load_perception_config()).name
        'hsv_ransac'
    """
    return HsvRansacBackend(cfg, **kw)
