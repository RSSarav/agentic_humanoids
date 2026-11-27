"""Perception step images: what a backend did on one frame, as five images + data (demo clips, debugging). CPU.

Works for any backend without changing it: :class:`StepRecorder` attaches to a backend **instance** and records the
masks and depth its next ``observe`` used (``oracle`` / ``hybrid`` / ``learned`` / ``GrounderBackend``); the opt-in
``hsv_ransac`` backend exposes its own intermediates (``last_steps``: exact 3D points, RANSAC inliers, plane). For the
mask-plane backends the 3D step re-runs the estimator's plane fit (``localize.estimate_from_mask`` steps) on the
recorded mask and depth; ``numbers.refit_vs_estimate_mm`` reports how far that refit is from the backend's estimate.

Files written by :func:`save_steps` into ``out_dir``:

=================== =======================================================================================
``01_rgb.png``      raw RGB of the frame
``02_detection.png`` RGB + detection mask (tinted) + detector box (when the backend has one)
``03_depth.png``    depth colour map with the mask outline
``04_points.png``   3D points of the mask (plane inliers / off-plane), fitted plane patch and normal (robot_base axes)
``05_target.png``   RGB + estimated target (cross) + simulator ground truth (small ring, for the error only)
``steps.json``      per step: file, title, caption; ``numbers`` (pixels, points, inliers, rms, target, error)
``steps.npz``       mask, box, points_w, inliers, normal_w, centroid_w, target_w
=================== =======================================================================================

Drawing settings: ``configs/perception/steps.yaml``.

Example (oracle on the synthetic frame):
    >>> import tempfile
    >>> from agentic_humanoids.perception.backends import make_backend
    >>> from agentic_humanoids.perception.config import load_perception_config
    >>> from agentic_humanoids.perception.types import PerceptionFrame
    >>> b = make_backend(load_perception_config(["localize.min_pixels=10"]), "oracle"); rec = StepRecorder(b)
    >>> f = PerceptionFrame.synthetic_example(); r = b.observe_detailed(f, "button")
    >>> info = save_steps(tempfile.mkdtemp(), f, r, rec)
    >>> [s["name"] for s in info["steps"]], info["source"], info["numbers"]["mask_px"], info["numbers"]["err_mm"]
    (['rgb', 'detection', 'depth', 'points', 'target'], 'refit', 36, 0.0)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import Field

from agentic_humanoids.common.config import ConfigModel, load_config
from agentic_humanoids.perception.config import LocalizeConfig

STEP_NAMES = ("rgb", "detection", "depth", "points", "target")
_TITLES = {"rgb": "raw image", "detection": "detection", "depth": "depth", "points": "3D points + plane",
           "target": "target"}


class StepsConfig(ConfigModel):
    """``configs/perception/steps.yaml`` (drawing only).

    Example:
        >>> c = load_steps_config(); c.object_id, c.points_max
        ('button_1', 4000)
    """

    object_id: str = "button_1"
    mask_rgb: list[int] = Field(default_factory=lambda: [60, 140, 255])
    mask_alpha: float = Field(0.45, ge=0.0, le=1.0)
    box_rgb: list[int] = Field(default_factory=lambda: [255, 200, 0])
    inlier_rgb: list[int] = Field(default_factory=lambda: [60, 210, 110])
    outlier_rgb: list[int] = Field(default_factory=lambda: [235, 70, 70])
    plane_rgb: list[int] = Field(default_factory=lambda: [79, 179, 255])
    target_rgb: list[int] = Field(default_factory=lambda: [255, 255, 255])
    gt_rgb: list[int] = Field(default_factory=lambda: [40, 220, 60])
    depth_percentiles: list[float] = Field(default_factory=lambda: [1.0, 99.0], min_length=2, max_length=2)
    points_max: int = Field(4000, ge=10)
    plane_half_m: float = Field(0.05, gt=0.0)
    normal_len_m: float = Field(0.06, gt=0.0)
    points_view: list[float] = Field(default_factory=lambda: [16.0, -128.0], min_length=2, max_length=2)
    background: list[int] = Field(default_factory=lambda: [15, 20, 25])


def load_steps_config(overrides: list[str] | None = None) -> StepsConfig:
    """Load ``configs/perception/steps.yaml`` with dotted overrides.

    Example:
        >>> load_steps_config(["points_max=100"]).points_max
        100
    """
    return load_config("perception/steps", overrides, model=StepsConfig)  # type: ignore[return-value]


class StepRecorder:
    """Records the masks (``Candidate`` list) and depth image a backend instance uses in its next ``observe``.

    Hooks are instance attributes wrapping ``_oracle_masks`` / ``_learned_masks`` / ``_depth`` of a ``SensingBackend``
    (the class and every other instance stay untouched); other backends are recorded through their own ``last_steps``
    (``hsv_ransac``) or not at all (``gt``: no camera).

    Example:
        >>> from agentic_humanoids.perception.backends import make_backend
        >>> from agentic_humanoids.perception.config import load_perception_config
        >>> from agentic_humanoids.perception.types import PerceptionFrame
        >>> b = make_backend(load_perception_config(["localize.min_pixels=10"]), "oracle"); rec = StepRecorder(b)
        >>> _ = b.observe(PerceptionFrame.synthetic_example()); [c.object_id for c in rec.candidates], rec.depth.shape
        (['button_1'], (48, 64))
    """

    def __init__(self, backend) -> None:
        from agentic_humanoids.perception.backends.sensing import SensingBackend

        self.backend = backend
        self.candidates: list | None = None
        self.depth: np.ndarray | None = None
        if isinstance(backend, SensingBackend):
            for name in ("_oracle_masks", "_learned_masks"):
                setattr(backend, name, self._keep_masks(getattr(backend, name)))
            orig_depth = backend._depth

            def _depth(frame, timings):
                self.depth = orig_depth(frame, timings)
                return self.depth

            backend._depth = _depth

    def _keep_masks(self, fn):
        def wrapped(*a, **kw):
            self.candidates = list(fn(*a, **kw))
            return self.candidates

        return wrapped

    def step_data(self, frame, result, object_id: str = "button_1", localize: LocalizeConfig | None = None) -> dict:
        """Mask, box, score, 3D points, inliers, plane and target of ``object_id`` from the last ``observe``.

        ``source``: ``backend`` (exact intermediates of ``hsv_ransac``), ``refit`` (mask + depth recorded, plane re-fit
        with the estimator's own steps), ``none`` (no mask: e.g. ``gt`` or a miss).

        Example:
            >>> from agentic_humanoids.perception.backends import make_backend
            >>> from agentic_humanoids.perception.config import load_perception_config
            >>> from agentic_humanoids.perception.types import PerceptionFrame
            >>> b = make_backend(load_perception_config(["localize.min_pixels=10"]), "hsv_ransac"); rec = StepRecorder(b)
            >>> f = PerceptionFrame.synthetic_example(); d = rec.step_data(f, b.observe_detailed(f, "button"))
            >>> d["source"], int(d["mask"].sum()), int(d["inliers"].sum()), d["mask_kind"]
            ('backend', 36, 36, 'hsv:mask')
        """
        obj = (result.objects or {}).get(object_id) if result is not None else None
        cls = obj["class_name"] if obj else object_id.rsplit("_", 1)[0]
        out: dict[str, Any] = {"object_id": object_id, "class_name": cls, "source": "none", "mask": None, "box": None,
                               "score": None, "mask_kind": None, "points_w": None, "inliers": None, "normal_w": None,
                               "centroid_w": None, "target_w": None if obj is None else np.asarray(obj["position_w"], float)}
        st = (getattr(self.backend, "last_steps", None) or {}).get(cls)
        if st is not None and st.get("mask") is not None:
            out.update(source="backend" if st.get("points_w") is not None else "none", mask=st["mask"], box=st.get("box"),
                       score=None if obj is None else obj.get("confidence"),
                       mask_kind=(obj or {}).get("sources", {}).get("mask") or f"hsv:{st.get('mask_kind')}")
            for k in ("points_w", "inliers", "normal_w", "centroid_w"):
                out[k] = st.get(k)
            return out
        c = next((c for c in self.candidates or [] if c.object_id == object_id), None) or \
            next((c for c in self.candidates or [] if c.class_name == cls), None)
        if c is None:
            return out
        out.update(mask=np.asarray(c.mask, bool), box=c.bbox, score=float(c.score), mask_kind=c.mask_kind)
        depth = self.depth if self.depth is not None else frame.obs.depth
        lc = localize or getattr(getattr(self.backend, "cfg", None), "localize", None) or LocalizeConfig()
        fit = plane_points(out["mask"], depth, frame.obs.K, frame.obs.T_world_cam, lc)
        if fit is not None:
            out.update(source="refit", **fit)
        return out


def plane_points(mask, depth, K, T_world_cam, cfg: LocalizeConfig) -> dict | None:
    """The 3D step of ``localize.estimate_from_mask`` exposed: MAD-filtered mask points (world), plane inliers of the
    eroded-mask fit, unit normal toward the camera and the inlier centroid; None with fewer than 3 valid pixels.

    Example:
        >>> from agentic_humanoids.perception.types import PerceptionFrame
        >>> f = PerceptionFrame.synthetic_example()
        >>> d = plane_points(f.obs.instance_ids == 1, f.obs.depth, f.obs.K, f.obs.T_world_cam, LocalizeConfig(min_pixels=10))
        >>> d["points_w"].shape, int(d["inliers"].sum()), np.round(d["centroid_w"], 3).tolist()
        ((36, 3), 36, [0.99, 0.0, 1.0])
    """
    from agentic_humanoids.perception.camera import CameraModel
    from agentic_humanoids.perception.localize import erode, fit_plane, robust_inliers

    depth = np.asarray(depth, np.float64)
    m0 = np.asarray(mask, bool) & np.isfinite(depth) & (depth > 0)
    if m0.sum() < 3:
        return None
    H, W = depth.shape
    cam = CameraModel.from_K(K, W, H)
    rows, cols = np.nonzero(m0)
    d = depth[rows, cols]
    keep = robust_inliers(d, cfg.mad_k)
    rows, cols, d = rows[keep], cols[keep], d[keep]
    pts = cam.backproject_pixels(rows, cols, d)
    core = erode(m0, cfg.erode_px)[rows, cols]
    if core.sum() < max(3, cfg.min_pixels // 2):
        core = np.ones(len(pts), bool)
    c, n, _, thr = fit_plane(pts[core], cfg.plane_tol_m, cfg.plane_iters)
    inl = np.abs((pts - c) @ n) <= thr
    if inl.sum() < 3:
        return None
    c = pts[inl].mean(axis=0)
    if np.dot(n, c) > 0:
        n = -n
    return {"points_w": T_world_cam.apply(pts), "inliers": inl, "normal_w": T_world_cam.rotate(n),
            "centroid_w": T_world_cam.apply(c)}


# --------------------------------------------------------------------------------------------------------- drawing
def colorize_depth(depth, percentiles=(1.0, 99.0)) -> np.ndarray:
    """Depth (m) -> uint8 RGB (viridis between the valid-depth percentiles; no-hit pixels black).

    Example:
        >>> colorize_depth(np.array([[1.0, 2.0], [0.0, 1.5]]))[1, 0].tolist()
        [0, 0, 0]
    """
    import matplotlib

    d = np.asarray(depth, float)
    ok = np.isfinite(d) & (d > 0)
    lo, hi = (np.percentile(d[ok], percentiles) if ok.any() else (0.0, 1.0))
    x = np.clip((d - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)
    rgb = (matplotlib.colormaps["viridis"](np.where(ok, x, 0.0))[..., :3] * 255).astype(np.uint8)
    rgb[~ok] = 0
    return rgb


def tint(rgb, mask, color, alpha: float) -> np.ndarray:
    """Blend ``color`` over the masked pixels.

    Example:
        >>> tint(np.zeros((1, 2, 3), np.uint8), np.array([[True, False]]), (200, 100, 0), 0.5)[0].tolist()
        [[100, 50, 0], [0, 0, 0]]
    """
    out = np.asarray(rgb, np.float32).copy()
    m = np.asarray(mask, bool)
    out[m] = (1 - alpha) * out[m] + alpha * np.asarray(color, np.float32)
    return out.clip(0, 255).astype(np.uint8)


def outline(mask) -> np.ndarray:
    """Boundary pixels of a mask (mask minus its 1-px erosion).

    Example:
        >>> m = np.zeros((5, 5), bool); m[1:4, 1:4] = True; int(outline(m).sum())
        8
    """
    from agentic_humanoids.perception.localize import erode

    m = np.asarray(mask, bool)
    return m & ~erode(m, 1)


def project(frame, pts_w) -> np.ndarray:
    """World points -> continuous image coordinates (N, 2) of the frame's camera (NaN behind).

    Example:
        >>> from agentic_humanoids.perception.types import PerceptionFrame
        >>> np.round(project(PerceptionFrame.synthetic_example(), [[0.99, 0.0, 1.0]]), 1).tolist()
        [[32.0, 24.0]]
    """
    from agentic_humanoids.perception.camera import CameraModel

    o = frame.obs
    cam = CameraModel.from_K(o.K, o.width, o.height)
    return cam.project(o.T_world_cam.inverse().apply(np.atleast_2d(np.asarray(pts_w, float))))


def _draw(img: np.ndarray):
    from PIL import Image, ImageDraw

    im = Image.fromarray(np.ascontiguousarray(img, np.uint8))
    return im, ImageDraw.Draw(im)


def _cross(d, uv, r: float, color, width: int = 2) -> None:
    u, v = float(uv[0]), float(uv[1])
    d.line([u - r, v, u + r, v], fill=tuple(color), width=width)
    d.line([u, v - r, u, v + r], fill=tuple(color), width=width)
    d.ellipse([u - r * 0.55, v - r * 0.55, u + r * 0.55, v + r * 0.55], outline=tuple(color), width=width)


def points_image(data: dict, robot_base_w, cfg: StepsConfig, size=(640, 480)) -> np.ndarray:
    """3D step: mask points in robot_base axes (inliers / off-plane), plane patch around the target, normal arrow.

    Example:
        >>> from agentic_humanoids.frames import Pose
        >>> P = np.c_[np.full(50, 1.0), np.linspace(-0.04, 0.04, 50), np.linspace(0.96, 1.04, 50)]
        >>> d = {"points_w": P, "inliers": np.ones(50, bool), "normal_w": np.array([-1.0, 0, 0]),
        ...      "target_w": np.array([1.0, 0, 1.0]), "centroid_w": np.array([1.0, 0, 1.0])}
        >>> points_image(d, Pose(), load_steps_config(), (320, 240)).shape
        (240, 320, 3)
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    T = robot_base_w.inverse()
    P = T.apply(np.asarray(data["points_w"], float))
    inl = np.asarray(data["inliers"], bool)
    c = T.apply(np.asarray(data["target_w"] if data.get("target_w") is not None else data["centroid_w"], float))
    n = T.rotate(np.asarray(data["normal_w"], float))
    rng = np.random.default_rng(0)
    idx = np.arange(len(P)) if len(P) <= cfg.points_max else np.sort(rng.choice(len(P), cfg.points_max, replace=False))
    bg = np.asarray(cfg.background, float) / 255.0
    fig = plt.figure(figsize=(size[0] / 100.0, size[1] / 100.0), dpi=100, facecolor=bg)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], projection="3d", facecolor=bg)
    col = lambda rgb: np.asarray(rgb, float) / 255.0  # noqa: E731
    for sel, rgb in ((idx[inl[idx]], cfg.inlier_rgb), (idx[~inl[idx]], cfg.outlier_rgb)):
        if len(sel):
            ax.scatter(P[sel, 0], P[sel, 1], P[sel, 2], s=4, c=[col(rgb)], depthshade=False, linewidths=0)
    up = np.array([0.0, 0.0, 1.0])
    u = np.cross(n, up)
    u = u / np.linalg.norm(u) if np.linalg.norm(u) > 1e-6 else np.array([0.0, 1.0, 0.0])
    v = np.cross(n, u)
    h = cfg.plane_half_m
    quad = np.array([c + h * (a * u + b * v) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))])
    ax.plot(quad[:, 0], quad[:, 1], quad[:, 2], color=col(cfg.plane_rgb), lw=1.5)
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    ax.add_collection3d(Poly3DCollection([quad[:4]], facecolors=[(*col(cfg.plane_rgb), 0.18)], edgecolors="none"))
    L = cfg.normal_len_m
    ax.quiver(c[0], c[1], c[2], n[0] * L, n[1] * L, n[2] * L, color=col(cfg.target_rgb), lw=2, arrow_length_ratio=0.25)
    ax.scatter([c[0]], [c[1]], [c[2]], s=40, c=[col(cfg.target_rgb)], depthshade=False)
    r = max(h, L) * 1.25
    ax.set_xlim(c[0] - r, c[0] + r)
    ax.set_ylim(c[1] - r, c[1] + r)
    ax.set_zlim(c[2] - r, c[2] + r)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=cfg.points_view[0], azim=cfg.points_view[1])
    ax.set_axis_off()
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return img


def step_images(frame, data: dict, cfg: StepsConfig) -> dict[str, np.ndarray]:
    """The five step images (``STEP_NAMES``) of one frame and its :meth:`StepRecorder.step_data`.

    Example:
        >>> from agentic_humanoids.perception.types import PerceptionFrame
        >>> f = PerceptionFrame.synthetic_example()
        >>> d = {"mask": f.obs.instance_ids == 1, "box": [26.0, 18.0, 38.0, 30.0], "target_w": np.array([0.99, 0, 1.0]),
        ...      "points_w": None}
        >>> sorted(step_images(f, d, load_steps_config()))
        ['depth', 'detection', 'rgb', 'target']
    """
    o = frame.obs
    rgb = np.asarray(o.rgb if o.rgb is not None else np.zeros((o.height, o.width, 3), np.uint8))[..., :3].astype(np.uint8)
    out = {"rgb": rgb}
    m = data.get("mask")
    det = rgb if m is None else tint(rgb, m, cfg.mask_rgb, cfg.mask_alpha)
    im, d = _draw(det)
    if data.get("box") is not None:
        x0, y0, x1, y1 = [float(v) for v in data["box"]]
        d.rectangle([x0, y0, x1, y1], outline=tuple(cfg.box_rgb), width=2)
    out["detection"] = np.asarray(im)
    dep = colorize_depth(o.depth, cfg.depth_percentiles)
    if m is not None:
        dep[outline(m)] = 255
    out["depth"] = dep
    if data.get("points_w") is not None and data.get("normal_w") is not None:
        out["points"] = points_image(data, frame.robot.robot_base_w(), cfg, (o.width, o.height))
    im, d = _draw(rgb)
    gt = [g for g in frame.gt_objects if g.object_id == data.get("object_id")]
    if gt:
        uv = project(frame, [gt[0].position_w])[0]
        if np.isfinite(uv).all():
            d.ellipse([uv[0] - 4, uv[1] - 4, uv[0] + 4, uv[1] + 4], outline=tuple(cfg.gt_rgb), width=2)
    if data.get("target_w") is not None:
        uv = project(frame, [data["target_w"]])[0]
        if np.isfinite(uv).all():
            _cross(d, uv, max(8.0, o.width / 40.0), cfg.target_rgb)
    out["target"] = np.asarray(im)
    return out


def _r(a, nd: int = 4):
    return None if a is None else [round(float(v), nd) + 0.0 for v in np.asarray(a).reshape(-1)]


def save_steps(out_dir, frame, result, recorder: StepRecorder, cfg: StepsConfig | None = None,
               tier: str | None = None) -> dict:
    """Write the step images + ``steps.json`` + ``steps.npz`` of the last ``observe`` (module doc); returns the json.

    Example: see the module doc.
    """
    from PIL import Image

    cfg = cfg or load_steps_config()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = recorder.step_data(frame, result, cfg.object_id)
    imgs = step_images(frame, data, cfg)
    o = frame.obs
    m = data.get("mask")
    n_valid = int((np.asarray(m, bool) & np.isfinite(o.depth) & (o.depth > 0)).sum()) if m is not None else 0
    gt = next((g for g in frame.gt_objects if g.object_id == cfg.object_id), None)
    tw = data.get("target_w")
    err = None if tw is None or gt is None else round(1000.0 * float(np.linalg.norm(np.asarray(tw) - gt.position_w)), 3)
    refit = None
    if data["source"] == "refit" and tw is not None:
        refit = round(1000.0 * float(np.linalg.norm(np.asarray(data["centroid_w"]) - tw)), 2)
    inl = data.get("inliers")
    obj = (result.objects or {}).get(cfg.object_id, {}) if result is not None else {}
    numbers = {"mask_px": None if m is None else int(np.asarray(m).sum()), "valid_depth_px": n_valid,
               "n_points": None if data.get("points_w") is None else int(len(data["points_w"])),
               "n_inliers": None if inl is None else int(np.asarray(inl).sum()),
               "plane_rms_mm": None if not obj else round(1000.0 * float(obj.get("plane_rms_m", 0.0)), 3),
               "normal_w": _r(data.get("normal_w")), "target_w": _r(tw), "gt_w": None if gt is None else _r(gt.position_w),
               "err_mm": err, "refit_vs_estimate_mm": refit, "box": data.get("box"), "score": data.get("score"),
               "mask_kind": data.get("mask_kind"), "fx": round(float(o.K[0, 0]), 2), "image": [o.width, o.height],
               "latency_ms": None if result is None else result.latency_ms,
               "timings_ms": None if result is None else result.timings_ms,
               "median_depth_m": None if not n_valid else round(float(np.median(o.depth[np.asarray(m, bool) & (o.depth > 0)])), 3)}
    caps = step_captions(numbers, data["source"])
    steps = []
    for i, name in enumerate(STEP_NAMES):
        if name not in imgs:
            continue
        fn = f"{i + 1:02d}_{name}.png"
        Image.fromarray(imgs[name]).save(out / fn)
        steps.append({"name": name, "file": fn, "title": _TITLES[name], "caption": caps[name]})
    arrs = {k: np.asarray(v) for k, v in data.items() if k in ("mask", "points_w", "inliers", "normal_w", "centroid_w",
                                                               "target_w") and v is not None}
    if data.get("box") is not None:
        arrs["box"] = np.asarray(data["box"], float)
    np.savez_compressed(out / "steps.npz", **arrs)
    info = {"frame_id": frame.frame_id, "frame_source": frame.source, "backend": None if result is None else result.backend,
            "tier": tier, "object_id": cfg.object_id, "source": data["source"], "steps": steps, "numbers": numbers}
    (out / "steps.json").write_text(json.dumps(info, indent=1))
    return info


def step_captions(n: dict, source: str) -> dict[str, str]:
    """One caption per step from :func:`save_steps` numbers (``source``: ``backend`` = RANSAC, else least squares).

    Example:
        >>> n = {"image": [640, 480], "fx": 420.0, "mask_kind": "hsv:mask", "mask_px": 400, "box": [1, 2, 3, 4],
        ...      "score": 1.0, "valid_depth_px": 398, "median_depth_m": 1.5, "n_points": 398, "n_inliers": 380,
        ...      "plane_rms_mm": 0.12, "target_w": [1.6, -0.1, 1.0], "err_mm": 0.4}
        >>> c = step_captions(n, "backend"); c["detection"], c["points"]
        ('HSV colour mask: 400 px + box', '398 points -> RANSAC plane: 380 inliers, rms 0.12 mm')
        >>> c["target"]
        'target (1.600, -0.100, 1.000) m; error vs sim ground truth 0.4 mm'
    """
    kind = str(n.get("mask_kind") or "")
    if kind.startswith("hsv"):
        det = f"HSV colour mask: {n.get('mask_px')} px"
    elif "sam" in kind:
        det = f"OWLv2 box (score {n.get('score') or 0:.2f}) + SAM 2.1 mask: {n.get('mask_px')} px"
    elif kind.endswith("_box") or "box" in kind:
        det = f"detector box (score {n.get('score') or 0:.2f}), inner crop: {n.get('mask_px')} px"
    elif kind == "oracle":
        det = f"renderer segmentation ids: {n.get('mask_px')} px"
    else:
        det = "no detection" if n.get("mask_px") is None else f"mask: {n.get('mask_px')} px"
    if n.get("box") is not None and kind.startswith("hsv"):
        det += " + box"
    fit = "RANSAC plane" if source == "backend" else "least-squares plane"
    pts = "no 3D points" if not n.get("n_points") else (f"{n['n_points']} points -> {fit}: {n.get('n_inliers')} inliers, "
                                                        f"rms {n.get('plane_rms_mm')} mm")
    t = n.get("target_w")
    tgt = "no target" if t is None else f"target ({t[0]:.3f}, {t[1]:.3f}, {t[2]:.3f}) m"
    if n.get("err_mm") is not None:
        tgt += f"; error vs sim ground truth {n['err_mm']:.1f} mm"
    dep = f"simulated depth under the mask: {n.get('valid_depth_px')} px"
    if n.get("median_depth_m") is not None:
        dep += f", {n['median_depth_m']:.2f} m"
    return {"rgb": f"torso camera {n['image'][0]}x{n['image'][1]}, f = {n['fx']:g} px", "detection": det, "depth": dep,
            "points": pts, "target": tgt}
