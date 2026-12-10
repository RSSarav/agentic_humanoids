"""Per-call perception trace (wave6): every step of one camera perception as files and numbers the UI can show.

For one ``PerceptionFrame`` and the :class:`~agentic_humanoids.perception.localize_tabletop.TabletopResult` a backend
made of it, :func:`write_perception_trace` writes into one folder:

* ``frame.jpg`` - the RGB image the backend saw;
* ``depth.jpg`` - the depth image (near = bright, no hit = black), for orientation only;
* ``mask_<object_id>.jpg`` - the object's segmentation mask over the frame, its pixel centroid (yellow cross), the
  backend's 3D estimate projected back into the image (cyan) and, evaluation only, the simulator's true centre (green);
* ``overlay.jpg`` - all masks of the call on one image;
* ``trace.json`` - the record :func:`object_trace` builds per object (below), the camera intrinsics / extrinsics and
  the frame's ``robot_base``.

Depth -> 3D per object (:func:`object_trace`), in the order the numbers are computed:

1. ``pixel_centroid_uv``: mean of the mask pixels (continuous image coordinates, pixel centre = index + 0.5);
2. ``depth_at_centroid_m`` (the depth pixel under it; None when it has no hit) and ``median_depth_m`` over the mask;
3. ``centroid_ray_point``: the centroid pixel back-projected at the median depth, ``x = (u - cx) / fx * d``,
   ``y = (v - cy) / fy * d``, ``z = d`` (camera, OpenCV), then ``world = T_world_cam * p`` and
   ``robot_base = T_world_robot_base^-1 * world`` - the "one pixel + one depth" reading of the mask;
4. ``estimate``: the backend's object centre (its class rule over all the mask's 3D points, e.g. a box's top-face
   rectangle; ``localize_tabletop``) in the same three frames, plus its pixel; this is what the skills target;
5. ``grasp``: the chosen side-grasp point (world, robot_base), approach direction and box yaw;
6. ``evaluation`` (only when the frame carries simulator truth, ``extra["sim_gt"]``; marked
   ``evaluation_only: true``, never given to the agent): the true centre and the estimate's error (mm).

Example (synthetic exact RGB-D tabletop frame, oracle masks):
    >>> import tempfile
    >>> from agentic_humanoids.perception.localize_tabletop import load_perception_config, localize_tabletop, synthetic_tabletop_frame
    >>> cfg = load_perception_config(["camera.width=320", "camera.height=240", "camera.fx=307.5", "camera.fy=307.5",
    ...                               "camera.cx=160", "camera.cy=120", "tabletop.reachability=false"])
    >>> f = synthetic_tabletop_frame(3, cfg); r = localize_tabletop(f, cfg, "oracle")
    >>> rec = write_perception_trace(f, r, tempfile.mkdtemp(), source="perceive")
    >>> sorted(rec["files"]), [o["object_id"] for o in rec["objects"]]
    (['depth', 'frame', 'overlay', 'trace'], ['ball_green', 'box_blue', 'mug_red'])
    >>> o = rec["objects"][1]; sorted(o["estimate"]), o["evaluation"]["evaluation_only"], o["evaluation"]["err_mm"] < 5.0
    (['camera', 'pixel_uv', 'robot_base', 'world'], True, True)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from agentic_humanoids.frames import Pose
from agentic_humanoids.perception.camera import CameraModel

__all__ = ["pose_dict", "object_trace", "write_perception_trace", "save_jpeg", "tint", "COLOR_RGB"]

#: overlay colour per colour name (others: magenta)
COLOR_RGB = {"red": (235, 40, 40), "green": (40, 210, 70), "blue": (50, 110, 255), "yellow": (240, 220, 40),
             "orange": (250, 150, 30), "purple": (170, 60, 220), "cyan": (40, 220, 230), "pink": (250, 120, 190)}  # fmt: skip


def _r(a: Any, nd: int = 4) -> list[float]:
    return [round(float(v), nd) for v in np.asarray(a, np.float64).reshape(-1)]


def pose_dict(T: Pose) -> dict[str, list[float]]:
    """``{"pos": [x, y, z], "quat_wxyz": [w, x, y, z]}`` of a pose (rounded).

    Example:
        >>> pose_dict(Pose([1.0, 2.0, 3.0]))
        {'pos': [1.0, 2.0, 3.0], 'quat_wxyz': [1.0, 0.0, 0.0, 0.0]}
    """
    return {"pos": _r(T.pos, 5), "quat_wxyz": _r(T.quat, 6)}


def save_jpeg(img: np.ndarray, path: str | Path, quality: int = 90) -> Path:
    """Write an RGB uint8 image as JPEG (PIL), creating the folder.

    Example:
        >>> import tempfile; p = save_jpeg(np.zeros((4, 4, 3), np.uint8), Path(tempfile.mkdtemp()) / "a.jpg"); p.suffix
        '.jpg'
    """
    from PIL import Image

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(img, np.uint8)).save(p, quality=int(quality))
    return p


def tint(img: np.ndarray, mask: np.ndarray, rgb: tuple[int, int, int], alpha: float = 0.55) -> np.ndarray:
    """``img`` with ``mask`` pixels blended toward ``rgb`` (returns a new uint8 image).

    Example:
        >>> tint(np.zeros((2, 2, 3), np.uint8), np.array([[1, 0], [0, 0]], bool), (200, 0, 0), 0.5)[0, 0].tolist()
        [100, 0, 0]
    """
    out = np.asarray(img, np.float64).copy()
    m = np.asarray(mask, bool)
    out[m] = (1.0 - alpha) * out[m] + alpha * np.asarray(rgb, np.float64)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def _depth_image(depth: np.ndarray) -> np.ndarray:
    d = np.asarray(depth, np.float64)
    ok = np.isfinite(d) & (d > 0)
    out = np.zeros(d.shape + (3,), np.uint8)
    if ok.any():
        lo, hi = np.percentile(d[ok], [1, 99])
        g = 1.0 - np.clip((d - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        out[ok] = (40 + 215 * g[ok])[:, None].astype(np.uint8)
    return out


def object_trace(object_id: str, mask: np.ndarray, depth: np.ndarray, K, T_world_cam: Pose, T_world_rb: Pose,
                 target: Any = None, gt_pos_w=None) -> dict[str, Any]:  # fmt: skip
    """Depth -> 3D numbers of one object (module docstring, steps 1-6). ``target``: the backend's ``GraspTarget``
    (None: mask-only record); ``gt_pos_w``: the simulator's true centre (evaluation only).

    Example (a 2x2 mask 1 m in front of a camera at the origin looking along +z, identity extrinsics):
        >>> m = np.zeros((4, 4), bool); m[1:3, 1:3] = True
        >>> t = object_trace("cube_red", m, np.ones((4, 4)), [[2.0, 0, 2.0], [0, 2.0, 2.0], [0, 0, 1]], Pose(), Pose(),
        ...                  gt_pos_w=[0.0, 0.0, 1.01])
        >>> t["pixel_centroid_uv"], t["median_depth_m"], t["centroid_ray_point"]["world"], t["evaluation"]["err_mm"]
        ([2.0, 2.0], 1.0, [0.0, 0.0, 1.0], None)
    """
    m = np.asarray(mask, bool)
    d = np.asarray(depth, np.float64)
    valid = m & np.isfinite(d) & (d > 0)
    rows, cols = np.nonzero(m)
    K = np.asarray(K, np.float64)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    inv_rb = T_world_rb.inverse()
    rec: dict[str, Any] = {"object_id": object_id, "n_mask_px": int(m.sum()), "n_depth_px": int(valid.sum())}
    if len(rows):
        u, v = float(cols.mean() + 0.5), float(rows.mean() + 0.5)
        ci, cj = min(int(v), d.shape[0] - 1), min(int(u), d.shape[1] - 1)
        dc = float(d[ci, cj]) if (np.isfinite(d[ci, cj]) and d[ci, cj] > 0) else None
        dm = float(np.median(d[valid])) if valid.any() else None
        rec |= {"pixel_centroid_uv": [round(u, 2), round(v, 2)], "depth_at_centroid_m": None if dc is None else round(dc, 4),
                "median_depth_m": None if dm is None else round(dm, 4)}  # fmt: skip
        if dm is not None:
            pc = np.array([(u - cx) / fx * dm, (v - cy) / fy * dm, dm])
            pw = T_world_cam.apply(pc[None])[0]
            rec["centroid_ray_point"] = {"camera": _r(pc), "world": _r(pw), "robot_base": _r(inv_rb.apply(pw[None])[0])}
    est_w = None
    if target is not None:
        est_w = np.asarray(target.center_w, np.float64)
        pc = T_world_cam.inverse().apply(est_w[None])[0]
        uv = [round(float(fx * pc[0] / pc[2] + cx), 2), round(float(fy * pc[1] / pc[2] + cy), 2)] if pc[2] > 0 else None
        rec["estimate"] = {"camera": _r(pc), "world": _r(est_w), "robot_base": _r(inv_rb.apply(est_w[None])[0]), "pixel_uv": uv}
        gp = np.asarray(target.grasp_point_w, np.float64)
        rec["grasp"] = {"point_world": _r(gp), "point_robot_base": _r(inv_rb.apply(gp[None])[0]),
                        "approach_dir_world": _r(target.approach_dir_w),
                        "yaw_deg": None if target.yaw_rad is None else round(float(np.degrees(target.yaw_rad)), 2),
                        "n_points": int(target.n_points), "sources": dict(target.sources), "reachable": target.reachable}  # fmt: skip
    if gt_pos_w is not None:
        g = np.asarray(gt_pos_w, np.float64)
        e = None if est_w is None else est_w - g
        rec["evaluation"] = {"evaluation_only": True, "gt_world": _r(g),
                             "err_mm": None if e is None else round(1000.0 * float(np.linalg.norm(e)), 2),
                             "err_xyz_mm": None if e is None else _r(1000.0 * e, 2)}  # fmt: skip
    return rec


def _markers(img: np.ndarray, rec: dict, gt: bool = True) -> np.ndarray:
    from agentic_humanoids.perception.visualize import draw_markers

    mk = []
    if rec.get("pixel_centroid_uv"):
        mk.append((rec["pixel_centroid_uv"], (255, 230, 0), "mask centroid"))
    uv = (rec.get("estimate") or {}).get("pixel_uv")
    if uv:
        mk.append((uv, (0, 230, 255), "estimate"))
    return draw_markers(img, mk)


def write_perception_trace(frame: Any, result: Any, out_dir: str | Path, *, source: str = "perceive",
                           backend: str | None = None, algorithm: str | None = None, rel_to: str | Path | None = None,
                           jpeg_quality: int = 90, mask_alpha: float = 0.55) -> dict[str, Any]:  # fmt: skip
    """Write the trace files of one perception call (module docstring) and return its record (also ``trace.json``).

    ``files`` and every ``mask_image`` are paths relative to ``rel_to`` (default: ``out_dir``'s parent's parent, i.e.
    the run folder of ``<run>/perception/<call>/``) so a UI can resolve them from the run folder.

    Example: see the module docstring.
    """
    from agentic_humanoids.perception.visualize import draw_markers, project_world

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    base = Path(rel_to) if rel_to is not None else out.parent.parent
    rel = lambda p: Path(p).resolve().relative_to(base.resolve()).as_posix() if Path(p).resolve().is_relative_to(base.resolve()) else Path(p).as_posix()  # noqa: E731
    o = frame.obs
    rgb = np.asarray(o.rgb if o.rgb is not None else np.zeros(o.depth.shape + (3,), np.uint8), np.uint8)
    depth = result.depth if getattr(result, "depth", None) is not None else o.depth
    T_wc = o.T_world_cam
    T_wrb = frame.robot.robot_base_w()
    gt = {g["object_id"]: g["pos_w"] for g in ((frame.extra or {}).get("sim_gt") or {}).get("objects", [])}
    files = {"frame": save_jpeg(rgb, out / "frame.jpg", jpeg_quality), "depth": save_jpeg(_depth_image(depth), out / "depth.jpg", jpeg_quality)}
    overlay = rgb.copy()
    objs = []
    for oid in sorted(result.targets):
        t = result.targets[oid]
        mask = result.masks.get(oid)
        if mask is None:
            mask = np.zeros(o.depth.shape, bool)
        rec = object_trace(oid, mask, depth, o.K, T_wc, T_wrb, target=t, gt_pos_w=gt.get(oid))
        rec |= {"class": t.class_name, "color": t.color_name}
        col = COLOR_RGB.get(t.color_name or "", (230, 40, 230))
        img = _markers(tint((rgb * 0.6).astype(np.uint8), mask, col, mask_alpha), rec)
        if oid in gt:
            img = draw_markers(img, [(project_world(frame, [gt[oid]])[0], (40, 230, 60), "true (eval)")])
        p = save_jpeg(img, out / f"mask_{oid}.jpg", jpeg_quality)
        rec["mask_image"] = rel(p)
        overlay = _markers(tint(overlay, mask, col, mask_alpha), {"pixel_centroid_uv": rec.get("pixel_centroid_uv"),
                                                                  "estimate": rec.get("estimate")})  # fmt: skip
        objs.append(rec)
    files["overlay"] = save_jpeg(overlay, out / "overlay.jpg", jpeg_quality)
    missed = sorted(k for k in gt if k not in result.targets and k in {g.object_id for g in (frame.gt_objects or [])})
    record = {"source": source, "backend": backend or result.backend, "algorithm": algorithm, "frame_id": frame.frame_id,
              "camera": {"name": getattr(frame, "camera_name", None) or "head", "width": int(o.depth.shape[1]),
                         "height": int(o.depth.shape[0]), "K": [_r(row, 3) for row in np.asarray(o.K)],
                         "T_world_cam": pose_dict(T_wc), "T_robot_base_cam": pose_dict(o.T_robot_base_cam),
                         "convention": "opencv (x right, y down, z forward)"},
              "robot_base_world": pose_dict(T_wrb), "objects": objs,
              "errors": [e.message for e in getattr(result, "errors", [])][:20],
              "evaluation": {"evaluation_only": True, "missed_true_objects": missed} if gt else None}  # fmt: skip
    files["trace"] = out / "trace.json"
    record["files"] = {k: rel(v) for k, v in files.items()}
    (out / "trace.json").write_text(json.dumps(record, indent=1, default=str))
    return record
