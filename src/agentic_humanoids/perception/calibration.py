"""Camera calibration / frame-chain validation against simulator ground truth (issue 068). Pure numpy.

Three checks per frame (sim calibration is exact by construction; these validate the conventions):

1. **extrinsics**: ``T_world_cam`` from waist FK vs the simulator's own camera pose (``extra["sim_camera_w"]``,
   Isaac's ``quat_w_ros`` = OpenCV axes) -> translation (mm) and rotation (deg) differences.
2. **wall plane**: wall pixels back-projected with K + ``T_world_cam`` -> signed distance to the GT wall front
   plane (the plane ``protrusion_m`` behind the cap face along the face normal).
3. **cap face**: cap pixels on the face plane -> distance from the GT face centre must stay within the cap radius.
4. **normals** (018.1): renderer normals (camera frame) on wall and cap-face pixels vs the GT wall normal -> angle (deg).

Example:
    >>> from agentic_humanoids.perception.types import PerceptionFrame
    >>> f = PerceptionFrame.synthetic_example()
    >>> r = plane_check(f, "wall_1", f.gt_objects[0].position_w, f.gt_objects[0].normal_w, offset_m=-0.01)
    >>> r["n"] > 0, r["abs_median_mm"] < 0.01
    (True, True)
"""

from __future__ import annotations

import numpy as np

from agentic_humanoids.frames import Pose, quat_angle
from agentic_humanoids.perception.camera import CameraModel
from agentic_humanoids.perception.types import PerceptionFrame


def extrinsics_check(frame: PerceptionFrame) -> dict | None:
    """FK camera pose vs simulator camera pose (None if the frame has no simulator pose).

    Example:
        >>> extrinsics_check(PerceptionFrame.synthetic_example()) is None
        True
    """
    d = frame.extra.get("sim_camera_w")
    if not d:
        return None
    sim = Pose.from_dict(d)
    fk = frame.obs.T_world_cam
    return {"pos_mm": round(1000.0 * float(np.linalg.norm(fk.pos - sim.pos)), 3),
            "rot_deg": round(float(np.degrees(quat_angle(fk.quat, sim.quat))), 4)}


def _points(frame: PerceptionFrame, mask: np.ndarray) -> np.ndarray:
    o = frame.obs
    valid = mask & np.isfinite(o.depth) & (o.depth > 0)
    rows, cols = np.nonzero(valid)
    cam = CameraModel.from_K(o.K, o.width, o.height)
    return o.T_world_cam.apply(cam.backproject_pixels(rows, cols, o.depth[rows, cols]))


def plane_check(frame: PerceptionFrame, object_id: str, point_w, normal_w, offset_m: float) -> dict:
    """Signed distances (mm) of ``object_id`` pixels to the plane through ``point_w + offset_m * normal_w``.

    ``offset_m`` < 0 moves the plane away from the camera (e.g. ``-protrusion_m`` for the wall front behind the cap).

    Example:
        >>> f = PerceptionFrame.synthetic_example()
        >>> r = plane_check(f, "button_1", f.gt_objects[0].position_w, f.gt_objects[0].normal_w, 0.0)
        >>> r["n"], r["abs_median_mm"], r["abs_p95_mm"]
        (36, 0.0, 0.0)
        >>> plane_check(f, "mug_1", [0, 0, 0], [1, 0, 0], 0.0)
        {'n': 0}
    """
    idx = frame.label_index(object_id)
    if idx is None:
        return {"n": 0}
    n = np.asarray(normal_w, float) / np.linalg.norm(normal_w)
    p0 = np.asarray(point_w, float) + offset_m * n
    pts = _points(frame, frame.obs.instance_ids == idx)
    if len(pts) == 0:
        return {"n": 0}
    d = 1000.0 * ((pts - p0) @ n)
    return {"n": int(len(d)), "abs_median_mm": round(float(np.median(np.abs(d))), 3),
            "abs_p95_mm": round(float(np.percentile(np.abs(d), 95)), 3), "mean_mm": round(float(d.mean()), 3)}


def cap_face_check(frame: PerceptionFrame, radius_m: float, face_tol_m: float = 0.002) -> dict:
    """Cap pixels within ``face_tol_m`` of the GT face plane: max radial distance from the GT centre (mm).

    Example:
        >>> cap_face_check(PerceptionFrame.synthetic_example(), 0.08)["max_radial_mm"] < 80.0
        True
    """
    g = frame.gt_objects[0]
    idx = frame.label_index(g.object_id)
    if idx is None:
        return {"n": 0}
    n = np.asarray(g.normal_w, float)
    c = np.asarray(g.position_w, float)
    pts = _points(frame, frame.obs.instance_ids == idx)
    on_face = np.abs((pts - c) @ n) <= face_tol_m
    if not on_face.any():
        return {"n": 0}
    r = pts[on_face] - c
    r = r - np.outer(r @ n, n)
    radial = 1000.0 * np.linalg.norm(r, axis=1)
    return {"n": int(on_face.sum()), "max_radial_mm": round(float(radial.max()), 2),
            "within_radius_frac": round(float((radial <= 1000.0 * radius_m + 2.0).mean()), 4)}


def normals_check(frame: PerceptionFrame, object_ids: tuple[str, ...] = ("wall_1", "button_1")) -> dict:
    """Angle (deg) between the stored camera-frame normals and the GT normal (``gt_objects[0].normal_w``) on the given
    objects' pixels (the button cap face and the wall front share that normal). ``{"n": 0}`` without normals.

    Example:
        >>> f = PerceptionFrame.synthetic_example()
        >>> f.obs.normals = np.zeros((*f.obs.depth.shape, 3), np.float32); f.obs.normals[..., 2] = -1.0   # facing camera
        >>> r = normals_check(f); r["n"] > 0, r["median_deg"]
        (True, 0.0)
    """
    o = frame.obs
    if o.normals is None or not frame.gt_objects:
        return {"n": 0}
    n_gt = o.T_world_cam.inverse().rotate(np.asarray(frame.gt_objects[0].normal_w, float))
    m = np.zeros(o.depth.shape, bool)
    for oid in object_ids:
        idx = frame.label_index(oid)
        if idx is not None:
            m |= o.instance_ids == idx
    nn = o.normals[m & (np.linalg.norm(o.normals, axis=-1) > 0.5)].astype(np.float64)
    if len(nn) == 0:
        return {"n": 0}
    ang = np.degrees(np.arccos(np.clip(nn @ n_gt / np.linalg.norm(nn, axis=1), -1.0, 1.0)))
    return {"n": int(len(ang)), "median_deg": round(float(np.median(ang)), 3),
            "p95_deg": round(float(np.percentile(ang, 95)), 3)}


def calibration_report(frames: list[PerceptionFrame], protrusion_m: float, radius_m: float) -> dict:
    """Aggregate the three checks over frames (p95 / max).

    Example:
        >>> rep = calibration_report([PerceptionFrame.synthetic_example()], 0.01, 0.05)
        >>> rep["frames"], rep["wall_plane_abs_p95_mm_max"] < 0.01
        (1, True)
    """
    ext = [e for e in (extrinsics_check(f) for f in frames) if e]
    walls, caps, norms = [], [], []
    for f in frames:
        g = f.gt_objects[0]
        walls.append(plane_check(f, "wall_1", g.position_w, g.normal_w, -protrusion_m))
        caps.append(cap_face_check(f, radius_m))
        norms.append(normals_check(f))
    w = [x for x in walls if x.get("n")]
    c = [x for x in caps if x.get("n")]
    nr = [x for x in norms if x.get("n")]
    return {
        "frames": len(frames),
        "extrinsics_pos_mm_max": max((e["pos_mm"] for e in ext), default=None),
        "extrinsics_rot_deg_max": max((e["rot_deg"] for e in ext), default=None),
        "wall_plane_abs_median_mm_max": max((x["abs_median_mm"] for x in w), default=None),
        "wall_plane_abs_p95_mm_max": max((x["abs_p95_mm"] for x in w), default=None),
        "cap_max_radial_mm_max": max((x["max_radial_mm"] for x in c), default=None),
        "cap_within_radius_frac_min": min((x["within_radius_frac"] for x in c), default=None),
        "normals_frames": len(nr),
        "normals_median_deg_max": max((x["median_deg"] for x in nr), default=None),
        "normals_p95_deg_max": max((x["p95_deg"] for x in nr), default=None),
    }
