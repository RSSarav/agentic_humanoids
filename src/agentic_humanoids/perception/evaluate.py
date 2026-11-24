"""Per-object 3D error of a backend against ground truth, and aggregation (issues 070/154). Pure numpy.

Each GT object is matched to the estimate of the same class nearest in 3D. The error is split in the camera frame
into **depth** (along the optical axis) and **lateral** (perpendicular) components, which is what separates depth
error from 2D detection error in the R5 factorial. A GT object without an estimate counts as a miss.

Example:
    >>> import numpy as np
    >>> from agentic_humanoids.perception.types import PerceptionFrame
    >>> from agentic_humanoids.perception.backends import make_backend
    >>> from agentic_humanoids.perception.config import load_perception_config
    >>> f = PerceptionFrame.synthetic_example()
    >>> r = make_backend(load_perception_config(["localize.min_pixels=10"]), "oracle").observe_detailed(f)
    >>> row = object_errors(r, f)[0]
    >>> row["detected"], row["err_mm"] < 1.0
    (True, True)
    >>> aggregate([row])["detection_rate"]
    1.0
"""

from __future__ import annotations

import numpy as np

from agentic_humanoids.frames import Pose
from agentic_humanoids.perception.backends.base import PerceptionResult
from agentic_humanoids.perception.types import PerceptionFrame


def object_errors(result: PerceptionResult, frame: PerceptionFrame) -> list[dict]:
    """One row per GT object: detected flag, 3D / depth / lateral error (mm), normal error (deg), latency.

    Example:
        >>> from agentic_humanoids.schemas.scene import SceneGraph
        >>> f = PerceptionFrame.synthetic_example()
        >>> object_errors(PerceptionResult(backend="x", frame_id="f", scene_graph=SceneGraph(stamp_s=0)), f)[0]["detected"]
        False
    """
    T_cw: Pose = frame.obs.T_world_cam.inverse()
    rows = []
    for g in frame.gt_objects:
        gp = np.asarray(g.position_w, float)
        cands = [o for o in result.objects.values() if o["class_name"] == g.class_name]
        row: dict = {"frame_id": frame.frame_id, "source": frame.source, "backend": result.backend,
                     "object_id": g.object_id, "detected": False, "latency_ms": result.latency_ms,
                     "cell": frame.extra.get("cell")}
        if cands:
            best = min(cands, key=lambda o: float(np.linalg.norm(np.asarray(o["position_w"]) - gp)))
            ep = np.asarray(best["position_w"], float)
            d_cam = T_cw.rotate(ep - gp)
            row.update(detected=True, err_mm=1000.0 * float(np.linalg.norm(ep - gp)),
                       depth_err_mm=1000.0 * float(d_cam[2]), lateral_err_mm=1000.0 * float(np.hypot(d_cam[0], d_cam[1])),
                       err_xyz_mm=[round(1000.0 * float(v), 2) for v in ep - gp], confidence=best.get("confidence"),
                       n_points=best.get("n_points"), color_name=best.get("color_name"))
            if best.get("normal_w") is not None:
                c = float(np.clip(np.dot(best["normal_w"], g.normal_w) / np.linalg.norm(best["normal_w"]), -1.0, 1.0))
                row["normal_err_deg"] = float(np.degrees(np.arccos(c)))
        rows.append(row)
    return rows


def _stats(v: list[float]) -> dict:
    if not v:
        return {"n": 0}
    a = np.asarray(v, float)
    return {"n": int(len(a)), "median": round(float(np.median(a)), 2), "p95": round(float(np.percentile(a, 95)), 2),
            "max": round(float(a.max()), 2), "mean": round(float(a.mean()), 2)}


def aggregate(rows: list[dict]) -> dict:
    """Detection rate + median/p95/max of 3D, |depth|, lateral and normal errors over rows.

    Example:
        >>> aggregate([{"detected": True, "err_mm": 2.0, "depth_err_mm": -1.0, "lateral_err_mm": 1.0, "latency_ms": 5},
        ...            {"detected": False, "latency_ms": 7}])["err_mm"]["median"]
        2.0
    """
    det = [r for r in rows if r.get("detected")]
    return {
        "n_objects": len(rows),
        "detection_rate": round(len(det) / len(rows), 4) if rows else 0.0,
        "err_mm": _stats([r["err_mm"] for r in det]),
        "abs_depth_err_mm": _stats([abs(r["depth_err_mm"]) for r in det]),
        "depth_bias_mm": round(float(np.mean([r["depth_err_mm"] for r in det])), 2) if det else None,
        "lateral_err_mm": _stats([r["lateral_err_mm"] for r in det]),
        "normal_err_deg": _stats([r["normal_err_deg"] for r in det if "normal_err_deg" in r]),
        "latency_ms": _stats([r["latency_ms"] for r in rows]),
    }
