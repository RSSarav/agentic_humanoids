"""Camera perception records of an agent episode (wave6): per-call perception traces and camera completion checks.

``SkillToolEnv`` calls these with a camera perceiver (one with ``last_frame`` / ``last_result``, e.g.
``pick.instruction.SortCameraPerceiver``); nothing here depends on which backend made the masks.

* :func:`trace_perceive` - after ``perceive()``: the frame, the masks and the depth -> 3D numbers of every object
  (``perception.trace.write_perception_trace``) into ``<run>/perception/perceive<k>/``;
* :func:`completion_check` - ``verify_placed(object_id, container_id)``: a workspace-camera frame -> verdict
  (``perception.container_check.check_placed``), evidence image + JSON into ``<run>/perception/check<k>_<obj>_<cont>/``,
  plus the simulator's SortDetector status of the object as an evaluation-only comparison (:func:`gt_inside`).

Records carry run-folder-relative paths; the ``perception_trace`` / ``completion_check`` UI events
(``schemas/ui_events.py``) are built from them by :func:`trace_event_fields` / :func:`check_event_fields`.

Example (completion check on a stand-in perceiver serving the synthetic bucket frame; truth from a stub sim):
    >>> import tempfile
    >>> from agentic_humanoids.perception.config import load_perception_config
    >>> from agentic_humanoids.perception.container_check import synthetic_bucket_frame
    >>> class P:
    ...     pcfg = load_perception_config()
    ...     def workspace_frame(self, hold_s=0.0):
    ...         rgb, d, K, T = synthetic_bucket_frame(True); return {"frame_id": "ws001", "rgb": rgb, "depth": d, "K": K, "T_world_cam": T, "extra": {}}
    >>> class S:
    ...     def sort_result(self): return {"per_object": {"cube_red": {"status": "correct", "container": "bucket_red"}}}
    >>> d = Path(tempfile.mkdtemp())
    >>> r = completion_check(P(), S(), "cube_red", "bucket_red", "red", "red", d / "perception" / "check00", rel_to=d)
    >>> r["verdict"], r["evaluation"]["gt_inside"], r["evaluation"]["agree"], sorted(r["files"])
    ('inside', True, True, ['frame', 'image', 'record'])
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["gt_inside", "trace_perceive", "completion_check", "trace_event_fields", "check_event_fields", "model_view_of_check",
           "summarize_checks", "perceive_errors"]

#: SortDetector statuses that mean "at rest inside a container" (``sim.detectors.sort``)
_INSIDE = ("correct", "swapped")


def gt_inside(sim: Any, object_id: str, container_id: str) -> dict[str, Any] | None:
    """Evaluation only: the simulator SortDetector's status of ``object_id`` now (``gt_status``, ``gt_container``) and
    ``gt_inside``: the SortDetector's geometric inside rule (``ContainerRestDetector.inside``: oriented box within the
    inner walls, above the floor, centre below the rim) for the live pose in ``container_id`` - without its settle
    condition, so an object still rocking right after a release is judged by where it is. Without the live detector
    (a stub sim): ``gt_inside`` = status ``correct`` / ``swapped`` in that container. None without a sort result.

    Example:
        >>> class S:
        ...     def sort_result(self): return {"per_object": {"cube_red": {"status": "on_rim", "container": "bucket_red"}}}
        >>> gt_inside(S(), "cube_red", "bucket_red")
        {'evaluation_only': True, 'gt_status': 'on_rim', 'gt_container': 'bucket_red', 'gt_inside': False, 'gt_rule': 'status'}
    """
    fn = getattr(sim, "sort_result", None)
    res = fn() if callable(fn) else {}
    st = (res or {}).get("per_object", {}).get(object_id)
    if st is None:
        return None
    out = {"evaluation_only": True, "gt_status": st.get("status"), "gt_container": st.get("container"),
           "gt_inside": bool(st.get("status") in _INSIDE and st.get("container") == container_id), "gt_rule": "status"}  # fmt: skip
    det = (getattr(sim, "step_detectors", None) or {}).get("sort")
    objs = sim.objects() if callable(getattr(sim, "objects", None)) else {}
    if det is not None and container_id in getattr(det, "containers", {}) and object_id in getattr(det, "objects", {}) and object_id in objs:
        from agentic_humanoids.sim.detectors.container import ContainerRestDetector

        geo = ContainerRestDetector(det.containers[container_id]["inner_aabb"], det.objects[object_id]["half_extents"], det.ccfg)
        o = objs[object_id]
        out["gt_inside"] = bool(geo.inside(np.asarray(o["pos"], float), np.asarray(o["quat"], float)))
        out["gt_rule"] = "ContainerRestDetector.inside (live pose, no settle condition)"
        out["gt_pos_w"] = [round(float(v), 4) for v in o["pos"]]
    return out


def trace_perceive(perceiver: Any, out_dir: str | Path, rel_to: str | Path, *, source: str = "perceive",
                   info: dict[str, Any] | None = None) -> dict[str, Any] | None:  # fmt: skip
    """Write the trace of the perceiver's last camera frame (``perception.trace``); None when the perceiver has no
    camera frame / result (e.g. the gt perceiver) or artifacts are off (``tools.artifacts.enabled``).

    Example: see ``tests/unit/test_perception_loop.py`` (a stand-in perceiver with a synthetic frame).
    """
    from agentic_humanoids.perception.trace import write_perception_trace

    frame = getattr(perceiver, "last_frame", None)
    res = getattr(getattr(perceiver, "camera", None), "last_result", None) or getattr(perceiver, "last_result", None)
    pcfg = getattr(perceiver, "pcfg", None)
    if frame is None or res is None or pcfg is None or not pcfg.tools.artifacts.enabled:
        return None
    a = pcfg.tools.artifacts
    info = info or {}
    return write_perception_trace(frame, res, out_dir, source=source, backend=info.get("backend"), algorithm=info.get("algorithm"),
                                  rel_to=rel_to, jpeg_quality=a.jpeg_quality, mask_alpha=a.mask_alpha)  # fmt: skip


def completion_check(perceiver: Any, sim: Any, object_id: str, container_id: str, object_color: str, container_color: str,
                     out_dir: str | Path, *, rel_to: str | Path, trigger: str = "verify_placed") -> dict[str, Any]:  # fmt: skip
    """One camera completion check (module docstring); returns the record (also ``check.json``).

    Example: see the module docstring.
    """
    from agentic_humanoids.perception.container_check import check_overlay, check_placed
    from agentic_humanoids.perception.trace import save_jpeg

    pcfg = perceiver.pcfg
    vc, ac = pcfg.tools.verify_placed, pcfg.tools.artifacts
    f = perceiver.workspace_frame(vc.hold_s)
    r = check_placed(f["rgb"], f["depth"], f["K"], f["T_world_cam"], object_color, container_color, vc)
    out, base = Path(out_dir), Path(rel_to)
    rel = lambda p: Path(p).resolve().relative_to(base.resolve()).as_posix()  # noqa: E731
    title = f"{object_id} in {container_id}? ({trigger})"
    files = {"image": save_jpeg(check_overlay(f["rgb"], f["K"], f["T_world_cam"], r, title, ac.mask_alpha), out / "check.jpg", ac.jpeg_quality),
             "frame": save_jpeg(f["rgb"], out / "frame.jpg", ac.jpeg_quality)}  # fmt: skip
    ev = gt_inside(sim, object_id, container_id)
    if ev is not None:
        ev["agree"] = None if r["inside"] is None else bool(r["inside"] == ev["gt_inside"])
    rec = {"object_id": object_id, "container_id": container_id, "trigger": trigger, "camera": getattr(pcfg.workspace_camera, "name", None),
           "frame_id": f["frame_id"], "camera_extra": f.get("extra"),
           **{k: v for k, v in r.items() if not k.startswith("_")}, "evaluation": ev}  # fmt: skip
    files["record"] = out / "check.json"
    rec["files"] = {k: rel(v) for k, v in files.items()}
    (out / "check.json").write_text(json.dumps(rec, indent=1, default=str))
    return rec


def model_view_of_check(rec: dict[str, Any]) -> dict[str, Any]:
    """What the agent sees of a completion check: verdict, reason, method, camera and the measured counts (never the
    ``evaluation`` block).

    Example:
        >>> sorted(model_view_of_check({"verdict": "inside", "reason": "r", "evaluation": {"gt_inside": True}, "object": {}}))
        ['camera', 'container', 'method', 'object', 'reason', 'verdict']
    """
    keep = ("verdict", "reason", "method", "camera")
    v = {k: rec.get(k) for k in keep}
    c = rec.get("container") or {}
    v["container"] = {k: c.get(k) for k in ("center_xy", "opening_size", "rim_z", "floor_z") if k in c}
    v["object"] = {k: (rec.get("object") or {}).get(k) for k in ("n_inside", "n_elsewhere", "elsewhere_median_world")
                   if k in (rec.get("object") or {})}  # fmt: skip
    return v


def trace_event_fields(rec: dict[str, Any], call: int) -> dict[str, Any]:
    """``perception_trace`` event fields of a trace record.

    Example:
        >>> f = trace_event_fields({"source": "perceive", "backend": "hsv_ransac", "objects": [{"object_id": "cube_red"}]}, 2)
        >>> f["call"], f["n_objects"], f["backend"]
        (2, 1, 'hsv_ransac')
    """
    keys = ("source", "backend", "algorithm", "frame_id", "files", "camera", "robot_base_world", "objects", "errors")
    out = {k: rec[k] for k in keys if rec.get(k) is not None}
    return out | {"call": int(call), "n_objects": len(rec.get("objects") or [])}


def check_event_fields(rec: dict[str, Any]) -> dict[str, Any]:
    """``completion_check`` event fields of a check record.

    Example:
        >>> check_event_fields({"object_id": "c", "container_id": "b", "trigger": "t", "verdict": "unsure", "x": 1})
        {'object_id': 'c', 'container_id': 'b', 'trigger': 't', 'verdict': 'unsure'}
    """
    keys = ("object_id", "container_id", "trigger", "verdict", "reason", "method", "camera", "files", "container", "object", "evaluation")
    return {k: rec[k] for k in keys if rec.get(k) is not None}


def summarize_checks(checks: list[dict[str, Any]]) -> dict[str, Any]:
    """Counts of completion checks by trigger: n, verdicts, agreement with the SortDetector (evaluation only).

    Example:
        >>> summarize_checks([{"trigger": "after_place", "verdict": "inside", "evaluation": {"agree": True}},
        ...                   {"trigger": "after_place", "verdict": "unsure", "evaluation": {"agree": None}}])
        {'after_place': {'n': 2, 'verdicts': {'inside': 1, 'unsure': 1}, 'agree': 1, 'disagree': 0, 'unsure': 1}}
    """
    out: dict[str, Any] = {}
    for c in checks:
        d = out.setdefault(c.get("trigger"), {"n": 0, "verdicts": {}, "agree": 0, "disagree": 0, "unsure": 0})
        d["n"] += 1
        d["verdicts"][c.get("verdict")] = d["verdicts"].get(c.get("verdict"), 0) + 1
        a = (c.get("evaluation") or {}).get("agree")
        d["agree" if a is True else "disagree" if a is False else "unsure"] += 1
    return out


def perceive_errors(traces: list[dict[str, Any]]) -> dict[str, Any]:
    """Centroid errors (mm, evaluation only) of every object of every perceive trace: per call and p50 / p95 / max.

    Example:
        >>> perceive_errors([{"objects": [{"object_id": "a", "evaluation": {"err_mm": 1.0}}, {"object_id": "b", "evaluation": {"err_mm": 3.0}}]}])
        {'per_call': [{'a': 1.0, 'b': 3.0}], 'n': 2, 'p50_mm': 2.0, 'p95_mm': 2.9, 'max_mm': 3.0}
    """
    per = [{o["object_id"]: (o.get("evaluation") or {}).get("err_mm") for o in t.get("objects", [])} for t in traces]
    v = [x for d in per for x in d.values() if x is not None]
    if not v:
        return {"per_call": per, "n": 0}
    return {"per_call": per, "n": len(v), "p50_mm": round(float(np.percentile(v, 50)), 2),
            "p95_mm": round(float(np.percentile(v, 95)), 2), "max_mm": round(float(max(v)), 2)}  # fmt: skip
