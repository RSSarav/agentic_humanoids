"""Data side of the run viewer: read one ``runs/real/<run>`` folder and prepare what ``real.viewer`` shows.

Nothing here renders video or HTML. Every function tolerates a missing file (a run that stopped early still gets a
page). Motions are plain dicts ``{q (T,29) MuJoCo order, root_pos (T,3), root_quat (T,4) wxyz, fps}`` as the render
module takes them.

Example:
    >>> import numpy as np
    >>> m = reference_motion({"joint_pos": np.zeros((4, 29)), "body_pos_w": np.zeros((4, 14, 3)),
    ...                       "body_quat_w": np.tile([1.0, 0, 0, 0], (4, 14, 1))})
    >>> m["q"].shape, m["fps"]
    ((4, 29), 50.0)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["load_run", "segmentation_overlay", "depth_image", "reference_motion", "logged_motion", "scene_objects",
           "DEPLOY_HZ"]  # fmt: skip

#: rows per second of the deploy's CSV logs (one per 20 ms control tick)
DEPLOY_HZ = 50.0


def _json(p: Path) -> Any:
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def load_run(run_dir: str | Path, step: str = "step0") -> dict[str, Any]:
    """Everything the viewer reads from a run folder; missing pieces are ``None``.

    Keys: ``run``, ``summary``, ``plan``, ``result`` (API-3), ``gate``, ``review``, ``observation`` (rgb/depth dict),
    ``arrays`` (exported SONIC arrays), ``motion`` (API-1 output, ``CanonicalMotion``), ``gate_logs`` / ``real_logs``
    (deploy CSV folders), ``sim_log`` (text), ``check_image`` (path).

    Example:
        >>> import tempfile
        >>> r = load_run(tempfile.mkdtemp())
        >>> r["summary"], r["arrays"], r["gate_logs"]
        (None, None, None)
    """
    run = Path(run_dir)
    st = run / step
    out: dict[str, Any] = {"run": run, "summary": _json(run / "summary.json"), "plan": _json(st / "plan.json"),
                           "result": _json(run / "api3" / "result.json"), "gate": _json(st / "sim_gate" / "gate.json"),
                           "review": _json(st / "real_review.json"), "observation": None, "arrays": None,
                           "motion": None, "sim_log": None}  # fmt: skip
    if out["gate"] is None:
        out["gate"] = _json(run / "gate.json")  # the workstation copy made by g1_task.sh plan
    obs = run / "api3" / "observation.npz"
    if obs.exists():
        with np.load(obs) as d:
            out["observation"] = {k: d[k] for k in ("rgb", "depth") if k in d.files}
    if (st / "sonic_arrays.npz").exists():
        with np.load(st / "sonic_arrays.npz") as d:
            out["arrays"] = {k: d[k] for k in d.files}
    mp = ((out["plan"] or {}).get("api1") or {}).get("motion_path")
    if mp:
        from agentic_humanoids.real.config import REPO_ROOT
        from agentic_humanoids.schemas.motion import load_npz

        cands = [Path(mp), REPO_ROOT / mp, run.parent.parent.parent / mp, st / "api1" / Path(mp).parent.name / "motion.npz"]
        hit = next((c for c in cands if c.exists()), None)
        out["motion"] = load_npz(hit) if hit else None
    out["gate_logs"] = st / "sim_gate" / "deploy" if (st / "sim_gate" / "deploy" / "q.csv").exists() else None
    out["real_logs"] = st / "robot_logs" if (st / "robot_logs" / "q.csv").exists() else None
    if (st / "sim_gate" / "sim.log").exists():
        out["sim_log"] = (st / "sim_gate" / "sim.log").read_text(errors="replace")
    ci = run / "perception_check.png"
    out["check_image"] = ci if ci.exists() else None
    return out


def segmentation_overlay(rgb: np.ndarray, colour: str, cfg: Any) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """The HSV grounder's mask of ``colour`` tinted on the image, detections boxed; returns ``(image, detections)``.

    Same grounder and thresholds as planning (``RealTabletopPerceiver``: ``interop`` hsv settings + the real config's
    ``perception.interop_overrides``). Detections: ``{"box": [x0, y0, x1, y1], "pixels": n, "score": s}``, largest first.

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> rgb = np.full((60, 80, 3), 120, np.uint8); rgb[20:40, 30:50] = (220, 40, 30)
        >>> img, dets = segmentation_overlay(rgb, "red", load_real_config())
        >>> img.shape, len(dets), dets[0]["pixels"] > 300
        ((60, 80, 3), 1, True)
    """
    from agentic_humanoids.perception.visualize import draw_markers
    from agentic_humanoids.real.runtime import colour_parts, union_grounder

    g = union_grounder(cfg.model_copy(update={"perception": cfg.perception.model_copy(update={"objects": {"_": colour}})}))
    colour = colour_parts(colour)[0]
    rgb = np.asarray(rgb, np.uint8)
    mask = g.color_mask(rgb, colour)
    img = rgb.astype(np.float32)
    img[mask] = 0.45 * img[mask] + 0.55 * np.array([255.0, 0.0, 255.0])
    img[~mask] *= 0.55
    dets = []
    for d in g.ground(rgb, colour):
        if d.box is None:
            continue
        px = 0 if d.mask is None else int(np.asarray(d.mask).sum())
        dets.append({"box": [round(float(v), 1) for v in d.box], "pixels": px, "score": round(float(d.score), 3)})
    out = draw_markers(img.clip(0, 255).astype(np.uint8), [], [(d["box"], (0, 255, 120)) for d in dets])
    return out, dets


def depth_image(depth: np.ndarray, near_m: float = 0.2, far_m: float = 2.0) -> np.ndarray:
    """Depth (m) as an RGB image: near = warm, far = cool, invalid (0 / NaN) = black.

    Example:
        >>> im = depth_image(np.array([[0.0, 0.2], [1.1, 2.0]], np.float32))
        >>> im.shape, im[0, 0].tolist()
        ((2, 2, 3), [0, 0, 0])
    """
    d = np.asarray(depth, np.float32)
    ok = np.isfinite(d) & (d > 0)
    t = np.clip((np.where(ok, d, far_m) - near_m) / (far_m - near_m), 0.0, 1.0)
    rgb = np.stack([1.0 - t, 1.0 - np.abs(2 * t - 1.0), t], axis=-1) * 255.0  # red -> green -> blue
    rgb[~ok] = 0.0
    return rgb.astype(np.uint8)


def reference_motion(arrays: dict[str, np.ndarray], fps: float = DEPLOY_HZ) -> dict[str, Any]:
    """The exported SONIC reference (what the robot tracks) as a render motion: joints to MuJoCo order, root = body 0.

    Example: see the module doc.
    """
    from agentic_humanoids.schemas.g1 import MJ_FROM_IL

    return {"q": np.asarray(arrays["joint_pos"], float)[:, MJ_FROM_IL], "root_pos": np.asarray(arrays["body_pos_w"][:, 0], float),
            "root_quat": np.asarray(arrays["body_quat_w"][:, 0], float), "fps": float(fps)}  # fmt: skip


def _yaw_removed(quat_wxyz: np.ndarray) -> np.ndarray:
    """Rotate all IMU quaternions by the inverse of the first one's yaw (the IMU heading is arbitrary)."""
    from agentic_humanoids.frames import mat_to_quat, quat_to_mat

    q = np.asarray(quat_wxyz, float)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    R0 = quat_to_mat(q[0])
    y = np.arctan2(R0[1, 0], R0[0, 0])
    c, s = np.cos(-y), np.sin(-y)
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return np.array([mat_to_quat(Rz @ quat_to_mat(v)) for v in q])


def logged_motion(deploy_dir: str | Path, ref: dict[str, Any], pre_start_s: float = 3.0) -> dict[str, Any] | None:
    """Measured motion from a deploy log folder, aligned with ``ref`` (reference frame i = log row ``start + i``).

    Returns ``{"executed", "reference", "start_row", "t0_s", "markers"}`` or ``None`` if the motion never played.
    ``executed``: measured joints (``q.csv``) and pelvis orientation (``base_quat.csv``, first heading removed); the
    pelvis *position* is not logged, so it is taken from the reference (the plan keeps it still). ``reference``: the
    reference on the same clock, held at frame 0 before the start. Both start ``pre_start_s`` before "T" (or at the
    first logged row). ``markers``: ``{"]": s, "T": s}`` on that clock ("]" = first non-zero policy action).

    Example (a deploy log folder is needed)::

        m = logged_motion("runs/real/<run>/step0/sim_gate/deploy", reference_motion(arrays))
        m["executed"]["q"].shape == m["reference"]["q"].shape        # True
    """
    from agentic_humanoids.real.sim_gate import load_deploy_csv

    d = Path(deploy_dir)
    q = load_deploy_csv(d / "q.csv")
    playing = load_deploy_csv(d / "motion_playing.csv")[:, 0]
    n = min(len(q), len(playing))
    starts = np.flatnonzero(np.diff((playing[:n] > 0.5).astype(int)) == 1) + 1
    if len(starts) == 0:
        return None
    s = int(starts[0])
    a = max(0, s - int(round(pre_start_s * DEPLOY_HZ)))
    T = len(ref["q"])
    e = min(n, s + T)
    idx = np.clip(np.arange(a, e) - s, 0, T - 1)  # reference frame per log row (held at 0 before T)
    bq_path = d / "base_quat.csv"
    bq = load_deploy_csv(bq_path)[a:e] if bq_path.exists() else np.tile([1.0, 0.0, 0.0, 0.0], (e - a, 1))
    executed = {"q": q[a:e], "root_pos": ref["root_pos"][idx], "root_quat": _yaw_removed(bq), "fps": DEPLOY_HZ}
    reference = {"q": ref["q"][idx], "root_pos": ref["root_pos"][idx], "root_quat": ref["root_quat"][idx], "fps": DEPLOY_HZ}
    markers = {"T": (s - a) / DEPLOY_HZ}
    if (d / "action.csv").exists():
        act = load_deploy_csv(d / "action.csv")
        on = np.flatnonzero(np.abs(act[: n]).max(1) > 1e-6)
        if len(on) and a <= on[0] < e:
            markers["]"] = (int(on[0]) - a) / DEPLOY_HZ
    return {"executed": executed, "reference": reference, "start_row": s, "t0_s": a / DEPLOY_HZ, "markers": markers}


def scene_objects(plan: dict[str, Any] | None, table_size_m: tuple[float, float] = (0.6, 1.0)) -> list[dict[str, Any]]:
    """Render-module scene objects for a plan: the detected box (measured pose/size) and a table slab at its height.

    The table's height comes from perception; its footprint is only drawn (``table_size_m``), starting at the box's
    near face.

    Example:
        >>> objs = scene_objects({"box_center": [0.37, -0.15, 0.95], "box_extents_m": [0.1, 0.1, 0.1],
        ...                       "box_yaw_rad": 0.0, "table_z_m": 0.9})
        >>> [o["name"] for o in objs], objs[1]["pos"]
        (['box', 'table'], [0.62, -0.15, 0.885])
    """
    if not plan or plan.get("box_center") is None:
        return []
    c = [float(v) for v in plan["box_center"]]
    ext = [float(v) for v in (plan.get("box_extents_m") or [0.1, 0.1, 0.1])]
    yaw = float(plan.get("box_yaw_rad") or 0.0)
    objs = [{"name": "box", "type": "box", "pos": c, "size": [v / 2 for v in ext], "rgba": [0.95, 0.35, 0.15, 1.0],
             "quat": [float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2))]}]  # fmt: skip
    if plan.get("table_z_m") is not None:
        tz, (dx, dy) = float(plan["table_z_m"]), table_size_m
        objs.append({"name": "table", "type": "box", "pos": [round(c[0] - ext[0] / 2 + dx / 2, 4), c[1], round(tz - 0.015, 4)],
                     "size": [dx / 2, dy / 2, 0.015], "rgba": [0.55, 0.42, 0.3, 1.0]})  # fmt: skip
    return objs
