#!/usr/bin/env python
"""P1: per-object centroid error of camera backends vs the simulator ground truth on the static sort captures
(``scripts/perception/capture_sort_frames.py``). Every backend sees the same pixels; each frame runs the tabletop
pipeline (``perception.localize_tabletop``) with the sort's perception config (cube metadata, head-camera preset).

Per ground-truth cube: ``detected_id`` (an estimate with the same id, i.e. class + colour read correctly),
``err_mm`` (that estimate's centre vs the cube centre), ``nearest_mm`` (the nearest estimate of the class, whatever
its id), ``reachable`` (scene graph flag). Writes ``<out>/rows.jsonl`` and ``<out>/summary.json`` (per backend:
frames, cubes, id detection rate, error p50 / p95 / max, false ids).

Usage (learned needs a GPU for OWLv2 / SAM 2.1 / Depth Anything):
    scripts/remote/clifford/run_job.sh 5 logs/p1_eval.log env PYTHONPATH=src .envs/sonic/bin/python scripts/perception/eval_sort_frames.py --frames runs/perception/sort/rtx/frames --out runs/perception/sort/eval --backends oracle hsv_ransac learned

Example summary entry (measured, the perception README's P1 table):
    {"oracle": {"frames": 18, "cubes": 54, "detected_id": 54, "err_mm": {"p50": 0.53, "p95": 0.57, "max": 0.59, ...}, ...}}
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))


def stats(v: list[float]) -> dict | None:
    """p50 / p95 / max / mean of a list (None when empty).

    Example:
        >>> stats([1.0, 2.0, 3.0])
        {'n': 3, 'p50': 2.0, 'p95': 2.9, 'max': 3.0, 'mean': 2.0}
    """
    if not v:
        return None
    a = np.asarray(v, float)
    return {"n": len(v), "p50": round(float(np.percentile(a, 50)), 2), "p95": round(float(np.percentile(a, 95)), 2),
            "max": round(float(a.max()), 2), "mean": round(float(a.mean()), 2)}


def frame_rows(frame, cfg, backend: str, backend_obj=None) -> tuple[list[dict], dict]:
    """Per-cube rows of one frame and one backend (module doc) plus frame info (false ids, errors, latency).

    Example (synthetic tabletop frame, gt backend: zero error):
        >>> from agentic_humanoids.perception.localize_tabletop import load_perception_config, synthetic_tabletop_frame
        >>> c = load_perception_config(["camera.width=320", "camera.height=240", "camera.fx=307.5", "camera.fy=307.5",
        ...                             "camera.cx=160", "camera.cy=120", "tabletop.reachability=false"])
        >>> rows, info = frame_rows(synthetic_tabletop_frame(3, c), c, "gt")
        >>> sorted((r["object_id"], r["detected_id"], r["err_mm"]) for r in rows)
        [('ball_green', True, 0.0), ('box_blue', True, 0.0), ('mug_red', True, 0.0)]
    """
    from agentic_humanoids.perception.localize_tabletop import localize_tabletop

    t0 = time.perf_counter()
    r = localize_tabletop(frame, cfg, backend_obj if backend_obj is not None else backend)
    ms = 1000.0 * (time.perf_counter() - t0)
    gt = [o for o in frame.extra["sim_gt"]["objects"] if o["class_name"] in cfg.tabletop.graspable_classes]
    gt_ids = {o["object_id"] for o in gt}
    reach = {o.object_id: o.reachable for o in r.scene_graph.objects}
    rows = []
    for o in gt:
        p = np.asarray(o["pos_w"], float)
        t = r.targets.get(o["object_id"])
        same = [x for x in r.targets.values() if x.class_name == o["class_name"]]
        near = min((float(np.linalg.norm(np.asarray(x.center_w) - p)) for x in same), default=None)
        rows.append({"frame": frame.frame_id, "backend": backend, "object_id": o["object_id"], "class_name": o["class_name"],
                     "detected_id": t is not None, "err_mm": None if t is None else round(1000 * float(np.linalg.norm(np.asarray(t.center_w) - p)), 2),
                     "nearest_mm": None if near is None else round(1000 * near, 2), "reachable": reach.get(o["object_id"]),
                     "yaw_est_rad": None if t is None or t.yaw_rad is None else round(float(t.yaw_rad), 4)})  # fmt: skip
    info = {"frame": frame.frame_id, "backend": backend, "ids": sorted(r.targets), "false_ids": sorted(set(r.targets) - gt_ids),
            "errors": [e.message for e in r.errors][:8], "latency_ms": round(ms, 1)}  # fmt: skip
    return rows, info


def summarize(rows: list[dict], infos: list[dict]) -> dict:
    """Per-backend summary of :func:`frame_rows` output.

    Example:
        >>> s = summarize([{"backend": "gt", "detected_id": True, "err_mm": 1.0, "nearest_mm": 1.0, "reachable": True}],
        ...               [{"backend": "gt", "false_ids": [], "latency_ms": 5.0}])
        >>> s["gt"]["detected_id"], s["gt"]["err_mm"]["p50"]
        (1, 1.0)
    """
    out: dict[str, dict] = {}
    for b in sorted({r["backend"] for r in rows}):
        rr = [r for r in rows if r["backend"] == b]
        ii = [i for i in infos if i["backend"] == b]
        out[b] = {"frames": len(ii), "cubes": len(rr), "detected_id": sum(r["detected_id"] for r in rr),
                  "err_mm": stats([r["err_mm"] for r in rr if r["err_mm"] is not None]),
                  "nearest_mm": stats([r["nearest_mm"] for r in rr if r["nearest_mm"] is not None]),
                  "false_ids": sum(len(i["false_ids"]) for i in ii),
                  "reachable_true": sum(1 for r in rr if r["reachable"] is True),
                  "latency_ms": stats([i["latency_ms"] for i in ii])}  # fmt: skip
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backends", nargs="*", default=["oracle", "learned", "hsv_ransac"])
    ap.add_argument("--set", nargs="*", default=[], help="pick config overrides")
    ap.add_argument("--pset", nargs="*", default=[], help="perception config overrides")
    a = ap.parse_args()

    from agentic_humanoids.orchestrator.pick.config import load_pick_config
    from agentic_humanoids.orchestrator.pick.instruction import sort_perception_config
    from agentic_humanoids.orchestrator.pick.scenes import task_scene
    from agentic_humanoids.perception.backends import make_backend
    from agentic_humanoids.perception.types import PerceptionFrame

    pcfg = load_pick_config(a.set)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    infos: list[dict] = []
    files = sorted(Path(a.frames).glob("*.npz"))
    cache: dict[tuple, tuple] = {}
    for fp in files:
        f = PerceptionFrame.load(fp)
        L = int(f.extra.get("layout", 0))
        for b in a.backends:
            if (L, b) not in cache:
                cfg = sort_perception_config(task_scene(pcfg, f.extra.get("task", "t200_sort"), layout=L), pcfg, b, a.pset)
                cache[(L, b)] = (cfg, make_backend(cfg, b))
            cfg, bo = cache[(L, b)]
            try:
                rr, info = frame_rows(f, cfg, b, bo)
            except Exception as e:  # noqa: BLE001 - a backend failure is a result, not a crash
                rr = [{"frame": f.frame_id, "backend": b, "object_id": None, "detected_id": False, "err_mm": None,
                       "nearest_mm": None, "reachable": None}]  # fmt: skip
                info = {"frame": f.frame_id, "backend": b, "ids": [], "false_ids": [], "errors": [f"{type(e).__name__}: {e}"[:300]],
                        "latency_ms": None}  # fmt: skip
            rows += rr
            infos.append(info)
            print(json.dumps({"event": "frame", **info, "err_mm": {r["object_id"]: r["err_mm"] for r in rr}}), flush=True)
    with open(out / "rows.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    with open(out / "frames.jsonl", "w") as fh:
        for i in infos:
            fh.write(json.dumps(i) + "\n")
    summ = summarize(rows, [i for i in infos if i.get("latency_ms") is not None] or infos)
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps({"event": "summary", **summ}), flush=True)


if __name__ == "__main__":
    main()
