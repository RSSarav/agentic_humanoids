#!/usr/bin/env python
"""Add ``sensor_call`` events (the chat's inline sensor cards) to a recorded run, from a recorded camera frame.

For a run recorded before ``sensor_call`` existed, or with gt perception: the chosen ``perception_result`` events
(default: the first, the loop's look at the untouched table) get a camera ``sensor_call`` built from a recorded
robot head-camera frame (``perception.types.PerceptionFrame`` ``.npz``, e.g. the P1 RTX captures
``runs/perception/sort/rtx/frames/L<layout>_s<seed>.npz``): the configured camera backend (default ``hsv_ransac``)
runs on its pixels through the same ``perception.localize_tabletop`` the live sort uses, and the event carries the
image, the backend's masks, their boxes, the projected 3D estimates and the robot_base positions (overlays drawn by
the page). Every other ``perception_result`` gets the sensor card of what the run really used (its scene graph:
``sim_scene_graph``, privileged). The camera card states where its frame came from (``values.frame_source``) and the
error of each estimate vs the simulator (``values.eval_err_mm``, evaluation only).

Writes a NEW run folder (events + state copied, video / calls linked, ``sensors/`` images, ``sensor_calls_backfill.json``);
refuses an ``--out`` that is the run or already holds events. CPU only (``hsv_ransac`` / ``oracle``).

Usage:
    PYTHONPATH=src .envs/sonic/bin/python scripts/ui/add_sensor_calls.py --run runs/ui/<run> \\
        --frame runs/perception/sort/rtx/frames/L0_s0.npz --out runs/ui/<new run>
    PYTHONPATH=src .envs/sonic/bin/python scripts/ui/serve.py --replay runs/ui/<new run>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))


def tabletop_masks(frame: Any, cfg: Any, backend: Any) -> dict[str, np.ndarray]:
    """Object masks of a sensing backend on one frame: the same ``candidates`` calls ``localize_tabletop`` makes
    (graspable classes; the oracle backend: every labelled object of those classes).

    Example:
        >>> from agentic_humanoids.perception.localize_tabletop import load_perception_config, synthetic_tabletop_frame
        >>> from agentic_humanoids.perception.backends import make_backend
        >>> c = load_perception_config(["camera.width=320", "camera.height=240", "camera.fx=307.5", "camera.fy=307.5",
        ...                             "camera.cx=160", "camera.cy=120", "tabletop.reachability=false"])
        >>> sorted(tabletop_masks(synthetic_tabletop_frame(3, c), c, make_backend(c, "oracle")))
        ['ball_green', 'box_blue', 'mug_red']
    """
    from agentic_humanoids.perception.backends.sensing import SensingBackend

    b = backend if isinstance(backend, SensingBackend) else backend.tabletop_backend()
    tc = cfg.tabletop
    if b.mask_source == "oracle":
        cands = [c for c in b.candidates(frame, None) if c.class_name in tc.graspable_classes]
    else:
        cands = [c for cls in tc.graspable_classes for c in b.candidates(frame, cls)]
    return {c.object_id: c.mask for c in cands}


def camera_call(frame: Any, cfg: Any, backend_name: str, run_dir: Path, tool: str, frame_source: str,
                request: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:  # fmt: skip
    """``(sensor_call fields, report)`` of one recorded frame: ``localize_tabletop`` with ``backend_name``, its masks,
    the robot_base positions of its scene graph, and the error of each estimate vs the simulator (evaluation only).

    Example:
        >>> import tempfile
        >>> from agentic_humanoids.perception.localize_tabletop import load_perception_config, synthetic_tabletop_frame
        >>> c = load_perception_config(["camera.width=320", "camera.height=240", "camera.fx=307.5", "camera.fy=307.5",
        ...                             "camera.cx=160", "camera.cy=120", "tabletop.reachability=false"])
        >>> f, rep = camera_call(synthetic_tabletop_frame(3, c), c, "oracle", Path(tempfile.mkdtemp()), "perceive", "synthetic")
        >>> sorted({o["type"] for o in f["media"][0]["overlays"]}), rep["ids"]
        (['box', 'mask', 'point', 'text'], ['ball_green', 'box_blue', 'mug_red'])
    """
    from agentic_humanoids.orchestrator.sensor_calls import camera_sensor_call, tabletop_objects
    from agentic_humanoids.perception.backends import make_backend
    from agentic_humanoids.perception.localize_tabletop import localize_tabletop

    bo = make_backend(cfg, backend_name)
    t0 = time.perf_counter()
    r = localize_tabletop(frame, cfg, bo)
    dt = time.perf_counter() - t0
    masks = {k: m for k, m in tabletop_masks(frame, cfg, bo).items() if k in r.targets}
    rb = {o.object_id: [round(float(v), 4) for v in o.centroid] for o in r.scene_graph.objects}
    objs = tabletop_objects(r, frame, cfg, rb)
    gt = {o["object_id"]: o["pos_w"] for o in ((frame.extra or {}).get("sim_gt") or {}).get("objects", [])}
    err = {k: round(1000 * float(np.linalg.norm(np.asarray(t.center_w) - np.asarray(gt[k]))), 1) for k, t in r.targets.items() if k in gt}
    values = {"frame_source": frame_source, "eval_err_mm": err or None, "warnings": [e.message for e in r.errors][:6] or None}
    fields = camera_sensor_call(frame, tool, objs, run_dir, backend=backend_name, request=request, masks=masks, duration_s=dt,
                                summary=f"{len(objs)} objects found by {backend_name} in the head-camera frame",
                                caption=f"head camera RGB ({frame.frame_id})", values={k: v for k, v in values.items() if v is not None})  # fmt: skip
    return fields, {"ids": sorted(r.targets), "eval_err_mm": err, "latency_ms": round(1000 * dt, 1), "n_masks": len(masks)}


def main(argv: list[str] | None = None) -> int:
    """Exit 0 when the new folder was written, 2 on a refused / bad input."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, help="recorded UI run folder (events.jsonl)")
    ap.add_argument("--frame", required=True, help="recorded head-camera frame (PerceptionFrame .npz)")
    ap.add_argument("--out", required=True, help="new run folder")
    ap.add_argument("--backend", default="hsv_ransac")
    ap.add_argument("--calls", type=int, nargs="*", default=[0], help="which perception_result events (0-based) get the camera frame")
    ap.add_argument("--set", nargs="*", default=[], help="pick config overrides")
    ap.add_argument("--pset", nargs="*", default=[], help="perception config overrides")
    a = ap.parse_args(argv)

    from agentic_humanoids.orchestrator.pick.config import load_pick_config
    from agentic_humanoids.orchestrator.pick.instruction import sort_perception_config
    from agentic_humanoids.orchestrator.pick.scenes import task_scene
    from agentic_humanoids.orchestrator.sensor_calls import scene_graph_sensor_call
    from agentic_humanoids.perception.types import PerceptionFrame
    from agentic_humanoids.schemas.ui_events import parse_event
    from agentic_humanoids.ui.backfill import check_new_run_folder, read_run_events, write_run_copy

    try:
        s, d = check_new_run_folder(a.run, a.out)
    except ValueError as e:
        print(f"add_sensor_calls: {e}", file=sys.stderr)
        return 2
    events = read_run_events(s)
    if not events:
        print(f"add_sensor_calls: no events in {s}", file=sys.stderr)
        return 2
    if any(e.get("kind") == "sensor_call" for e in events):
        print(f"add_sensor_calls: {s.name} already has sensor_call events", file=sys.stderr)
        return 2
    frame = PerceptionFrame.load(a.frame)
    pcfg = load_pick_config(a.set)
    layout = int((frame.extra or {}).get("layout", 0))
    cfg = sort_perception_config(task_scene(pcfg, (frame.extra or {}).get("task", "t200_sort"), layout=layout), pcfg, a.backend, a.pset)
    d.mkdir(parents=True, exist_ok=True)
    out: list[dict[str, Any]] = []
    report: dict[str, Any] = {"frame": str(a.frame), "backend": a.backend, "camera_calls": [], "scene_graph_calls": 0}
    k = -1
    for e in sorted(events, key=lambda x: x.get("seq", 0)):
        out.append(dict(e))
        if e.get("kind") != "perception_result":
            continue
        k += 1
        env = {x: e.get(x) for x in ("run_id", "t_wall", "t_sim", "video_frame", "call_id")}
        tool = "perceive" if e.get("source") in (None, "perceive", "loop_start") else str(e.get("source"))
        if k in a.calls:
            src = (f"recorded head-camera frame {Path(a.frame).name} (layout {layout}; captured separately at the sort "
                   f"stance, not during this run, whose own perception was {e.get('backend')})")  # fmt: skip
            fields, rep = camera_call(frame, cfg, a.backend, d, tool, src, request={"note": "camera frame added after the run"})
            report["camera_calls"].append({"perception_index": k, "seq": e.get("seq"), **rep})
        else:
            fields = scene_graph_sensor_call(tool, e.get("objects") or [], backend=e.get("backend"), frame=e.get("frame"),
                                             duration_s=e.get("duration_s"))  # fmt: skip
            report["scene_graph_calls"] += 1
        ev = {"kind": "sensor_call", **env, **fields, "seq": 0}
        parse_event(ev)
        out.append(ev)
    for i, ev in enumerate(out):
        ev["seq"] = i
    write_run_copy(s, d, out, "sensor_calls_backfill.json", report)
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
