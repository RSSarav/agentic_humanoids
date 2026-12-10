#!/usr/bin/env python
"""P1 static sort captures: one Isaac RTX frame of the sort scene (``tasks.t200_sort``) per layout and seed, taken by
the sort's live camera (``configs/orchestrator_pick.yaml sort.perception.set``: the G1 head D435 preset) while SONIC
stands at the seed's spawn after the objects settle. Frames carry the renderer segmentation, sensor depth and the
simulator ground truth (``extra["sim_gt"]``), so every backend is evaluated later on the same pixels
(``scripts/perception/eval_sort_frames.py``).

One process per layout (layouts differ in stand heights; ``set_layout`` only moves props). Writes
``<out>/frames/L<layout>_s<seed>.npz``, ``<out>/rgb/L<layout>_s<seed>.png`` and ``<out>/capture.jsonl`` (oracle error per
cube as a capture sanity check).

Usage (clifford, bwrap for the RTX camera):
    AH_ISOLATE=bwrap scripts/remote/clifford/run_job.sh 5 logs/p1_capture_L0.log env PYTHONPATH=src .envs/sonic/bin/python scripts/perception/capture_sort_frames.py --out runs/perception/sort/rtx --layout 0 --hard-exit

Example output line (one per frame):
    {"event": "frame", "frame": "L0_s0", "ids": ["cube_blue", "cube_green", "cube_red"], "oracle_err_mm": {"cube_red": 1.2, ...}}
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))


def log(**kw) -> None:
    """One JSON line on stdout.

    Example:
        >>> log(event="x", n=1)
        {"event": "x", "n": 1}
    """
    print(json.dumps(kw, default=str), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", default="t200_sort")
    ap.add_argument("--layout", type=int, required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=None, help="default: the task's seeds")
    ap.add_argument("--set", nargs="*", default=[], help="pick config overrides a.b=v")
    ap.add_argument("--pset", nargs="*", default=[], help="perception config overrides (after sort.perception.set)")
    ap.add_argument("--max-attempts", type=int, default=3, help="resets per seed when the robot falls during the settle")
    ap.add_argument("--min-pelvis-z", type=float, default=0.5, help="pelvis height below which the robot has fallen (m)")
    ap.add_argument("--hard-exit", action="store_true")
    a = ap.parse_args()

    import numpy as np

    from agentic_humanoids.orchestrator.config import load_orchestrator_config
    from agentic_humanoids.orchestrator.pick.config import load_pick_config
    from agentic_humanoids.orchestrator.pick.instruction import LiveTabletopPerceiver, sort_perception_config
    from agentic_humanoids.orchestrator.pick.scenes import spawn_for_seed, task_scene

    pcfg = load_pick_config(a.set)
    tc = pcfg.tasks[a.task]
    spec = task_scene(pcfg, a.task, layout=a.layout)
    cam = sort_perception_config(spec, pcfg, "oracle", a.pset)
    out = Path(a.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    (out / "rgb").mkdir(parents=True, exist_ok=True)
    if os.environ.get("AH_ISOLATE") == "bwrap" or "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    from agentic_humanoids.orchestrator.pick.runtime import IsaacPickRuntime

    t0 = time.time()
    sim = IsaacPickRuntime(load_orchestrator_config(), pcfg, spec, tracker_overrides={"gpu": 0}, camera=cam, video=None)
    log(event="launched", s=round(time.time() - t0, 1), layout=a.layout, camera=cam.camera.model_dump())
    rows = []
    for seed in (a.seeds if a.seeds is not None else list(tc.seeds)):
        spawn = spawn_for_seed(pcfg, tc.spawn_xy_yaw, seed)
        for attempt in range(a.max_attempts):  # a fall during the settle gives a useless frame: reset and try again
            sim.set_layout(spec)
            sim.reset(seed, spawn)
            sim.hold(pcfg.execution.object_settle_s, name="object_settle")
            p = LiveTabletopPerceiver(sim, cam, backend="oracle")
            g = p.perceive()
            f = p.last_frame
            pel_z = float(f.robot.pelvis_w.pos[2])
            dev = f.extra.get("extrinsics_dev") or {}
            fell = pel_z < a.min_pelvis_z or not dev.get("ok", True)
            log(event="attempt", layout=a.layout, seed=seed, attempt=attempt, pelvis_z=round(pel_z, 3), extrinsics_dev=dev, fell=fell)
            if not fell:
                break
        f.extra.update(attempts=attempt + 1, fell=fell)
        fid = f"L{a.layout}_s{seed}"
        f.frame_id = fid
        f.extra.update(layout=a.layout, seed=seed, spawn_xy_yaw=[float(v) for v in spawn], task=a.task)
        f.save(out / "frames" / f"{fid}.npz")
        try:
            from PIL import Image

            Image.fromarray(np.asarray(f.obs.rgb, np.uint8)).save(out / "rgb" / f"{fid}.png")
        except Exception as e:  # noqa: BLE001 - the png is a convenience
            log(event="png_failed", error=str(e))
        row = {"event": "frame", "frame": fid, "attempts": attempt + 1, "fell": fell, "ids": g.ids(), "oracle_err_mm": p.errors_mm(),
               "errors": [e.message for e in p.last_result.errors]}  # fmt: skip
        rows.append(row)
        log(**row)
    with open(out / "capture.jsonl", "a") as fh:
        for r in rows:
            fh.write(json.dumps(r, default=str) + "\n")
    log(event="done", n=len(rows), s=round(time.time() - t0, 1))
    if a.hard_exit:
        os._exit(0)


if __name__ == "__main__":
    main()
