#!/usr/bin/env python3
"""Generate ONE task-loop motion live (DreamControl through API-1 on ``generation.host``) and export it with the hard
checks -- no robot is contacted, nothing is streamed. Prints the feasibility (R7), the export checks, the generation
host and the latency, and where the reference folder is.

Usage (repository root, sonic env; the API-1 server is started on this computer's GPU if none answers):
  PYTHONPATH=src .envs/sonic/bin/python scripts/taskloop/gen_motion.py --text "a person stands in place and grasps the \
bottle with the right hand" --target 0.35 -0.15 0.85 --hand right --grasp power --standoff 0.06
  ... --kind posture --text "a person stands up straight and still"
  ... --explore turn 30          # an explore move (text from configs/taskloop_motion.yaml texts)
Options: --port (API-1 port override), --set-host ssh (remote GPU host from configs/real/hosts.env), --keep-server
(leave a server this script started running; default: stop it), --seed.
Sample output:
  feasibility: ok=True reasons=[]
  generated t173012000_reach on local in 41.2 s: checks ok=True peak 1.84 / 3.0 rad/s, 0 joint-limit violations
  reference: runs/taskloop/motions/t173012000_reach/reference/t173012000_reach (331 frames, 6.62 s)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--text", default=None)
    ap.add_argument("--kind", default="reach", choices=["reach", "explore", "walk", "posture", "retract", "place"])
    ap.add_argument("--target", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"))
    ap.add_argument("--hand", choices=["left", "right"], default=None)
    ap.add_argument("--grasp", choices=["power", "pinch", "top", "touch"], default=None)
    ap.add_argument("--standoff", type=float, default=None)
    ap.add_argument("--explore", nargs=2, metavar=("KIND", "MAGNITUDE"), default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--set-host", choices=["local", "ssh"], default=None)
    ap.add_argument("--keep-server", action="store_true")
    a = ap.parse_args()

    from agentic_humanoids.taskloop.config import load_taskloop_config
    from agentic_humanoids.taskloop.interfaces import DCMotionSpec, ExploreMove
    from agentic_humanoids.taskloop.motion import DreamControlGenerator
    from agentic_humanoids.taskloop.motion.config import load_motion_config
    from agentic_humanoids.taskloop.motion.request import explore_spec

    cfg, mc = load_taskloop_config(), load_motion_config()
    if a.set_host:
        cfg = cfg.model_copy(update={"generation": cfg.generation.model_copy(update={"host": a.set_host})})
    if a.port:
        mc = mc.model_copy(update={"api1": mc.api1.model_copy(update={"port": a.port})})
    if a.explore:
        spec = explore_spec(ExploreMove(kind=a.explore[0], magnitude=float(a.explore[1])), mc, seed=a.seed)
    else:
        if not a.text:
            ap.error("--text is required (or --explore)")
        spec = DCMotionSpec(text=a.text, kind=a.kind, target_rb=tuple(a.target) if a.target else None, hand=a.hand,
                            grasp_type=a.grasp, standoff_m=a.standoff, seed=a.seed)  # fmt: skip

    async def run() -> int:
        g = DreamControlGenerator(cfg, mc)
        try:
            f = await g.feasibility(spec)
            print(f"feasibility: ok={f.ok} reasons={f.reasons}", flush=True)
            t0 = time.monotonic()
            m = await g.generate(spec)
            dt = time.monotonic() - t0
            for n in getattr(g.backend, "notes", []):
                print(f"api1: {n}", flush=True)
            c = m.checks
            print(f"generated {m.motion_id} on {m.host} in {dt:.1f} s (API-1 {m.gen_s} s): checks ok={c.ok} peak "
                  f"{c.peak_joint_speed_rad_s} / {c.max_joint_speed_rad_s} rad/s, {c.joint_limit_violations} joint-limit "
                  f"violations {c.messages}", flush=True)  # fmt: skip
            if m.meta_path:
                meta = json.load(open(m.meta_path))
                print(f"reference: {meta.get('reference_dir')} ({m.n_frames} frames, {m.duration_s:.2f} s); "
                      f"palm goal {meta.get('palm_goal_rb')} aim {meta.get('aim_rb')} skill {meta.get('skill_id')}", flush=True)
            return 0 if m.ok else 1
        finally:
            if not a.keep_server:
                await g.close()

    return asyncio.run(run())


if __name__ == "__main__":
    sys.exit(main())
