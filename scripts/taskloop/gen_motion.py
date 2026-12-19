#!/usr/bin/env python3
"""Generate ONE task-loop motion live (DreamControl through API-1 on ``generation.host``) and export it with the hard
checks -- no robot is contacted, nothing is streamed. Prints the feasibility (R7), the export checks, the generation
host and the latency, and where the reference folder is.

Usage (repository root, sonic env; the API-1 server is started on this computer's GPU if none answers):
  PYTHONPATH=src .envs/sonic/bin/python scripts/taskloop/gen_motion.py --text "a person stands in place and grasps the \
bottle with the right hand" --target 0.35 -0.15 0.85 --hand right --grasp power --standoff 0.06
  ... --kind posture --text "a person stands up straight and still"
  ... --explore turn 30          # an explore move (text from configs/taskloop_motion.yaml texts)
  ... --kind ground_reach --text "crouch and reach the box" --target 0.40 -0.15 0.33 --hand right --approach side \
      --palm-yaw -1.5708 --tip 0.1953 0.0486 0.028 --standoff 0.08 --then-rise   # planted crouch onto a planned pinch,
      then the stand-up from the reach's last pose (+ --rise-offset rad on every joint, as if measured)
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
    ap.add_argument("--kind", default="reach", choices=["reach", "explore", "walk", "posture", "retract", "place", "ground_reach"])
    ap.add_argument("--approach", choices=["top", "side"], default=None, help="ground_reach: grasp planner convention")
    ap.add_argument("--palm-yaw", type=float, default=None, help="ground_reach: wrist y (closing axis) yaw, rad")
    ap.add_argument("--approach-yaw", type=float, default=None, help="ground_reach side: fingers' yaw, rad")
    ap.add_argument("--tip", type=float, nargs=3, default=None, help="ground_reach: hand point at the target, wrist frame (m)")
    ap.add_argument("--then-rise", action="store_true", help="after a ground_reach: generate the rise from its last pose")
    ap.add_argument("--rise-offset", type=float, default=0.01, help="rad added to every joint of that pose (a 'measured' crouch)")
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
                            grasp_type=a.grasp, standoff_m=a.standoff, seed=a.seed, approach=a.approach, palm_yaw_rad=a.palm_yaw,
                            approach_yaw_rad=a.approach_yaw, grasp_tip_m=tuple(a.tip) if a.tip else None)  # fmt: skip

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
                gp = meta.get("ground_plan")
                if gp:
                    print("ground plan: " + json.dumps({k: gp.get(k) for k in (
                        "ik_delta_m", "ik_residual_m", "rot_err_deg", "min_com_margin_m", "min_pelvis_z_m", "waist_yaw_rad",
                        "approach_m", "approach_residual_m", "ik_starts_converged", "contact_frame", "pregrasp_frame")}), flush=True)
                    print(f"notes: {meta.get('notes')}; slow-down {meta.get('slow_down_factor')}", flush=True)
            if not m.ok or not a.then_rise:
                return 0 if m.ok else 1
            import numpy as np

            meta = json.load(open(m.meta_path))
            g.tracker.hold(meta["final_q_mj"], meta["final_root_quat"], m.motion_id)  # what the executor does after streaming
            start = tuple(float(x) + a.rise_offset for x in meta["final_q_mj"])
            t0 = time.monotonic()
            r = await g.generate(DCMotionSpec(text="stand up holding the object", kind="rise", hand=spec.hand, start_q_mj=start))
            rm = json.load(open(r.meta_path)) if r.meta_path else {}
            print(f"rise {r.motion_id} in {time.monotonic() - t0:.1f} s: checks ok={r.checks.ok} peak {r.checks.peak_joint_speed_rad_s} "
                  f"rad/s {r.checks.messages}; {r.n_frames} frames, {r.duration_s:.2f} s; slow-down {rm.get('slow_down_factor')}; "
                  f"rise {json.dumps(rm.get('rise'))}; start vs measured {float(np.abs(np.asarray(rm.get('start_q_mj', start)) - np.asarray(start)).max()):.4f} rad",
                  flush=True)  # fmt: skip
            return 0 if r.ok else 1
        finally:
            if not a.keep_server:
                await g.close()

    return asyncio.run(run())


if __name__ == "__main__":
    sys.exit(main())
