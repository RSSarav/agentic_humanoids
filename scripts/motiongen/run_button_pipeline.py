#!/usr/bin/env python3
"""Run the button pipeline (032.3) for one target and save candidates + a JSON summary. Trajgen env, one GPU.

  CUDA_VISIBLE_DEVICES=8 XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONDONTWRITEBYTECODE=1 \
    .envs/trajgen/bin/python scripts/motiongen/run_button_pipeline.py \
      --target 1.2 -0.15 1.15 --variant approach --seed 0 --k 8 --out runs/motiongen/button_approach_demo \
      [--respacing ddim50] [--repeat 2]

Writes: <out>/cand_<i>.npz (q27, q29, root_pos (+0.035 z fix applied for q29/root_pos_fixed), root_quat, fps,
contact_frame, target, hand_error, accepted), <out>/summary.json (timings per stage, per-candidate errors/reasons).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--target", type=float, nargs=3, required=True)
ap.add_argument("--frame", default="robot_base")
ap.add_argument("--variant", default="approach", choices=["approach", "stand"])
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--k", type=int, default=8)
ap.add_argument("--respacing", default=None)
ap.add_argument("--profile", default=None, help="hint_frame profile override: identity|shipped_affine_v0")
ap.add_argument("--offset", type=float, nargs=3, default=None, help="hint_frame.offset_xyz override (robot axes, m)")
ap.add_argument("--repeat", type=int, default=1, help="run the call this many times (2nd call = warm timings)")
ap.add_argument("--out", required=True)
a = ap.parse_args()

from agentic_humanoids.motiongen.pipelines.button import ButtonEngine
from agentic_humanoids.motiongen.config import repo_root

cfg = {"hint_frame": {}}
if a.profile:
    cfg["hint_frame"]["profile"] = a.profile
if a.offset:
    cfg["hint_frame"]["offset_xyz"] = a.offset
cfg = cfg if cfg["hint_frame"] else None
eng = ButtonEngine(cfg)
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
params = {"respacing": a.respacing} if a.respacing else None
runs = []
for r in range(a.repeat):
    t = time.time()
    run = eng.run(tuple(a.target), a.frame, a.variant, a.seed, a.k, params=params)
    wall = time.time() - t
    runs.append({"call": r, "wall_s": wall, "timings": run["timings"], "meta": run["meta"]})
    print(f"call {r}: wall {wall:.1f}s timings {({k: round(v, 1) for k, v in run['timings'].items() if isinstance(v, float)})}",
          flush=True)
cands = run["candidates"]
summary = {"target": a.target, "frame": a.frame, "variant": a.variant, "seed": a.seed, "k": a.k,
           "respacing": a.respacing, "profile": a.profile or "identity", "offset": a.offset, "calls": runs,
           "candidates": [{"i": c["candidate_index"], "hand_error_m": c["hand_error_m"], "accepted": c["accepted"],
                           "reject_reasons": c["reject_reasons"], "contact_frame": c["contact_frame"],
                           "T": int(c["q27"].shape[0]), "refine_s": c["refine_s"],
                           "hand_robot_base": c["hand_pos_robot_base"].round(4).tolist()} for c in cands]}
for c in cands:
    q29 = np.insert(c["q27"].astype(np.float64), [13, 13], 0.0, axis=1)
    rp = c["root_pos"].astype(np.float64).copy()
    rp[:, 2] += c["ground_offset_m"]
    np.savez(out / f"cand_{c['candidate_index']}.npz", q27=c["q27"], q=q29, root_pos=rp, root_quat=c["root_quat_wxyz"].astype(np.float64),
             fps=20.0, contact_frame=c["contact_frame"], target_pos=np.asarray(c["target_robot_base"]),
             hand_pos=c["hand_pos_robot_base"], hand_error_m=c["hand_error_m"], accepted=c["accepted"],
             reject_reasons=json.dumps(c["reject_reasons"]), phases=json.dumps(c["phases"]))
(out / "summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps([(s["i"], round(s["hand_error_m"], 3), s["accepted"], s["reject_reasons"]) for s in summary["candidates"]]))
