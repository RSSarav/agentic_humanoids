#!/usr/bin/env python3
"""Run the API-1 library ``generate_motion`` for one or more button targets (trajgen env, one GPU) and print a summary.

  scripts/remote/clifford/run_job.sh 3 logs/motiongen_gen_demo.log .envs/trajgen/bin/python \
      scripts/motiongen/run_generate.py --skill press_button_stand --target 0.30 -0.15 1.0 --seed 0 --k 8

Targets are in robot_base (x fwd, y left, z up, floor z=0); robot_base = world at the origin. Several ``--target`` flags
run several requests in one process (models stay warm). Each request writes runs/motiongen/requests/<id>/ and a line
of JSON (summary) to stdout.
"""
import argparse
import json
import time

ap = argparse.ArgumentParser()
ap.add_argument("--skill", default="press_button_stand")
ap.add_argument("--target", type=float, nargs=3, action="append", required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--k", type=int, default=8)
ap.add_argument("--respacing", default=None)
ap.add_argument("--mode", default="live")
ap.add_argument("--no-ik", action="store_true")
ap.add_argument("--save-candidates", action="store_true")
ap.add_argument("--prefix", default="demo")
a = ap.parse_args()

from agentic_humanoids.motiongen.api import generate_motion, load_models  # noqa: E402

t = time.time()
models = load_models()
print(json.dumps({"load_s": round(time.time() - t, 1)}), flush=True)
for i, tg in enumerate(a.target):
    opts = {"mode": a.mode, "save_candidates": a.save_candidates}
    if a.respacing:
        opts["sampling"] = {"respacing": a.respacing}
    if a.no_ik:
        opts["ik_postpass"] = False
    req = {"request_id": f"{a.prefix}_{a.skill}_{i}_s{a.seed}", "skill_id": a.skill, "seed": a.seed,
           "num_candidates": a.k, "options": opts,
           "target": {"position": tg, "frame": "robot_base", "frame_pose_world": {"pos": [0, 0, 0]}}}
    t = time.time()
    r = generate_motion(req, models=models)
    st = r.provenance.extra.get("stage_timings", {})
    out = {"request_id": r.request_id, "target": tg, "state": r.state.value, "wall_s": round(time.time() - t, 1),
           "error": None if r.error is None else [r.error.code.value, r.error.message[:200]],
           "selected": r.selected_index, "motion_path": r.motion_path,
           "candidates": [{"i": c.index, "valid": c.valid, "score": c.score, "err_post_mm": c.ee_error_mm,
                           "err_pre_mm": None if c.metrics.get("contact_error_pre_ik_m") is None
                           else round(1000 * c.metrics["contact_error_pre_ik_m"], 1),
                           "reasons": c.rejection_reasons} for c in r.candidates],
           "timings": {k: round(v, 3) for k, v in st.items() if isinstance(v, (int, float))}}
    print(json.dumps(out), flush=True)
