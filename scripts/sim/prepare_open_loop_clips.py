#!/usr/bin/env python3
"""Convert DreamControl Button_Press clips -> SONIC motion-lib PKL + per-clip button targets.

Run (trajgen env):
  JAX_PLATFORMS=cpu .envs/trajgen/bin/python -I scripts/sim/prepare_open_loop_clips.py \
      --out runs/sim/clips_v1 --ids 0 10 11 12 7 15
Writes <out>/motions.pkl, <out>/targets.json, and <out>/standing.pkl (static pose, for sim tests).
"""
import argparse
import sys

import joblib

sys.path.insert(0, "src")
from agentic_humanoids.sim.motion_prep import make_standing_motion, prepare_clips  # noqa: E402

SRC = "runs/trajgen/baseline/TrajGen/sample/Button_Press_sim2"
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--ids", type=int, nargs="+", required=True)
ap.add_argument("--src", default=SRC)
ap.add_argument("--no-face-robot", action="store_true", help="wall yaw 0 instead of pelvis heading")
a = ap.parse_args()
p = prepare_clips(a.src, a.ids, a.out, face_robot=not a.no_face_robot)
joblib.dump({"stand": make_standing_motion(f"{a.src}/{a.ids[0]}_n.pkl", 16.0)}, f"{a.out}/standing.pkl", compress=True)
print("wrote", p)
