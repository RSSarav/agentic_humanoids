#!/usr/bin/env python3
"""Cache the merged-hand collision vertices (wrist_yaw_link frame) for both hands.

Run (trajgen env, needs yourdfpy + trimesh):
  .envs/trajgen/bin/python -I scripts/sim/build_hand_geometry.py
Output: configs/sim/hand_collision_vertices.npz  (keys: left, right; (N,3) metres)
"""
import sys

import numpy as np

sys.path.insert(0, "src")
from agentic_humanoids.sim.hand_geometry import CACHE, build_hand_vertices  # noqa: E402

out = {s: build_hand_vertices(s).astype(np.float32) for s in ("left", "right")}
CACHE.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(CACHE, **out)
for s, v in out.items():
    print(s, v.shape, "x range", v[:, 0].min().round(3), v[:, 0].max().round(3))
