#!/usr/bin/env python3
"""Cache the per-link Dex3 hand collision hulls (wrist_yaw_link frame) of SONIC's G1 asset.

Run once (sonic or trajgen env; needs trimesh + scipy; reads the submodule, writes nothing there):
  .envs/sonic/bin/python scripts/sim/build_dex3_link_hulls.py
Output: configs/sim/dex3_link_hulls.npz (18 links: vertices, plane equations, surface samples).
Prints one line per link, e.g. ``right_hand_index_1_link verts=... front_x=0.2170``.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from agentic_humanoids.sim.dex3_hulls import build_link_hulls, save_link_hulls  # noqa: E402

hulls = build_link_hulls()
path = save_link_hulls(hulls)
for n, h in hulls.items():
    print(f"{n} verts={len(h.vertices)} faces={len(h.simplices)} samples={len(h.samples)} front_x={h.vertices[:, 0].max():.4f}")
print(f"wrote {path} ({path.stat().st_size // 1024} KiB)")
