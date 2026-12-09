#!/usr/bin/env python3
"""Render pick API-1 results side by side (sonic env, MuJoCo EGL, headless; small mp4).

  MUJOCO_GL=egl .envs/sonic/bin/python scripts/motiongen/render_pick_clip.py OUT.mp4 \
      runs/motiongen/pick/v1/requests/<id>/motion.npz:LABEL[:table|ground] [...] [--size W H]

Red sphere = grasp point (motion.target['world']); after the contact frame it follows the palm point (ATTACHMENT GRASP:
SONIC's G1 has fixed Dex3 fingers, the object is welded to the palm; shown as kinematic follow along the lift direction).
``table`` draws a table top at 0.86 m (configs/sim/scenes/tabletop.yaml height) in front of the grasp point; the
generated motions are NOT collision-checked against it (refine does not model the table). Label = request, arm,
FK grasp-point error at contact (mm).
"""
import argparse
from pathlib import Path

import numpy as np

from agentic_humanoids.adapter.fk import effector_pos
from agentic_humanoids.render.core import MotionArrays, preview_frames as render_frames, side_by_side
from agentic_humanoids.schemas import load_npz

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("motions", nargs="+")
ap.add_argument("--size", type=int, nargs=2, default=[320, 240])
ap.add_argument("--table-height", type=float, default=0.86)
a = ap.parse_args()

panels, fps = [], 25
for spec in a.motions:
    path, lab, scene = (spec.split(":") + ["", ""])[:3]
    m = load_npz(path)
    tgt = np.asarray(m.target["world"], float)
    c = int(m.contact_frame)
    palm = effector_pos(m.q.astype(float), m.root_pos.astype(float), m.root_quat.astype(float), m.end_effector)
    err_mm = 1000 * float(np.linalg.norm(palm[c] - tgt))
    d = palm - palm[c]
    d[:c] = 0.0
    ax = d[-1] / max(float(np.linalg.norm(d[-1])), 1e-6)
    travel = d @ ax
    objs = [{"name": "obj", "type": "sphere", "size": [0.035], "rgba": [0.9, 0.1, 0.1, 1.0], "pos": tgt.tolist(),
             "travel_axis": ax.tolist()}]
    if scene == "table":
        h = a.table_height
        objs.append({"name": "table", "type": "box", "rgba": [0.55, 0.4, 0.25, 0.6],
                     "pos": [float(tgt[0]) + 0.22, float(tgt[1]), h / 2], "size": [0.25, 0.35, h / 2]})
    text = f"{lab} {m.end_effector.split('_')[0]} err {err_mm:.1f} mm"
    fr, fps = render_frames(MotionArrays(m.q, m.root_pos, m.root_quat, m.fps), scene_objects=objs,
                            object_travel={"obj": travel}, label=text,
                            phases=[(p.name, p.start, p.end) for p in m.phases], fps_out=25, size=tuple(a.size))
    panels.append(fr)
    print(text, Path(path).parent.name, flush=True)
print("wrote", side_by_side(panels, a.out, fps, titles=[p.split(":")[1] if ":" in p else "" for p in a.motions]))
