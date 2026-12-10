#!/usr/bin/env python3
"""Render API-1 results (CanonicalMotion motion.npz from generate_motion) side by side; sonic env, MuJoCo EGL, headless.

  MUJOCO_GL=egl .envs/sonic/bin/python scripts/motiongen/render_m2a.py OUT.mp4 \
      runs/motiongen/requests/<id>/motion.npz[:LABEL] [...] [--size W H]

(the exact command for the M2A clip is in internal/results/phase1_M2A_completed.md, section Re-run)

Red sphere = requested target (motion.target['world']); label = request, arm, FK contact error (mm) at the contact
frame. Panels play in sync (shorter clips hold their last frame). Output is small (320x240 per panel, crf 28).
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
a = ap.parse_args()

BTN = {"name": "target", "type": "sphere", "size": [0.03], "rgba": [0.9, 0.1, 0.1, 1.0]}
panels, titles, fps = [], [], 25
for spec in a.motions:
    path, _, lab = spec.partition(":")
    m = load_npz(path)
    tgt = np.asarray(m.target["world"], float)
    c = int(m.contact_frame)
    ee = effector_pos(m.q[c:c + 1].astype(float), m.root_pos[c:c + 1], m.root_quat[c:c + 1], m.end_effector)[0]
    err_mm = 1000 * float(np.linalg.norm(ee - tgt))
    lab = lab or Path(path).parent.name
    text = f"{lab} {m.end_effector.split('_')[0]} err {err_mm:.1f} mm"
    fr, fps = render_frames(MotionArrays(m.q, m.root_pos, m.root_quat, m.fps), scene_objects=[dict(BTN, pos=tgt.tolist())],
                            label=text, phases=[(p.name, p.start, p.end) for p in m.phases], fps_out=25,
                            size=tuple(a.size))
    panels.append(fr)
    titles.append(text)
    print(text, flush=True)
print("wrote", side_by_side(panels, a.out, fps, titles=titles))
