#!/usr/bin/env python3
"""Render saved pipeline candidates (from run_button_pipeline.py) to a small mp4 (sonic env, MuJoCo EGL, headless).

  MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 CUDA_VISIBLE_DEVICES=8 .envs/sonic/bin/python \
    scripts/motiongen/render_candidates.py OUT_MP4 RUN_DIR[:N] [RUN_DIR[:N] ...] [--only-accepted]

One panel per selected candidate: the N lowest-hand-error candidates of each RUN_DIR (default N=1). Red sphere = requested
target (robot_base frame, floor z=0). Label: run, candidate index, hand error (cm), accepted/rejected.
"""
import argparse
from pathlib import Path

import numpy as np

from agentic_humanoids.render.core import MotionArrays, preview_frames as render_frames, side_by_side

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("runs", nargs="+")
ap.add_argument("--only-accepted", action="store_true")
a = ap.parse_args()

BTN = {"name": "target", "type": "sphere", "size": [0.035], "rgba": [0.9, 0.1, 0.1, 1.0]}
panels, titles, fps = [], [], 25
for spec in a.runs:
    run, _, n = spec.partition(":")
    n = int(n) if n else 1
    cands = []
    for f in sorted(Path(run).glob("cand_*.npz")):
        d = np.load(f)
        if a.only_accepted and not bool(d["accepted"]):
            continue
        cands.append((float(d["hand_error_m"]), f, d))
    cands.sort(key=lambda c: c[0])
    for err, f, d in cands[:n]:
        m = MotionArrays(d["q"], d["root_pos"], d["root_quat"], float(d["fps"]))
        tgt = [float(x) for x in d["target_pos"]]
        tag = Path(run).name.replace("button_", "")
        lab = f"{tag} #{f.stem.split('_')[1]} err {err * 100:.0f}cm {'ok' if bool(d['accepted']) else 'rej'}"
        fr, fps = render_frames(m, scene_objects=[dict(BTN, pos=tgt)], label=lab, fps_out=25, size=(320, 240))
        panels.append(fr)
        titles.append(lab)
assert panels, "no candidates to render"
print("wrote", side_by_side(panels, a.out, fps, titles=titles))
