#!/usr/bin/env python3
"""Render a demo clip (MuJoCo EGL, headless, small) from a tracker telemetry ``.npz``.

Executed robot = opaque; translucent green ghost = SONIC's reference.  ``ghost_root=ref`` shows world drift (SONIC
mode 0 has no root-position input), ``executed`` isolates joint tracking.  When the telemetry's ``.meta.json`` has a
button pose (scene runs), the wall and the cap are drawn and the cap moves with the recorded ``button_travel``.

    MUJOCO_GL=egl .envs/sonic/bin/python scripts/tracking/make_clips.py <telemetry.npz> <out.mp4> "<label>" [ref|executed]

(run it through scripts/remote/clifford/run_job.sh <gpu> ... so EGL uses one pinned GPU)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(os.environ.get("AH_ROOT") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(REPO / "src"))
from agentic_humanoids.render import render_compare  # noqa: E402
from agentic_humanoids.tracking.telemetry import load_telemetry  # noqa: E402


def scene_objects(button: dict | None) -> list[dict]:
    """Wall + cap boxes for the renderer from ``{face_xyz, yaw}`` (the tracker's ``run_meta()['button']``)."""
    if not button:
        return []
    f, yaw = np.asarray(button["face_xyz"], float), float(button["yaw"])
    n = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    q = [float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2))]
    wall_c = f + n * (0.015 + 0.05)  # drawn as a translucent 0.8 x 0.6 m panel around the cap (sim wall: 1.6 x 4 m)
    return [
        dict(name="wall", type="box", pos=wall_c.tolist(), size=[0.05, 0.4, 0.3], quat=q, rgba=[0.75, 0.75, 0.85, 0.35]),
        dict(name="cap", type="box", pos=(f + n * 0.015).tolist(), size=[0.015, 0.04, 0.04], quat=q,
             rgba=[0.9, 0.1, 0.1, 1], travel_axis=n.tolist()),
    ]


def main(npz: str, out: str, label: str, ghost_root: str = "ref") -> str:
    t = load_telemetry(npz)
    meta_p = Path(npz[:-4] + ".meta.json")
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    n = len(t["time_s"])
    segs = [s for s in t["segments"] if not s.get("auto_hold")]
    end = min(n, segs[-1]["start_step"] + segs[-1]["n_motion"] + 50) if segs else n  # 1 s after the last motion
    k = slice(0, end)
    ref = dict(q=t["ref_q"][k], root_pos=t["ref_root_pos"][k], root_quat=t["ref_root_quat"][k], fps=50.0)
    ex = dict(q=t["robot_q"][k], root_pos=t["robot_root_pos"][k], root_quat=t["robot_root_quat"][k], fps=50.0)
    objs = scene_objects(meta.get("button"))
    travel = {"cap": t["button_travel"][k]} if objs and "button_travel" in t else None
    bar = (t["button_travel"][k] / 0.01, "button") if travel else None
    cam = {"azimuth": 60.0, "distance": 3.2} if objs else None  # behind-left, so the wall does not hide the robot
    return render_compare(ref, ex, out, scene_objects=objs or None, object_travel=travel, label=label,
                          ghost_root=ghost_root, bar=bar, camera=cam)


if __name__ == "__main__":
    print(main(sys.argv[1], sys.argv[2], sys.argv[3], *(sys.argv[4:5] or ["ref"])))
