#!/usr/bin/env python
"""MuJoCo video of a sim robot run: ``sim_robot.py --record run.npz`` (qpos at 30 Hz) -> an mp4 at real time.

Each frame is a third-person view following the pelvis beside the robot's head camera (``head_d435``), with the sim
time, the pelvis height, the box height and the newest mark (``<record>.marks`` lines, e.g. the UI's step names) written
on it. ``--from-mark TEXT`` starts at the first mark containing TEXT (``--t0`` / ``--t1`` cut by sim time).

Run with the sim interpreter (MuJoCo + OpenCV) and ffmpeg on PATH::

    MUJOCO_GL=egl $AH_SIM_PY scripts/real/sim/record_video.py logs/sim_robot/<tag>.npz \\
        --scene assets/sim_robot/<hash>/scene.xml --from-mark "rollout start" --out logs/sim_robot/rollout_sim.mp4

Example (the pure helper)::

    >>> mark_at([1.0, 5.0], ["init", "reach"], 4.0)
    'init'
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np


def mark_at(mark_t, mark_text, t: float) -> str:
    """Newest mark at or before sim time ``t`` ('' before the first; example: module docstring)."""
    k = int(np.searchsorted(np.asarray(mark_t, float), t, side="right")) - 1
    return str(mark_text[k]) if k >= 0 else ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("record")
    ap.add_argument("--scene", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--from-mark", default=None)
    ap.add_argument("--t0", type=float, default=None)
    ap.add_argument("--t1", type=float, default=None)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--to-mark", default=None, help="end at the first mark after the start containing this text")
    ap.add_argument("--title", default="", help="text drawn under the time line (e.g. the run's contact setting)")
    a = ap.parse_args()
    import cv2
    import mujoco

    r = np.load(a.record, allow_pickle=True)
    t, Q = r["t"], r["qpos"]
    mt = list(r["mark_t"]) if "mark_t" in r else []
    mx = [str(x) for x in r["mark_text"]] if "mark_text" in r else []
    t0 = a.t0 if a.t0 is not None else float(t[0])
    if a.from_mark:
        hits = [tm for tm, tx in zip(mt, mx) if a.from_mark in tx]
        if not hits:
            raise SystemExit(f"no mark containing {a.from_mark!r} in {a.record}.marks")
        t0 = float(hits[0])
    t1 = a.t1 if a.t1 is not None else float(t[-1])
    if a.to_mark:
        ends = [tm for tm, tx in zip(mt, mx) if a.to_mark in tx and tm > t0]
        if ends:
            t1 = float(ends[0])
    sel = np.nonzero((t >= t0) & (t <= t1))[0]
    fps = float(round(1.0 / np.median(np.diff(t))))
    m = mujoco.MjModel.from_xml_path(a.scene)
    d = mujoco.MjData(m)
    H = a.height
    W3 = H * 4 // 3
    side = mujoco.Renderer(m, H, W3)
    head = mujoco.Renderer(m, 480, 640)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.azimuth, cam.elevation = 2.6, 145.0, -18.0
    box = m.body("box").id
    hw = 640 * H // 480
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                           f"{W3 + hw}x{H}", "-r", f"{fps:g}", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                           "-crf", "22", "-movflags", "+faststart", a.out], stdin=subprocess.PIPE)
    for k in sel:
        d.qpos[:] = Q[k]
        mujoco.mj_forward(m, d)
        cam.lookat[:] = d.qpos[:3] + np.array([0.25, 0.0, -0.25])
        side.update_scene(d, camera=cam)
        head.update_scene(d, camera="head_d435")
        img = np.concatenate([side.render(), cv2.resize(head.render(), (hw, H))], axis=1).copy()
        txt = f"sim t={t[k] - t0:6.1f}s  pelvis z={d.qpos[2]:.3f} m  box z={d.xpos[box][2]:.3f} m"
        cv2.putText(img, txt, (14, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        if a.title:
            cv2.putText(img, a.title, (14, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (120, 255, 120), 2)
        mk = mark_at(mt, mx, float(t[k]))
        if mk:
            cv2.putText(img, mk[:110], (14, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 120), 2)
        ff.stdin.write(img.tobytes())
    ff.stdin.close()
    ff.wait()
    print(f"{a.out}: {len(sel)} frames, {len(sel) / fps:.1f} s at {fps:g} fps (sim t {t0:.1f}..{t1:.1f})")


if __name__ == "__main__":
    main()
