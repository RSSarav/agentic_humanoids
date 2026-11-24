#!/usr/bin/env python3
"""Convert a compat-investigation traj.npz (one motion) to the telemetry.npz layout, then render_telemetry
(executed robot + translucent green ghost of the SONIC reference joint targets). SONIC env.

Usage: make_phase0_M1_compare.py <traj.npz> <motion_key> <out_telemetry.npz> <out.mp4>
"""
import sys

import numpy as np

from agentic_humanoids.render import render_telemetry, reorder_joints
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_phase0_M1 import pelvis_quat_from_bodies


def main(traj, key, out_npz, out_mp4):
    d = np.load(traj)
    e = [str(k) for k in d["motion_keys"]].index(key)
    fr = d["frame"][:, e]
    n = int(np.argmax(np.diff(fr) < 0)) + 1 if np.any(np.diff(fr) < 0) else len(fr)
    names = [str(b) for b in d["body_names"]]
    rb = d["robot_body"][:n, e].astype(np.float64)
    rb[..., :2] -= rb[0, 0, :2]
    np.savez(out_npz, t=np.arange(n) / 50.0, q_ref=reorder_joints(d["ref_q"][:n, e], d["joint_names"]),
             q=reorder_joints(d["robot_q"][:n, e], d["joint_names"]), root_pos=rb[:, 0],
             root_quat=pelvis_quat_from_bodies(rb, names), bodies_pos=rb)
    print(render_telemetry(out_npz, out_mp4, label="green ghost = SONIC ref joints", out_fps=25))


if __name__ == "__main__":
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    main(*sys.argv[1:5])
