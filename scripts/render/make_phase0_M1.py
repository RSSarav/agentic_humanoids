#!/usr/bin/env python3
"""Phase0/M1 demo (SONIC env): side-by-side kinematic replay of
(left)   regenerated DreamControl Button_Press motion (runs/trajgen/baseline, export_dc_motion.py)
(middle) the DreamControl sample motion that SONIC was actually fed in the compat investigation
         (submodules/.../Button_Press_sim2 - NOT the same sample as the regenerated one)
(right)  pretrained SONIC tracking of the middle motion (compat-investigation traj.npz, run4_raw_fixheight).

Usage: make_phase0_M1.py <regen.npz> <sample.npz> <traj.npz> <motion_key> <out.mp4> [numbers.json]
"""
import json
import os
import sys

import numpy as np

from agentic_humanoids.render import fk_body_positions, reorder_joints, rotmat_to_quat_wxyz
from agentic_humanoids.render.core import MotionArrays, render_frames, side_by_side

BTN = {"name": "button", "type": "sphere", "size": [0.035], "rgba": [0.9, 0.1, 0.1, 1.0]}


def pelvis_quat_from_bodies(body_pos, names):
    """Approx pelvis orientation (wxyz) from tracked body positions: y = left-right hip, z = pelvis->torso."""
    ix = {n: i for i, n in enumerate(names)}
    y = body_pos[:, ix["left_hip_roll_link"]] - body_pos[:, ix["right_hip_roll_link"]]
    z = body_pos[:, ix["torso_link"]] - body_pos[:, ix["pelvis"]]
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    y = y - (y * z).sum(1, keepdims=True) * z
    y /= np.linalg.norm(y, axis=1, keepdims=True)
    x = np.cross(y, z)
    return rotmat_to_quat_wxyz(np.stack([x, y, z], axis=2))


def main(regen_npz, dc_npz, traj_npz, key, out, num_json=None):
    dc = np.load(dc_npz)
    rg = np.load(regen_npz)
    regen = MotionArrays(rg["q"], rg["root_pos"], rg["root_quat"], float(rg["fps"]))
    ref = MotionArrays(dc["q"], dc["root_pos"], dc["root_quat"], float(dc["fps"]))
    tgt = dc["target_pos"]
    d = np.load(traj_npz)
    keys = [str(k) for k in d["motion_keys"]]
    e = keys.index(key)
    fr = d["frame"][:, e]
    n = int(np.argmax(np.diff(fr) < 0)) + 1 if np.any(np.diff(fr) < 0) else len(fr)  # stop at env reset
    q_rob = reorder_joints(d["robot_q"][:n, e], d["joint_names"])
    q_ref = reorder_joints(d["ref_q"][:n, e], d["joint_names"])
    names = [str(b) for b in d["body_names"]]
    rb, fb = d["robot_body"][:n, e].astype(np.float64), d["ref_body"][:n, e].astype(np.float64)
    off_xy = fb[0, 0, :2] - dc["root_pos"][0, :2]          # remove IsaacLab env-origin offset
    rb[..., :2] -= off_xy
    fb[..., :2] -= off_xy
    root = rb[:, 0]
    quat = pelvis_quat_from_bodies(rb, names)
    sonic = MotionArrays(q_rob, root, quat, fps=50.0)
    kw = dict(fps_out=25, size=(320, 240))
    a, fps = render_frames(regen, scene_objects=[dict(BTN, pos=[float(x) for x in rg["target_pos"]])],
                           label="regenerated sample", **kw)
    m, _ = render_frames(ref, scene_objects=[dict(BTN, pos=[float(x) for x in tgt])], label="sample fed to SONIC", **kw)
    b, _ = render_frames(sonic, scene_objects=[dict(BTN, pos=[float(x) for x in tgt])], label="SONIC tracked", **kw)
    path = side_by_side([a, m, b], out, fps, titles=["DreamControl regenerated", "DreamControl sample", "SONIC tracked (sim)"])
    wr = ["left_wrist_yaw_link", "right_wrist_yaw_link"]
    fk = fk_body_positions(regen.q, regen.root_pos, regen.root_quat, wr)
    nums = {
        "motion_key": key, "tracked_steps": n, "tracked_seconds": n / 50.0, "dc_frames": int(len(ref.q)),
        "sonic_ref_vs_sample_q_rmse_rad": float(np.sqrt(np.mean((q_ref - np.stack(
            [np.interp(np.arange(n) / 50.0, np.arange(len(ref.q)) / 20.0, ref.q[:, j]) for j in range(29)], 1)) ** 2))),
        "terminated_steps": int(d["terminated"][:n, e].sum()),
        "joint_rmse_rad_robot_vs_ref": float(np.sqrt(np.mean((q_rob - q_ref) ** 2))),
        "pelvis_pos_err_m_mean": float(np.linalg.norm(rb[:, 0] - fb[:, 0], axis=1).mean()),
        "pelvis_pos_err_m_final": float(np.linalg.norm(rb[-1, 0] - fb[-1, 0])),
        "wrist_to_target_min_m": {s: float(np.linalg.norm(rb[:, names.index(f"{s}_wrist_yaw_link")] - tgt,
                                                            axis=1).min()) for s in ("left", "right")},
        "ref_wrist_to_target_min_m_in_sonic_ref": {s: float(np.linalg.norm(
            fb[:, names.index(f"{s}_wrist_yaw_link")] - tgt, axis=1).min()) for s in ("left", "right")},
        "robot_vs_ref_wrist_pos_err_m_mean": {s: float(np.linalg.norm(
            rb[:, names.index(f"{s}_wrist_yaw_link")] - fb[:, names.index(f"{s}_wrist_yaw_link")],
            axis=1).mean()) for s in ("left", "right")},
        "regen_dc_wrist_to_target_min_m": {s: float(np.linalg.norm(fk[:, i] - rg["target_pos"], axis=1).min())
                                           for i, s in enumerate(("left", "right"))},
        "regen_dc_frames": int(len(regen.q)),
        "clip_bytes": os.path.getsize(path), "clip": path,
    }
    print(json.dumps(nums, indent=1))
    if num_json:
        json.dump(nums, open(num_json, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:7])
