#!/usr/bin/env python3
"""Export a DreamControl TrajGen ``*_n.pkl`` to a pure-numpy ``.npz`` (run in the TRAJGEN env).

Adapted from internal/Investigations/Incompatibilty_test/scripts/dreamcontrol_to_sonic_motionlib.py
(27->29 joint insert of zeros at indices 13,14; global_pose is wxyz+xyz; +0.035 m ground-height fix).
Output keys: q (T,29) MuJoCo order, root_pos (T,3), root_quat (T,4) wxyz, fps, target_pos (3,), grab_idx.

Run:
  JAX_PLATFORMS=cpu .envs/trajgen/bin/python -I scripts/render/export_dc_motion.py \
      runs/trajgen/baseline/TrajGen/sample/Button_Press_sim2/0_n.pkl runs/render/dc_button0.npz
"""
import pickle
import sys

import numpy as np

Z_FIX = 0.035  # required ground-height fix (0/14 motions survive in SONIC without it)


def to_np(x):
    if hasattr(x, "wxyz_xyz"):
        return np.asarray(x.wxyz_xyz)
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def main(src, dst):
    with open(src, "rb") as fh:
        d = pickle.load(fh)
    gp = to_np(d["global_pose"]).astype(np.float64)       # (T,7) wxyz xyz
    j27 = to_np(d["joints"]).astype(np.float64)           # (T,27)
    assert j27.shape[1] == 27, j27.shape
    q29 = np.insert(j27, [13, 13], 0.0, axis=1)           # waist_roll, waist_pitch := 0
    quat = gp[:, :4] / np.linalg.norm(gp[:, :4], axis=1, keepdims=True)
    pos = gp[:, 4:7].copy()
    pos[:, 2] += Z_FIX
    tgt = next((to_np(d[k]).astype(np.float64) for k in ("hit_pos", "grab_pos", "kick_pos", "sit_pos") if k in d),
               np.full(3, np.nan))
    np.savez(dst, q=q29, root_pos=pos, root_quat=quat, fps=20.0, target_pos=tgt,
             grab_idx=int(to_np(d["grab_idx"])) if "grab_idx" in d else -1)
    print(f"wrote {dst} T={len(q29)} z0={pos[0,2]:.3f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
