"""Replay the robot's leg odometry (``real.leg_odometry.LegOdometry``) on a sim record's qpos, per ``track`` mark of
``contacts_probe.sh``, at several stance-switch margins, beside the ground truth (pelvis xy in the start heading).

The record is 30 Hz (the robot's odometry runs on 500 Hz ``rt/lowstate``), so the numbers are indicative::

    .envs/sonic_sim/bin/python scripts/real/sim/odometry_replay.py . logs/sim_robot/contacts/walk_fixed_b/record.npz

Sample output line::

    track 5 [-0.2, 0.0]     truth -0.331 +0.029  m0.010 -0.112 +0.040 sw2  ...  m0.000 -0.324 -0.001 sw14
"""
import json, math, sys
import numpy as np
sys.path.insert(0, sys.argv[1] + "/src")
from agentic_humanoids.real.leg_odometry import LegOdometry

def yaw(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

for rec in sys.argv[2:]:
    r = np.load(rec, allow_pickle=True)
    t, Q = r["t"], r["qpos"].astype(float)
    marks = [(float(a), str(b)) for a, b in zip(r["mark_t"], r["mark_text"])]
    print("==", rec)
    for i, (t0, txt) in enumerate(marks):
        if not txt.startswith("track "):
            continue
        t1 = next((tm for tm, tx in marks[i + 1:] if not tx.startswith("cmd ")), float(t[-1]))
        k = np.nonzero((t >= t0) & (t < t1))[0]
        y0 = yaw(Q[k[0], 3:7]); d = Q[k[-1], :2] - Q[k[0], :2]
        truth = [math.cos(y0) * d[0] + math.sin(y0) * d[1], -math.sin(y0) * d[0] + math.cos(y0) * d[1]]
        row = [txt[:22].ljust(22), "truth %+.3f %+.3f" % tuple(truth)]
        for m in (0.01, 0.005, 0.002, 0.0):
            o = LegOdometry(m)
            for j in k:
                xy = o.update(Q[j, 7:36], Q[j, 3:7])
            row.append("m%.3f %+.3f %+.3f sw%d" % (m, xy[0], xy[1], o.switches))
        print("  ".join(row))
