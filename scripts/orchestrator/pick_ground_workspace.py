#!/usr/bin/env python
"""062 evidence: how low can the palm go from the generated crouches with the waist fixed (G1 29-DoF, 27 + zeros)?

For every ground-pick clip of the pick bank (``runs/motiongen/bank_pick/v1``, skill ``pick_ground``) the pelvis pose and
the waist / leg joints are taken at the clip's contact frame (the deepest generated crouch at the grasp) and the 7 arm
joints of the grasping side are sampled uniformly inside their limits (``--samples`` configurations, seed 0). The
forward kinematics (WS-ik ``ArmChain``, palm point = the sim's attach point) gives the lowest palm height reachable in front
of the robot (robot_base x 0.15-0.9 m, |y| <= 0.45 m), which is compared with the palm height a floor-level grasp needs
(side_back_down: palm point at the ball centre, ball radius 4 cm -> 0.04 m) and with the 062 stand top. Optionally the
pelvis heights SONIC actually reached in executed 062 runs (``--runs``, telemetry) are reported: SONIC did not reach the
generated crouch depth. **Grasp = attachment abstraction** (fixed Dex3 fingers).

Usage:
    .envs/sonic/bin/python scripts/orchestrator/pick_ground_workspace.py --runs runs/orchestrator/pick/t062_v2 --out runs/orchestrator/pick/ground_workspace.json

Example output:
    clip ground_700_-150_300: pelvis z 0.41 m pitch 27 deg -> lowest palm 0.21 m (needs 0.04 m for a floor ball)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from agentic_humanoids.frames import Pose, quat_to_mat, quat_yaw  # noqa: E402


def lowest_palm(q_clip: np.ndarray, root_pos, root_quat, side: str, n: int, seed: int = 0) -> dict:
    """Lowest world palm height over ``n`` uniform arm samples (other joints from ``q_clip``), in front of the robot.

    Example:
        >>> from agentic_humanoids.schemas import CanonicalMotion
        >>> r = lowest_palm(np.zeros(29), [0, 0, 0.78], [1, 0, 0, 0], "right", 2000)
        >>> 0.2 < r["lowest_palm_z_m"] < 0.6
        True
    """
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
    from agentic_humanoids.orchestrator.pick.grasp import palm_offset

    ch = ArmChain(side, tuple(palm_offset(side)))
    rng = np.random.default_rng(seed)
    Q = np.repeat(np.asarray(q_clip, dtype=np.float64).reshape(1, 29), n, 0)
    Q[:, ch.free_idx] = rng.uniform(ch.lower, ch.upper, (n, ch.nv))
    p = ch.tip_pos(Q)
    pel = Pose(np.asarray(root_pos, dtype=np.float64), np.asarray(root_quat, dtype=np.float64))
    w = (quat_to_mat(pel.quat) @ p.T).T + pel.pos
    yaw = float(quat_yaw(pel.quat))
    R = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
    rb = (R @ (w[:, :2] - pel.pos[:2]).T).T
    front = (rb[:, 0] >= 0.15) & (rb[:, 0] <= 0.9) & (np.abs(rb[:, 1]) <= 0.45)
    z = w[front, 2]
    return {"lowest_palm_z_m": round(float(z.min()), 4), "p01_palm_z_m": round(float(np.percentile(z, 1)), 4), "samples_in_front": int(front.sum()),
            "lowest_palm_z_any_m": round(float(w[:, 2].min()), 4)}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bank", default="runs/motiongen/bank_pick/v1")
    ap.add_argument("--samples", type=int, default=200000)
    ap.add_argument("--runs", nargs="*", default=[], help="executed 062 run roots (telemetry) for the SONIC pelvis heights")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from agentic_humanoids.schemas import load_npz

    bank = REPO / a.bank
    idx = json.loads((bank / "index.json").read_text())["entries"]
    rows = []
    for e in idx:
        if not str(e["skill_id"]).startswith("pick_ground"):
            continue
        m = load_npz(bank / e["path"])
        c = int(m.contact_frame)
        side = "left" if str(m.end_effector or "").startswith("left") else "right"
        rq = np.asarray(m.root_quat[c], dtype=np.float64)
        Rm = quat_to_mat(rq)
        pitch = float(np.degrees(np.arcsin(np.clip(-Rm[2, 0], -1, 1))))
        r = lowest_palm(np.asarray(m.q[c], dtype=np.float64), m.root_pos[c], rq, side, a.samples)
        z_min_clip = float(np.asarray(m.root_pos)[:, 2].min())
        row = {"clip": e["id"], "side": side, "target_rb": e.get("target_rb"), "pelvis_z_contact_m": round(float(m.root_pos[c][2]), 4),
               "pelvis_pitch_deg": round(pitch, 1), "pelvis_z_min_clip_m": round(z_min_clip, 4), **r}  # fmt: skip
        rows.append(row)
        print(f"clip {e['id']}: pelvis z {row['pelvis_z_contact_m']:.3f} m pitch {pitch:.0f} deg -> lowest palm in front "
              f"{r['lowest_palm_z_m']:.3f} m (1st pct {r['p01_palm_z_m']:.3f}); floor ball needs 0.040 m", flush=True)  # fmt: skip
    sonic = []
    for root in a.runs:
        for rd in sorted(Path(root).iterdir()):
            tp = rd / "telemetry.npz"
            if not tp.exists():
                continue
            t = np.load(tp)
            sonic.append({"run": rd.name, "pelvis_z_min_m": round(float(t["root_pos"][:, 2].min()), 4)})
    if sonic:
        print("SONIC pelvis z min per executed run:", {s["run"]: s["pelvis_z_min_m"] for s in sonic})
    out = {"grasp_mode": "attach (attachment abstraction: fixed Dex3 fingers)", "waist": "fixed at the clip values (27 + zeros)",
           "floor_ball_palm_z_needed_m": 0.04, "clips": rows, "sonic_runs": sonic,
           "lowest_palm_over_clips_m": None if not rows else min(r["lowest_palm_z_m"] for r in rows)}  # fmt: skip
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1))
    print("lowest palm over all clips:", out["lowest_palm_over_clips_m"], "m")


if __name__ == "__main__":
    main()
