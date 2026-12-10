#!/usr/bin/env python3
"""Measure DreamControl's released two-hand pick clips (``TrajGen/sample/Bimanual_Pick_real``,
``Bimanual_Pick_Drop_real``): where the hands are at the rest, how they face, what the body does, how the box is lifted.

Why they are not in the real motion bank (``real.pick_bimanual`` solves its own arm motion instead): each folder holds
ONE clip, a squat pick for a 0.37 m wide box on a 0.50 m platform. The pelvis drops 0.13 m and pitches forward, the
legs move up to 1.06 rad (the real export allows 0.001 rad), and 0.12 m of the 0.155 m lift is the legs standing up.
With the arms alone on a standing body the hands rest at 0.87 m with the fingers pitched up 25 deg, then go DOWN.
DreamControl runs these clips with its own Bimanual_Pick policy, trained with the box in the loop.

Two steps, as ``build_dc_pick_bank.py`` (the pickles hold jaxlie objects):
  1. ``dump``    (DreamControl retarget env): every pkl of a sample folder -> one ``.npz`` of plain arrays.
  2. ``measure`` (any repo env): FK on the dumped clip, numbers printed.

Usage:
  <dc_python> scripts/real/measure_dc_bimanual.py dump --dc-dir <DreamControl> --source Bimanual_Pick_real --out runs/real/dc_bimanual_npz
  <ah_python> scripts/real/measure_dc_bimanual.py measure runs/real/dc_bimanual_npz/0_n_500.npz
Sample output of ``measure`` (Bimanual_Pick_real/0_n_500; Bimanual_Pick_Drop_real is the same clip up to the lift, then
goes back to the start pose):
  234 frames at 20 Hz, released grab_idx 137 (hands still moving 0.05 m/s); rest = frames 138..147
  at the rest (frame 142): right hand [0.289, -0.179, 0.609], left [0.291, 0.186, 0.604], separation 0.365 m
    right wrist: fingers [1.0, -0.01, -0.04], palm normal [0.01, 1.0, -0.0]; left: fingers [1.0, 0.0, -0.04], palm normal [0.0, -1.0, 0.0]
  body: pelvis z 0.778 -> 0.656 -> 0.773 m (start, rest, end), pitch 0.0 / 27.5 / 4.4 deg, legs move up to 1.06 rad, waist 0.05 rad
  before the rest: hands widest 0.589 m apart (frame 47); last 20 frames: 0.041 m inward per hand, 0.009 m forward
  lift: hand z +0.155 m, of which the pelvis +0.118 m; separation 0.354..0.380 m after the rest; ends holding (no set-down)
  arms alone on the standing body: rest at right [0.346, -0.139, 0.87], fingers pitched 25.0 deg up; afterwards the hands go to z 0.785 m
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def measure(npz: str, rest_speed: float = 0.04, lead_frames: int = 20) -> dict:
    """FK measurements of one dumped two-hand clip; prints them and returns the numbers."""
    import numpy as np

    sys.path.insert(0, str(REPO / "src"))
    from agentic_humanoids.adapter.fk import BODY_NAMES, effector_pos, fk_bodies
    from agentic_humanoids.adapter.import_dc import import_dc_dict
    from agentic_humanoids.frames.pose import quat_to_mat

    z = np.load(npz)
    d = {k: z[k] for k in z.files if k != "source"}
    d["grab_pos"] = d["squat_pos_real"] if "squat_pos_real" in d else d["grab_pos_real"]  # the importer's tag key
    m = import_dc_dict(d, "Pick", "real", str(z["source"]), run_validation=False)
    q, rp, rq = m.q.astype(float), m.root_pos.astype(float), m.root_quat.astype(float)
    n, fps, g = len(q), float(m.fps), int(d["grab_idx"])
    _, rot = fk_bodies(q, rp, rq)
    wl, wr = BODY_NAMES.index("left_wrist_yaw_link"), BODY_NAMES.index("right_wrist_yaw_link")
    hl, hr = effector_pos(q, rp, rq, "left_rubber_hand"), effector_pos(q, rp, rq, "right_rubber_hand")
    speed = np.maximum(np.linalg.norm(np.diff(hl, axis=0), axis=1), np.linalg.norm(np.diff(hr, axis=0), axis=1)) * fps
    low = 60 + int(np.argmin(hr[60:, 2]))  # the hands are lowest just after the rest; the rest is the slow run before it
    b = max(i for i in range(low) if speed[i] < rest_speed)
    a = b
    while a > 0 and speed[a - 1] < rest_speed:
        a -= 1
    r = (a + b) // 2
    sep = np.linalg.norm(hl - hr, axis=1)
    pitch = [float(np.degrees(np.arctan2(quat_to_mat(rq[t])[0, 2], quat_to_mat(rq[t])[2, 2]))) for t in (0, r, n - 1)]
    wide = int(np.argmax(sep[:a]))
    qs = q.copy()
    qs[:, :15] = q[0, :15]  # arms alone: legs and waist of frame 0, pelvis of frame 0
    rps, rqs = np.tile(rp[0], (n, 1)), np.tile(rq[0], (n, 1))
    hr2 = effector_pos(qs, rps, rqs, "right_rubber_hand")
    fingers2 = fk_bodies(qs, rps, rqs)[1][r, wr][:, 0]
    out = {"frames": n, "fps": fps, "grab_idx": g, "rest_frames": [a, b], "right_hand": hr[r], "left_hand": hl[r],
           "separation_m": float(sep[r]), "pelvis_z_m": [float(rp[t, 2]) for t in (0, r, n - 1)], "pelvis_pitch_deg": pitch,
           "leg_motion_rad": float(np.ptp(q[:, :12], axis=0).max()), "waist_motion_rad": float(np.ptp(q[:, 12:15], axis=0).max()),
           "widest_m": float(sep[wide]), "lift_m": float(hr[b:, 2].max() - hr[r, 2]), "pelvis_rise_m": float(rp[b:, 2].max() - rp[r, 2]),
           "standing_rest_right": hr2[r], "standing_fingers_pitch_deg": float(np.degrees(np.arcsin(fingers2[2]))),
           "standing_end_z_m": float(hr2[-1, 2])}  # fmt: skip
    f3 = lambda v: [round(float(x), 3) for x in v]  # noqa: E731
    f2 = lambda v: [round(float(x), 2) for x in v]  # noqa: E731
    print(f"{n} frames at {fps:.0f} Hz, released grab_idx {g} (hands still moving {speed[g]:.2f} m/s); rest = frames {a}..{b}")
    print(f"at the rest (frame {r}): right hand {f3(hr[r])}, left {f3(hl[r])}, separation {sep[r]:.3f} m")
    print(f"  right wrist: fingers {f2(rot[r, wr][:, 0])}, palm normal {f2(rot[r, wr][:, 1])}; "
          f"left: fingers {f2(rot[r, wl][:, 0])}, palm normal {f2(-rot[r, wl][:, 1])}")
    print(f"body: pelvis z {rp[0, 2]:.3f} -> {rp[r, 2]:.3f} -> {rp[-1, 2]:.3f} m (start, rest, end), pitch "
          f"{pitch[0]:.1f} / {pitch[1]:.1f} / {pitch[2]:.1f} deg, legs move up to {out['leg_motion_rad']:.2f} rad, "
          f"waist {out['waist_motion_rad']:.2f} rad")
    print(f"before the rest: hands widest {sep[wide]:.3f} m apart (frame {wide}); last {lead_frames} frames: "
          f"{(sep[a - lead_frames] - sep[a]) / 2:.3f} m inward per hand, {hr[a, 0] - hr[a - lead_frames, 0]:.3f} m forward")
    back = "returns to the start pose" if np.abs(q[-1] - q[0]).max() < 0.05 else "ends holding (no set-down)"
    print(f"lift: hand z +{out['lift_m']:.3f} m, of which the pelvis +{out['pelvis_rise_m']:.3f} m; separation "
          f"{sep[b:].min():.3f}..{sep[b:].max():.3f} m after the rest; {back}")
    print(f"arms alone on the standing body: rest at right {f3(hr2[r])}, fingers pitched "
          f"{out['standing_fingers_pitch_deg']:.1f} deg up; afterwards the hands go to z {hr2[-1, 2]:.3f} m")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    du = sub.add_parser("dump", help="pkl -> npz (DreamControl retarget env)")
    du.add_argument("--dc-dir", required=True)
    du.add_argument("--source", default="Bimanual_Pick_real", help="folder under TrajGen/sample")
    du.add_argument("--out", default="runs/real/dc_bimanual_npz")
    me = sub.add_parser("measure", help="FK numbers of dumped clips (any repo env)")
    me.add_argument("npz", nargs="+")
    me.add_argument("--rest-speed", type=float, default=0.04, help="both hands slower than this (m/s) = at rest")
    a = ap.parse_args()
    if a.cmd == "dump":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from build_dc_pick_bank import dump

        dump(a.dc_dir, a.out, a.source)
    else:
        for f in a.npz:
            print(f"== {f}")
            measure(f, a.rest_speed)


if __name__ == "__main__":
    main()
