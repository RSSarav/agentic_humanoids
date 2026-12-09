#!/usr/bin/env python3
"""Add the ``pick_stand`` entries to the real-robot motion bank from DreamControl's released real-G1 pick clips.

``TrajGen/sample/Pick_real2/*.pkl`` (300 clips, 195 frames at 20 Hz) are one stand-in-place side pick re-optimised for
a grid of hand offsets (``Pick_real1/refine_motions.py``): legs, pelvis and left arm fixed, the right hand comes in
from the side, rests, lifts ~6 cm and stays there. Same two steps as ``build_dc_stand_bank.py`` (the pickles hold
jaxlie objects, the repo needs pydantic):

  1. ``dump``  (DreamControl retarget env): every pkl -> one ``.npz`` of plain arrays.
  2. ``build`` (any repo env): ``adapter.import_dc.import_dc_dict`` -> contact frame -> ``motiongen.cache.MotionBank.add``
     into the same bank folder as the presses (entries are looked up per skill id).

Contact frame and target, measured with FK on the 300 clips:
  * ``grab_pos_real`` is the same point in every file ([0.318, -0.097, 1.026]): it is the base clip's tag, not this
    clip's target. The target stored in the bank is the FK position of the rubber-hand origin at the contact frame.
  * at the released ``grab_idx`` (33) the hand is still moving in 271 of 300 clips: it travels 0.024 m more (median;
    max 0.059 m) and comes to rest at frame 35-36, stays for 6 frames (0.3 s) and starts the lift at frame 42-43.
    The contact frame is therefore the first frame of that rest (``--rest-speed``, ``--rest-frames``), and the
    ``contact`` phase is the rest, so the pick IK (``motiongen.pick.ik_carry``) holds the target through it and carries
    the correction through the lift.
  * the wrist (``right_wrist_yaw_link``) is within 2.5 deg of the pelvis axes at that frame: hand along +x, wrist z up.

Usage:
  <dc_python> scripts/real/build_dc_pick_bank.py dump  --dc-dir <DreamControl> --out runs/real/dc_pick_real2_npz
  <ah_python> scripts/real/build_dc_pick_bank.py build --npz-dir runs/real/dc_pick_real2_npz --version dc_real_v1
Sample output of ``build``:
  bank runs/motiongen/bank/dc_real_v1: 300 pick_stand entries; contact frame 36 (released grab_idx 33, hand 0.024 m
  from there), rest until frame 42; hand x 0.27..0.39, y -0.40..-0.03, z 1.04..1.05 m (robot_base)

Top grasp (``real.pick_top``): ``TrajGen/sample/Pick_Top_real1/*.pkl`` (301 clips, same format and length) are the same
pick with the palm turned down, stored under the bank skill id ``pick_top_stand``. Measured with FK on the 301 clips:
  * at the rest the wrist is within 2.6 deg of palm straight down, fingers forward (wrist x = +x, wrist y = -z, wrist
    z = +y); rubber-hand origin x 0.28..0.39, y -0.32..-0.07, z 0.87..0.89 m.
  * the hand goes up to 0.11 m (median; 0.07..0.13) above the rest height (frame 28-29), then comes straight down in
    4 frames (0.2 s; at most 0.021 m sideways in the last 0.05 m) and is at rest at the released ``grab_idx`` (33) in
    every clip (hand speed at most 0.014 m/s). In 235 clips it then jumps once between frames 35 and 36 (median
    0.003 m, max 0.028 m) and rests again until frame 42; the lift starts from that second pose. The same rule as above
    therefore gives the contact frame: first frame of a rest of ``--rest-frames`` frames (36 in 233 clips, 33 in 65,
    37 and 38 in one each). In the 6 frames before it the hand is up to 0.027 m to the side of and 0.018 m below
    where it rests; ``real.pick_top_motion.descent_offsets`` takes that out.
  * one clip (``base_100_-89``) never rests that long before the lift; ``--max-rest-delay`` skips it.
  * the lift is 0.067 m (median; 0.053..0.072) straight up at 0.037 m/s, over by frame 77; the hand stays there.

  <dc_python> scripts/real/build_dc_pick_bank.py dump  --dc-dir <DreamControl> --source Pick_Top_real1 \
      --out runs/real/dc_pick_top_real1_npz
  <ah_python> scripts/real/build_dc_pick_bank.py build --npz-dir runs/real/dc_pick_top_real1_npz --version dc_real_v1 \
      --skill pick_top_stand --source-name Pick_Top_real1 --max-rest-delay 10
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def dump(dc_dir: str, out: str, source: str = "Pick_real2") -> None:
    import pickle

    import numpy as np

    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    files = sorted(glob.glob(os.path.join(dc_dir, "TrajGen/sample", source, "*.pkl")))
    if not files:
        sys.exit(f"no {source}/*.pkl under {dc_dir}")
    os.makedirs(out, exist_ok=True)
    for f in files:
        raw = pickle.load(open(f, "rb"))
        arr = {}
        for k, v in raw.items():  # == adapter.import_dc.to_numpy
            arr[k] = np.asarray(v.wxyz_xyz) if hasattr(v, "wxyz_xyz") else (
                v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v))
        np.savez(os.path.join(out, Path(f).stem + ".npz"), source=f, **arr)
    print(f"dumped {len(files)} clips to {out}")


def rest_after(hand, start: int, fps: float, speed: float, frames: int) -> tuple[int, int]:
    """``(first, last)`` frame of the hand's first rest at or after ``start``: hand speed below ``speed`` m/s for at
    least ``frames`` frames. Falls back to ``(start, start)`` when the hand never rests."""
    import numpy as np

    still = np.linalg.norm(np.diff(hand, axis=0), axis=1) * fps < speed  # still[t]: between frames t and t + 1
    for a in range(start, len(still) - frames):
        if still[a:a + frames].all():
            b = a
            while b < len(still) and still[b]:
                b += 1
            return a, b
    return start, start


def build(npz_dir: str, version: str, root: str | None, skill: str, rest_speed: float, rest_frames: int,
          source_name: str = "Pick_real2", max_rest_delay: int | None = None) -> None:
    import numpy as np

    sys.path.insert(0, str(REPO / "src"))
    from agentic_humanoids.adapter.fk import effector_pos
    from agentic_humanoids.adapter.import_dc import import_dc_dict
    from agentic_humanoids.motiongen.cache import MotionBank
    from agentic_humanoids.motiongen.config import load_config, resolve_path
    from agentic_humanoids.schemas import Phase

    cfg = load_config()
    bank = MotionBank(Path(root) if root else resolve_path(cfg["bank"]["dir"]) / version)
    files = sorted(glob.glob(os.path.join(npz_dir, "*.npz")))
    if not files:
        sys.exit(f"no *.npz in {npz_dir} (run the dump step first)")
    tips, frames, ends, grabs, moved, skipped = [], [], [], [], [], []
    for f in files:
        z = np.load(f)
        d = {k: z[k] for k in z.files if k != "source"}
        d["grab_pos"] = d["grab_pos_real"]  # the importer's tag key; the target itself is recomputed from FK
        m = import_dc_dict(d, "Pick", "real", str(z["source"]), run_validation=False)
        hand = effector_pos(m.q.astype(float), m.root_pos.astype(float), m.root_quat.astype(float), "right_rubber_hand")
        g = int(d["grab_idx"])
        c, e = rest_after(hand, g, float(m.fps), rest_speed, rest_frames)
        if max_rest_delay is not None and (c == e or c - g > max_rest_delay):  # no rest before the lift: not a pick clip
            skipped.append(Path(f).stem)
            continue
        s = min(p.start for p in m.phases if p.name == "reach") if any(p.name == "reach" for p in m.phases) else max(0, c - 20)
        ph = [p for p in m.phases if p.end <= s] + [Phase("reach", s, c), Phase("contact", c, e + 1),
                                                    Phase("retract", e + 1, m.num_frames)]
        prov = dict(m.provenance)
        prov["pick_contact"] = {"dc_grab_idx": g, "contact_frame": c, "rest_end_frame": e}
        tip = hand[c]  # rubber-hand origin at the contact frame; root sits at xy 0, yaw 0 = robot_base
        m = m.copy(contact_frame=c, phases=ph, provenance=prov,
                   target={**m.target, "world": tip.tolist(), "pelvis": (tip - m.root_pos[0]).tolist()})
        bank.add(m, skill, "stand", tip, meta={"source": Path(str(z["source"])).name, "contact_frame": c,
                                               "rest_end_frame": e, "dc_grab_idx": g})
        tips.append(tip), frames.append(c), ends.append(e), grabs.append(g)
        moved.append(float(np.linalg.norm(hand[c] - hand[g])))
    bank.index[f"description_{skill}"] = (f"DreamControl {source_name} (released real-G1 stand picks), contact frame = "
                                          "first frame of the hand's rest after grab_idx")
    p = bank.save()
    t = np.array(tips)
    if skipped:
        print(f"skipped {len(skipped)} clips without a rest within {max_rest_delay} frames of grab_idx: {skipped}")
    print(f"bank {p.parent}: {len(tips)} {skill} entries; contact frame {int(np.median(frames))} (released grab_idx "
          f"{int(np.median(grabs))}, hand {np.median(moved):.3f} m from there), rest until frame {int(np.median(ends))}; "
          f"hand x {t[:, 0].min():.2f}..{t[:, 0].max():.2f}, y {t[:, 1].min():.2f}..{t[:, 1].max():.2f}, "
          f"z {t[:, 2].min():.2f}..{t[:, 2].max():.2f} m (robot_base)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("dump")
    a.add_argument("--dc-dir", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--source", default="Pick_real2", help="folder under TrajGen/sample")
    b = sub.add_parser("build")
    b.add_argument("--npz-dir", required=True)
    b.add_argument("--version", default="dc_real_v1")
    b.add_argument("--root", default=None, help="bank folder (default <motiongen bank.dir>/<version>)")
    b.add_argument("--skill", default="pick_stand", help="skill id of the bank entries")
    b.add_argument("--rest-speed", type=float, default=0.02, help="hand speed (m/s) below which it is at rest")
    b.add_argument("--rest-frames", type=int, default=4, help="frames the hand must stay at rest")
    b.add_argument("--source-name", default="Pick_real2", help="DreamControl sample folder, for the bank description")
    b.add_argument("--max-rest-delay", type=int, default=None,
                   help="skip a clip whose rest starts more than this many frames after grab_idx (default: keep all)")
    args = ap.parse_args()
    if args.cmd == "dump":
        dump(args.dc_dir, args.out, args.source)
    else:
        build(args.npz_dir, args.version, args.root, args.skill, args.rest_speed, args.rest_frames, args.source_name,
              args.max_rest_delay)


if __name__ == "__main__":
    main()
