#!/usr/bin/env python3
"""Build the ``press_button_stand`` motion bank from DreamControl's released real-robot press clips.

DreamControl made its real-G1 press trajectories with ``TrajGen/sample/Button_Press_real1/refine_motions.py``: one
diffusion + retarget base motion, re-optimised for a grid of 501 hand offsets (``Button_Press_real2/*.pkl``). Legs are
fixed in one stance, the pelvis does not move, and the left arm is fixed, so these clips suit a robot in a gantry.
API-1's ``bank_only`` mode (``motiongen.cache.bank_generate``) then picks the nearest clip and moves the hand onto the
exact target with the repo's arm IK (issue 130).

Two steps, because the pickles hold jaxlie objects and the repo needs pydantic (no server env has both):

  1. ``dump``  (DreamControl retarget env: jax, jaxlie, torch): every pkl -> one ``.npz`` of plain arrays (the same
     conversion as ``adapter.import_dc.to_numpy``; this env cannot import the repo).
  2. ``build`` (any repo env, e.g. the sonic env): ``adapter.import_dc.import_dc_dict`` (27 -> 29, +0.035 m ground fix,
     phases) -> ``orchestrator.press_clip.press_frame`` / ``with_press_frame`` (the released ``grab_idx`` is ~17 frames
     after the hand's deepest point; the existing press-frame helper finds it) -> ``motiongen.cache.MotionBank.add``.

Usage:
  <dc_python> scripts/real/build_dc_stand_bank.py dump  --dc-dir <DreamControl> --out runs/real/dc_real2_npz
  <ah_python> scripts/real/build_dc_stand_bank.py build --npz-dir runs/real/dc_real2_npz --version dc_real_v1
Sample output of ``build``:
  bank runs/motiongen/bank/dc_real_v1: 501 entries; press frame 39 (released grab_idx 56); hand x 0.26..0.36,
  y -0.29..-0.08, z 0.87..1.02 m (robot_base)
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def dump(dc_dir: str, out: str) -> None:
    import pickle

    import numpy as np

    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    files = sorted(glob.glob(os.path.join(dc_dir, "TrajGen/sample/Button_Press_real2/*.pkl")))
    if not files:
        sys.exit(f"no Button_Press_real2/*.pkl under {dc_dir}")
    os.makedirs(out, exist_ok=True)
    for f in files:
        raw = pickle.load(open(f, "rb"))
        arr = {}
        for k, v in raw.items():  # == adapter.import_dc.to_numpy
            arr[k] = np.asarray(v.wxyz_xyz) if hasattr(v, "wxyz_xyz") else (
                v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v))
        np.savez(os.path.join(out, Path(f).stem + ".npz"), source=f, **arr)
    print(f"dumped {len(files)} clips to {out}")


def build(npz_dir: str, version: str, root: str | None) -> None:
    import numpy as np

    sys.path.insert(0, str(REPO / "src"))
    from agentic_humanoids.adapter.import_dc import import_dc_dict
    from agentic_humanoids.motiongen.cache import MotionBank
    from agentic_humanoids.motiongen.config import load_config, resolve_path
    from agentic_humanoids.motiongen.convert import ee_contact_point
    from agentic_humanoids.orchestrator.press_clip import press_frame, with_press_frame

    cfg = load_config()
    bank = MotionBank(Path(root) if root else resolve_path(cfg["bank"]["dir"]) / version)
    files = sorted(glob.glob(os.path.join(npz_dir, "*.npz")))
    tips, frames, grabs = [], [], []
    for f in files:
        z = np.load(f)
        d = {k: z[k] for k in z.files if k != "source"}
        d["hit_pos"] = d["hit_pos_real"]  # the importer's tag key; the target itself is recomputed from FK
        m = import_dc_dict(d, "Button_Press", "real", str(z["source"]), run_validation=False)
        c = press_frame(m, "right", [1.0, 0.0, 0.0])
        m = with_press_frame(m, c)
        tip = ee_contact_point(m)  # rubber-hand origin at the press frame; root sits at xy 0, yaw 0 = robot_base
        m.target = {**m.target, "world": tip.tolist(), "pelvis": (tip - m.root_pos[0]).tolist()}
        bank.add(m, "press_button_stand", "stand", tip, meta={"source": Path(str(z["source"])).name, "press_frame": c})
        tips.append(tip), frames.append(c), grabs.append(int(d["grab_idx"]))
    bank.index["description"] = "DreamControl Button_Press_real2 (released real-G1 stand presses), press frame re-found"
    p = bank.save()
    t = np.array(tips)
    print(f"bank {p.parent}: {len(files)} entries; press frame {int(np.median(frames))} (released grab_idx "
          f"{int(np.median(grabs))}); hand x {t[:, 0].min():.2f}..{t[:, 0].max():.2f}, y {t[:, 1].min():.2f}.."
          f"{t[:, 1].max():.2f}, z {t[:, 2].min():.2f}..{t[:, 2].max():.2f} m (robot_base)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("dump")
    a.add_argument("--dc-dir", required=True)
    a.add_argument("--out", required=True)
    b = sub.add_parser("build")
    b.add_argument("--npz-dir", required=True)
    b.add_argument("--version", default="dc_real_v1")
    b.add_argument("--root", default=None, help="bank folder (default <motiongen bank.dir>/<version>)")
    args = ap.parse_args()
    if args.cmd == "dump":
        dump(args.dc_dir, args.out)
    else:
        build(args.npz_dir, args.version, args.root)


if __name__ == "__main__":
    main()
