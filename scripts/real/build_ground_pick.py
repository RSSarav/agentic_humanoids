#!/usr/bin/env python3
"""Dump DreamControl's released ground-pick clips (pickles of jaxlie/torch objects) to plain ``.npz`` for the repo.

The pickles need JAX, jaxlie and torch (the DreamControl retarget env, ``AH_DC_PYTHON`` in ``configs/real/hosts.env``);
the repo side (``real.ground_pick``) reads the ``.npz`` in any env. Clips: ``Ground_Pick_Top_sim2/0_n.pkl`` (top grasp,
the one ``configs/real/g1_real.yaml`` ``ground_pick`` uses) and ``Ground_Pick_sim2/0_n.pkl`` (side grasp).

Usage (normally through ``scripts/real/g1_task.sh ground setup``):
    JAX_PLATFORMS=cpu <dc_python> scripts/real/build_ground_pick.py dump --dc-dir <DreamControl> --out runs/real/dc_ground_npz
Sample output:
    Ground_Pick_Top_sim2: 195 frames, grab_idx 60 -> runs/real/dc_ground_npz/Ground_Pick_Top_sim2.npz
    Ground_Pick_sim2: 215 frames, grab_idx 120 -> runs/real/dc_ground_npz/Ground_Pick_sim2.npz
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path

CLIPS = ("Ground_Pick_Top_sim2/0_n.pkl", "Ground_Pick_sim2/0_n.pkl")


def to_arrays(raw: dict) -> dict:
    """Plain numpy arrays from a DreamControl pickle dict (same conversion as ``adapter.import_dc.to_numpy``).

    Example:
        >>> import numpy as np
        >>> sorted(to_arrays({"grab_idx": 3, "joints": np.zeros((2, 27))}))
        ['grab_idx', 'joints']
    """
    import numpy as np

    return {k: np.asarray(v.wxyz_xyz) if hasattr(v, "wxyz_xyz") else (
        v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)) for k, v in raw.items()}  # fmt: skip


def dump(dc_dir: str, out: str) -> int:
    import numpy as np

    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    Path(out).mkdir(parents=True, exist_ok=True)
    n = 0
    for rel in CLIPS:
        f = Path(dc_dir) / "TrajGen/sample" / rel
        if not f.exists():
            print(f"missing {f}", file=sys.stderr)
            continue
        arr = to_arrays(pickle.load(open(f, "rb")))
        dst = Path(out) / f"{rel.split('/')[0]}.npz"
        np.savez(dst, source=str(f), **arr)
        print(f"{rel.split('/')[0]}: {len(arr['joints'])} frames, grab_idx {int(arr['grab_idx'])} -> {dst}")
        n += 1
    return 0 if n else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["dump"])
    ap.add_argument("--dc-dir", required=True)
    ap.add_argument("--out", default="runs/real/dc_ground_npz")
    a = ap.parse_args(argv)
    return dump(a.dc_dir, a.out)


if __name__ == "__main__":
    sys.exit(main())
