#!/usr/bin/env python3
"""FK equivalence (issue 041): DC 27-DoF URDF FK (yourdfpy) vs the adapter's numpy G1-29 FK on DC motions.

Adapted from internal/Investigations/Incompatibilty_test/scripts/dreamcontrol_to_sonic_motionlib.py (``dc_fk``) and
fk_check_sonic_vs_dreamcontrol.py. Run in the trajgen env (needs yourdfpy + jax/torch to unpickle):

    JAX_PLATFORMS=cpu .envs/trajgen/bin/python scripts/adapter/fk_equivalence.py \\
        --folders Button_Press_sim2 Pick_sim2 Kick_sim2 Sit_sim2 --per-folder 10 --out runs/fk_equivalence/run1

Writes ``<out>/fk_check.json`` with per-link max error (mm) over all files and frames. Expected: 0.00 mm everywhere
except the documented constant 10.0 mm ``torso_link`` frame relabel (URDF torso 0.054 vs MJCF 0.044 above the waist).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from agentic_humanoids.adapter.fk import fk_positions  # noqa: E402
from agentic_humanoids.adapter.import_dc import load_dc_pkl  # noqa: E402
from agentic_humanoids.adapter.joint_map import DC_JOINT_NAMES, map_27_to_29  # noqa: E402

URDF = (
    REPO
    / "submodules/DreamControl/Training/HumanoidVerse/humanoidverse/data/robots/g1/g1_27dof.urdf"
)
LINKS = ["pelvis", "torso_link", "left_knee_link", "right_knee_link", "left_ankle_roll_link",
         "right_ankle_roll_link", "left_elbow_link", "right_elbow_link", "left_wrist_roll_link",
         "right_wrist_roll_link", "left_wrist_yaw_link", "right_wrist_yaw_link", "left_rubber_hand",
         "right_rubber_hand"]  # fmt: skip


def dc_fk(urdf, j27: np.ndarray, gp: np.ndarray) -> np.ndarray:
    """yourdfpy FK of ``LINKS`` -> ``(T, L, 3)`` in the world frame of the DC root pose ``gp (T,7 wxyz_xyz)``."""
    rot = Rotation.from_quat(gp[:, [1, 2, 3, 0]]).as_matrix()
    out = np.zeros((len(j27), len(LINKS), 3))
    for t in range(len(j27)):
        urdf.update_cfg(dict(zip(DC_JOINT_NAMES, j27[t].astype(np.float64), strict=True)))
        for b, n in enumerate(LINKS):
            out[t, b] = rot[t] @ urdf.get_transform(n, "pelvis")[:3, 3] + gp[t, 4:7]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(REPO / "runs/trajgen/baseline/TrajGen/sample"))
    ap.add_argument(
        "--folders", nargs="+", default=["Button_Press_sim2", "Pick_sim2", "Kick_sim2", "Sit_sim2"]
    )
    ap.add_argument("--per-folder", type=int, default=10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import yourdfpy

    urdf = yourdfpy.URDF.load(str(URDF))
    worst = {n: 0.0 for n in LINKS}
    per_file = {}
    for fol in a.folders:
        files = sorted((Path(a.root) / fol).glob("*_n.pkl"), key=lambda p: (len(p.stem), p.stem))[
            : a.per_folder
        ]
        for f in files:
            d = load_dc_pkl(f)
            gp = d["global_pose"].astype(np.float64)
            j27 = d["joints"].astype(np.float32)
            ref = dc_fk(urdf, j27, gp)
            q29 = map_27_to_29(j27).astype(np.float64)
            ours = fk_positions(q29, gp[:, 4:7], gp[:, :4], LINKS)
            err = np.linalg.norm(ours - ref, axis=-1)  # (T, L)
            per_file[f"{fol}/{f.name}"] = {
                n: float(1000 * err[:, i].max()) for i, n in enumerate(LINKS)
            }
            for i, n in enumerate(LINKS):
                worst[n] = max(worst[n], float(1000 * err[:, i].max()))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"max_error_mm_per_link": worst, "num_files": len(per_file), "folders": a.folders,
           "per_file": per_file}  # fmt: skip
    (out / "fk_check.json").write_text(json.dumps(res, indent=1))
    print(f"{len(per_file)} files; max FK error (mm) per link:")
    for n, v in worst.items():
        print(f"  {n:24s} {v:9.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
