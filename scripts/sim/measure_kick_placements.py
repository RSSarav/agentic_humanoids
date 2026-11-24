#!/usr/bin/env python3
"""Measure the kick-ball placement on every imported Kick clip (runs/import_dc/Kick/*.npz) -> min/median/max table.

Sonic env (MuJoCo FK). Quantities at each clip's kick frame (``meta.contact_frame``): right_ankle_roll_link ORIGIN z,
lowest right-foot geometry point z, foot-geometry centroid z, placed ball centre z, foot-to-ball gap, kick direction z
component (unit 3D foot velocity), and whether the ball floats (centre above its radius).

    .envs/sonic/bin/python scripts/sim/measure_kick_placements.py > logs/sim_kick68_measure.log
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from agentic_humanoids.sim.kinematics import G1Kinematics, load_canonical_npz  # noqa: E402
from agentic_humanoids.sim.scenes.kick import KickConfig, kick_placement_from_motion  # noqa: E402


def main() -> int:
    cfg, kin = KickConfig.from_yaml(), G1Kinematics()
    rows = []
    for p in sorted((REPO / "runs/import_dc/Kick").glob("*.npz")):
        m = load_canonical_npz(p)
        pl = kick_placement_from_motion(m, cfg, kin)
        k = pl["kick_frame"]
        pts = kin.body_points(m["q"][k], m["root_pos"][k], m["root_quat"][k], cfg.foot_body)
        rows.append({"clip": p.name, "ankle_origin_z": float(pl["foot_pos"][2]), "foot_low_z": float(pts[:, 2].min()),
                     "foot_centroid_z": float(pts.mean(axis=0)[2]), "ball_center_z": float(pl["center"][2]),
                     "gap_m": pl["foot_gap_m"], "dir_z": float(pl["direction"][2]), "floating": pl["floating"]})
    print(f"clips {len(rows)}; floating {sum(r['floating'] for r in rows)}/{len(rows)}; "
          f"direction z < -0.3: {sum(r['dir_z'] < -0.3 for r in rows)}/{len(rows)}")
    for key in ("ankle_origin_z", "foot_low_z", "foot_centroid_z", "ball_center_z", "gap_m", "dir_z"):
        v = np.array([r[key] for r in rows])
        print(f"{key:16s} min {v.min():.3f}  median {np.median(v):.3f}  max {v.max():.3f}")
    out = REPO / "runs/sim/kick_placements.json"
    out.write_text(json.dumps(rows, indent=1))
    print(f"wrote {out.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
