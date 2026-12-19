#!/usr/bin/env python3
"""Kinematic MuJoCo check of planted ground-reach clips in the sim robot's scene (taskloop README "Ground reach").

Replays each ``CanonicalMotion`` .npz (e.g. ``planted_*.npz`` written by ``measure_ground_reach.py``) frame by frame in
``scene.xml`` (SONIC's G1 + Inspire hands, ``python -m agentic_humanoids.sim.sim_robot_scene``) and prints the floor
penetrations (feet excluded) and self-collisions (as simulated, and every geom pair new vs the standing first frame).

    PYTHONPATH=src .envs/sonic/bin/python scripts/taskloop/ground_reach_kincheck.py \\
        --scene assets/sim_robot/<hash>/scene.xml runs/taskloop/ground_reach_measure/m2/planted_*.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--scene", required=True, help="the sim robot's scene.xml (scene.json next to it)")
    ap.add_argument("--out", default=None, help="JSON with every result")
    a = ap.parse_args()

    from agentic_humanoids.schemas import load_npz
    from agentic_humanoids.taskloop.motion.kincheck import check_motion_in_scene

    rows = {}
    for c in a.clips:
        r = check_motion_in_scene(a.scene, load_npz(c))
        rows[Path(c).name] = r
        s, p = r["as_simulated"], r["all_pairs"]
        print(f"{Path(c).name}: frames {s['frames']} | floor: {s['floor']['frames']} frames, max {s['floor']['max_penetration_m'] * 1000:.0f} mm "
              f"{s['floor']['bodies']} | self (sim): {s['self']['frames']} frames, max {s['self']['max_penetration_m'] * 1000:.0f} mm "
              f"{s['self']['pairs'][:4]} | self (all pairs, new vs frame 0): {p['self']['frames']} frames, max "
              f"{p['self']['max_penetration_m'] * 1000:.0f} mm {p['self']['pairs'][:6]}", flush=True)  # fmt: skip
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
