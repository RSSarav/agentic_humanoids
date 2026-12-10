#!/usr/bin/env python3
"""Write a ground-pick plan for the sim gate (or the robot): step0/walk.json (SONIC planner) + step1 (planted clip).

The grasp point is the top centre of the object in the robot's frame now (x forward, y left, z up from the floor).
No perception here: the point is given (synthetic). See ``src/agentic_humanoids/real/ground_pick.py``.

Usage (planning machine, sonic env; normally through ``scripts/real/g1_task.sh ground plan``):
    PYTHONPATH=src <python> scripts/real/plan_ground_pick.py --grasp 1.0 -0.15 0.30 --out runs/real/ground_demo
    PYTHONPATH=src <python> scripts/real/plan_ground_pick.py --in-place --hold 4 --out runs/real/ground_crouch
    AH_SIM_GPU=<idle gpu> bash scripts/real/sim_gate.sh runs/real/ground_demo/step1     # walks step0 first
``--in-place``: the grasp point is the clip's own (no walk, no IK): the crouch-only test, nothing to pick.
``--no-walk``: plan from where the robot stands (after a walk, with the measured walk taken off the grasp point).
``--hold S``: hold the grasp pose S seconds (default ``ground_pick.plant.grasp_hold_s``), e.g. to close the hand by hand.
Sample output:
    walk 0.544 m (+0.544, +0.013); IK delta 0.017 m residual 0.0000 m; checks PASS; grasp at 6.82 s -> runs/real/ground_demo
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))


def main(argv: list[str] | None = None) -> int:
    from agentic_humanoids.real.config import load_real_config
    from agentic_humanoids.real.export import load_writer, write_reference_folder
    from agentic_humanoids.real.ground_pick import plan_ground_pick

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--grasp", nargs=3, type=float, metavar=("X", "Y", "Z"), help="grasp point now (m, robot frame)")
    g.add_argument("--in-place", action="store_true", help="the clip's own grasp point: crouch-only test, no walk")
    ap.add_argument("--no-walk", action="store_true", help="never walk; the arm IK absorbs the offset")
    ap.add_argument("--hold", type=float, default=None, help="grasp hold (s)")
    ap.add_argument("--demo", action="store_true", help=argparse.SUPPRESS)  # synthetic clip (tests)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-reference", action="store_true", help="skip the deploy reference folder (no writer needed)")
    a = ap.parse_args(argv)
    ov: dict = {}
    if a.demo:
        ov["clip_npz"] = "<demo>"
    if a.hold is not None:
        ov["plant"] = {"grasp_hold_s": a.hold}
    cfg = load_real_config(overrides={"ground_pick": ov} if ov else None)
    if a.in_place:
        from agentic_humanoids.real.ground_pick import clip_aim_point

        grasp = list(clip_aim_point(cfg)[0])
    else:
        grasp = a.grasp
    p = plan_ground_pick(grasp, cfg, allow_walk=not (a.no_walk or a.in_place), tracking_offset=not a.in_place)
    out = Path(a.out)
    s0, s1 = out / "step0", out / "step1"
    s0.mkdir(parents=True, exist_ok=True)
    s1.mkdir(parents=True, exist_ok=True)
    w = p["walk"]
    if w["needed"]:
        rec = {"skill_id": "walk_to", "frame": "robot now (x fwd, y left)", "point": "ground-pick grasp point", **w}
        (s0 / "walk.json").write_text(json.dumps(rec, indent=1, default=float))
    info = p["info"]
    plan = {"skill": "pick_ground_planted", "grasp_rb": p["grasp_rb"], "grasp_after_walk_rb": p["grasp_after_walk_rb"],
            "reference_hand_rb": p["reference_hand_rb"], "tracking_offset_m": p["tracking_offset_m"], "aim": p["aim"],
            "clip_grasp_rb": p["clip_grasp_rb"], "ik": p["ik"], "safety": p["safety"], "grasp": p["grasp"],
            "api1": {"arm": cfg.ground_pick.arm}, "after_walk_m": w["displacement_m"] if w["needed"] else None,
            "export": {"press_frame": info["press_frame"], "task_frames": info["task_frames"], "whole_body": True,
                       "duration_s": info["duration_s"]},
            "planted": p["motion"].provenance.get("planted"), "ok": p["ok"], "grasp_time_s": p["grasp_time_s"],
            "in_place": bool(a.in_place), "hold_s": cfg.ground_pick.plant.grasp_hold_s}  # fmt: skip
    (s1 / "plan.json").write_text(json.dumps(plan, indent=1, default=float))
    np.savez(s1 / "sonic_arrays.npz", **p["arrays"])
    if not a.no_reference:
        hosts = {}
        for line in (REPO / "configs/real/hosts.env").read_text().splitlines():
            if line.startswith("AH_") and "=" in line:
                k, v = line.split("=", 1)
                hosts[k] = v.split("#")[0].strip()
        write_reference_folder(p["arrays"], s1 / "reference", "ground_pick", load_writer(hosts["AH_SONIC_DEPLOY_DIR"]))
    ik = p["ik"]
    print(f"walk {w['distance_m']:.3f} m ({w['displacement_m'][0]:+.3f}, {w['displacement_m'][1]:+.3f})" if w["needed"] else "no walk",
          f"; IK delta {ik['delta_m']:.3f} m residual {ik.get('residual_m') or 0:.4f} m" + ("" if ik["ok"] else f" FAILED: {ik['error']}"),
          f"; checks {'PASS' if p['safety']['passed'] else 'FAIL ' + '; '.join(p['safety']['failures'])}"
          f"; grasp at {p['grasp_time_s']:.2f} s of {p['info']['duration_s']:.1f} s -> {out}")  # fmt: skip
    return 0 if p["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
