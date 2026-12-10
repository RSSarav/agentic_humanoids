#!/usr/bin/env python3
"""Write a two-hand box pick plan (DreamControl's Bimanual_Pick_real clip, feet planted): step0/walk.json + step1.

The box is given in the robot's frame now (x forward, y left, z up from the floor): its top's centre, its depth (x) and
width (y), and the height of what it stands on. See ``src/agentic_humanoids/real/bimanual_dc.py``.

Usage (planning machine, sonic env; normally through ``scripts/real/g1_task.sh bimanual plan``):
    PYTHONPATH=src <python> scripts/real/plan_bimanual_dc.py --box 0.80 0.0 0.80 0.25 0.32 --table-z 0.50 --out runs/real/bi_demo
    PYTHONPATH=src <python> scripts/real/plan_bimanual_dc.py --in-place --out runs/real/bi_squat   # test squat, no box
``--no-walk``: plan from where the robot stands (after a walk and a camera re-check).
Sample output:
    box 0.320 m wide: walk 0.412 m (+0.410, +0.031); IK right 0.042 m left 0.038 m; separation 0.240 m; checks PASS;
    squeeze at 6.10 s, set down by 17.3 s of 24.0 s -> runs/real/bi_demo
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
    from agentic_humanoids.real.bimanual_dc import demo_box, plan_bimanual_dc
    from agentic_humanoids.real.config import load_real_config
    from agentic_humanoids.real.export import load_writer, write_reference_folder

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--box", nargs=5, type=float, metavar=("CX", "CY", "TOP", "DEPTH", "WIDTH"), help="box top centre, size (m)")
    g.add_argument("--in-place", action="store_true", help="test squat: the clip as planted, no walk, no box")
    g.add_argument("--demo-box", action="store_true", help=argparse.SUPPRESS)  # box at the clip's hands (tests)
    ap.add_argument("--table-z", type=float, default=None, help="top of what the box stands on (m); default: unknown")
    ap.add_argument("--no-walk", action="store_true")
    ap.add_argument("--demo", action="store_true", help=argparse.SUPPRESS)  # synthetic clip (tests)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-reference", action="store_true", help="skip the deploy reference folder (no writer needed)")
    a = ap.parse_args(argv)
    cfg = load_real_config(overrides={"bimanual_dc": {"clip_npz": "<demo>"}} if a.demo else None)
    if a.box:
        cx, cy, top, dep, wid = a.box
        hgt = (top - a.table_z) if a.table_z is not None else 0.2
        box = {"center": [cx, cy, top - hgt / 2], "extents": [dep, wid, hgt], "top_z": top, "table_z": a.table_z, "yaw_rad": 0.0}
    else:
        box = demo_box(cfg) if a.demo_box else None
    p = plan_bimanual_dc(box, cfg, allow_walk=not a.no_walk, in_place=a.in_place)
    out = Path(a.out)
    s0, s1 = out / "step0", out / "step1"
    s0.mkdir(parents=True, exist_ok=True)
    s1.mkdir(parents=True, exist_ok=True)
    w = p["walk"]
    if w["needed"]:
        rec = {"skill_id": "walk_to", "frame": "robot now (x fwd, y left)", "point": "two-hand pick: midpoint of the pads", **w}
        (s0 / "walk.json").write_text(json.dumps(rec, indent=1, default=float))
    info, pl = p["info"], p["motion"].provenance.get("planted") or {}
    plan = {"skill": "pick_bimanual_dc", "box": box, "geometry": p["geometry"], "ik": p["ik"], "safety": p["safety"],
            "clip_pads_rb": p["clip_pads_rb"], "pads_after_ik_rb": p.get("pads_after_ik_rb"),
            "separation_after_ik_m": p.get("separation_after_ik_m"), "tracking_offset_m": p["tracking_offset_m"],
            "api1": {"arm": "both"}, "after_walk_m": w["displacement_m"] if w["needed"] else None,
            "export": {"press_frame": info["press_frame"], "task_frames": info["task_frames"], "whole_body": True,
                       "duration_s": info["duration_s"]},
            "planted": pl, "ok": p["ok"], "grasp_time_s": p["grasp_time_s"], "set_down_time_s": p["set_down_time_s"],
            "in_place": bool(a.in_place), "hands": "both open as paddles the whole time (no finger action)",
            "grasp": "squeeze by position only (pick_bimanual.squeeze_depth_m); force not measured"}  # fmt: skip
    (s1 / "plan.json").write_text(json.dumps(plan, indent=1, default=float))
    np.savez(s1 / "sonic_arrays.npz", **p["arrays"])
    hosts = {}
    if not a.no_reference:
        for line in (REPO / "configs/real/hosts.env").read_text().splitlines():
            if line.startswith("AH_") and "=" in line:
                k, v = line.split("=", 1)
                hosts[k] = v.split("#")[0].strip()
        write_reference_folder(p["arrays"], s1 / "reference", "bimanual_pick", load_writer(hosts["AH_SONIC_DEPLOY_DIR"]))
    if w["needed"]:  # after the walk: bend down to look again (the box is below the camera's view up close)
        from agentic_humanoids.real.bimanual_dc import box_in_view, look_motion
        from agentic_humanoids.real.export import safety_check, sonic_arrays

        lm = look_motion(cfg)
        la, li = sonic_arrays(lm, cfg.export, whole_body=True)
        ls = safety_check(la, li, cfg.safety)
        moved = {**box, "center": [box["center"][0] - w["displacement_m"][0], box["center"][1] - w["displacement_m"][1], box["center"][2]]}
        look = {"hold_from_s": li["press_time_s"], "hold_s": cfg.bimanual_dc.look_hold_s, "duration_s": li["duration_s"],
                "capture_at_s": round(li["press_time_s"] + cfg.bimanual_dc.look_capture_delay_s, 2),
                "pelvis_z_m": lm.provenance["look"]["pelvis_z_m"], "safety": ls,
                "box_in_view_standing": box_in_view(lm, 0, moved, cfg),
                "box_in_view_bent": box_in_view(lm, int(lm.contact_frame), moved, cfg)}  # fmt: skip
        sl = out / "step_look"
        sl.mkdir(parents=True, exist_ok=True)
        (sl / "plan.json").write_text(json.dumps(look, indent=1, default=float))
        if not a.no_reference:
            write_reference_folder(la, sl / "reference", "bimanual_look", load_writer(hosts["AH_SONIC_DEPLOY_DIR"]))
        plan["look"] = {k: v for k, v in look.items() if k != "safety"} | {"safety_passed": ls["passed"]}
        (s1 / "plan.json").write_text(json.dumps(plan, indent=1, default=float))
        print(f"look after the walk: bend to pelvis {look['pelvis_z_m']} m, box corners in view {look['box_in_view_standing']:.0%} "
              f"standing -> {look['box_in_view_bent']:.0%} bent; capture at {look['capture_at_s']} s of {look['duration_s']:.1f} s; "
              f"checks {'PASS' if ls['passed'] else 'FAIL ' + '; '.join(ls['failures'])}")  # fmt: skip
    head = "test squat (no box)" if a.in_place else f"box {p['geometry'].get('width_m')} m wide"
    ik = "; ".join(f"IK {s} {r['delta_m']:.3f} m" + ("" if r["ok"] else f" FAILED: {r['error']}") for s, r in p["ik"].items())
    print(f"{head}: " + (f"walk {w['distance_m']:.3f} m ({w['displacement_m'][0]:+.3f}, {w['displacement_m'][1]:+.3f}); " if w["needed"] else "no walk; ")
          + (f"GEOMETRY REFUSED: {p['geometry']['error']['message']}; " if p["geometry"].get("error") else "")
          + (ik + f"; separation {p.get('separation_after_ik_m')} m; " if ik else "")
          + f"checks {'PASS' if p['safety']['passed'] else 'FAIL ' + '; '.join(p['safety']['failures'])}; "
          f"pelvis min {pl.get('min_pelvis_z_m')} m; squeeze at {p['grasp_time_s']:.2f} s, set down by {p['set_down_time_s']} s "
          f"of {info['duration_s']:.1f} s -> {out}")  # fmt: skip
    return 0 if p["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
