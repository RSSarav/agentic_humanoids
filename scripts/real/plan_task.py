#!/usr/bin/env python3
"""Plan one real-G1 task: instruction + capture -> API-3 -> API-1 bank_only -> SONIC reference folder (no robot motion).

Runs on the GPU server in the repo env (CPU only). The robot is never commanded; the printed folder is copied to the
robot and played by the user (docs/real_robot.md).

Usage:
  <ah_python> scripts/real/plan_task.py --instruction "touch the orange box" \
      --rgbd runs/real/<run>/rgbd.npz --lowstate runs/real/<run>/lowstate.npz --out runs/real/<run>
  <ah_python> scripts/real/plan_task.py --instruction "touch the orange box" --synthetic --out runs/real/synthetic
Sample output:
  status SUCCEEDED  ready True
  box box_1 centre [0.37, -0.15, 0.95]; press point [0.32, -0.15, 0.97]; hand target [0.305, -0.15, 0.97] (motion frame...)
  API-1 bank entry press_button_stand_..., IK ok; export 12.1 s at 50 Hz, press at 4.1 s, peak joint speed 2.4 rad/s
  REFERENCE runs/real/synthetic/step0/reference
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--instruction", required=True)
    ap.add_argument("--rgbd", help="npz with rgb, depth_m, K (scripts/real/robot_capture.py)")
    ap.add_argument("--lowstate", help="npz with q (29, MuJoCo order) and imu_quat_wxyz")
    ap.add_argument("--synthetic", action="store_true", help="use a rendered test scene instead of a capture")
    ap.add_argument("--synthetic-face", default="0.32,-0.15,0.95",
                    help="with --synthetic: centre of the box face toward the robot, x,y,z in metres (robot_base)")
    ap.add_argument("--synthetic-size", default="0.10",
                    help="with --synthetic: box size in metres, one value (cube) or depth,width,height")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=None, help="default configs/real/g1_real.yaml")
    ap.add_argument("--slow-down", type=float, default=None, help="override export.slow_down_factor (1-3)")
    ap.add_argument("--no-writer", action="store_true", help="skip the deploy's CSV writer (arrays only)")
    ap.add_argument("--walk", action="store_true",
                    help="allow walk_to (walk.enabled=true): an out-of-reach object gets a walk step before the press")
    a = ap.parse_args()
    os.chdir(REPO)  # API-1 paths (bank, out_dir) are repo-relative

    from agentic_humanoids.real.capture import load_capture, synthetic_capture
    from agentic_humanoids.real.config import load_hosts, load_real_config
    from agentic_humanoids.real.export import load_writer
    from agentic_humanoids.real.plan import plan_instruction

    over: dict = {}
    if a.slow_down:
        over["export"] = {"slow_down_factor": a.slow_down}
    if a.walk:
        over["walk"] = {"enabled": True}
    cfg = load_real_config(a.config, over or None)
    if a.synthetic:
        size = [float(v) for v in a.synthetic_size.split(",")]
        cap = synthetic_capture(tuple(float(v) for v in a.synthetic_face.split(",")), size_m=size[0] if len(size) == 1 else size,
                                cfg=cfg)
    elif a.rgbd and a.lowstate:
        cap = load_capture(a.rgbd, a.lowstate)
    else:
        ap.error("give --rgbd and --lowstate, or --synthetic")
    writer = None
    if not a.no_writer:
        hosts = load_hosts()
        if not hosts.get("AH_SONIC_DEPLOY_DIR"):
            ap.error("AH_SONIC_DEPLOY_DIR is not set (configs/real/hosts.env); or pass --no-writer")
        writer = load_writer(hosts["AH_SONIC_DEPLOY_DIR"])
    res, s = plan_instruction(a.instruction, cap, cfg, a.out, writer)
    p = s.get("plan") or {}
    print(f"status {s['status']}  ready {s['ready']}")
    if s["instruction_used"] != s["instruction"]:
        print(f"instruction rewritten: {s['instruction_used']!r}")
    rs = s["robot_state"]
    print(f"robot: pelvis height {rs.get('pelvis_height_m', float('nan')):.3f} m, tilt {rs.get('tilt_deg', float('nan')):.1f} deg"
          + (f"  PROBLEMS {s['robot_problems']}" if s["robot_problems"] else ""))
    per = s.get("perception") or {}
    print(f"perception: table z {per.get('table_z_m')} m, objects {[(o['object_id'], o['centroid']) for o in per.get('objects', [])]}")
    print(f"check image {s.get('check_image')} (box outline must sit on the real box)")
    for d in s.get("decisions") or []:
        print(f"agent: skill {d.get('skill_id')} on {d.get('object_id')}")
    for oid, r in (s.get("reachability") or {}).items():
        print(f"reach: {oid} press {'in reach' if r.get('reachable') else 'OUT OF REACH'} ({r.get('reason')}, margin {r.get('margin_m')})")
    for w in s.get("walk") or []:
        print(f"walk: {w['displacement_m']} m (x fwd, y left) in {w['duration_s']:.1f} s"
              + (f"  ERROR {w['error']}" if w.get("error") else "" if w.get("needed") else "  (not needed)"))
    if s.get("press_step"):
        print(f"press planned in {s['press_step']}" + ("  (from the predicted stance after the walk)" if s.get("walk") else ""))
    if s.get("hand_schedule"):  # a pick step (real.pick): same step folder, plus the hand schedule
        sc = p.get("hand_schedule") or {}
        print(f"pick {s.get('skill_id')}: {sc.get('arm')} hand, grasp point {p.get('grasp_point')}; hand schedule "
              f"{s['hand_schedule']}: " + ", ".join(f"{x['action']} at {x['t_s']} s" for x in sc.get("actions", [])))
        if (p.get("grasp") or {}).get("variant") == "top":  # real.pick_top: the side grasp refused the object
            print(f"  grasp from above, type {sc['actions'][0].get('grasp')}; margins at the grasp frame (m): {p['grasp']['top'].get('margins_at_grasp')}")
    ag = s.get("agent") or {}
    print(f"agent provider: {ag.get('provider')}  reasoning: {ag.get('reasoning')}" + (f"  fallback: {ag['fallback_reason']}" if ag.get('fallback_reason') else ""))
    if p:
        print(f"box {p.get('object_id')} centre {p.get('box_center')}; press point {p.get('press_point')}; "
              f"hand target {p.get('hand_target')} (motion frame: feet-anchored, z from the floor)")
        api1 = p.get("api1") or {}
        print(f"API-1 {api1.get('state')}: bank entry {api1.get('bank_entry')} ({api1.get('bank_distance_m')} m), "
              f"IK {json.dumps(api1.get('ik'))}" + (f"  error {api1['error']['message']}" if api1.get("error") else ""))
        ex, sf = p.get("export") or {}, p.get("safety") or {}
        if ex:
            print(f"export: {ex.get('duration_s')} s at {ex.get('fps')} Hz, press at {ex.get('press_time_s')} s, hand at press "
                  f"{ex.get('hand_at_press')}; checks {'PASS' if sf.get('passed') else 'FAIL'} {sf.get('metrics')}")
            for f in sf.get("failures", []):
                print(f"  check failed: {f}")
    for e in s["errors"]:
        print(f"error: {e}")
    print(f"summary {Path(a.out) / 'summary.json'}")
    if s["ready"]:
        print(f"REFERENCE {s['reference_dir']}")
    return 0 if s["ready"] else 1


if __name__ == "__main__":
    sys.exit(main())
