#!/usr/bin/env python3
"""Sweep the two-hand pick (``real.pick_bimanual``) over box widths and positions: geometry -> motion -> export ->
checks for every case, no perception and no robot. Prints one line per case and a summary; ``--out`` writes the rows
as JSON.

A case is ``ok`` when the geometry is accepted, every frame is within the IK tolerances and the exported motion passes
``safety_check`` and ``clamp_checks``. Otherwise the line names the refusal (``object_too_wide``, ...), ``out_of_reach``
or the first failed check.

Usage:
  <ah_python> scripts/real/sweep_pick_bimanual.py                       # the default grid, 75 cases
  <ah_python> scripts/real/sweep_pick_bimanual.py --widths 0.28 --near-x 0.38 0.42 --y 0.0 --table-z 0.8 0.9
  <ah_python> scripts/real/sweep_pick_bimanual.py --summary --max-width 0.5 --widths 0.44 0.50
Sample output (``--summary``, default grid):
   width  near_x      y  table  status                                    speed  hand_clr  box_clr  force_N
    0.34    0.50  -0.06   0.90  out_of_reach
    0.34    0.50   0.06   0.90  out_of_reach
    0.40    0.48  -0.06   0.90  check: joint speed 4.57 > 3.0 rad/s        4.57     0.109    0.060  1.4-3.3
    0.40    0.48   0.06   0.90  out_of_reach
    0.40    0.50  -0.06   0.90  out_of_reach
    0.40    0.50   0.06   0.90  out_of_reach
  ok 69/75 | near_x where every y passes, by width@table: 0.18@0.90: 0.38..0.50, 0.22@0.90: 0.38..0.50, 0.28@0.90: 0.38..0.50, 0.34@0.90: 0.38..0.48, 0.40@0.90: 0.38..0.46
  ok cases: joint speed <= 1.63 rad/s, hand-table clearance >= 0.110 m, force 1.4..6.8 N per hand (estimate from joint gains)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))


def run_case(width: float, near_x: float, y: float, table_z: float, depth: float, height: float, cfg) -> dict:
    """One case: a ``depth`` x ``width`` x ``height`` box standing on the table, its near face at ``near_x``, centred at ``y``."""
    from agentic_humanoids.real.pick_bimanual import (
        clamp_geometry,
        clamp_motion,
        export_bimanual,
        squeeze_estimate,
    )

    row = {"width_m": width, "near_x_m": near_x, "y_m": y, "table_z_m": table_z, "status": "ok"}
    geo = clamp_geometry([near_x + depth / 2, y, table_z + height / 2], 0.0, [depth, width, height], table_z + height, table_z, cfg)
    if geo["error"] is not None:
        return {**row, "status": geo["error"]["reason"]}
    motion, made = clamp_motion(geo, cfg)
    row["ik"] = made["ik"]
    if not made["ik"]["passed"]:
        return {**row, "status": "out_of_reach"}
    _, info, safety = export_bimanual(motion, made, geo, cfg, table_z)
    m = safety["metrics"]
    sq = squeeze_estimate(info["q_mj"][info["grasp_frame"]], geo, cfg)
    row.update(max_joint_speed_rad_s=round(float(m["max_joint_speed_rad_s"]), 3), slow_down_factor=info["slow_down_factor"],
               min_hand_table_clearance_m=m.get("min_hand_table_clearance_m"), duration_s=info["duration_s"],
               min_object_table_clearance_m=m.get("min_object_table_clearance_m"), force_n=sq["force_n"], holds_kg=sq["holds_kg"])  # fmt: skip
    if not safety["passed"]:
        row.update(status="check: " + safety["failures"][0][:60], failures=safety["failures"])
    return row


def main() -> None:
    from agentic_humanoids.real.config import load_real_config

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--widths", type=float, nargs="+", default=[0.18, 0.22, 0.28, 0.34, 0.40])
    ap.add_argument("--near-x", type=float, nargs="+", default=[0.38, 0.42, 0.46, 0.48, 0.50])
    ap.add_argument("--y", type=float, nargs="+", default=[-0.06, 0.0, 0.06])
    ap.add_argument("--table-z", type=float, nargs="+", default=[0.90])
    ap.add_argument("--depth", type=float, default=0.15)
    ap.add_argument("--height", type=float, default=0.20)
    ap.add_argument("--max-width", type=float, default=None, help="probe past pick_bimanual.max_width_m")
    ap.add_argument("--squeeze-depth", type=float, default=None, help="instead of pick_bimanual.squeeze_depth_m")
    ap.add_argument("--summary", action="store_true", help="print only the cases that are not ok, and the summary")
    ap.add_argument("--out", default=None, help="write the rows as JSON here")
    a = ap.parse_args()
    over = {"enabled": True, **({} if a.max_width is None else {"max_width_m": a.max_width}),
            **({} if a.squeeze_depth is None else {"squeeze_depth_m": a.squeeze_depth})}  # fmt: skip
    cfg = load_real_config(overrides={"pick_bimanual": {**load_real_config().pick_bimanual.model_dump(), **over}})
    rows = []
    print(" width  near_x      y  table  status                                    speed  hand_clr  box_clr  force_N")
    for tz in a.table_z:
        for w in a.widths:
            for x in a.near_x:
                for y in a.y:
                    r = run_case(w, x, y, tz, a.depth, a.height, cfg)
                    rows.append(r)
                    tail = ""
                    if "max_joint_speed_rad_s" in r:
                        tail = (f"{r['max_joint_speed_rad_s']:6.2f}  {r['min_hand_table_clearance_m']:8.3f}  "
                                f"{r['min_object_table_clearance_m']:7.3f}  {r['force_n'][0]:.1f}-{r['force_n'][1]:.1f}")
                    if not (a.summary and r["status"] == "ok"):
                        print(f"{w:6.2f}  {x:6.2f}  {y:5.2f}  {tz:5.2f}  {r['status']:<40s} {tail}")
    ok = [r for r in rows if r["status"] == "ok"]
    band = []
    for tz in a.table_z:
        for w in a.widths:  # near-x values where every y passes
            xs = [x for x in a.near_x if all(r["status"] == "ok" for r in rows
                                             if r["width_m"] == w and r["near_x_m"] == x and r["table_z_m"] == tz)]
            band.append(f"{w:.2f}@{tz:.2f}: " + (f"{min(xs):.2f}..{max(xs):.2f}" if xs else "none"))
    print(f"ok {len(ok)}/{len(rows)} | near_x where every y passes, by width@table: " + ", ".join(band))
    if ok:
        print(f"ok cases: joint speed <= {max(r['max_joint_speed_rad_s'] for r in ok):.2f} rad/s, hand-table clearance >= "
              f"{min(r['min_hand_table_clearance_m'] for r in ok):.3f} m, force {min(r['force_n'][0] for r in ok):.1f}.."
              f"{max(r['force_n'][1] for r in ok):.1f} N per hand (estimate from joint gains)")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
