#!/usr/bin/env python
"""Markdown tables from pick run directories (rows.jsonl + summary.json written by scripts/orchestrator/pick_run.py).

    .envs/sonic/bin/python scripts/orchestrator/pick_report.py runs/orchestrator/pick/t061_v1 [more run roots ...]

Prints per task: success n/N with the Wilson 95% CI, failure modes, wall time, and one row per run with the key numbers
(attach distance, palm error at contact, drift, lift, hold, transit variant). Grasp = attachment abstraction.

Example output:
    ## t061 - 7/9 succeeded (0.78, Wilson 95% [0.45, 0.94]); failure modes {'tracking': 2}; wall median 240 s
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def fmt(v, nd=1):
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def report(root: Path) -> str:
    s = json.loads((root / "summary.json").read_text())
    rows = [json.loads(x) for x in (root / "rows.jsonl").read_text().splitlines() if x.strip()]
    sm = s["summary"]
    out = [f"## {s['task']} ({root}) - {sm['succeeded']}/{sm['n']} succeeded ({sm['rate']}, Wilson 95% {sm['wilson95']}); "
           f"failure modes {sm['failure_modes']}; out of workspace {sm['out_of_workspace']}; wall median {sm['wall_s_median']} s "
           f"(max {sm['wall_s_max']}); grasp: {s['grasp_mode']}"]  # fmt: skip
    if s.get("plan_only"):
        out.append(f"- plan-only fixture: {s['plan_only']}")
    if s["task"] in ("t082", "t083"):
        out.append(f"- correct object selected: {s.get('correct_object')}/{len(rows)}; pick step: {s.get('pick_summary')}")
        out.append("")
        out.append("| run | status | decisions | pick | place | failure | perceived err mm | palm-grasp @grasp mm | lift cm | "
                   "release mode | release from centre mm | plan s (pick) | wall s |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in rows:
            pk, pl = r.get("pick") or {}, r.get("place") or {}
            lift = None if pk.get("max_lift_m") is None else 100 * pk["max_lift_m"]
            out.append(f"| {r['run_id']} | {r['status']} | {' '.join(r.get('decisions') or [])} | {fmt(r.get('pick_success'))} | "
                       f"{fmt(r.get('place_success'))} | {fmt(r.get('failure_mode'))} | {fmt(r.get('perceived_error_mm'))} | "
                       f"{fmt(pk.get('palm_grasp_mm_at_grasp'))} | {fmt(lift)} | {fmt(pl.get('place_release_mode'))} | "
                       f"{fmt(pl.get('release_from_centre_mm'))} | {fmt((pk.get('timings') or {}).get('plan_s'))} | {fmt(r.get('wall_s'))} |")  # fmt: skip
        return "\n".join(out)
    out.append("")
    out.append("| run | object | side | status | failure | attach mm | palm-grasp @window open mm | palm-grasp @grasp mm | drift mm | "
               "lift cm | hold s | servo swaps | extra dwell s | walks (back) | transit | wall s |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        lift = None if r.get("max_lift_m") is None else 100 * r["max_lift_m"]
        out.append(f"| {r['run_id']} | {fmt(r.get('object_id'))} | {fmt(r.get('side'))} | {r['status']} | {fmt(r.get('failure_mode') or r.get('error_reason'))} | "
                   f"{fmt(r.get('palm_obj_min_mm'))} | {fmt(r.get('palm_grasp_mm_at_window_open'))} | {fmt(r.get('palm_grasp_mm_at_grasp'))} | "
                   f"{fmt(r.get('drift_mm'))} | {fmt(lift)} | {fmt(r.get('hold_time_s'), 2)} | {fmt(r.get('servo_updates'), 0)} | "
                   f"{fmt(r.get('servo_extra_dwell_s'))} | {fmt(r.get('approach_walks'))} ({fmt(r.get('approach_backward_steps'))}) | "
                   f"{fmt(r.get('transit'))} | {fmt(r.get('wall_s'))} |")  # fmt: skip
    return "\n".join(out)


if __name__ == "__main__":
    print("\n\n".join(report(Path(p)) for p in sys.argv[1:]))
