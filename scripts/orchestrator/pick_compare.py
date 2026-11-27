#!/usr/bin/env python
"""Old-vs-new table for pick run roots (rows.jsonl + per-run result.json / plan.json / telemetry.npz of pick_run.py).

The palm-to-grasp-point distances are recomputed from each run's telemetry with
``orchestrator.pick.metrics.grasp_point_errors`` (attach step, else the closest approach while the grasp window was open;
and at the step the window opened), so runs made before those metrics existed get the same numbers. Also: final object
position relative to the robot after the approach, number of walks, pelvis motion during the pick, lift, hold, plan and
wall time. **Grasp = attachment abstraction** (SONIC's G1 has fixed Dex3 fingers).

Usage:
    .envs/sonic/bin/python scripts/orchestrator/pick_compare.py runs/orchestrator/pick/t061_v7 runs/orchestrator/pick/t061_s1 [--md]

Example output (one line per root, then per-run rows with --md):
    t061_v7: 3/9 (0.33, Wilson 95% [0.12, 0.65]) | palm-grasp @grasp median 85 mm (executed 7) | modes {'ik': 2, ...}
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from agentic_humanoids.orchestrator.pick.metrics import grasp_point_errors, wilson_row  # noqa: E402


def run_numbers(rd: Path) -> dict:
    """Recomputed numbers of one run directory (empty dict when it has no result).

    Example:
        >>> run_numbers(Path("/nonexistent"))
        {}
    """
    if not (rd / "result.json").exists():
        return {}
    r = json.loads((rd / "result.json").read_text())
    ex, m = r["provenance"]["extra"], r["metrics"]
    out = {"status": r["status"], "failure": ex.get("failure_mode") or (r.get("error") or {}).get("detail", {}).get("reason"),
           "walks": ex.get("approach_walks"), "back_steps": ex.get("approach_backward_steps"), "lift_cm": None if m.get("max_lift_m") is None else round(100 * m["max_lift_m"], 1),
           "hold_s": m.get("hold_time_s"), "plan_s": (ex.get("timings_extra_s") or {}).get("plan_s"), "servo_swaps": m.get("servo_updates"),
           "extra_dwell_s": m.get("servo_extra_dwell_s"), "palm_obj_min_mm": m.get("palm_obj_min_mm")}  # fmt: skip
    fin = [a for a in (ex.get("approach") or []) if a.get("iteration") == "final"]
    if fin:
        out["object_rb"] = [round(v, 3) for v in fin[0]["object_rb"][:2]]
    gp = ex.get("grasp_plan")
    tp = rd / "telemetry.npz"
    if gp and tp.exists():
        t = np.load(tp)
        ids = [str(x) for x in t["object_ids"]]
        side_i = 0 if gp["side"] == "left" else 1
        ge = grasp_point_errors(t["palm"][:, side_i], t["window"], t["attached"], ids.index(gp["object_id"]), gp["grasp_w"])
        out |= {k: ge[k] for k in ("palm_grasp_mm_at_window_open", "palm_grasp_mm_at_grasp", "grasp_moment")}
        win = t["window"].astype(bool)
        if win.any():
            seg = t["segment"]
            i0 = int(np.argmax(win))
            s0 = int(np.where(seg == seg[i0])[0][0])
            gi = ge["grasp_index"] if ge["grasp_index"] is not None else i0
            out["pelvis_move_pick_mm"] = round(1000 * float(np.linalg.norm(t["root_pos"][gi, :2] - t["root_pos"][s0, :2])), 1)
    return out


def summarize(root: Path) -> tuple[str, list[tuple[str, dict]]]:
    """One summary line + per-run numbers of a run root.

    Example:
        >>> summarize.__name__
        'summarize'
    """
    rows = [json.loads(x) for x in (root / "rows.jsonl").read_text().splitlines() if x.strip()]
    scored = [r for r in rows if r.get("failure_mode") != "out_of_workspace"]
    k = sum(1 for r in scored if r.get("success"))
    runs = [(r["run_id"], run_numbers(root / r["run_id"]) | {"wall_s": r.get("wall_s"), "success": r.get("success")}) for r in rows if (root / r["run_id"]).is_dir()]
    pg = [n["palm_grasp_mm_at_grasp"] for _, n in runs if n.get("palm_grasp_mm_at_grasp") is not None]
    po = [n["palm_grasp_mm_at_window_open"] for _, n in runs if n.get("palm_grasp_mm_at_window_open") is not None]
    modes: dict[str, int] = {}
    for _, n in runs:
        if not n.get("success"):
            modes[str(n.get("failure"))] = modes.get(str(n.get("failure")), 0) + 1
    walls = [n["wall_s"] for _, n in runs if n.get("wall_s") is not None]
    plans = [n["plan_s"] for _, n in runs if n.get("plan_s") is not None]
    lifts = [n["lift_cm"] for _, n in runs if n.get("success") and n.get("lift_cm") is not None]
    med = lambda v: None if not v else round(float(np.median(v)), 1)  # noqa: E731
    line = (f"{root.name}: {wilson_row(k, len(scored))} | palm-grasp @grasp median {med(pg)} mm, @window-open median {med(po)} mm "
            f"(executed {len(pg)}) | modes {modes} | success lift {min(lifts) if lifts else '-'}-{max(lifts) if lifts else '-'} cm | "
            f"plan median {med(plans)} s (max {max(plans) if plans else '-'}) | wall median {med(walls)} s")  # fmt: skip
    return line, runs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--md", action="store_true", help="also print a markdown row per run")
    a = ap.parse_args()
    for root in map(Path, a.roots):
        line, runs = summarize(root)
        print(line)
        if a.md:
            print("\n| run | status | failure | object rb (x, y) m | walks (back) | palm-grasp @window open mm | @grasp mm | moment | "
                  "pelvis move in pick mm | lift cm | hold s | swaps | extra dwell s | plan s | wall s |")
            print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
            for rid, n in runs:
                f = lambda k: "-" if n.get(k) is None else n.get(k)  # noqa: E731
                print(f"| {rid} | {f('status')} | {f('failure')} | {f('object_rb')} | {f('walks')} ({f('back_steps')}) | {f('palm_grasp_mm_at_window_open')} | "
                      f"{f('palm_grasp_mm_at_grasp')} | {f('grasp_moment')} | {f('pelvis_move_pick_mm')} | {f('lift_cm')} | {f('hold_s')} | "
                      f"{f('servo_swaps')} | {f('extra_dwell_s')} | {f('plan_s')} | {f('wall_s')} |")  # fmt: skip
            print()


if __name__ == "__main__":
    main()
