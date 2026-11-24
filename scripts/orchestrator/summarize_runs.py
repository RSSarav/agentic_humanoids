#!/usr/bin/env python3
"""Print markdown tables from orchestrator experiment ``summary.json`` files (run_button_experiment / run_nl_button).

Run:
    .envs/sonic/bin/python scripts/orchestrator/summarize_runs.py runs/integration/closed_loop_button/walkup_v4/summary.json [...]
    (``--rows`` also prints every run; default: the per-condition table only)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

COLS = [("condition", "cond"), ("target", "target"), ("seed", "seed"), ("status", "status"), ("max_travel_mm", "travel mm"),
        ("ee_err_world_mm_at_contact", "hand err world mm"), ("predicted_error_mm", "generation mm"), ("tracking_err_mm", "tracking mm"),
        ("drift_mm", "drift mm"), ("depth_err_mm", "depth mm"), ("lateral_err_mm", "lateral mm"), ("approach_iterations", "walks"),
        ("warp_swaps", "swaps"), ("error", "error"), ("error_reason", "reason")]  # fmt: skip
SUMMARY = [("condition", "condition"), ("success", "pressed"), ("n", "n"), ("wilson95", "Wilson 95%"), ("median_ee_err_world_mm", "median hand err mm"),
           ("median_predicted_error_mm", "generation mm"), ("median_tracking_err_mm", "tracking mm"), ("median_drift_mm", "drift mm"),
           ("falls", "falls"), ("gate_rejected_runs", "30 mm gate: rejected runs"), ("gate_rejected_candidates", "30 mm gate: rejected candidates"),
           ("ik_reach_rejected_runs", "beyond IK reach (runs)"),
           ("max_generation_hold_s", "hold s"), ("max_plan_wall_s", "max plan wall s"), ("approach_in_reach", "in reach after walk"),
           ("median_standoff_residual_m", "standoff residual m"), ("errors", "errors")]  # fmt: skip


def fmt(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.1f}"
    return str(v)


def table(rows: list[dict]) -> str:
    out = ["| " + " | ".join(h for _, h in COLS) + " |", "|" + "---|" * len(COLS)]
    for r in rows:
        out.append("| " + " | ".join(fmt(r.get(k)) for k, _ in COLS) + " |")
    return "\n".join(out)


def _reason(row: dict) -> str | None:
    """Error reason from the run's result.json (rows written before ``error_reason`` existed)."""
    if row.get("error_reason") is not None or not row.get("error") or not row.get("run_dir"):
        return row.get("error_reason")
    try:
        r = json.loads((Path(row["run_dir"]) / "result.json").read_text())
        d = (r.get("error") or {}).get("detail") or {}
        return d.get("reason") or d.get("guard")
    except (OSError, ValueError):
        return None


def recount(d: dict) -> None:
    """Recompute fall / gate / IK-reach counts per condition from the rows (+ run dirs)."""
    for cond, s in d["summary"].items():
        rows = [x for x in d["rows"] if x["cond"] == cond]
        for x in rows:
            x["error_reason"] = _reason(x)
        s["falls"] = sum(1 for x in rows if x.get("fell") or x.get("error") == "ROBOT_FELL")
        s["gate_rejected_runs"] = sum(1 for x in rows if x.get("error") == "TARGET_UNREACHABLE" and x["error_reason"] == "predicted_contact_error")
        s["ik_reach_rejected_runs"] = sum(1 for x in rows if x.get("error") == "TARGET_UNREACHABLE" and x["error_reason"] != "predicted_contact_error")


def summary_table(summ: dict) -> str:
    out = ["| " + " | ".join(h for _, h in SUMMARY) + " |", "|" + "---|" * len(SUMMARY)]
    for cond, s in summ.items():
        lab = ", ".join(s.get("condition") or []) or cond
        if cond.startswith("warp") or cond.startswith("closed_") and cond not in ("closed_s2",):
            lab = f"{lab} ({cond})"
        out.append("| " + " | ".join(fmt(lab if k == "condition" else s.get(k)) for k, _ in SUMMARY) + " |")
    return "\n".join(out)


def main() -> None:
    args = [a for a in sys.argv[1:] if a != "--rows"]
    rows = "--rows" in sys.argv
    for p in args:
        d = json.loads(Path(p).read_text())
        print(f"### {p}\n")
        if "summary" in d:
            recount(d)
            print(summary_table(d["summary"]))
            if rows:
                print()
                print(table(d["rows"]))
        else:
            print(f"- {d['succeeded']}/{d['n']} SUCCEEDED (Wilson 95% {d['wilson95']}) of the reachable buttons; "
                  f"{d.get('n_unreachable', 0)} of {d.get('n_total', d['n'])} outside the reachable set (seeds {d.get('unreachable_seeds', [])}); "
                  f"identical decisions: {d['identical_decisions']}, agent_source: {d['agent_source']}, perception: {d['perception_tier']}, "
                  f"condition: {d.get('conditions')}, retries off: {d.get('retry_benchmark_mode')}\n")
            print("| seed | button (world) | status | decision | travel mm | hand err mm | walks | total s | errors |\n|---|---|---|---|---|---|---|---|---|")
            for r in d["rows"]:
                print(f"| {r['seed']} | {r['button_world']} | {r['status']} | {', '.join(r['decision'])} | {fmt(r['max_travel_mm'])} | "
                      f"{fmt(r['ee_err_world_mm_at_contact'])} | {fmt(r['approach_iterations'])} | {fmt(r['timings'].get('total_s'))} | {r['errors']} |")
        print()


if __name__ == "__main__":
    main()
