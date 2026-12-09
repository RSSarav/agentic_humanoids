#!/usr/bin/env python
"""Which ``shift_stance`` requests the walk bank can serve: :func:`~agentic_humanoids.orchestrator.pick.stance.corrective_step`
over a grid of requested robot_base steps (dx, dy, dyaw), with ``approach.corrective.backward`` false and true (CPU only).

Per request: the outcome (``walk`` or the refusal reason), the matched prefix (clip @ stop frame), its match cost, the
prefix's REFERENCE move (dx, dy, dyaw of the clip from frame 0 to the stop frame) and, when ``--calibration`` has the prefix,
the move SONIC MEASURABLY made with it (``walk_sonic_calibration.json``: n executions, median dx / dy). Writes
``coverage.json`` (all rows), ``coverage.md`` (tables) and ``coverage.png`` (dx x dy outcome maps per yaw) to ``--out``.

Usage (cluster, from the repo root; bank paths as in configs/orchestrator.yaml banks.walk_approach):
    .envs/sonic/bin/python scripts/orchestrator/stance_step_coverage.py --bank-dir runs/import_dc/Button_Press \\
        --index runs/orchestrator/bank/walk_index.json --calibration runs/orchestrator/pick/walk_sonic_calibration.json \\
        --out runs/orchestrator/pick/stance_step_coverage

Example output:
    900 requests -> runs/orchestrator/pick/stance_step_coverage (backward=False: walk 31, no_matching_walk 300, ...)
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DX = [-0.20, -0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15, 0.20, 0.25]
DY = [-0.20, -0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15, 0.20]
DYAW = [-30.0, -15.0, 0.0, 15.0, 30.0]


def _ref_move(m: Any) -> list[float]:
    """Reference (dx, dy, dyaw_deg) of a motion from its first to its last frame, start robot_base frame.

    Example:
        >>> from agentic_humanoids.schemas import CanonicalMotion
        >>> m = CanonicalMotion.standing(5); m.root_pos[:, 1] = np.linspace(0, 0.1, 5); _ref_move(m)
        [0.0, 0.1, 0.0]
    """
    from agentic_humanoids.frames import Pose, quat_yaw
    from agentic_humanoids.orchestrator.geometry import robot_base_pose

    s0 = robot_base_pose(Pose(np.asarray(m.root_pos[0], float), np.asarray(m.root_quat[0], float)))
    s1 = robot_base_pose(Pose(np.asarray(m.root_pos[-1], float), np.asarray(m.root_quat[-1], float)))
    rel = s0.inverse() @ s1
    return [round(float(rel.pos[0]), 4), round(float(rel.pos[1]), 4), round(math.degrees(float(quat_yaw(rel.quat))), 2)]


def run(bank: Any, calib: dict[tuple[str, int], dict], backward: bool, overrides: list[str]) -> list[dict[str, Any]]:
    """One ``corrective_step`` per grid request; rows as in the module docstring.

    Example:
        >>> from agentic_humanoids.orchestrator.fakes import StraightWalkBank
        >>> rows = run(StraightWalkBank(), {}, False, []); len(rows), rows[0]["reason"]
        (450, 'too_close_no_backward_step')
    """
    from agentic_humanoids.orchestrator.config import load_orchestrator_config
    from agentic_humanoids.orchestrator.pick.config import load_pick_config
    from agentic_humanoids.orchestrator.pick.stance import corrective_step

    pc = load_pick_config([f"approach.corrective.backward={'true' if backward else 'false'}", *overrides])
    oc = load_orchestrator_config()
    rows = []
    for yaw in DYAW:
        for dx in DX:
            for dy in DY:
                m, info = corrective_step(bank, [dx, dy, math.radians(yaw)], oc, pc)
                row: dict[str, Any] = {"backward": backward, "dx_m": dx, "dy_m": dy, "dyaw_deg": yaw,
                                       "outcome": "walk" if m is not None else info.get("reason"), "reason": info.get("reason"),
                                       "clip": info.get("clip"), "stop_frame": info.get("stop_frame"), "match_cost_m": info.get("match_cost_m")}  # fmt: skip
                if m is not None:
                    row["direction"] = info.get("direction")
                    row["ref_move"] = _ref_move(m)
                    c = calib.get((str(info["clip"]), int(info["stop_frame"])))
                    if c is not None:
                        s = -1.0 if row["direction"] == "backward" else 1.0
                        row["sonic_measured"] = {"n": c["n"], "dx_m": round(s * c["moved_dx_m"], 4), "dy_m": round(s * c["moved_dy_m"], 4),
                                                 "spread_m": c["spread_m"], "reversed": s < 0}  # fmt: skip
                rows.append(row)
    return rows


def _md(rows: list[dict[str, Any]]) -> str:
    out = []
    for back in (False, True):
        rs = [r for r in rows if r["backward"] == back]
        cnt = Counter(r["outcome"] for r in rs)
        out.append(f"### backward = {str(back).lower()} ({len(rs)} requests): " + ", ".join(f"{k} {v}" for k, v in cnt.most_common()))
        for yaw in DYAW:
            out.append(f"\n**dyaw = {yaw:+.0f} deg** (cell: outcome; walk = clip@stop cost / reference move dx,dy,dyaw / SONIC measured dx,dy (n))\n")
            out.append("| dx \\ dy | " + " | ".join(f"{y:+.2f}" for y in DY) + " |")
            out.append("|---|" + "---|" * len(DY))
            for dx in DX:
                cells = []
                for dy in DY:
                    r = next(r for r in rs if r["dx_m"] == dx and r["dy_m"] == dy and r["dyaw_deg"] == yaw)
                    if r["outcome"] == "walk":
                        mv = r["ref_move"]
                        s = r.get("sonic_measured")
                        meas = f"; SONIC {s['dx_m']:+.2f},{s['dy_m']:+.2f} (n{s['n']})" if s else "; SONIC n/a"
                        cells.append(f"**walk** {r['clip'].replace('.npz', '')}@{r['stop_frame']} c{r['match_cost_m']:.3f}: "
                                     f"{mv[0]:+.2f},{mv[1]:+.2f},{mv[2]:+.0f}°{meas}")  # fmt: skip
                    else:
                        c = r.get("match_cost_m")
                        short = {"no_matching_walk": "no_match", "too_close_no_backward_step": "no_back", "below_min_step": "below_min"}
                        cells.append(short.get(r["outcome"], r["outcome"]) + (f" c{c:.3f}" if c is not None else ""))
                out.append(f"| {dx:+.2f} | " + " | ".join(cells) + " |")
        out.append("")
    return "\n".join(out)


def _png(rows: list[dict[str, Any]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    codes = {"walk": 0, "no_matching_walk": 1, "too_close_no_backward_step": 2, "below_min_step": 3}
    colors = ["#2a9d8f", "#e76f51", "#8d99ae", "#e9ecef", "#6c757d"]
    labels = ["walk (bank prefix)", "no_matching_walk", "too_close_no_backward_step", "below_min_step", "other"]
    from matplotlib.colors import ListedColormap

    fig, axes = plt.subplots(2, len(DYAW), figsize=(3.0 * len(DYAW), 6.4), sharex=True, sharey=True)
    for i, back in enumerate((False, True)):
        for j, yaw in enumerate(DYAW):
            ax = axes[i, j]
            g = np.full((len(DX), len(DY)), 4)
            for r in rows:
                if r["backward"] == back and r["dyaw_deg"] == yaw:
                    g[DX.index(r["dx_m"]), DY.index(r["dy_m"])] = codes.get(r["outcome"], 4)
            ax.imshow(g, origin="lower", cmap=ListedColormap(colors), vmin=0, vmax=4, aspect="auto",
                      extent=[DY[0] - 0.025, DY[-1] + 0.025, DX[0] - 0.025, DX[-1] + 0.025])  # fmt: skip
            for r in rows:
                if r["backward"] == back and r["dyaw_deg"] == yaw and r.get("match_cost_m") is not None:
                    ax.text(r["dy_m"], r["dx_m"], f"{100 * r['match_cost_m']:.0f}", ha="center", va="center", fontsize=6)
            ax.set_title(f"backward={str(back).lower()}  dyaw={yaw:+.0f}°", fontsize=9)
            if i == 1:
                ax.set_xlabel("requested dy (m, + left)")
            if j == 0:
                ax.set_ylabel("requested dx (m, + forward)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors]
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=8)
    fig.suptitle("shift_stance / corrective_step coverage (walk bank, configs/orchestrator_pick.yaml); numbers = match cost (cm)", fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(path, dpi=110)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bank-dir", default="runs/import_dc/Button_Press")
    ap.add_argument("--index", default="runs/orchestrator/bank/walk_index.json")
    ap.add_argument("--calibration", default="runs/orchestrator/pick/walk_sonic_calibration.json")
    ap.add_argument("--out", default="runs/orchestrator/pick/stance_step_coverage")
    ap.add_argument("--set", action="append", default=[], help="extra configs/orchestrator_pick.yaml overrides (key=value)")
    a = ap.parse_args()
    from agentic_humanoids.orchestrator.approach import WalkBank

    p = lambda s: Path(s) if Path(s).is_absolute() else REPO / s  # noqa: E731
    idx = p(a.index)
    if not idx.exists() or not json.loads(idx.read_text()).get("clips"):
        raise SystemExit(f"walk index {idx} missing or empty: point --index at a built walk_index.json")
    bank = WalkBank(p(a.bank_dir), cache=idx)
    calib = {}
    if p(a.calibration).exists():
        calib = {(r["clip"], int(r["stop_frame"])): r for r in json.loads(p(a.calibration).read_text()).get("prefixes", [])}
    rows = run(bank, calib, False, a.set) + run(bank, calib, True, a.set)
    out = p(a.out)
    out.mkdir(parents=True, exist_ok=True)
    from agentic_humanoids.orchestrator.pick.config import load_pick_config
    from agentic_humanoids.orchestrator.pick.stance import directions_summary, step_directions

    dirs = {b: step_directions(bank, load_pick_config([f"approach.corrective.backward={b}", *a.set])) for b in ("false", "true")}
    head = "".join(f"- backward = {b}: {directions_summary(d)}\n" for b, d in dirs.items())
    (out / "coverage.md").write_text("Pure steps the bank serves (stance.step_directions):\n\n" + head + "\n" + _md(rows))
    (out / "coverage.json").write_text(json.dumps({"bank_clips": len(bank.clips), "calibrated_prefixes": len(calib), "directions": dirs, "rows": rows}))
    _png(rows, out / "coverage.png")
    print(head, end="")
    for back in (False, True):
        print(f"backward={back}:", dict(Counter(r["outcome"] for r in rows if r["backward"] == back)))
    print(f"{len(rows)} requests, {len(bank.clips)} bank clips, {len(calib)} calibrated prefixes -> {out}")


if __name__ == "__main__":
    main()
