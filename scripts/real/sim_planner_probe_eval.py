#!/usr/bin/env python3
"""Report a ``sim_planner_probe.sh`` run: per step, the sim's ground-truth pelvis change (yaw, xy in the heading the
step started with, pelvis height) next to what the step asked for, plus the planner's own closed-loop numbers.

Usage: python scripts/real/sim_planner_probe_eval.py <probe_out_dir>   (writes <dir>/probe.json and prints a table)

Example (parsing one headless_sim line):
    >>> parse_sim('[sim] t=12.0s rtf=1.00 steps/s=200 xy=(+0.012,-0.003) yaw=+0.4 pelvis_z=0.785 band=off')
    {'t': 12.0, 'x': 0.012, 'y': -0.003, 'yaw': 0.4, 'z': 0.785}
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

_RE = re.compile(r"\[sim\] t=([\d.]+)s .*?xy=\(([-+\d.]+),([-+\d.]+)\) yaw=([-+\d.]+) pelvis_z=([\d.]+)")


def parse_sim(line: str) -> dict | None:
    """One ``[sim] t=...`` status line -> ``{t, x, y, yaw (deg), z}``; None for other lines."""
    m = _RE.search(line)
    if not m:
        return None
    t, x, y, yaw, z = (float(v) for v in m.groups())
    return {"t": t, "x": x, "y": y, "yaw": yaw, "z": z}


def wrap(a: float) -> float:
    """Degrees wrapped to (-180, 180].

    >>> wrap(350.0)
    -10.0
    """
    a = (a + 180.0) % 360.0 - 180.0
    return 180.0 if a == -180.0 else a


def step_rows(lines: list[str], a: int, b: int) -> list[dict]:
    """Parsed sim status lines between line numbers ``a`` and ``b``."""
    return [r for r in (parse_sim(x) for x in lines[a:b]) if r]


def evaluate(d: Path) -> list[dict]:
    """One record per step of ``steps.tsv`` (see the module docstring)."""
    lines = (d / "sim.log").read_text(errors="replace").splitlines()
    out = []
    for row in (d / "steps.tsv").read_text().splitlines():
        k, name, arg, a, b = row.split("\t")
        rs = step_rows(lines, int(a), int(b))
        rec: dict = {"step": int(k), "name": name, "arg": arg}
        if len(rs) >= 2:
            s, e = rs[0], rs[-1]
            dx, dy = e["x"] - s["x"], e["y"] - s["y"]
            h = math.radians(s["yaw"])
            rec.update(yaw_start=s["yaw"], yaw_end=e["yaw"], dyaw_deg=round(wrap(e["yaw"] - s["yaw"]), 2),
                       forward_m=round(dx * math.cos(h) + dy * math.sin(h), 3), left_m=round(-dx * math.sin(h) + dy * math.cos(h), 3),
                       pelvis_z_start=s["z"], pelvis_z_end=e["z"], pelvis_z_min=min(r["z"] for r in rs), seconds=round(e["t"] - s["t"], 1),
                       fell=min(r["z"] for r in rs) < 0.45 and name not in ("squat",))  # fmt: skip
        lg = d / f"step_{k}_log.json"
        if lg.exists():
            j = json.loads(lg.read_text())
            rec["planner"] = {key: j.get(key) for key in ("stops", "facing_deg", "pelvis_height_m", "height_cmd_m", "after_settle_m", "closed_loop") if key in j}
        out.append(rec)
    return out


def main() -> None:
    d = Path(sys.argv[1])
    recs = evaluate(d)
    (d / "probe.json").write_text(json.dumps(recs, indent=1))
    print(f"{'step':<14}{'asked':>8}{'dyaw':>8}{'fwd m':>8}{'left m':>8}{'z start':>9}{'z end':>8}{'z min':>8}{'s':>6}")
    for r in recs:
        if "dyaw_deg" not in r:
            print(f"{r['step']}:{r['name']:<12}{r['arg']:>8}  (no sim lines)")
            continue
        print(f"{str(r['step']) + ':' + r['name']:<14}{r['arg']:>8}{r['dyaw_deg']:>+8.1f}{r['forward_m']:>+8.3f}{r['left_m']:>+8.3f}"
              f"{r['pelvis_z_start']:>9.3f}{r['pelvis_z_end']:>8.3f}{r['pelvis_z_min']:>8.3f}{r['seconds']:>6.1f}{'  FELL' if r['fell'] else ''}")


if __name__ == "__main__":
    main()
