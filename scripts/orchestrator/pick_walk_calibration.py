#!/usr/bin/env python
"""Measured SONIC walk displacements per walk-bank prefix (clip, stop frame), from executed approach logs.

SONIC follows a walk-bank prefix only partly and the ratio depends strongly on the prefix (t061_v7 / button runs: 76_n
stopped at frame 59 commands 0.77 m and moves 0.469-0.472 m in 20 runs; 8_n at frame 24 commands 0.24 m and moves
0.01-0.04 m), so the table pick's approach (``approach.walk_select: calibrated``, :mod:`agentic_humanoids.orchestrator.pick.stance`)
chooses walks by what SONIC did with them. This script scans ``runs/orchestrator/**/approach.json`` (runs whose path
contains ``fake`` are skipped: kinematic fake, no SONIC) and writes, per (clip, stop_frame): number of executions, the
median measured displacement (robot_base of the start; forward / lateral where the log has it, else along the commanded
direction), its spread (max - min of the distance), and the commanded displacement.

Usage:
    .envs/sonic/bin/python scripts/orchestrator/pick_walk_calibration.py --out runs/orchestrator/pick/walk_sonic_calibration.json

Example output:
    142 executed walks, 61 prefixes -> runs/orchestrator/pick/walk_sonic_calibration.json (31 with n >= 3 and spread <= 0.08 m)
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]


def collect(roots: list[Path]) -> dict[tuple[str, int], list[dict]]:
    """``{(clip, stop_frame): [{commanded_xy, moved_xy, source}]}`` from the approach logs under ``roots``.

    Example:
        >>> collect([Path("/nonexistent")])
        {}
    """
    out: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for root in roots:
        for f in sorted(root.glob("**/approach.json")):
            if "fake" in str(f.relative_to(root)) or "fake" in root.name:
                continue
            try:
                log = json.loads(f.read_text())
            except Exception:  # noqa: BLE001
                continue
            if not isinstance(log, list):
                continue
            for a in log:
                if not isinstance(a, dict) or not a.get("walk") or a.get("clip") is None or a.get("stop_frame") is None:
                    continue
                cmd = np.asarray(a.get("commanded_xy") or [0.0, 0.0], dtype=float)
                if a.get("moved_xy") is not None:
                    mv = np.asarray(a["moved_xy"], dtype=float)
                elif a.get("moved_m") is not None:
                    u = cmd / max(float(np.linalg.norm(cmd)), 1e-9)
                    mv = float(a["moved_m"]) * u
                else:
                    continue
                if a.get("direction") == "backward":
                    continue  # reversed prefixes are a different motion
                out[(str(a["clip"]), int(a["stop_frame"]))].append({"commanded_xy": cmd.tolist(), "moved_xy": mv.tolist(), "source": str(f.parent)})
    return dict(out)


def table(samples: dict[tuple[str, int], list[dict]]) -> list[dict]:
    """One row per prefix: n, median moved (dx, dy, distance), spread, commanded.

    Example:
        >>> table({("a.npz", 3): [{"commanded_xy": [0.5, 0], "moved_xy": [0.2, 0.0], "source": "x"}]})[0]["moved_m"]
        0.2
    """
    rows = []
    for (clip, sf), v in sorted(samples.items()):
        mv = np.asarray([s["moved_xy"] for s in v], dtype=float)
        d = np.linalg.norm(mv, axis=1)
        rows.append({"clip": clip, "stop_frame": sf, "n": len(v), "commanded_xy": np.round(v[0]["commanded_xy"], 4).tolist(),
                     "moved_dx_m": round(float(np.median(mv[:, 0])), 4), "moved_dy_m": round(float(np.median(mv[:, 1])), 4),
                     "moved_m": round(float(np.median(d)), 4), "spread_m": round(float(d.max() - d.min()), 4)})  # fmt: skip
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--roots", nargs="*", default=["runs/orchestrator"])
    ap.add_argument("--out", default="runs/orchestrator/pick/walk_sonic_calibration.json")
    ap.add_argument("--min-n", type=int, default=3)
    ap.add_argument("--max-spread", type=float, default=0.08)
    a = ap.parse_args()
    s = collect([REPO / r for r in a.roots])
    rows = table(s)
    good = [r for r in rows if r["n"] >= a.min_n and r["spread_m"] <= a.max_spread]
    out = REPO / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"what": "measured SONIC displacement per walk-bank prefix (approach logs, fake runs excluded)",
                               "roots": a.roots, "walks": sum(r["n"] for r in rows), "prefixes": rows}, indent=1))  # fmt: skip
    print(f"{sum(r['n'] for r in rows)} executed walks, {len(rows)} prefixes -> {a.out} ({len(good)} with n >= {a.min_n} and spread <= {a.max_spread} m)")


if __name__ == "__main__":
    main()
