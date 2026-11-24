#!/usr/bin/env python3
"""Analyze the M3A smoke runs under runs/sim/scenes_m3a/ -> summary JSON + compact table on stdout.

Any env with numpy (sonic env used by run_m3a_smoke.sh):
    .envs/sonic/bin/python scripts/sim/analyze_m3a.py --out runs/sim/scenes_m3a/summary.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from agentic_humanoids.sim.scene_analysis import analyze_env, analyze_probe_env  # noqa: E402


def _fmt(v):
    return round(v, 4) if isinstance(v, float) else v


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(REPO / "runs/sim/scenes_m3a"))
    ap.add_argument("--out", default=str(REPO / "runs/sim/scenes_m3a/summary.json"))
    a = ap.parse_args()
    root = Path(a.root)
    summary: dict = {}
    for run in sorted(p for p in root.iterdir() if p.is_dir()):
        cfg_path = root / f"{run.name}.json"
        if not cfg_path.exists():
            continue
        cfg = json.loads(cfg_path.read_text())
        rows = []
        if cfg["mode"] == "scene":
            for env in sorted(run.glob("env*"), key=lambda p: int(p.name[3:])):
                try:
                    rows.append(analyze_env(env))
                except Exception as exc:  # noqa: BLE001  (report, keep going)
                    rows.append({"env": env.name, "error": repr(exc)})
        else:
            for env in sorted(run.glob("stand_env*")):
                rows.append(analyze_probe_env(env, cfg["threshold_m"], cfg["probe"]["settle"]) | {"env": env.name})
        summary[run.name] = rows
        for r in rows:
            keys = ("expect", "verdict", "events", "follow_err_m", "pick", "basket", "kick", "sit", "stiffness_n_per_m",
                    "press_max_travel_m", "return_time_s", "passed", "error", "terminated")
            short = {k: r[k] for k in keys if k in r}
            for k in ("pick", "basket", "kick", "sit"):
                if k in short:
                    short[k] = {kk: _fmt(vv) for kk, vv in short[k].items() if kk != "thresholds"}
            print(run.name, r.get("env"), json.dumps(short, default=str))
    Path(a.out).write_text(json.dumps(summary, indent=1, default=str))
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
