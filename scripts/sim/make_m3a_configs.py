#!/usr/bin/env python3
"""Write the M3A smoke-run JSON configs (scene runs + button-tier probe runs) from configs/sim/m3a_smoke.yaml.

Any env (numpy + yaml + pydantic). Prints one line per run: ``<name> <cfg.json> <motion.pkl> <num_envs>``, which
scripts/sim/run_m3a_smoke.sh feeds to scripts/sim/run_sim_eval.sh.

    .envs/sonic/bin/python scripts/sim/make_m3a_configs.py [--only tabletop kick]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from agentic_humanoids.sim.button_tiers import load_tiers, sweep_cells, tier_config  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "configs/sim/m3a_smoke.yaml"))
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    c = yaml.safe_load(open(a.config))
    root = Path(c["out_root"])
    (REPO / root).mkdir(parents=True, exist_ok=True)
    lines = []
    for name, r in c["runs"].items():
        if a.only and name not in a.only:
            continue
        cfg = {"mode": "scene", "scene": r["scene"], "out_dir": str(root / name), "envs": r["envs"],
               "gt_steps": c["gt_steps"]}
        p = root / f"{name}.json"
        (REPO / p).write_text(json.dumps(cfg, indent=1))
        lines.append(f"{name} {p} {r.get('motion', c['standing_motion'])} {len(r['envs'])}")
    bt = c["button_tiers"]
    for tier in load_tiers():
        name = f"button_{tier}"
        if a.only and name not in a.only:
            continue
        cells = [x for x in sweep_cells(tier) if x.penetration_m == sweep_cells(tier)[0].penetration_m]
        tc = tier_config(tier)
        probe = dict(bt["probe"], press_depth=bt[tier]["press_depth_m"], points=[bt["point"]],
                     stiffness_per_env=[x.stiffness_n_per_m for x in cells],
                     damping_per_env=[x.damping_ns_per_m for x in cells],
                     press_depth_per_env=[bt[tier]["press_depth_m"]] * len(cells))
        cfg = {"mode": "probe", "tier": tier, "out_dir": str(root / name), "probe": probe,
               "threshold_m": tc.detector.press_threshold_m}
        p = root / f"{name}.json"
        (REPO / p).write_text(json.dumps(cfg, indent=1))
        lines.append(f"{name} {p} {c['standing_motion']} {len(cells)}")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
