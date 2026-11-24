#!/usr/bin/env python3
"""Build + persist the G1-29 arm reachability maps (issue 037) into assets/workspace/.

Run (CPU only, ~1 min per map):
    JAX_PLATFORMS=cpu .envs/trajgen/bin/python scripts/motiongen_ik/build_workspace.py [--tips rubber_hand palm] \
        > logs/motiongen_ik/build_workspace.log 2>&1
"""
import argparse
import time

from agentic_humanoids.motiongen.ik.config import load_ik_config
from agentic_humanoids.motiongen.ik.workspace import asset_path, build_workspace


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tips", nargs="+", default=["rubber_hand"])
    ap.add_argument("--arms", nargs="+", default=["right", "left"])
    ap.add_argument("--waist", nargs="+", default=["fixed", "free"])
    a = ap.parse_args()
    cfg = load_ik_config()
    for tip in a.tips:
        for arm in a.arms:
            for waist in a.waist:
                if tip != "rubber_hand" and waist == "free":
                    continue
                t = time.time()
                ws = build_workspace(arm, waist, cfg, tip=tip, verbose=True)
                p = ws.save(asset_path(arm, waist, tip, cfg))
                print(f"{arm}/{waist}/{tip}: occupied(0.05 rad)={int(ws.occupancy(0.05).sum())} "
                      f"occupied(0)={int(ws.occupancy(0.0).sum())} -> {p} ({time.time() - t:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
