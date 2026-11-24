"""Capture Isaac RTX torso-camera frames of seeded tabletop layouts while SONIC stands (issue 071).

Run on ONE GPU inside the bwrap namespace (RTX needs it on this host), from the repo root:

  AH_ISOLATE=bwrap scripts/remote/clifford/run_job.sh 5 logs/perception/tabletop_capture.log \
      .envs/sonic/bin/python scripts/perception/capture_tabletop_frames.py --out runs/perception/tabletop/rtx

Output: ``<out>/frames/tNNN.npz`` (PerceptionFrame with ``extra["sim_gt"]``, one per seed of ``tabletop.seed0 ..
seed0 + n_seeds - 1``), ``<out>/capture_summary.json``. Last log line: ``TABLETOP_CAPTURE_DONE frames=<n>``.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO = Path(os.environ.get("AH_ROOT") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(REPO / "src"))


def main() -> int:
    """Parse args, capture, print the summary line.

    Example:
        >>> # python scripts/perception/capture_tabletop_frames.py --out runs/perception/tabletop/rtx --n 2
        >>> # -> "TABLETOP_CAPTURE_DONE frames=2" and runs/perception/tabletop/rtx/frames/t000.npz, t001.npz
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="runs/perception/tabletop/rtx")
    ap.add_argument("--n", type=int, default=0, help="number of seeds (0 = tabletop.n_seeds)")
    ap.add_argument("--set", nargs="*", default=[], help="perception config overrides, e.g. tabletop.spawn_xy_yaw=[-0.6,0,0]")
    args = ap.parse_args()
    os.chdir(REPO)

    from agentic_humanoids.perception.capture.tabletop_capture import TabletopCapture, log
    from agentic_humanoids.perception.config import load_perception_config

    cfg = load_perception_config(args.set)
    tc = cfg.tabletop
    seeds = range(tc.seed0, tc.seed0 + (args.n or tc.n_seeds))
    cap = TabletopCapture(cfg, str(REPO / args.out))
    s = cap.run(seeds)
    log(f"summary {s['frames']}/{len(seeds)} fell={s['fell']} extrinsics_ok={s['extrinsics_ok']} "
        f"fk_vs_isaac={s['fk_vs_isaac_camera_max']}")
    print(f"TABLETOP_CAPTURE_DONE frames={s['frames']}", flush=True)
    sys.stdout.flush()
    os._exit(0 if s["frames"] > 0 else 1)  # Kit shutdown can hang; frames are already on disk


if __name__ == "__main__":
    sys.exit(main())
