"""Capture Isaac RTX torso-camera frames of the button scene while SONIC stands (perception spike, 018.1 RTX).

Run on ONE GPU inside the bwrap namespace (RTX needs it on this host), from the repo root:

  AH_ISOLATE=bwrap scripts/remote/clifford/run_job.sh 5 logs/perception/rtx_capture.log \
      .envs/sonic/bin/python scripts/perception/capture_rtx_frames.py --out runs/perception/rtx_spike

Output: ``<out>/frames/{fNNN,pNNN,c_<case>}.npz`` (PerceptionFrame: rgb, depth, normals, oracle ids, K, T_world_cam,
robot state, GT, per-frame 068 guard) for the grid / proposal / case sets of ``grid.capture_plan``,
``<out>/capture_summary.json``.
Last log line: ``RTX_CAPTURE_DONE frames=<n>``.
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
        >>> # python scripts/perception/capture_rtx_frames.py --out runs/perception/rtx_spike --limit 2
        >>> # -> "RTX_CAPTURE_DONE frames=2" and runs/perception/rtx_spike/frames/f000.npz, f001.npz
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="runs/perception/rtx_spike")
    ap.add_argument("--limit", type=int, default=0, help="capture only the first N cells of the plan (0 = all)")
    ap.add_argument("--sets", nargs="*", default=["grid", "proposal", "cases"], help="subset of grid/proposal/cases")
    ap.add_argument("--set", nargs="*", default=[], help="perception config overrides, e.g. camera.pitch_deg=0")
    args = ap.parse_args()
    os.chdir(REPO)

    from agentic_humanoids.perception.capture.grid import capture_plan
    from agentic_humanoids.perception.capture.rtx_capture import RtxCapture, log
    from agentic_humanoids.perception.config import load_perception_config
    from agentic_humanoids.sim.config import ButtonSceneConfig

    cfg = load_perception_config(args.set)
    plan = [c for c in capture_plan(cfg.capture) if c["set"] in args.sets]
    if args.limit:
        plan = plan[: args.limit]
    cap = RtxCapture(cfg, ButtonSceneConfig.from_yaml(), str(REPO / args.out))
    summary = cap.run(plan)
    log(f"summary {summary['frames']}/{summary['plan']} step_ms_mean={summary['step_ms_mean']} "
        f"extrinsics_ok={summary['extrinsics_ok']}")
    print(f"RTX_CAPTURE_DONE frames={summary['frames']}", flush=True)
    sys.stdout.flush()
    os._exit(0 if summary["frames"] > 0 else 1)  # Kit shutdown can hang; frames are already on disk


if __name__ == "__main__":
    sys.exit(main())
