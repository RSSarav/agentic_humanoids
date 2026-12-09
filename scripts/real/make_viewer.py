#!/usr/bin/env python3
"""Write runs/real/<run>/viewer.html: agent, perception + segmentation, DreamControl motion, sim gate, real run.

Videos need mujoco + EGL on an NVIDIA GPU: the first GPU under 5 % utilisation and 2000 MiB (or AH_VIEW_GPU) is used,
like scripts/real/sim_gate.sh; --no-video skips them. The robot MJCF comes from AH_GR00T_WBC_DIR (hosts.env).

Usage:
  <ah_python> scripts/real/make_viewer.py runs/real/<run> [--no-video]
Sample output:
  viewer runs/real/synthetic/viewer.html (2.1 MB)
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))


def _idle_gpu() -> str | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for line in out.splitlines():
        i, u, m = (v.strip() for v in line.split(","))
        if float(u) < 5 and float(m) < 2000:
            return i
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args()
    from agentic_humanoids.real.config import load_hosts, load_real_config

    cfg = load_real_config()
    video = cfg.viewer.video and not a.no_video
    if video:
        gpu = os.environ.get("AH_VIEW_GPU") or _idle_gpu()
        if gpu is None:
            print("viewer: no idle GPU found, writing the page without videos")
            video = False
        else:
            os.environ.update(MUJOCO_GL="egl", MUJOCO_EGL_DEVICE_ID=gpu, CUDA_VISIBLE_DEVICES=gpu)
    gr = load_hosts().get("AH_GR00T_WBC_DIR")
    mjcf = str(Path(gr) / cfg.viewer.mjcf_in_gr00t) if gr and (Path(gr) / cfg.viewer.mjcf_in_gr00t).exists() else None
    from agentic_humanoids.real.viewer import build_viewer

    p = build_viewer(a.run_dir, video=video, mjcf=mjcf, cfg=cfg)
    print(f"viewer {p} ({p.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
