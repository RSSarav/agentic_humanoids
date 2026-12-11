#!/usr/bin/env python3
"""READ-ONLY live check of the head LiDAR (Livox MID-360): receive point packets for a few reads and print the numbers.

Receive-only (``perception.sensors.livox``): nothing is sent to the LiDAR, the robot is not moved. Route, ports, mount
and corridor come from ``library/sensors.yaml`` ``lidar.real``; ``AH_ROBOT_PC2`` from ``configs/real/hosts.env``.

Usage:
  .envs/sonic/bin/python scripts/real/lidar_probe.py [--reads 5] [--route auto|local|pc2] [--lowstate]
                                                    [--record tests/fixtures/lidar/mid360_sample.bin --record-packets 40]
``--lowstate``: pose the points with one ssh ``capture-lowstate`` (joints + IMU) instead of the DreamControl stance.
``--record``: also save the first packets of the first read (``livox_dump`` record format) as a test fixture.

Sample output:
  read 1 via pc2: 98112 points in 0.50 s = 196224 /s; floor z 0.004 m (roll pi) / None (roll 0); nearest surface ahead
  1.42 m (top 0.74 m); table edge 1.42 m, top 0.74 m; 0 obstacle(s)
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reads", type=int, default=5)
    ap.add_argument("--route", default=None, help="override lidar.real.receive_on")
    ap.add_argument("--window", type=float, default=None, help="override lidar.real.window_s")
    ap.add_argument("--lowstate", action="store_true")
    ap.add_argument("--record", default=None)
    ap.add_argument("--record-packets", type=int, default=40)
    a = ap.parse_args()
    from agentic_humanoids.perception.sensors.config import default_sensors_config
    from agentic_humanoids.perception.sensors.lidar import corridor_ahead, corridor_text, floor_height
    from agentic_humanoids.perception.sensors.livox import LivoxSource, LivoxUnavailable, points_from_packets
    from agentic_humanoids.perception.sensors.real import lidar_points_rb
    from agentic_humanoids.real.config import load_hosts

    cfg = dict(default_sensors_config().sensors["lidar"].real)
    cfg |= {k: v for k, v in (("receive_on", a.route), ("window_s", a.window)) if v is not None}
    hosts = load_hosts()
    src = LivoxSource(cfg, hosts)
    state = None
    if a.lowstate:
        from agentic_humanoids.taskloop.perceive.state import capture_lowstate_source

        state = capture_lowstate_source(ROOT / "runs/real", env=hosts)()
    flipped = cfg | {"mount_rpy_rad": [0.0, *cfg["mount_rpy_rad"][1:]]}
    rc = 1
    for i in range(a.reads):
        recs = None
        for route in src.order():
            fn = src.routes.get(route)
            if fn is None:
                print(f"read {i + 1}: route {route} not configured")
                continue
            try:
                recs = fn()
            except LivoxUnavailable as e:
                print(f"read {i + 1}: route {route}: {e}")
                continue
            if recs:
                src.chosen = route
                break
            print(f"read {i + 1}: route {route}: 0 packets in {src.window_s:g} s")
        if not recs:
            continue
        rc = 0
        if a.record and i == 0:
            p = Path(a.record)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"".join(struct.pack("<dH", t, len(b)) + b for t, b in recs[: a.record_packets]))
            print(f"recorded {min(len(recs), a.record_packets)} packets -> {p} ({p.stat().st_size} B)")
        pts = points_from_packets([b for _, b in recs], bool(cfg.get("drop_noise", True)))
        span = max(recs[-1][0] - recs[0][0], 1e-6)
        rb, how = lidar_points_rb(pts, cfg, state)
        rb0, _ = lidar_points_rb(pts, flipped, state)
        fz, fz0 = floor_height(rb, float(cfg.get("floor_band_m", 0.15))), floor_height(rb0, float(cfg.get("floor_band_m", 0.15)))
        corr = corridor_ahead(rb, dict(cfg.get("corridor") or {}))
        lowest = float(np.percentile(rb[:, 2], 1)) if len(rb) else None
        print(f"read {i + 1} via {src.chosen}: {len(recs)} packets, {len(pts)} points in {src.window_s:g} s window "
              f"({len(pts) / src.window_s:.0f} /s; arrival span {span:.2f} s); pose {how}; floor z {fz} m (configured mount) / "
              f"{fz0} m (roll 0); 1st-percentile z {lowest if lowest is None else round(lowest, 3)} m; {corridor_text(corr)}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
