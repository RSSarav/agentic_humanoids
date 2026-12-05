#!/usr/bin/env python3
"""READ-ONLY: one aligned RGB-D frame from the G1 head RealSense D435i (when cam_stream.py is not running).

Only one process can open the camera: if cam_stream.py is serving, capture.sh uses its /snapshot instead.

Usage:  python3 capture_rgbd.py <out.npz> [--warmup 30]     (system python3 on the Orin, pyrealsense2)
Output: <out.npz> with rgb (480, 640, 3) uint8 RGB, depth_m (480, 640) float32 metres aligned to colour (0 = no depth),
        K (3, 3) colour intrinsics, width, height, stamp.
Sample output:
  rgbd: 640x480, fx 606.1, depth valid 91 %, centre depth 0.63 m -> logs/ah_capture/x/rgbd.npz
"""
import argparse
import sys
import time

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--warmup", type=int, default=30, help="frames to skip while auto-exposure settles")
    a = ap.parse_args()
    import pyrealsense2 as rs

    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
    cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    prof = pipe.start(cfg)
    try:
        scale = prof.get_device().first_depth_sensor().get_depth_scale()
        align = rs.align(rs.stream.color)
        intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]])
        for _ in range(a.warmup):
            pipe.wait_for_frames()
        fr = align.process(pipe.wait_for_frames())
        rgb = np.asanyarray(fr.get_color_frame().get_data()).copy()
        depth_m = np.asanyarray(fr.get_depth_frame().get_data()).astype(np.float32) * scale
    finally:
        pipe.stop()
    np.savez_compressed(a.out, rgb=rgb, depth_m=depth_m, K=K, width=640, height=480, stamp=time.strftime("%Y%m%d_%H%M%S"))
    c = depth_m[235:245, 315:325]
    print(f"rgbd: 640x480, fx {intr.fx:.1f}, depth valid {100 * (depth_m > 0).mean():.0f} %, centre depth "
          f"{float(np.median(c[c > 0])) if (c > 0).any() else 0.0:.2f} m -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
