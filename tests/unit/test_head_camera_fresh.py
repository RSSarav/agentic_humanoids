"""The robot head camera never serves an old frame as live: perception refuses it, the panel says NO LIVE FRAME."""

from __future__ import annotations

import io
import time

import numpy as np
from PIL import Image

from agentic_humanoids.real.head_camera import RsStreamHeadCamera, encode_jpeg, no_signal_jpeg


def _cam_with_frame(age_s: float) -> RsStreamHeadCamera:
    cam = RsStreamHeadCamera("127.0.0.1", 9, stale_s=5.0, retry_s=60.0)  # nothing listens: the reader thread idles
    cam.close()
    b = io.BytesIO()
    Image.fromarray(np.full((4, 6), 500, np.uint16)).save(b, format="PNG")
    cam.header = {"fx": 600, "fy": 600, "cx": 3, "cy": 2, "depth_scale": 0.001}
    cam._frame = (encode_jpeg(np.zeros((4, 6, 3), np.uint8)), b.getvalue())
    cam._t, cam._wall = time.monotonic() - age_s, time.time() - age_s
    return cam


def test_fresh_frame_is_served_with_its_arrival_time() -> None:
    cam = _cam_with_frame(0.5)
    f = cam.latest_rgbd()
    assert f is not None and cam.latest_jpeg() is not None
    assert abs(f["received"] - (time.time() - 0.5)) < 0.2  # the arrival time, not the decode time
    assert cam.describe()["stale"] is False


def test_stale_frame_is_refused_for_perception_and_the_panel() -> None:
    cam = _cam_with_frame(30.0)
    assert cam.latest_rgbd() is None and cam.latest_jpeg() is None
    d = cam.describe()
    assert d["stale"] is True and d["age_s"] >= 29.9 and d["measured_fps"] == 0.0


def test_no_signal_picture_is_a_jpeg() -> None:
    j = no_signal_jpeg(["NO LIVE FRAME", "last frame 30 s ago", "TimeoutError: timed out"])
    assert j[:2] == b"\xff\xd8" and Image.open(io.BytesIO(j)).size == (640, 480)
