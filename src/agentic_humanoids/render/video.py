"""Video writing: mp4 (H.264) through imageio-ffmpeg or system ffmpeg; gif fallback only if no encoder."""
from __future__ import annotations

import os
import shutil
import subprocess
from typing import Optional

import numpy as np


def _ffmpeg_exe() -> Optional[str]:
    """Path of an ffmpeg binary (imageio-ffmpeg bundle first, then PATH) or None.

    Example:
        >>> exe = _ffmpeg_exe()      # doctest: +SKIP
    """
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001
        return shutil.which("ffmpeg")


def write_video(frames: np.ndarray, out_path: str, fps: float, crf: int = 28) -> str:
    """Write (N,H,W,3) uint8 frames to ``out_path`` and return the path actually written.

    ``.mp4`` is encoded with libx264/yuv420p (dimensions padded to even). If no ffmpeg exists the clip is
    written as a ``.gif`` next to it and the returned path has the ``.gif`` suffix (a warning is printed).

    Example:
        >>> import tempfile, os
        >>> p = write_video(np.zeros((4, 32, 48, 3), np.uint8), os.path.join(tempfile.mkdtemp(), "a.mp4"), 10)
        >>> os.path.getsize(p) > 0
        True
    """
    frames = np.asarray(frames, dtype=np.uint8)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    exe = _ffmpeg_exe()
    if out_path.endswith(".mp4") and exe:
        n, h, w, _ = frames.shape
        cmd = [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
               "-r", str(fps), "-i", "-", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264",
               "-pix_fmt", "yuv420p", "-crf", str(crf), "-preset", "slow", "-movflags", "+faststart", out_path]
        subprocess.run(cmd, input=frames.tobytes(), check=True)
        return out_path
    import imageio.v2 as iio
    gif = os.path.splitext(out_path)[0] + ".gif"
    print(f"[render] WARNING: no mp4 encoder available, writing gif {gif}")
    iio.mimsave(gif, list(frames), duration=1.0 / fps, loop=0)
    return gif
