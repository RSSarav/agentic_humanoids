"""Video of a run for the UI (ticket M8, replay mode): which mp4s ``<run>/video/`` holds and where an event sits in them.

Isaac runs record ``<run>/video/{world_camera,closeup_camera,hand_camera,composite}.mp4`` (``sim.cameras.run_video``).
Every UI event carries ``video_frame`` (frames captured when it was emitted), so the page can seek the player to
``(video_frame - 1) / fps`` when a chat card is clicked. Live frames (MJPEG from ``frames/``) are ticket M9.

Example:
    >>> import tempfile
    >>> d = Path(tempfile.mkdtemp()); (d / "video").mkdir()
    >>> for n in ("world_camera.mp4", "composite.mp4", "notes.txt"):
    ...     _ = (d / "video" / n).write_bytes(b"x")
    >>> list_videos(d, order=["composite", "world_camera"])
    ['composite.mp4', 'world_camera.mp4']
    >>> frame_time_s(26, 25.0), frame_time_s(0, 25.0), frame_time_s(None, 25.0)
    (1.0, 0.0, None)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

__all__ = ["VIDEO_SUBDIR", "list_videos", "video_file", "frame_time_s", "video_fps"]

#: run sub-folder the run videos are written to (``sim.cameras.session``)
VIDEO_SUBDIR = "video"


def list_videos(run_dir: str | Path, order: list[str] | None = None) -> list[str]:
    """File names of ``<run>/video/*.mp4``: the names in ``order`` (stem, e.g. ``composite``) first, the rest sorted.

    Example: see the module docstring.
    """
    d = Path(run_dir) / VIDEO_SUBDIR
    if not d.is_dir():
        return []
    names = sorted(p.name for p in d.glob("*.mp4") if p.is_file())
    rank = {stem: i for i, stem in enumerate(order or [])}
    return sorted(names, key=lambda n: (rank.get(Path(n).stem, len(rank)), n))


def video_file(run_dir: str | Path, name: str) -> Path | None:
    """Path of one listed video, or None for any name that :func:`list_videos` does not return (no path tricks).

    Example:
        >>> video_file(".", "../../etc/passwd") is None
        True
    """
    if name not in list_videos(run_dir):
        return None
    return Path(run_dir) / VIDEO_SUBDIR / name


def frame_time_s(video_frame: int | None, fps: float) -> float | None:
    """Player time (s) of the last frame captured before an event (``video_frame`` = frames captured so far).

    Example:
        >>> frame_time_s(1, 25.0)
        0.0
    """
    if video_frame is None or fps <= 0:
        return None
    return round(max(int(video_frame) - 1, 0) / float(fps), 4)


def video_fps(events: list[dict[str, Any]]) -> float | None:
    """Frame rate of the run video, from its ``video`` start event (None when the run recorded none).

    Example:
        >>> video_fps([{"kind": "video", "action": "start", "fps": 25.0}]), video_fps([])
        (25.0, None)
    """
    for e in events:
        if e.get("kind") == "video" and e.get("fps"):
            return float(e["fps"])
    return None
