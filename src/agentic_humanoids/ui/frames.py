"""Video of a run for the UI: recorded mp4s (ticket M8) and live camera frames while the run is recording (ticket M9).

Isaac runs record ``<run>/video/{world_camera,closeup_camera,hand_camera,composite}.mp4`` (``sim.cameras.run_video``).
Every UI event carries ``video_frame`` (frames captured when it was emitted), so the page can seek the player to
``(video_frame - 1) / fps`` when a chat card is clicked.

**Live (M9).** While recording, the run video's writer threads write ``<run>/video/frames/<camera>/f<step>.jpg``.
:class:`LiveFrames` lists that folder when it changed and returns the newest frame whose JPEG is complete (a file still
being written by a writer thread lacks the end-of-image marker and is skipped). :func:`mjpeg_part` wraps one JPEG as a part of a
``multipart/x-mixed-replace`` stream, which a browser ``<img>`` shows as video. After the run the recorder encodes the
mp4s and deletes ``frames/`` (``video.record.keep_frames``), and the page switches to the mp4 player.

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

import os
import re
import time
from pathlib import Path
from typing import Any

__all__ = ["VIDEO_SUBDIR", "FRAMES_SUBDIR", "MJPEG_BOUNDARY", "list_videos", "video_file", "frame_time_s",
           "video_fps", "is_complete_jpeg", "is_newer_frame", "live_cameras", "valid_camera_name", "LiveFrames", "mjpeg_part", "frame_jpeg", "run_file", "IMAGE_TYPES"]  # fmt: skip

#: run files the page may fetch through ``/api/file`` (stage pictures): suffix -> media type
IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}

#: run sub-folder the run videos are written to (``sim.cameras.session``)
VIDEO_SUBDIR = "video"
#: ``<run>/video/<FRAMES_SUBDIR>/<camera>/f<step>.jpg``: frames written while recording (``sim.cameras.run_video``)
FRAMES_SUBDIR = "frames"
#: part separator of the live ``multipart/x-mixed-replace`` stream
MJPEG_BOUNDARY = "ahframe"
_CAMERA_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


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


def is_complete_jpeg(data: bytes) -> bool:
    """True for bytes that start with the JPEG start-of-image marker and end with the end-of-image marker (a frame a
    writer thread is still writing does not end with it yet).

    Example:
        >>> is_complete_jpeg(b"\\xff\\xd8abc\\xff\\xd9"), is_complete_jpeg(b"\\xff\\xd8ab"), is_complete_jpeg(b"")
        (True, False, False)
    """
    return len(data) >= 4 and data[:2] == b"\xff\xd8" and data.rstrip(b"\x00\r\n")[-2:] == b"\xff\xd9"


def valid_camera_name(name: str) -> bool:
    """A camera folder name the server accepts in a URL (letters, digits, ``_``, ``-``; no path tricks).

    Example:
        >>> valid_camera_name("world"), valid_camera_name("../etc"), valid_camera_name("")
        (True, False, False)
    """
    return bool(_CAMERA_RE.match(name or ""))


def live_cameras(run_dir: str | Path, order: list[str] | None = None) -> list[str]:
    """Camera folders under ``<run>/video/frames/`` (names in ``order`` first, the rest sorted); [] when none.

    Example:
        >>> import tempfile
        >>> d = Path(tempfile.mkdtemp())
        >>> for n in ("hand", "world", "closeup"):
        ...     (d / "video" / "frames" / n).mkdir(parents=True)
        >>> live_cameras(d, ["world", "closeup"]), live_cameras(d / "nothing")
        (['world', 'closeup', 'hand'], [])
    """
    d = Path(run_dir) / VIDEO_SUBDIR / FRAMES_SUBDIR
    try:
        names = sorted(e.name for e in os.scandir(d) if e.is_dir() and valid_camera_name(e.name))
    except OSError:  # not recording (yet), or frames/ deleted after the encode
        return []
    rank = {n: i for i, n in enumerate(order or [])}
    return sorted(names, key=lambda n: (rank.get(n, len(rank)), n))


class LiveFrames:
    """Newest complete frame of each camera of a run that is recording (see module docstring).

    The camera folder is listed again when its mtime changes (a writer created a new file) or when the listing is older
    than ``rescan_s`` (folder mtimes are coarse on some file systems: on the GPU cluster two files written within one
    tick left it unchanged), so a poll costs one ``stat`` most of the time. The newest name whose bytes are a complete JPEG wins; a file still being
    written is skipped and re-checked on the next call. ``<run>/video/index.jsonl`` is not used: the recorder writes it
    block-buffered (no flush per row), so it lagged the frames on disk by ~30 captures (measured in the M9 live sort).

    Args:
        run_dir: the run folder (frames under ``<run>/video/frames/<camera>/``).
        recent: how many of the newest names are tried before giving up (frames still being written).
        rescan_s: list the folder at least this often even when its mtime looks unchanged (0 = on every call).

    Example:
        >>> import tempfile
        >>> d = Path(tempfile.mkdtemp()); f = d / "video" / "frames" / "world"; f.mkdir(parents=True)
        >>> lf = LiveFrames(d, rescan_s=0.0); lf.latest("world") is None      # nothing captured yet
        True
        >>> _ = (f / "f000002.jpg").write_bytes(b"\\xff\\xd8one\\xff\\xd9")
        >>> _ = (f / "f000004.jpg").write_bytes(b"\\xff\\xd8tw")                # still being written
        >>> name, data, mtime = lf.latest("world"); name, data
        ('f000002.jpg', b'\\xff\\xd8one\\xff\\xd9')
        >>> _ = (f / "f000004.jpg").write_bytes(b"\\xff\\xd8two\\xff\\xd9"); lf.latest("world")[0]   # finished
        'f000004.jpg'
    """

    def __init__(self, run_dir: str | Path, recent: int = 64, rescan_s: float = 0.2) -> None:
        self.run_dir = Path(run_dir)
        self.recent = max(2, int(recent))
        self.rescan_s = float(rescan_s)
        self._scanned: dict[str, float] = {}
        self._dir_mtime: dict[str, int] = {}
        self._names: dict[str, list[str]] = {}
        self._last: dict[str, tuple[str, bytes, float]] = {}

    def _names_of(self, camera: str) -> list[str]:
        d = self.run_dir / VIDEO_SUBDIR / FRAMES_SUBDIR / camera
        try:
            mt = d.stat().st_mtime_ns
        except OSError:  # not recording (yet), or frames/ deleted after the encode
            self._dir_mtime.pop(camera, None)
            self._names.pop(camera, None)
            return []
        now = time.monotonic()
        if self._dir_mtime.get(camera) != mt or now - self._scanned.get(camera, -1e9) >= self.rescan_s:
            try:
                names = sorted((e.name for e in os.scandir(d) if e.name.endswith(".jpg")), reverse=True)
            except OSError:
                return []
            self._dir_mtime[camera] = mt
            self._scanned[camera] = now
            self._names[camera] = names[: self.recent]
        return self._names.get(camera, [])

    def latest(self, camera: str) -> tuple[str, bytes, float] | None:
        """``(file name, jpeg bytes, file mtime)`` of the newest complete frame of ``camera``, None when there is none.

        Example: see the class docstring.
        """
        if not valid_camera_name(camera):
            return None
        d = self.run_dir / VIDEO_SUBDIR / FRAMES_SUBDIR / camera
        last = self._last.get(camera)
        for name in self._names_of(camera):
            if last is not None and name == last[0]:
                return last  # newest complete frame unchanged: no re-read
            p = d / name
            try:
                data = p.read_bytes()
                mtime = p.stat().st_mtime
            except OSError:
                continue
            if is_complete_jpeg(data):
                self._last[camera] = (name, data, mtime)
                return self._last[camera]
        return None


def is_newer_frame(name: str, mtime: float, last: str | None, last_mtime: float) -> bool:
    """True when frame ``name`` (written at ``mtime``) should follow the last one sent: a later file name, or a newer
    file (a new recording restarted the step count). Not true for an older frame, which becomes the newest left while
    the recorder deletes ``frames/`` after the encode (the first live sort sent its last frames backwards, ~214 s old).

    Example:
        >>> is_newer_frame("f000006.jpg", 10.0, "f000004.jpg", 9.0), is_newer_frame("f000002.jpg", 5.0, "f000006.jpg", 10.0)
        (True, False)
        >>> is_newer_frame("f000002.jpg", 11.0, "f000006.jpg", 10.0), is_newer_frame("f000002.jpg", 1.0, None, 0.0)
        (True, True)
    """
    if last is None:
        return True
    return name > last or (name != last and mtime > last_mtime)


def mjpeg_part(jpeg: bytes, headers: dict[str, Any] | None = None, boundary: str = MJPEG_BOUNDARY) -> bytes:
    """One part of a ``multipart/x-mixed-replace; boundary=<boundary>`` stream: the boundary line, headers, the JPEG.

    Example:
        >>> mjpeg_part(b"JPG", {"X-Frame": "f000002.jpg"}).split(b"\\r\\n")[:4]
        [b'--ahframe', b'Content-Type: image/jpeg', b'Content-Length: 3', b'X-Frame: f000002.jpg']
    """
    h = {"Content-Type": "image/jpeg", "Content-Length": len(jpeg), **(headers or {})}
    head = "".join(f"{k}: {v}\r\n" for k, v in h.items())
    return f"--{boundary}\r\n{head}\r\n".encode() + jpeg + b"\r\n"


def _index_file(run_dir: Path, k: int) -> str | None:
    """``file`` of row ``k`` of ``<run>/video/index.jsonl`` (None when it has no such row)."""
    import json

    p = run_dir / VIDEO_SUBDIR / "index.jsonl"
    try:
        with open(p, encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                if i == k:
                    return json.loads(line).get("file")
    except (OSError, ValueError):
        return None
    return None


def frame_jpeg(run_dir: str | Path, camera: str, k: int, every_n: int | None = None, quality: int = 85) -> bytes | None:
    """JPEG of frame ``k`` (0-based, = the k-th frame of the camera's mp4) of a run camera, None when it cannot be had.

    Order: the live frame file (``video/frames/<camera>/<file>``: the file of index row ``k``, else
    ``f<(k + 1) * every_n>.jpg``), then a decode of ``video/<camera>_camera.mp4`` with OpenCV when it is installed.
    The page falls back to grabbing the frame from the mp4 in the browser when this returns nothing.

    Example:
        >>> import tempfile
        >>> d = Path(tempfile.mkdtemp()); f = d / "video" / "frames" / "hand"; f.mkdir(parents=True)
        >>> _ = (f / "f000004.jpg").write_bytes(b"\\xff\\xd8x\\xff\\xd9")
        >>> frame_jpeg(d, "hand", 1, every_n=2), frame_jpeg(d, "hand", 7, every_n=2), frame_jpeg(d, "../x", 0)
        (b'\\xff\\xd8x\\xff\\xd9', None, None)
    """
    if not valid_camera_name(camera) or k < 0:
        return None
    rd = Path(run_dir)
    d = rd / VIDEO_SUBDIR / FRAMES_SUBDIR / camera
    names = [n for n in (_index_file(rd, k), f"f{(k + 1) * every_n:06d}.jpg" if every_n else None) if n]
    for n in names:
        try:
            data = (d / Path(n).name).read_bytes()
        except OSError:
            continue
        if is_complete_jpeg(data):
            return data
    mp4 = rd / VIDEO_SUBDIR / f"{camera}_camera.mp4"
    if not mp4.is_file():
        return None
    try:
        import cv2  # optional: the server env may not have it
    except ImportError:
        return None
    cap = cv2.VideoCapture(str(mp4))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(k))
        ok, img = cap.read()
        if not ok:
            return None
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        return bytes(buf) if ok else None
    finally:
        cap.release()


def run_file(run_dir: str | Path, rel: str) -> Path | None:
    """A picture inside the run folder by its relative path (stage images), None for anything else: absolute paths,
    ``..``, hidden parts, other file types, missing files. Sub-folders may be symlinks (a back-filled run links the
    recorded run's folders).

    Example:
        >>> import tempfile
        >>> d = Path(tempfile.mkdtemp()); (d / "calls").mkdir(); _ = (d / "calls" / "a.png").write_bytes(b"p")
        >>> run_file(d, "calls/a.png").name, run_file(d, "../etc/passwd"), run_file(d, "/etc/passwd"), run_file(d, "calls/a.txt")
        ('a.png', None, None, None)
    """
    p = Path(rel)
    if p.is_absolute() or not p.parts or any(part in ("..", "") or part.startswith(".") for part in p.parts):
        return None
    if p.suffix.lower() not in IMAGE_TYPES:
        return None
    f = Path(run_dir) / p
    return f if f.is_file() else None
