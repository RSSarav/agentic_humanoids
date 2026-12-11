"""The G1 head camera as a continuous JPEG source for the live real-robot UI (CPU only, read-only).

The D435i has one user at a time: ``scripts/real/robot/cam_stream.py`` on the robot owns it, serves the live view and
also hands out the frames perception uses (``/snapshot``, used by ``capture.sh``; ``/rgbd.npz``). This module is the
Legion side:

* :class:`StreamHeadCamera` - polls the robot's ``cam_stream.py`` ``/color.jpg`` at ``fps`` in a background thread
  and keeps the newest JPEG (the UI server re-serves it as MJPEG); :meth:`StreamHeadCamera.latest_rgbd` pulls the
  newest aligned RGB-D frame (``/rgbd.npz``). The URL comes from ``AH_ROBOT_CAM_URL`` (``configs/real/hosts.env``),
  never from code;
* :class:`ReplayHeadCamera` - the dry run (no robot): cycles recorded frames (``rgbd.npz`` files with ``rgb``, or
  ``.jpg`` / ``.png`` pictures) from a folder, or the synthetic test scene when there is none;
* :func:`head_camera` - picks one of the two.

Example (dry run on the synthetic scene):
    >>> cam = head_camera(dry_run=True, fps=5.0)
    >>> jpg = cam.latest_jpeg(); jpg[:2], cam.describe()["source"]
    (b'\\xff\\xd8', 'synthetic')
    >>> cam.latest_rgbd()["rgb"].shape[2]
    3
"""

from __future__ import annotations

import io
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["StreamHeadCamera", "RsStreamHeadCamera", "SwitchableHeadCamera", "ReplayHeadCamera", "head_camera", "encode_jpeg", "load_frames",
           "grab_rs_rgbd", "read_rs_header", "read_rs_frame", "decode_rs_frame"]


def encode_jpeg(rgb: np.ndarray, quality: int = 80) -> bytes:
    """JPEG bytes of an RGB uint8 image.

    Example:
        >>> encode_jpeg(np.zeros((4, 6, 3), np.uint8))[:3]
        b'\\xff\\xd8\\xff'
    """
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.asarray(rgb, np.uint8)).save(buf, format="JPEG", quality=int(quality))
    return buf.getvalue()


def load_frames(folder: str | Path | None) -> list[dict[str, Any]]:
    """Recorded frames of a folder (sorted by name, recursive): ``*.npz`` with ``rgb`` (and ``depth_m`` / ``K`` when
    present: a captured ``rgbd.npz``) and ``*.jpg`` / ``*.png`` pictures. ``[]`` for None or a missing folder.

    Example:
        >>> import tempfile
        >>> d = Path(tempfile.mkdtemp()); np.savez(d / "rgbd.npz", rgb=np.zeros((4, 6, 3), np.uint8), depth_m=np.ones((4, 6)))
        >>> f = load_frames(d); len(f), sorted(f[0])
        (1, ['depth_m', 'name', 'rgb'])
    """
    if folder is None or not Path(folder).is_dir():
        return []
    out: list[dict[str, Any]] = []
    for p in sorted(Path(folder).rglob("*")):
        if p.suffix == ".npz":
            with np.load(p) as z:
                if "rgb" not in z.files:
                    continue
                fr = {"name": p.name, "rgb": np.asarray(z["rgb"], np.uint8)}
                for k in ("depth_m", "K"):
                    if k in z.files:
                        fr[k] = np.asarray(z[k])
            out.append(fr)
        elif p.suffix.lower() in (".jpg", ".jpeg", ".png"):
            from PIL import Image

            out.append({"name": p.name, "rgb": np.asarray(Image.open(p).convert("RGB"), np.uint8)})
    return out


class ReplayHeadCamera:
    """Dry-run head camera: recorded frames in a loop at ``fps`` (the synthetic scene when ``frames`` is empty).

    Example:
        >>> c = ReplayHeadCamera([], fps=2.0, clock=lambda: 0.0); c.describe()["n_frames"], c.latest_rgbd()["K"].shape
        (1, (3, 3))
    """

    def __init__(self, frames: list[dict[str, Any]], fps: float = 5.0, quality: int = 80, clock: Any = time.monotonic) -> None:
        self.source = "recorded" if frames else "synthetic"
        if not frames:
            from agentic_humanoids.real.capture import synthetic_capture

            c = synthetic_capture()
            frames = [{"name": "synthetic", "rgb": c.rgb, "depth_m": c.depth_m, "K": c.K}]
        self.frames, self.fps, self.quality, self.clock = frames, float(fps), int(quality), clock
        self._jpg: dict[int, bytes] = {}
        self._t0 = clock()

    def _index(self) -> int:
        return int((self.clock() - self._t0) * self.fps) % len(self.frames)

    def latest_jpeg(self) -> bytes | None:
        """JPEG of the current frame.

        Example: see the module docstring.
        """
        i = self._index()
        if i not in self._jpg:
            self._jpg[i] = encode_jpeg(self.frames[i]["rgb"], self.quality)
        return self._jpg[i]

    def latest_rgbd(self) -> dict[str, Any] | None:
        """``{rgb, depth_m, K}`` of the current frame (``depth_m`` / ``K`` only when recorded).

        Example: see the class docstring.
        """
        return dict(self.frames[self._index()])

    def describe(self) -> dict[str, Any]:
        """What the page shows under the panel.

        Example: see the class docstring.
        """
        return {"source": self.source, "fps": self.fps, "n_frames": len(self.frames), "dry_run": True}

    def close(self) -> None:
        """Nothing to stop.

        Example:
            >>> ReplayHeadCamera([]).close()
        """


class StreamHeadCamera:
    """Robot head camera through ``cam_stream.py``: background poll of ``<url>/color.jpg`` at ``fps``.

    ``latest_jpeg()`` is the newest frame (None before the first one or when the stream has been silent for
    ``stale_s``); ``describe()`` carries the measured rate and the last error.

    Example (nothing serves at the URL: no frame, the error is reported)::

        cam = StreamHeadCamera("http://127.0.0.1:9", fps=2.0, timeout_s=0.2); time.sleep(0.5)
        cam.latest_jpeg(), cam.describe()["error"][:20]      # (None, 'URLError: <urlopen e')
    """

    def __init__(self, url: str, fps: float = 5.0, timeout_s: float = 2.0, stale_s: float = 5.0, opener: Any = None) -> None:
        self.url, self.fps, self.timeout_s, self.stale_s = url.rstrip("/"), float(fps), float(timeout_s), float(stale_s)
        self.open = opener or (lambda u, t: urllib.request.urlopen(u, timeout=t).read())  # noqa: S310 - configured robot URL
        self._jpg: bytes | None = None
        self._t_jpg = 0.0
        self._n, self._t_rate, self._rate = 0, time.monotonic(), 0.0
        self.error: str | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="head-camera", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        period = 1.0 / max(self.fps, 0.1)
        while not self._stop.is_set():
            t0 = time.monotonic()
            try:
                data = self.open(self.url + "/color.jpg", self.timeout_s)
                if data[:2] == b"\xff\xd8":
                    self._jpg, self._t_jpg, self.error = data, time.monotonic(), None
                    self._n += 1
            except Exception as e:  # noqa: BLE001 - robot unplugged / stream down: keep trying, report it
                self.error = f"{type(e).__name__}: {e}"[:200]
            if time.monotonic() - self._t_rate >= 2.0:
                self._rate, self._n, self._t_rate = self._n / (time.monotonic() - self._t_rate), 0, time.monotonic()
            self._stop.wait(max(0.0, period - (time.monotonic() - t0)))

    def latest_jpeg(self) -> bytes | None:
        """Newest JPEG, None when there is none or it is older than ``stale_s``.

        Example: see the class docstring.
        """
        if self._jpg is None or time.monotonic() - self._t_jpg > self.stale_s:
            return None
        return self._jpg

    def latest_rgbd(self) -> dict[str, Any] | None:
        """Newest aligned RGB-D frame from ``<url>/rgbd.npz``: ``{rgb, depth_m, K}`` (None on failure).

        Example: see the class docstring.
        """
        try:
            with np.load(io.BytesIO(self.open(self.url + "/rgbd.npz", max(self.timeout_s, 10.0)))) as z:
                return {k: np.asarray(z[k]) for k in z.files}
        except Exception as e:  # noqa: BLE001
            self.error = f"rgbd: {type(e).__name__}: {e}"[:200]
            return None

    def describe(self) -> dict[str, Any]:
        """Source, measured rate, last error.

        Example: see the class docstring.
        """
        return {"source": "robot cam_stream", "fps": self.fps, "measured_fps": round(self._rate, 1), "error": self.error,
                "dry_run": False}  # fmt: skip

    def close(self) -> None:
        """Stop the poll thread.

        Example: see the class docstring.
        """
        self._stop.set()


def _read_exact(sock: Any, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("rs_stream closed the connection")
        buf += chunk
    return bytes(buf)


def read_rs_header(sock: Any) -> dict[str, Any]:
    """The JSON header ``rs_stream_server.py`` sends once per connection: a 4-byte length (big-endian; little-endian is
    accepted too) and the JSON (``width``, ``height``, ``fx``, ``fy``, ``cx``, ``cy``, ``dist``, ``depth_scale``).

    Example:
        >>> import json, struct
        >>> class S:
        ...     def __init__(self, b): self.b = b
        ...     def recv(self, n): out, self.b = self.b[:n], self.b[n:]; return out
        >>> h = json.dumps({"fx": 600.0, "depth_scale": 0.001}).encode()
        >>> read_rs_header(S(struct.pack(">I", len(h)) + h))["fx"]
        600.0
    """
    import json
    import struct

    raw = _read_exact(sock, 4)
    n = struct.unpack(">I", raw)[0]
    if n > 1_000_000:
        n = struct.unpack("<I", raw)[0]
    return json.loads(_read_exact(sock, n).decode())


def read_rs_frame(sock: Any) -> tuple[bytes, bytes]:
    """One frame: ``struct >II`` (jpeg length, depth-PNG length), then the colour JPEG and the aligned 16-bit depth PNG.

    Example:
        >>> import struct
        >>> class S:
        ...     def __init__(self, b): self.b = b
        ...     def recv(self, n): out, self.b = self.b[:n], self.b[n:]; return out
        >>> read_rs_frame(S(struct.pack(">II", 2, 3) + b"JJPPP"))
        (b'JJ', b'PPP')
    """
    import struct

    nj, nd = struct.unpack(">II", _read_exact(sock, 8))
    return _read_exact(sock, nj), _read_exact(sock, nd)


def decode_rs_frame(jpg: bytes, depth_png: bytes, header: dict[str, Any], received: float | None = None) -> dict[str, Any]:
    """``{rgb, depth_m, K, width, height, stamp, received}`` of one rs_stream frame (depth = PNG value x
    ``depth_scale``). ``received``: wall-clock time the frame arrived (default now); ``stamp`` is that time, so a kept
    frame never looks newer than it is.

    Example:
        >>> from PIL import Image
        >>> b = io.BytesIO(); Image.fromarray(np.full((4, 6), 500, np.uint16)).save(b, format="PNG")
        >>> f = decode_rs_frame(encode_jpeg(np.zeros((4, 6, 3), np.uint8)), b.getvalue(),
        ...                     {"fx": 600, "fy": 600, "cx": 3, "cy": 2, "depth_scale": 0.001})
        >>> f["rgb"].shape, float(f["depth_m"][0, 0]), f["K"][0, 0]
        ((4, 6, 3), 0.5, 600.0)
    """
    from PIL import Image

    rgb = np.asarray(Image.open(io.BytesIO(jpg)).convert("RGB"), np.uint8)
    d = np.asarray(Image.open(io.BytesIO(depth_png)), dtype=np.float64) * float(header.get("depth_scale", 0.001))
    K = np.array([[float(header["fx"]), 0.0, float(header["cx"])], [0.0, float(header["fy"]), float(header["cy"])], [0.0, 0.0, 1.0]])
    t = time.time() if received is None else float(received)
    return {"rgb": rgb, "depth_m": d.astype(np.float32), "K": K, "width": rgb.shape[1], "height": rgb.shape[0],
            "stamp": time.strftime("%Y%m%d_%H%M%S", time.localtime(t)), "received": t}  # fmt: skip


def no_signal_jpeg(lines: list[str], width: int = 640, height: int = 480) -> bytes:
    """A dark JPEG with ``lines`` of text: what the live panel shows while the head camera has no fresh frame (so a
    frozen picture is never mistaken for live video).

    Example:
        >>> j = no_signal_jpeg(["NO LIVE FRAME", "last frame 12.0 s ago"]); j[:2] == b"\\xff\\xd8"
        True
    """
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (width, height), (30, 30, 30))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default(size=26)
    except TypeError:  # Pillow < 10.1: fixed-size default font
        font = ImageFont.load_default()
    y = height // 2 - 20 * len(lines)
    for i, line in enumerate(lines):
        draw.text((24, y + 40 * i), line[:60], fill=(255, 90, 90) if i == 0 else (230, 230, 230), font=font)
    b = io.BytesIO()
    img.save(b, format="JPEG", quality=80)
    return b.getvalue()


def grab_rs_rgbd(host: str, port: int, timeout_s: float = 10.0, skip: int = 2) -> dict[str, Any]:
    """One aligned RGB-D frame from ``rs_stream_server.py`` (its own short connection; the server serves many
    clients, so the live panel keeps running). ``skip`` frames are dropped first (the server may send a buffered one).

    Example (needs the robot)::

        f = grab_rs_rgbd(hosts["AH_ROBOT_RS_HOST"], int(hosts["AH_ROBOT_RS_PORT"]))
        f["rgb"].shape, f["depth_m"].dtype          # ((480, 640, 3), dtype('float32'))
    """
    import socket

    with socket.create_connection((host, int(port)), timeout=timeout_s) as s:
        hdr = read_rs_header(s)
        for _ in range(max(0, skip)):
            read_rs_frame(s)
        return decode_rs_frame(*read_rs_frame(s), hdr) | {"header": hdr}


class RsStreamHeadCamera:
    """Robot head camera through ``rs_stream_server.py`` on PC2 (TCP; colour JPEG + aligned depth PNG per frame).

    A background thread keeps the newest frame (reconnecting on errors); :meth:`latest_jpeg` serves the panel at no
    cost (the JPEG is passed through), :meth:`latest_rgbd` decodes the newest frame for perception.

    Example (nothing listens on the port: no frame, the error is reported)::

        cam = RsStreamHeadCamera("127.0.0.1", 9); time.sleep(0.5)
        cam.latest_jpeg(), cam.describe()["error"][:22]      # (None, 'ConnectionRefusedError')
    """

    def __init__(self, host: str, port: int, stale_s: float = 5.0, timeout_s: float = 3.0, retry_s: float = 1.0) -> None:
        self.host, self.port, self.stale_s, self.timeout_s, self.retry_s = host, int(port), float(stale_s), float(timeout_s), retry_s
        self.header: dict[str, Any] | None = None
        self._frame: tuple[bytes, bytes] | None = None
        self._t = 0.0  # monotonic arrival time of _frame (staleness)
        self._wall = 0.0  # wall-clock arrival time of _frame (stamps)
        self._n, self._t_rate, self._rate = 0, time.monotonic(), 0.0
        self.error: str | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="rs-stream", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        import socket

        while not self._stop.is_set():
            try:
                with socket.create_connection((self.host, self.port), timeout=self.timeout_s) as s:
                    self.header = read_rs_header(s)
                    while not self._stop.is_set():
                        fr = read_rs_frame(s)
                        self._frame, self._t, self._wall, self.error = fr, time.monotonic(), time.time(), None
                        self._n += 1
                        if time.monotonic() - self._t_rate >= 2.0:
                            self._rate, self._n, self._t_rate = self._n / (time.monotonic() - self._t_rate), 0, time.monotonic()
            except Exception as e:  # noqa: BLE001 - PC2 down / server restarting: retry, report
                self.error = f"{type(e).__name__}: {e}"[:200]
                self._stop.wait(self.retry_s)

    def latest_jpeg(self) -> bytes | None:
        """Newest colour JPEG (None when none, or older than ``stale_s``).

        Example: see the class docstring.
        """
        if self._frame is None or time.monotonic() - self._t > self.stale_s:
            return None
        return self._frame[0]

    def age_s(self) -> float | None:
        """Seconds since the newest frame arrived (None before the first one).

        Example: see the class docstring.
        """
        return None if self._frame is None else round(time.monotonic() - self._t, 2)

    def latest_rgbd(self) -> dict[str, Any] | None:
        """Newest frame decoded: ``{rgb, depth_m, K, ..., stamp, received}``; None when there is none or it is older
        than ``stale_s`` (perception must never answer from an old frame; :meth:`describe` says why).

        Example: see the class docstring.
        """
        fr, hdr, t, wall = self._frame, self.header, self._t, self._wall
        if fr is None or hdr is None or time.monotonic() - t > self.stale_s:
            return None
        return decode_rs_frame(fr[0], fr[1], hdr, received=wall)

    def describe(self) -> dict[str, Any]:
        """Source, measured rate, last error.

        Example: see the class docstring.
        """
        age = self.age_s()
        stale = age is None or age > self.stale_s
        return {"source": f"robot rs_stream ({self.host}:{self.port})", "measured_fps": 0.0 if stale else round(self._rate, 1),
                "error": self.error, "dry_run": False, "age_s": age, "stale": stale}  # fmt: skip

    def close(self) -> None:
        """Stop the reader thread.

        Example: see the class docstring.
        """
        self._stop.set()


class SwitchableHeadCamera:
    """The panel's camera across the header's Dry run / Real robot switch: the dry-run frames, or the robot camera
    (made on the first switch to real by ``real_factory``; a factory error is shown as the camera's error).

    Example:
        >>> cam = SwitchableHeadCamera(lambda: ReplayHeadCamera(load_frames(None)), lambda: (_ for _ in ()).throw(ValueError("no host")), True)
        >>> cam.describe()["dry_run"], cam.latest_jpeg()[:2]
        (True, b'\\xff\\xd8')
        >>> cam.set_dry_run(False); cam.latest_jpeg(), cam.describe()["error"]
        (None, 'no host')
    """

    def __init__(self, dry_factory: Any, real_factory: Any, dry_run: bool) -> None:
        self._dry_f, self._real_f = dry_factory, real_factory
        self._dry: Any = None
        self._real: Any = None
        self.error: str | None = None
        self.dry_run = True
        self.set_dry_run(dry_run)

    def set_dry_run(self, dry_run: bool) -> None:
        """Switch source (the robot camera is kept once made: switching back is instant)."""
        self.dry_run = bool(dry_run)
        try:
            if self.dry_run and self._dry is None:
                self._dry = self._dry_f()
            if not self.dry_run and self._real is None:
                self._real = self._real_f()
            self.error = None
        except Exception as e:  # noqa: BLE001 - shown on the panel
            self.error = str(e)[:300]

    @property
    def cur(self) -> Any:
        """The active camera (None when it could not be made)."""
        return self._dry if self.dry_run else self._real

    def latest_jpeg(self) -> bytes | None:
        """See :class:`RsStreamHeadCamera`."""
        return None if self.cur is None else self.cur.latest_jpeg()

    def latest_rgbd(self) -> dict[str, Any] | None:
        """See :class:`RsStreamHeadCamera`."""
        return None if self.cur is None else self.cur.latest_rgbd()

    def describe(self) -> dict[str, Any]:
        """The active camera's description (or the error that kept it from starting)."""
        if self.cur is None:
            return {"source": "none", "error": self.error, "dry_run": self.dry_run}
        return self.cur.describe() | {"dry_run": self.dry_run}

    def close(self) -> None:
        """Close both."""
        for c in (self._dry, self._real):
            if c is not None:
                c.close()


def head_camera(dry_run: bool, url: str | None = None, frames_dir: str | Path | None = None, fps: float = 5.0,
                quality: int = 80, rs: tuple[str, int] | None = None) -> Any:  # fmt: skip
    """The UI's head camera: :class:`ReplayHeadCamera` for a dry run; else :class:`RsStreamHeadCamera` when ``rs`` =
    ``(host, port)`` (``AH_ROBOT_RS_HOST`` / ``AH_ROBOT_RS_PORT``: ``rs_stream_server.py`` on PC2), else
    :class:`StreamHeadCamera` at ``url`` (``AH_ROBOT_CAM_URL``: ``cam_stream.py``). Raises ``ValueError`` with neither.

    Example:
        >>> head_camera(True).describe()["dry_run"]
        True
        >>> try:
        ...     head_camera(False, None)
        ... except ValueError as e:
        ...     print(str(e)[:22])
        no head-camera source:
    """
    if dry_run:
        return ReplayHeadCamera(load_frames(frames_dir), fps, quality)
    if rs and rs[0]:
        return RsStreamHeadCamera(rs[0], int(rs[1]))
    if not url:
        raise ValueError("no head-camera source: set AH_ROBOT_RS_HOST + AH_ROBOT_RS_PORT (rs_stream_server.py on PC2) "
                         "or AH_ROBOT_CAM_URL (cam_stream.py) in configs/real/hosts.env")
    return StreamHeadCamera(url, fps)
