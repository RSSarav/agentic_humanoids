"""Run videos of Isaac runs: multi-camera frame recorder with burned-in banner, H.264 encoding, composite, provenance.

:class:`RunVideoRecorder` is a ``SonicTracker`` step callback (or is called explicitly by a runtime after its own
per-step bookkeeping). Every ``every_n`` control steps it renders once (through the :class:`~.recorder.RenderGate` when
gated), reads every camera (``{name: sensor}``, ``sensor.data.output["rgb"]``), builds the banner on the sim thread
(sim time, ``labels`` such as skill / phase, and the lines of every overlay hook) and hands image + banner to writer
threads that burn the banner and write ``<out>/frames/<name>/f<step>.jpg``. :func:`finalize_run_video` then encodes
``<out>/<name>_camera.mp4`` per camera (libx264, CRF from ``video.record.crf``, yuv420p, faststart, streamed through
ffmpeg so long runs never sit in memory), ``<out>/composite.mp4`` (cameras side by side) and ``<out>/provenance.json``
(which source made the video and why). The playback rate is ``50 / every_n`` fps, i.e. sim real time. After a clean
encode the intermediate frames are deleted unless ``video.record.keep_frames`` is true.

Example:
    >>> import tempfile, types
    >>> cam = types.SimpleNamespace(data=types.SimpleNamespace(output={"rgb": np.zeros((1, 72, 128, 3), np.uint8)}))
    >>> out = Path(tempfile.mkdtemp())
    >>> rec = RunVideoRecorder({"world": cam, "closeup": cam}, out, every_n=2, record=RecordConfig(writer_threads=1))
    >>> rec.labels["phase"] = "pick"
    >>> rec.add_overlay_hook(lambda ctx: ["extra line"] if ctx["step"] == 2 else [])
    >>> for i in range(6):
    ...     rec(None, {"time_s": 0.02 * (i + 1)})
    >>> s = rec.close(); s["frames"], sorted(p.name for p in (out / "frames" / "world").iterdir())
    (3, ['f000002.jpg', 'f000004.jpg', 'f000006.jpg'])
    >>> v = finalize_run_video(out, rec, source="isaac_rtx", reason="ok")
    >>> sorted(Path(p).name for p in v["mp4"].values()), v["fps"]
    (['closeup_camera.mp4', 'composite.mp4', 'world_camera.mp4'], 25.0)
    >>> (out / "frames").exists()          # video.record.keep_frames: false -> frames deleted after a clean encode
    False
"""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import numpy as np

from agentic_humanoids.sim.cameras.overlay import BannerLine, OverlayHook, base_lines, burn_banner, normalize_lines
from agentic_humanoids.sim.cameras.settings import REPLAY_LABEL, RecordConfig
from agentic_humanoids.sim.cameras.world_camera import capture_due

__all__ = ["STEP_HZ", "SOURCE_TEXT", "frame_file", "RunVideoRecorder", "encode_frames", "encode_composite", "decode_mp4", "StreamWriter",
           "finalize_run_video", "video_fps"]

#: SONIC control rate (steps per second of sim time). Fixed by the pretrained policy (the runtimes' ``step_s`` = 0.02),
#: so it is a constant here, not a config value.
STEP_HZ = 50.0
#: bottom-right source tag per video source
SOURCE_TEXT = {"isaac_rtx": "Isaac Sim RTX camera - physics simulation",
               "mujoco_egl": "MuJoCo replay of recorded state - " + REPLAY_LABEL}


def video_fps(every_n: int) -> float:
    """Playback fps that shows sim time in real time for a capture every ``every_n`` control steps (50 Hz).

    Example:
        >>> video_fps(2), video_fps(5)
        (25.0, 10.0)
    """
    return STEP_HZ / max(1, int(every_n))


def frame_file(step: int, fmt: str = "jpg") -> str:
    """Frame file name of control step ``step``.

    Example:
        >>> frame_file(4), frame_file(4, "png")
        ('f000004.jpg', 'f000004.png')
    """
    return f"f{int(step):06d}.{fmt}"


def _to_uint8_rgb(x: Any) -> np.ndarray:
    a = x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)
    return np.ascontiguousarray(a[..., :3]).astype(np.uint8)


class RunVideoRecorder:
    """Capture every ``every_n`` control steps from several cameras, with a burned-in banner (see module docstring).

    Args:
        cameras: ``{name: sensor}``; each ``sensor.data.output["rgb"]`` is (1, H, W, 3|4) (torch or numpy).
        out_dir: video folder (``<run>/video``); frames go to ``<out_dir>/frames/<name>/``.
        every_n: capture period in control steps.
        record: ``video.record`` (format, overlay, writer threads).
        jpeg_quality: JPEG quality (4:4:4, no chroma subsampling).
        gate: optional ``RenderGate``; when enabled the recorder renders ``renders_per_capture`` times per capture.
        source: video source written in the bottom-right tag (``isaac_rtx`` | ``mujoco_egl``).
        alert: optional red banner line on every frame (the replica's ``KINEMATIC REPLAY - no physics``).

    Attributes:
        labels: ``{key: value}`` shown after the sim time (e.g. ``skill``, ``phase``); the owner updates it.

    Example:
        >>> import tempfile, types
        >>> cam = types.SimpleNamespace(data=types.SimpleNamespace(output={"rgb": np.zeros((1, 8, 8, 4), np.uint8)}))
        >>> rec = RunVideoRecorder({"world": cam}, tempfile.mkdtemp(), every_n=1, record=RecordConfig(overlay=False))
        >>> rec.capture(0.02); rec.close()["frames"]
        1
    """

    def __init__(self, cameras: Mapping[str, Any], out_dir: str | Path, every_n: int, record: RecordConfig | None = None,
                 jpeg_quality: int = 95, gate: Any = None, renders_per_capture: int = 1, source: str = "isaac_rtx",
                 alert: str | None = None) -> None:
        self.cameras = dict(cameras)
        self.record = record or RecordConfig()
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.dirs = {n: self.out / "frames" / n for n in self.cameras}
        for d in self.dirs.values():
            d.mkdir(parents=True, exist_ok=True)
        self.every_n = int(every_n)
        self.quality = int(jpeg_quality)
        self.gate = gate
        self.renders_per_capture = int(renders_per_capture)
        self.source = source
        self.alert = alert
        self.labels: dict[str, Any] = {}
        self.hooks: list[OverlayHook] = []
        self.pre_capture: list[Callable[[], None]] = []  # called before every capture (e.g. move a follow camera)
        self.active = True
        self.steps = 0
        self.rows: list[dict] = []
        self.errors: list[str] = []
        self._pool = ThreadPoolExecutor(max_workers=self.record.writer_threads)
        self._slots = threading.BoundedSemaphore(self.record.max_pending)
        self._index = open(self.out / "index.jsonl", "w")  # noqa: SIM115  (closed in close())

    def add_overlay_hook(self, fn: OverlayHook) -> None:
        """Register ``fn(ctx) -> list[str | BannerLine]`` (``ctx = {step, t_sim, camera}``), called per capture.

        Example:
            >>> import tempfile
            >>> r = RunVideoRecorder({}, tempfile.mkdtemp(), 1); r.add_overlay_hook(lambda ctx: ["lift 1.20 m"])
            >>> [ln.text for ln in r.banner(0.5, "world")]
            ['t = 0.50 s', 'lift 1.20 m']
        """
        self.hooks.append(fn)

    def banner(self, t_sim: float | None, camera: str) -> list[BannerLine]:
        """Banner of the current step: alert, sim time + labels, then every hook's lines (a failing hook is skipped).

        Example:
            >>> import tempfile
            >>> r = RunVideoRecorder({}, tempfile.mkdtemp(), 1, alert="REPLAY"); r.labels["phase"] = "hold"
            >>> r.add_overlay_hook(lambda ctx: [f"cam {ctx['camera']}"])
            >>> [ln.text for ln in r.banner(1.0, "world")]
            ['REPLAY', 't = 1.00 s   phase: hold', 'cam world']
        """
        lines = base_lines(t_sim, self.labels, None, self.alert)
        ctx = {"step": self.steps, "t_sim": t_sim, "camera": camera}
        for h in self.hooks:
            try:
                lines += normalize_lines(h(ctx))
            except Exception as e:  # noqa: BLE001  (an overlay must never stop the run)
                if len(self.errors) < 20:
                    self.errors.append(f"overlay hook {h!r}: {e!r}")
        return lines

    def __call__(self, tracker: Any, row: Mapping[str, Any] | None) -> None:
        """Step callback: count one control step and capture when due (:func:`capture_due`)."""
        if not self.active:
            return
        self.steps += 1
        if capture_due(self.steps, self.every_n):
            t = (row or {}).get("time_s")
            self.capture(None if t is None else float(t))

    def capture(self, t_sim: float | None) -> None:
        """Render (gated), read every camera and queue the frames for the writers.

        Example:
            >>> import tempfile, types
            >>> cam = types.SimpleNamespace(data=types.SimpleNamespace(output={"rgb": np.zeros((1, 18, 32, 3), np.uint8)}))
            >>> out = Path(tempfile.mkdtemp()); r = RunVideoRecorder({"world": cam}, out, 1)
            >>> r.capture(0.02); r.close()["frames"], len(list((out / "frames" / "world").iterdir()))
            (1, 1)
        """
        t0 = time.perf_counter()
        for fn in self.pre_capture:
            try:
                fn()
            except Exception as e:  # noqa: BLE001  (a camera move must never stop the run)
                if len(self.errors) < 20:
                    self.errors.append(f"pre_capture {fn!r}: {e!r}")
        if self.gate is not None and getattr(self.gate, "enabled", False):
            self.gate.render_now(self.renders_per_capture)
        t1 = time.perf_counter()
        imgs = {n: _to_uint8_rgb(c.data.output["rgb"][0]) for n, c in self.cameras.items()}
        t2 = time.perf_counter()
        name = frame_file(self.steps, self.record.frame_format)
        for n, img in imgs.items():
            lines = self.banner(t_sim, n) if self.record.overlay else []
            self._slots.acquire()
            fut = self._pool.submit(self._write, img, lines, self.dirs[n] / name)
            fut.add_done_callback(lambda _f: self._slots.release())
        r = {"step": self.steps, "t_sim": t_sim, "file": name, "render_ms": round(1000 * (t1 - t0), 3),
             "read_ms": round(1000 * (t2 - t1), 3), "queue_ms": round(1000 * (time.perf_counter() - t2), 3),
             "labels": {k: v for k, v in self.labels.items() if v is not None}}
        self.rows.append(r)
        self._index.write(json.dumps(r, default=str) + "\n")

    def _write(self, img: np.ndarray, lines: list, path: Path) -> None:
        from PIL import Image

        try:
            if self.record.overlay:
                img = burn_banner(img, lines, self.record.font_px, SOURCE_TEXT.get(self.source, self.source), self.record)
            if path.suffix == ".png":
                Image.fromarray(img).save(path, compress_level=1)
            else:
                Image.fromarray(img).save(path, quality=self.quality, subsampling=0)
        except Exception as e:  # noqa: BLE001
            if len(self.errors) < 20:
                self.errors.append(f"write {path.name}: {e!r}")

    def summary(self) -> dict:
        """Frames captured and mean render / read / queue times (ms) on the sim thread.

        Example:
            >>> import tempfile
            >>> RunVideoRecorder({}, tempfile.mkdtemp(), 2).summary()["frames"]
            0
        """
        out: dict[str, Any] = {"frames": len(self.rows), "every_n": self.every_n, "cameras": sorted(self.cameras),
                               "errors": list(self.errors)}
        for k in ("render_ms", "read_ms", "queue_ms"):
            v = [r[k] for r in self.rows]
            out[f"{k}_mean"] = round(float(np.mean(v)), 3) if v else None
        return out

    def close(self) -> dict:
        """Stop capturing, wait for the writers, close ``index.jsonl``; returns :meth:`summary`.

        Example:
            >>> import tempfile
            >>> r = RunVideoRecorder({}, tempfile.mkdtemp(), 2); r.close()["frames"], r.active
            (0, False)
        """
        self.active = False
        self._pool.shutdown(wait=True)
        if not self._index.closed:
            self._index.close()
        return self.summary()


# ----------------------------------------------------------------------------------------------------------- encode
def _ffmpeg() -> str:
    from agentic_humanoids.render.video import _ffmpeg_exe

    exe = _ffmpeg_exe()
    if not exe:
        raise RuntimeError("no ffmpeg (install imageio-ffmpeg in the env)")
    return exe


def _x264_args(record: RecordConfig) -> list[str]:
    return ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-preset", record.x264_preset, "-crf",
            str(record.crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart"]


def encode_frames(files: Iterable[str | Path], out_path: str | Path, fps: float, record: RecordConfig | None = None) -> str:
    """Stream image files (jpg/png, one size) through ffmpeg into an H.264 mp4 (libx264, yuv420p, faststart).

    Example:
        >>> import tempfile
        >>> from PIL import Image
        >>> d = Path(tempfile.mkdtemp())
        >>> for i in (1, 2, 3):
        ...     Image.fromarray(np.full((36, 64, 3), 60 * i, np.uint8)).save(d / frame_file(i))
        >>> Path(encode_frames(sorted(d.glob("*.jpg")), d / "v.mp4", 25.0)).stat().st_size > 0
        True
    """
    record = record or RecordConfig()
    files = [Path(f) for f in files]
    if not files:
        raise FileNotFoundError(f"no frames for {out_path}")
    codec = "png" if files[0].suffix == ".png" else "mjpeg"
    cmd = [_ffmpeg(), "-y", "-loglevel", "error", "-f", "image2pipe", "-c:v", codec, "-framerate", f"{fps:g}", "-i", "-",
           *_x264_args(record), str(out_path)]
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert p.stdin is not None
    for f in files:
        p.stdin.write(f.read_bytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError(f"ffmpeg failed ({p.returncode}) writing {out_path}")
    return str(out_path)


def encode_composite(columns: list[list[Path]], out_path: str | Path, fps: float, record: RecordConfig | None = None) -> str:
    """Side-by-side mp4 of several frame sequences (same frame count; panels scaled to the first panel's height, or to
    ``record.composite_height`` when set). Streams raw frames through ffmpeg.

    Example:
        >>> import tempfile
        >>> from PIL import Image
        >>> d = Path(tempfile.mkdtemp()); cols = [[], []]
        >>> for i in (1, 2):
        ...     for k, (w, h) in enumerate([(64, 36), (32, 18)]):
        ...         f = d / f"c{k}_{i}.jpg"; Image.fromarray(np.full((h, w, 3), 90, np.uint8)).save(f); cols[k].append(f)
        >>> Path(encode_composite(cols, d / "c.mp4", 25.0)).stat().st_size > 0
        True
    """
    from PIL import Image

    record = record or RecordConfig()
    n = min(len(c) for c in columns)
    if n == 0:
        raise FileNotFoundError(f"no frames for {out_path}")
    first = [Image.open(c[0]) for c in columns]
    h = record.composite_height or first[0].height
    h += h % 2
    widths = [int(round(im.width * h / im.height)) for im in first]
    W = sum(widths)
    cmd = [_ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{h}", "-framerate",
           f"{fps:g}", "-i", "-", *_x264_args(record), str(out_path)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert p.stdin is not None
    for i in range(n):
        panels = []
        for c, w in zip(columns, widths):
            im = Image.open(c[i]).convert("RGB")
            panels.append(np.asarray(im if im.size == (w, h) else im.resize((w, h), Image.LANCZOS)))
        p.stdin.write(np.concatenate(panels, axis=1).tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError(f"ffmpeg failed ({p.returncode}) writing {out_path}")
    return str(out_path)


class StreamWriter:
    """Streaming H.264 writer: ``write(frames)`` (N, H, W, 3) uint8 batches of one size, ``close()`` -> path.
    Long demos never hold all frames in memory.

    Example:
        >>> import tempfile
        >>> w = StreamWriter(Path(tempfile.mkdtemp()) / "s.mp4", 25.0)
        >>> w.write(np.zeros((3, 18, 32, 3), np.uint8)); w.write(np.ones((2, 18, 32, 3), np.uint8))
        >>> Path(w.close()).stat().st_size > 0, w.frames
        (True, 5)
    """

    def __init__(self, out_path: str | Path, fps: float, record: RecordConfig | None = None) -> None:
        self.out, self.fps, self.record = Path(out_path), float(fps), record or RecordConfig()
        self.out.parent.mkdir(parents=True, exist_ok=True)
        self.proc: subprocess.Popen | None = None
        self.size: tuple[int, int] | None = None
        self.frames = 0

    def write(self, frames: np.ndarray) -> None:
        """Append frames (all of the first batch's size)."""
        frames = np.ascontiguousarray(np.asarray(frames, dtype=np.uint8))
        h, w = frames.shape[1:3]
        if self.proc is None:
            self.size = (w, h)
            cmd = [_ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                   "-framerate", f"{self.fps:g}", "-i", "-", *_x264_args(self.record), str(self.out)]
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        if (w, h) != self.size:
            raise ValueError(f"frame size {(w, h)} != {self.size}")
        assert self.proc.stdin is not None
        self.proc.stdin.write(frames.tobytes())
        self.frames += len(frames)

    def close(self) -> str:
        """Finish the file; returns its path."""
        if self.proc is None:
            raise ValueError("no frames written")
        assert self.proc.stdin is not None
        self.proc.stdin.close()
        if self.proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed ({self.proc.returncode}) writing {self.out}")
        return str(self.out)


def decode_mp4(path: str | Path, size: tuple[int, int] | None = None, fps: float | None = None) -> np.ndarray:
    """Decode an mp4 into (N, H, W, 3) uint8 frames, optionally scaled to ``size`` = (W, H) and resampled to ``fps``
    (used by demo builders that splice run videos between title cards).

    Example:
        >>> import tempfile
        >>> from PIL import Image
        >>> d = Path(tempfile.mkdtemp())
        >>> for i in range(1, 5):
        ...     Image.fromarray(np.full((36, 64, 3), 50 * i, np.uint8)).save(d / frame_file(i))
        >>> v = encode_frames(sorted(d.glob("*.jpg")), d / "v.mp4", 25.0)
        >>> decode_mp4(v, (32, 18)).shape
        (4, 18, 32, 3)
    """
    vf = []
    if fps:
        vf.append(f"fps={fps:g}")
    if size:
        vf.append(f"scale={int(size[0])}:{int(size[1])}:flags=lanczos")
    cmd = [_ffmpeg(), "-loglevel", "error", "-i", str(path), *(["-vf", ",".join(vf)] if vf else []), "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-"]
    if size:
        w, h = int(size[0]), int(size[1])
    else:
        import imageio_ffmpeg

        meta = next(imageio_ffmpeg.read_frames(str(path)))
        w, h = meta["size"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def finalize_run_video(out_dir: str | Path, rec: RunVideoRecorder | None = None, *, source: str, reason: str,
                       cameras: Mapping[str, Any] | None = None, every_n: int | None = None,
                       record: RecordConfig | None = None, extra: Mapping[str, Any] | None = None) -> dict:
    """Encode ``<out>/<name>_camera.mp4`` per camera and ``<out>/composite.mp4``; write ``<out>/provenance.json``.

    Args:
        out_dir: the recorder's folder. rec: closed recorder (gives cameras / every_n / record / summary), or None for
            frames written by another producer (the replica: pass ``cameras`` names, ``every_n`` and ``record``).
        source: ``isaac_rtx`` | ``mujoco_egl``. reason: why this source (``settings.resolve_source``).
        cameras: ``{name: WorldCameraConfig | dict}`` written to the provenance (configs, not sensors).
        extra: more provenance fields (e.g. RTX settings applied, run id).

    Returns ``{"mp4": {name: path}, "fps", "frames", "source", "provenance"}``; encoder errors land in ``errors``.

    Example: see the module docstring.
    """
    out = Path(out_dir)
    record = record or (rec.record if rec is not None else RecordConfig())
    every_n = int(every_n or (rec.every_n if rec is not None else 1))
    names = list(cameras) if cameras else (list(rec.cameras) if rec is not None else [])
    fps = video_fps(every_n)
    ext = record.frame_format
    files = {n: sorted((out / "frames" / n).glob(f"f*.{ext}")) for n in names}
    mp4: dict[str, str] = {}
    errors: list[str] = []
    t0 = time.perf_counter()
    for n in names:
        try:
            mp4[n] = encode_frames(files[n], out / f"{n}_camera.mp4", fps, record)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{n}: {e!r}")
    if record.composite and len(names) > 1:
        try:
            mp4["composite"] = encode_composite([files[n] for n in names], out / "composite.mp4", fps, record)
        except Exception as e:  # noqa: BLE001
            errors.append(f"composite: {e!r}")
    cams = {}
    for n in names:
        c = (cameras or {}).get(n)
        cams[n] = c.model_dump() if hasattr(c, "model_dump") else c
    prov = {"source": source, "reason": reason, "physics": source == "isaac_rtx",
            "label": None if source == "isaac_rtx" else REPLAY_LABEL, "fps": fps, "every_n_steps": every_n,
            "frames": {n: len(f) for n, f in files.items()}, "cameras": cams,
            "encoder": {"codec": "libx264", "crf": record.crf, "preset": record.x264_preset, "pix_fmt": "yuv420p",
                        "faststart": True, "frame_format": ext},
            "recorder": rec.summary() if rec is not None else None, "encode_s": round(time.perf_counter() - t0, 2),
            "mp4": {k: Path(v).name for k, v in mp4.items()}, "errors": errors, **dict(extra or {})}
    complete = not errors and all(n in mp4 for n in names) and all(files[n] for n in names)
    prov["frames_deleted"] = False
    if not record.keep_frames and complete and (out / "frames").is_dir():
        shutil.rmtree(out / "frames", ignore_errors=True)  # video.record.keep_frames: false (mp4s are the record)
        prov["frames_deleted"] = True
    (out / "provenance.json").write_text(json.dumps(prov, indent=1, default=str))
    return {"mp4": mp4, "fps": fps, "frames": prov["frames"], "source": source, "errors": errors,
            "provenance": str(out / "provenance.json")}
