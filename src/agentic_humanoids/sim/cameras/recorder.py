"""Write world-camera frames to JPEG while SONIC tracks (ticket M0c), and assemble them into an mp4.

:class:`WorldCameraRecorder` is a ``SonicTracker`` step callback: every ``every_n`` control steps it reads the RGB
buffer of ``scene["ui_world_camera"]`` and writes ``<out>/frames/f<step>.jpg`` plus one line of ``index.jsonl``
(step, sim time, read and write milliseconds). Isaac Lab renders every control step once an RTX sensor exists, whatever
``every_n`` is; :class:`RenderGate` (optional, "gated" mode) turns the env's per-step ``sim.render()`` into a no-op so
that Kit renders only when the recorder asks for a frame. Pure parts (:func:`frame_name`, :func:`summarize_index`,
:func:`assemble_mp4`) run in any env with numpy + Pillow.

Example (sonic env, GPU)::

    rec = WorldCameraRecorder(tr.isaac_scene[CAMERA_KEY], "runs/ui/m0c/n5", every_n=5)
    tr.add_step_callback(rec)            # tracker calls rec(tr, row) after each control step
    tr.execute(motion)                   # -> runs/ui/m0c/n5/frames/f000005.jpg, f000010.jpg, ...
    rec.summary()["frames"]              # 295 for a 1475-step clip
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from agentic_humanoids.sim.cameras.world_camera import capture_due

__all__ = ["frame_name", "summarize_index", "assemble_mp4", "RenderGate", "WorldCameraRecorder"]


def frame_name(step: int) -> str:
    """JPEG file name of the frame captured after control step ``step``.

    Example:
        >>> frame_name(35)
        'f000035.jpg'
    """
    return f"f{int(step):06d}.jpg"


def summarize_index(rows: list[dict]) -> dict:
    """Frame count and mean/max read and write times (ms) of ``index.jsonl`` rows.

    Example:
        >>> summarize_index([{"read_ms": 2.0, "write_ms": 4.0}, {"read_ms": 4.0, "write_ms": 6.0}])
        {'frames': 2, 'read_ms_mean': 3.0, 'read_ms_max': 4.0, 'write_ms_mean': 5.0, 'write_ms_max': 6.0}
        >>> summarize_index([])["frames"]
        0
    """
    out: dict[str, Any] = {"frames": len(rows)}
    for k in ("read_ms", "write_ms"):
        v = np.array([r[k] for r in rows], dtype=np.float64)
        out[f"{k}_mean"] = round(float(v.mean()), 3) if v.size else None
        out[f"{k}_max"] = round(float(v.max()), 3) if v.size else None
    return out


def assemble_mp4(frames_dir: str | Path, out_path: str | Path, fps: float) -> str:
    """Encode the sorted ``f*.jpg`` of ``frames_dir`` into an mp4 (``render.video.write_video``; gif if no ffmpeg).

    Example:
        >>> import tempfile
        >>> from PIL import Image
        >>> d = Path(tempfile.mkdtemp())
        >>> for i in (5, 10):
        ...     Image.fromarray(np.full((48, 64, 3), 40 * i, np.uint8)).save(d / frame_name(i))
        >>> Path(assemble_mp4(d, d / "v.mp4", 10.0)).stat().st_size > 0
        True
    """
    from PIL import Image

    from agentic_humanoids.render.video import write_video

    files = sorted(Path(frames_dir).glob("f*.jpg"))
    if not files:
        raise FileNotFoundError(f"no f*.jpg frames in {frames_dir}")
    frames = np.stack([np.asarray(Image.open(f).convert("RGB")) for f in files])
    return write_video(frames, str(out_path), fps)


class RenderGate:
    """Make the env's ``sim.render()`` a no-op while enabled; :meth:`render_now` calls the real one.

    Args:
        sim: Isaac Lab ``SimulationContext`` (``tracker.mc._env.sim``), or any object with a ``render()`` method.

    Example:
        >>> class Sim:
        ...     n = 0
        ...     def render(self, *a, **k): self.n += 1
        >>> s = Sim(); g = RenderGate(s); g.enable(); s.render(); s.n
        0
        >>> g.render_now(2); s.n
        2
        >>> g.disable(); s.render(); s.n
        3
    """

    def __init__(self, sim: Any) -> None:
        self.sim = sim
        self._orig: Callable = sim.render
        self.enabled = False

    def enable(self) -> None:
        """Skip every ``sim.render()`` call until :meth:`disable`."""
        self.sim.render = lambda *a, **k: None
        self.enabled = True

    def disable(self) -> None:
        """Restore the real ``sim.render``."""
        self.sim.render = self._orig
        self.enabled = False

    def render_now(self, n: int = 1) -> None:
        """Call the real renderer ``n`` times (Kit app update + RTX)."""
        for _ in range(int(n)):
            self._orig()


class WorldCameraRecorder:
    """Tracker step callback that saves every ``every_n``-th RGB frame as JPEG.

    Args:
        camera: Isaac Lab ``Camera`` sensor (``tracker.isaac_scene[CAMERA_KEY]``) or any object with
            ``data.output["rgb"]`` of shape (1, H, W, 3|4).
        out_dir: run folder; frames go to ``<out_dir>/frames``, the per-frame log to ``<out_dir>/index.jsonl``.
        every_n: capture period in control steps (0 = never read the camera).
        jpeg_quality: Pillow JPEG quality.
        gate: optional :class:`RenderGate`; when enabled the recorder renders ``renders_per_capture`` times before
            reading.

    Example:
        >>> import tempfile, types
        >>> cam = types.SimpleNamespace(data=types.SimpleNamespace(output={"rgb": np.zeros((1, 4, 6, 3), np.uint8)}))
        >>> rec = WorldCameraRecorder(cam, tempfile.mkdtemp(), every_n=2)
        >>> for i in range(5):
        ...     rec(None, {"time_s": 0.02 * (i + 1)})
        >>> rec.summary()["frames"], sorted(p.name for p in rec.frames_dir.iterdir())
        (2, ['f000002.jpg', 'f000004.jpg'])
    """

    def __init__(self, camera: Any, out_dir: str | Path, every_n: int, jpeg_quality: int = 85,
                 gate: RenderGate | None = None, renders_per_capture: int = 1) -> None:
        self.camera = camera
        self.out = Path(out_dir)
        self.frames_dir = self.out / "frames"
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.every_n = int(every_n)
        self.quality = int(jpeg_quality)
        self.gate = gate
        self.renders_per_capture = int(renders_per_capture)
        self.active = True
        self.steps = 0
        self.rows: list[dict] = []
        self._index = open(self.out / "index.jsonl", "w")  # noqa: SIM115  (closed in close())

    def __call__(self, tracker: Any, row: dict) -> None:
        """Count one control step; capture when due (see :func:`capture_due`)."""
        if not self.active:
            return
        self.steps += 1
        if not capture_due(self.steps, self.every_n):
            return
        from PIL import Image

        t0 = time.perf_counter()
        if self.gate is not None and self.gate.enabled:
            self.gate.render_now(self.renders_per_capture)
        rgb = self.camera.data.output["rgb"][0]
        rgb = rgb.detach().cpu().numpy() if hasattr(rgb, "detach") else np.asarray(rgb)
        rgb = np.ascontiguousarray(rgb[..., :3]).astype(np.uint8)
        t1 = time.perf_counter()
        name = frame_name(self.steps)
        Image.fromarray(rgb).save(self.frames_dir / name, quality=self.quality)
        t2 = time.perf_counter()
        r = {"step": self.steps, "t_sim": float(row.get("time_s", np.nan)) if row else None, "file": name,
             "read_ms": round(1000 * (t1 - t0), 3), "write_ms": round(1000 * (t2 - t1), 3),
             "rgb_mean": round(float(rgb.mean()), 2)}
        self.rows.append(r)
        self._index.write(json.dumps(r) + "\n")

    def summary(self) -> dict:
        """:func:`summarize_index` of the frames written so far plus ``every_n`` and mean pixel value.

        Example:
            >>> import tempfile, types
            >>> cam = types.SimpleNamespace(data=types.SimpleNamespace(output={"rgb": np.ones((1, 2, 2, 4), np.uint8)}))
            >>> rec = WorldCameraRecorder(cam, tempfile.mkdtemp(), every_n=1); rec(None, {})
            >>> rec.summary()["rgb_mean"], rec.summary()["every_n"]
            (1.0, 1)
        """
        s = summarize_index(self.rows)
        s["every_n"] = self.every_n
        s["rgb_mean"] = round(float(np.mean([r["rgb_mean"] for r in self.rows])), 2) if self.rows else None
        return s

    def close(self) -> None:
        """Stop capturing and close ``index.jsonl``."""
        self.active = False
        self._index.close()
