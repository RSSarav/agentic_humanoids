"""Media side of the run viewer: PNG / plot / MuJoCo-video encoding as ``data:`` URIs for one self-contained page.

Plots need matplotlib, videos need mujoco + imageio-ffmpeg + EGL (``MUJOCO_GL=egl``, an NVIDIA GPU). When one is
missing the function returns ``None`` and the page says what was skipped; nothing here raises for a missing package.

Example:
    >>> import numpy as np
    >>> png_uri(np.zeros((4, 6, 3), np.uint8))[:22]
    'data:image/png;base64,'
"""

from __future__ import annotations

import base64
import io
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["png_uri", "file_uri", "plot_motion", "plot_tracking", "video_motion", "video_compare"]

_ARM = {"right": slice(22, 29), "left": slice(15, 22)}
_ARM_NAMES = ["shoulder pitch", "shoulder roll", "shoulder yaw", "elbow", "wrist roll", "wrist pitch", "wrist yaw"]


def png_uri(img: np.ndarray) -> str:
    """uint8 image (H, W, 3) -> ``data:image/png;base64,...``.

    Example: see the module doc.
    """
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.asarray(img, np.uint8)).save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def file_uri(path: str | Path) -> str:
    """A PNG / MP4 / GIF file -> ``data:`` URI (MIME type from the suffix).

    Example:
        >>> import tempfile, os
        >>> p = os.path.join(tempfile.mkdtemp(), "a.mp4"); open(p, "wb").write(b"abc")
        3
        >>> file_uri(p)
        'data:video/mp4;base64,YWJj'
    """
    p = Path(path)
    mime = {".png": "image/png", ".mp4": "video/mp4", ".gif": "image/gif"}.get(p.suffix.lower(), "application/octet-stream")
    return f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode()


def _fig_uri(fig: Any) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _plt() -> Any:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        return plt
    except ImportError:
        return None


def plot_motion(ref: dict[str, Any], export: dict[str, Any], hand_target: list[float] | None, arm: str = "right") -> str | None:
    """Reference arm joints and hand position over time (press time and arm-motion window marked); PNG URI or None.

    Example:
        >>> ref = {"q": np.zeros((100, 29)), "root_pos": np.tile([0, 0, 0.76], (100, 1)),
        ...        "root_quat": np.tile([1.0, 0, 0, 0], (100, 1)), "fps": 50.0}
        >>> u = plot_motion(ref, {"press_time_s": 1.0, "task_frames": [10, 90]}, [0.3, -0.15, 0.97])
        >>> u is None or u.startswith("data:image/png")
        True
    """
    plt = _plt()
    if plt is None:
        return None
    from agentic_humanoids.adapter.fk import effector_pos

    t = np.arange(len(ref["q"])) / ref["fps"]
    hand = effector_pos(ref["q"], ref["root_pos"], ref["root_quat"], f"{arm}_rubber_hand")
    fig, ax = plt.subplots(2, 1, figsize=(9, 5.2), sharex=True)
    for j, name in enumerate(_ARM_NAMES):
        ax[0].plot(t, ref["q"][:, _ARM[arm]][:, j], lw=1.3, label=name)
    ax[0].set_ylabel(f"{arm} arm joints (rad)")
    ax[0].legend(fontsize=7, ncol=4, loc="upper right")
    for k, c in zip(range(3), ("tab:red", "tab:green", "tab:blue")):
        ax[1].plot(t, hand[:, k], color=c, lw=1.4, label="hand " + "xyz"[k])
        if hand_target is not None:
            ax[1].axhline(hand_target[k], color=c, ls=":", lw=1)
    ax[1].set_ylabel("hand position (m)\n(dotted: target)")
    ax[1].set_xlabel("time in the reference (s)")
    ax[1].legend(fontsize=7, ncol=3, loc="upper right")
    tf = export.get("task_frames")
    for a in ax:
        if tf:
            a.axvspan(tf[0] / ref["fps"], tf[1] / ref["fps"], color="0.9", zorder=0)
        if export.get("press_time_s") is not None:
            a.axvline(export["press_time_s"], color="k", ls="--", lw=1)
        a.grid(alpha=0.3)
    ax[0].set_title("grey: arm motion (legs still), dashed: planned press", fontsize=9)
    return _fig_uri(fig)


def plot_tracking(aligned: dict[str, Any], deploy_dir: str | Path, arm: str = "right") -> str | None:
    """Measured vs reference arm joints, tracking error, and peak joint speed / torque per tick; PNG URI or None.

    ``aligned``: :func:`real.viewer_data.logged_motion` output; ``deploy_dir``: its log folder (dq / torque CSVs).

    Example (a deploy log folder is needed)::

        plot_tracking(logged_motion(d, ref), d)[:22]          # 'data:image/png;base64,'
    """
    plt = _plt()
    if plt is None:
        return None
    from agentic_humanoids.real.sim_gate import load_deploy_csv

    ex, rf, mk = aligned["executed"], aligned["reference"], aligned["markers"]
    t = np.arange(len(ex["q"])) / ex["fps"]
    fig, ax = plt.subplots(3, 1, figsize=(9, 7.2), sharex=True)
    cols = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for j, name in enumerate(_ARM_NAMES):
        ax[0].plot(t, ex["q"][:, _ARM[arm]][:, j], color=cols[j % len(cols)], lw=1.3, label=name)
        ax[0].plot(t, rf["q"][:, _ARM[arm]][:, j], color=cols[j % len(cols)], lw=1, ls="--")
    ax[0].set_ylabel(f"{arm} arm (rad)\nsolid measured, dashed ref")
    ax[0].legend(fontsize=7, ncol=4, loc="upper right")
    ax[1].plot(t, np.abs(ex["q"][:, _ARM[arm]] - rf["q"][:, _ARM[arm]]).mean(1), lw=1.3, label=f"{arm} arm |error| mean")
    ax[1].plot(t, np.abs(ex["q"][:, :12] - ex["q"][0, :12]).max(1), lw=1.3, label="legs: max change since start")
    ax[1].set_ylabel("rad")
    ax[1].legend(fontsize=7, loc="upper right")
    d = Path(deploy_dir)
    a0, n = int(round(aligned["t0_s"] * ex["fps"])), len(t)
    for name, lab in (("dq.csv", "max |joint speed| (rad/s)"), ("motor_torque.csv", "max |torque| / 10 (Nm)")):
        if (d / name).exists():
            v = np.abs(load_deploy_csv(d / name)[a0: a0 + n]).max(1)
            ax[2].plot(t[: len(v)], v / (10.0 if "torque" in name else 1.0), lw=1.1, label=lab)
    ax[2].legend(fontsize=7, loc="upper right")
    ax[2].set_xlabel("time (s)")
    for a in ax:
        for k, v in mk.items():
            a.axvline(v, color="k", ls="--" if k == "T" else ":", lw=1)
        a.grid(alpha=0.3)
    ax[0].set_title("dotted: \"]\" (policy starts), dashed: \"T\" (motion starts)", fontsize=9)
    return _fig_uri(fig)


def _render_cfg(vcfg: Any, mjcf: str | None) -> dict[str, Any]:
    cfg: dict[str, Any] = {"hand": vcfg.hand, "camera": {"track": False, **dict(vcfg.camera)}, "out_fps": vcfg.video_fps,
                           "max_out_fps": max(30.0, vcfg.video_fps)}  # fmt: skip
    if mjcf:
        cfg["mjcf"] = mjcf
    return cfg


def _lookat(scene: list[dict[str, Any]]) -> list[float]:
    box = next((o["pos"] for o in scene if o["name"] == "box"), None)
    return [0.0, 0.0, 0.8] if box is None else [box[0] / 2, box[1] / 2, 0.85]


def video_motion(motion: dict[str, Any], scene: list[dict[str, Any]], vcfg: Any, mjcf: str | None, label: str,
                 target: list[float] | None = None) -> tuple[str | None, str | None]:  # fmt: skip
    """MuJoCo replay of one motion with the box/table (and the hand target as a small sphere); ``(uri, error)``.

    Example (mujoco + EGL needed)::

        uri, err = video_motion(reference_motion(arrays), scene_objects(plan), cfg.viewer, mjcf, "reference")
    """
    try:
        from agentic_humanoids.render import render_motion

        objs = list(scene) + ([{"name": "target", "type": "sphere", "pos": list(target), "size": [0.015],
                                "rgba": [0.1, 0.6, 1.0, 0.9]}] if target is not None else [])  # fmt: skip
        with tempfile.TemporaryDirectory() as td:
            p = render_motion(motion["q"], motion["root_pos"], motion["root_quat"], motion["fps"], str(Path(td) / "m.mp4"),
                              scene_objects=objs, size=tuple(vcfg.video_size), label=label, lookat=_lookat(scene),
                              config=_render_cfg(vcfg, mjcf))  # fmt: skip
            return file_uri(p), None
    except Exception as e:  # noqa: BLE001 - any render failure only removes the video from the page
        return None, f"{type(e).__name__}: {e}"[:300]


def video_compare(aligned: dict[str, Any], scene: list[dict[str, Any]], vcfg: Any, mjcf: str | None,
                  label: str) -> tuple[str | None, str | None]:  # fmt: skip
    """Measured robot (solid) with the reference as a green ghost, box/table drawn; ``(uri, error)``.

    Example (mujoco + EGL and a deploy log folder needed)::

        uri, err = video_compare(logged_motion(d, ref), scene_objects(plan), cfg.viewer, mjcf, "sim gate")
    """
    try:
        from agentic_humanoids.render import render_compare

        cfg = _render_cfg(vcfg, mjcf)
        cfg["camera"]["track"] = False
        with tempfile.TemporaryDirectory() as td:
            p = render_compare(aligned["reference"], aligned["executed"], str(Path(td) / "c.mp4"), scene_objects=scene,
                               size=tuple(vcfg.video_size), label=label, ghost_root="ref",
                               config={**cfg, "camera": {**cfg["camera"]}}, title=None)  # fmt: skip
            return file_uri(p), None
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {e}"[:300]
