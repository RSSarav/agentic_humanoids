"""Run-video settings (``configs/ui.yaml`` ``video.record`` / ``video.rtx``) and the RTX-or-replica source decision.

Every Isaac run records its video with the Isaac RTX cameras where the host can render them; elsewhere it falls back to
the MuJoCo EGL replica, whose frames carry a burned-in ``KINEMATIC REPLAY - no physics`` label. Whether RTX can render
is decided **before** Kit starts (a Kit RTX segfault cannot be caught): :func:`rtx_available` checks the configured
isolation (``AH_ISOLATE=bwrap`` on shared hosts, where Kit's Vulkan renderer otherwise enumerates every GPU) and the
NVIDIA driver against ``video.rtx.blocked_driver_prefixes`` (driver 595.91 segfaults in Kit's scenedb plugin).

Example:
    >>> rtx_available(RtxConfig(), env={"AH_ISOLATE": "bwrap"}, driver="570.133.07")
    (True, 'ok')
    >>> rtx_available(RtxConfig(), env={"AH_ISOLATE": "bwrap"}, driver="595.91")
    (False, 'driver 595.91 is blocked for RTX (video.rtx.blocked_driver_prefixes)')
"""

from __future__ import annotations

import os
import subprocess
from typing import Any, Literal, Mapping

from pydantic import BaseModel, ConfigDict, Field

__all__ = ["RecordConfig", "RtxConfig", "nvidia_driver", "rtx_available", "resolve_source", "apply_rtx_settings",
           "REPLAY_LABEL", "PREVIEW_LABEL"]

from agentic_humanoids.common.video_labels import PREVIEW_LABEL, REPLAY_LABEL  # noqa: E402


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RecordConfig(_Strict):
    """``video.record``: what an Isaac run records into ``<run>/video/`` and how it is encoded.

    Example:
        >>> r = RecordConfig(); r.enabled, r.closeup, r.composite, r.crf, r.frame_format, r.keep_frames
        (True, True, True, 16, 'jpg', False)
    """

    enabled: bool = True                 # the off switch (also --no-video on the scripts)
    closeup: bool = True                 # second fixed camera (video.closeup_camera) for pick/place presets
    hand: bool = True                    # camera following the grasping palm (video.hand_camera) where a preset has one
    composite: bool = True               # side-by-side world | close-up mp4
    frame_format: Literal["jpg", "png"] = "jpg"
    crf: int = Field(16, ge=0, le=51)    # libx264 constant rate factor (lower = better; <= 18 is visually lossless)
    x264_preset: str = "medium"
    overlay: bool = True                 # burned-in banner (sim time, skill/phase, attachment, source)
    font_px: int = Field(0, ge=0)        # banner font height in pixels; 0 = image height / 30
    writer_threads: int = Field(2, ge=1)  # JPEG/PNG encode + overlay off the sim thread
    max_pending: int = Field(16, ge=1)   # frames queued for the writers before the sim thread waits
    composite_height: int = Field(0, ge=0)  # 0 = native panel height
    keep_frames: bool = False            # False: delete frames/ after every mp4 encoded without error
    with_perception: bool = False        # record runs that carry perception's RTX torso camera (ungated, Kit defaults)
    font_min_px: int = Field(10, ge=1)   # banner font floor when font_px is 0
    banner_colors: dict[str, tuple[tuple[int, int, int], tuple[int, int, int] | None]] = {
        "info": ((255, 255, 255), None), "attached": ((255, 220, 40), None), "alert": ((255, 255, 255), (200, 20, 20))}
    replica_button_rgba: list[float] = [0.9, 0.2, 0.1, 1.0]


class RtxConfig(_Strict):
    """``video.rtx``: when Isaac RTX may render, and the Kit render settings applied after launch.

    ``antialiasing`` goes through ``omni.replicator.core.settings.set_render_rtx_realtime`` (Isaac Lab's
    ``RenderCfg.antialiasing_mode`` path); ``carb_settings`` are written with ``carb.settings`` as given.

    Example:
        >>> c = RtxConfig(); c.require_isolate, c.blocked_driver_prefixes, c.antialiasing
        ('bwrap', ['595.'], 'DLAA')
    """

    require_isolate: str | None = "bwrap"   # RTX only when AH_ISOLATE has this value (None = no requirement)
    blocked_driver_prefixes: list[str] = ["595."]
    antialiasing: Literal["Off", "FXAA", "DLSS", "TAA", "DLAA"] | None = "DLAA"
    carb_settings: dict[str, Any] = {}


def nvidia_driver() -> str | None:
    """NVIDIA driver version of the first healthy GPU (``nvidia-smi``), or None without one.

    A faulted GPU makes ``nvidia-smi`` print ``Unable to determine the device handle for GPU1: ... Unknown Error`` on
    stdout (and exit non-zero) before the healthy GPUs' versions: only version-looking lines count.

    Example:
        >>> v = nvidia_driver(); v is None or v[0].isdigit()
        True
    """
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=30)
        lines = [ln.strip() for ln in out.stdout.splitlines() if ln.strip()[:1].isdigit()]
        return lines[0] if lines else None
    except (OSError, subprocess.SubprocessError):
        return None


def rtx_available(rtx: RtxConfig, env: Mapping[str, str] | None = None, driver: str | None = "auto") -> tuple[bool, str]:
    """Can this process render Isaac RTX cameras? ``(ok, reason)``; decided before Kit starts.

    Args:
        rtx: ``video.rtx``.
        env: environment (default ``os.environ``); ``AH_VIDEO_SOURCE=mujoco_egl`` forces the replica.
        driver: driver version, ``"auto"`` = :func:`nvidia_driver`, None = no NVIDIA GPU.

    Example:
        >>> rtx_available(RtxConfig(), env={}, driver="570.133.07")
        (False, 'AH_ISOLATE is not bwrap (video.rtx.require_isolate)')
        >>> rtx_available(RtxConfig(require_isolate=None), env={}, driver=None)
        (False, 'no NVIDIA driver')
        >>> rtx_available(RtxConfig(), env={"AH_ISOLATE": "bwrap", "AH_VIDEO_SOURCE": "mujoco_egl"}, driver="570.1")
        (False, 'AH_VIDEO_SOURCE=mujoco_egl')
    """
    env = os.environ if env is None else env
    if env.get("AH_VIDEO_SOURCE", "") == "mujoco_egl":
        return False, "AH_VIDEO_SOURCE=mujoco_egl"
    if rtx.require_isolate and env.get("AH_ISOLATE", "") != rtx.require_isolate:
        return False, f"AH_ISOLATE is not {rtx.require_isolate} (video.rtx.require_isolate)"
    drv = nvidia_driver() if driver == "auto" else driver
    if not drv:
        return False, "no NVIDIA driver"
    for p in rtx.blocked_driver_prefixes:
        if drv.startswith(p):
            return False, f"driver {drv} is blocked for RTX (video.rtx.blocked_driver_prefixes)"
    return True, "ok"


def resolve_source(vc: Any, record: bool | None = None, env: Mapping[str, str] | None = None,
                   driver: str | None = "auto") -> tuple[str, str]:
    """Video source of an Isaac run: ``("isaac_rtx" | <fallback_source> | "off", reason)``.

    Args:
        vc: ``VideoConfig``. record: override of ``vc.record.enabled`` (None = config).

    Example:
        >>> from agentic_humanoids.sim.cameras import VideoConfig
        >>> resolve_source(VideoConfig(source="isaac_rtx"), env={"AH_ISOLATE": "bwrap"}, driver="570.133.07")
        ('isaac_rtx', 'ok')
        >>> resolve_source(VideoConfig(source="isaac_rtx"), env={}, driver="570.133.07")[0]
        'mujoco_egl'
        >>> resolve_source(VideoConfig(), record=False)
        ('off', 'recording disabled')
    """
    if not (vc.record.enabled if record is None else record):
        return "off", "recording disabled"
    if vc.source != "isaac_rtx":
        return vc.source, f"video.source is {vc.source}"
    ok, why = rtx_available(vc.rtx, env, driver)
    return ("isaac_rtx", why) if ok else (vc.fallback_source, why)


def apply_rtx_settings(rtx: RtxConfig) -> dict:
    """Write ``video.rtx`` render settings into the running Kit app; returns ``{key: (old, new)}``.

    Example (sonic env, Kit running)::

        apply_rtx_settings(RtxConfig(carb_settings={"/rtx/post/dlss/execMode": 2}))
        # {'/rtx/post/dlss/execMode': (1, 2), 'antialiasing': (None, 'DLAA')}
    """
    import carb

    s = carb.settings.get_settings()
    out: dict = {}
    for k, v in rtx.carb_settings.items():
        out[k] = (s.get(k), v)
        s.set(k, v)
    if rtx.antialiasing is not None:
        try:
            import omni.replicator.core as rep

            rep.settings.set_render_rtx_realtime(antialiasing=rtx.antialiasing)
            out["antialiasing"] = (None, rtx.antialiasing)
        except Exception as e:  # noqa: BLE001  (setting is cosmetic; keep recording)
            out["antialiasing"] = (None, f"failed: {e!r}")
    return out
