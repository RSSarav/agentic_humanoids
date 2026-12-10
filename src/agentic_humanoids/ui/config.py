"""UI server settings: the ``server``, ``replay``, ``live`` and ``canvas`` blocks of ``configs/ui.yaml`` (M8, M9).

The ``video`` block of the same file belongs to ``sim.cameras`` and the ``events`` block to ``common.events``; this
module reads only its own four blocks.

Example:
    >>> c = load_ui_config(["replay.speed=2"])
    >>> c.server.port, c.replay.speed, c.canvas.footprint_m["cube"], c.live.max_frame_hz
    (8200, 2.0, 0.06, 25.0)
"""

from __future__ import annotations

from pydantic import Field, model_validator

from agentic_humanoids.schemas.base import AHModel

__all__ = ["ServerConfig", "ReplayConfig", "LiveConfig", "CanvasConfig", "UIConfig", "load_ui_config"]


class ServerConfig(AHModel):
    """``server`` block: where the UI listens and which run video it shows first.

    Example:
        >>> ServerConfig().host
        '127.0.0.1'
    """

    host: str = "127.0.0.1"
    port: int = Field(default=8200, ge=1, le=65535)
    poll_s: float = Field(default=0.05, gt=0.0)
    video_order: list[str] = Field(default_factory=lambda: ["composite", "world_camera"])


class ReplayConfig(AHModel):
    """``replay`` block: pacing of a recorded run (see :func:`agentic_humanoids.ui.replay.replay_delays`).

    Example:
        >>> ReplayConfig().max_gap_s, ReplayConfig().min_speed
        (2.5, 0.05)
    """

    speed: float = Field(default=1.0, ge=0.0, allow_inf_nan=False)  # inf would reach the hello reply as Infinity
    min_speed: float = Field(default=0.05, gt=0.0, allow_inf_nan=False)  # smallest non-zero speed (1e-300 stalls a replay)
    min_gap_s: float = Field(default=0.3, ge=0.0)
    max_gap_s: float = Field(default=2.5, ge=0.0)
    speeds: list[float] = Field(default_factory=lambda: [0.5, 1.0, 2.0, 4.0, 0.0])

    @model_validator(mode="after")
    def _speeds_reach_min_speed(self) -> "ReplayConfig":
        from agentic_humanoids.ui.replay import valid_speed

        bad = [s for s in [self.speed, *self.speeds] if valid_speed(s, self.min_speed) is None]
        if bad:  # NaN in the menu would reach /api/run as bare NaN (invalid JSON); a negative is never accepted
            raise ValueError(f"replay speeds {bad} must be 0 or finite >= min_speed {self.min_speed}")
        return self


class LiveConfig(AHModel):
    """``live`` block (ticket M9): how often a live server looks for new events, state rows and camera frames.

    Example:
        >>> LiveConfig().poll_s, LiveConfig().camera_order[0]
        (0.02, 'world')
    """

    poll_s: float = Field(default=0.02, gt=0.0, allow_inf_nan=False)
    frame_poll_s: float = Field(default=0.02, gt=0.0, allow_inf_nan=False)
    max_frame_hz: float = Field(default=25.0, gt=0.0, allow_inf_nan=False)
    frame_recent: int = Field(default=64, ge=2)
    rescan_s: float = Field(default=0.2, ge=0.0, allow_inf_nan=False)
    wait_for_run_s: float = Field(default=1800.0, ge=0.0, allow_inf_nan=False)
    end_idle_s: float = Field(default=2.0, ge=0.0, allow_inf_nan=False)
    camera_order: list[str] = Field(default_factory=lambda: ["world", "closeup", "hand"])


class CanvasConfig(AHModel):
    """``canvas`` block: area and object footprints of the top-down 2D scene drawn by the page.

    Example:
        >>> CanvasConfig().x_range_m
        [-0.3, 1.2]
    """

    x_range_m: list[float] = Field(default_factory=lambda: [-0.3, 1.2], min_length=2, max_length=2)
    y_range_m: list[float] = Field(default_factory=lambda: [-0.9, 0.9], min_length=2, max_length=2)
    hand_offset_m: list[float] = Field(default_factory=lambda: [0.3, -0.2], min_length=2, max_length=2)
    footprint_m: dict[str, float] = Field(default_factory=lambda: {"default": 0.08})


class UIConfig(AHModel):
    """The UI server's part of ``configs/ui.yaml``.

    Example:
        >>> UIConfig().replay.speed
        1.0
    """

    server: ServerConfig = Field(default_factory=ServerConfig)
    replay: ReplayConfig = Field(default_factory=ReplayConfig)
    live: LiveConfig = Field(default_factory=LiveConfig)
    canvas: CanvasConfig = Field(default_factory=CanvasConfig)


def load_ui_config(overrides: list[str] | None = None) -> UIConfig:
    """Validated ``server`` / ``replay`` / ``live`` / ``canvas`` blocks of ``configs/ui.yaml`` (overrides like ``replay.speed=0``).

    Example:
        >>> load_ui_config(["server.port=8300"]).server.port
        8300
    """
    from agentic_humanoids.common.config import load_config_dict

    raw = load_config_dict("ui", overrides)
    return UIConfig(**{k: raw.get(k) or {} for k in ("server", "replay", "live", "canvas")})
