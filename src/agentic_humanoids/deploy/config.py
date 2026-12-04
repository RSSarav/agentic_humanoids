"""Configs of the reference stream (``configs/deploy.yaml``) and the state recorder (``configs/deploy_recorder.yaml``).

Example:
    >>> cfg = load_stream_config()
    >>> cfg.port, cfg.topic, cfg.lookahead_frames
    (5556, 'pose', 60)
    >>> load_stream_config(["lookahead_frames=10"])
    Traceback (most recent call last):
    ...
    agentic_humanoids.common.config.ConfigError: INVALID_REQUEST: Input should be greater than or equal to 45 (key lookahead_frames)
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from pydantic import Field

from agentic_humanoids.common.config import ConfigModel, load_config

__all__ = [
    "MIN_LOOKAHEAD_FRAMES",
    "RecorderConfig",
    "StreamConfig",
    "load_recorder_config",
    "load_stream_config",
]

#: Furthest frame ahead of playback that the released policy reads: its ``g1`` encoder mode uses
#: ``motion_joint_positions_10frame_step5`` (``gear_sonic_deploy/policy/release/observation_config.yaml``),
#: that is frames 0, 5, .., 45 from the playback cursor. Past the end of what it has, the binary repeats the last frame.
MIN_LOOKAHEAD_FRAMES = (10 - 1) * 5


class StreamConfig(ConfigModel):
    """Validated ``configs/deploy.yaml``; each key is documented there.

    Example:
        >>> StreamConfig(config_version=1).bind_host
        '127.0.0.1'
    """

    bind_host: str = "127.0.0.1"
    port: int = Field(5556, ge=0, le=65535)
    wire_format: Literal["pose", "onboard_command"] = "pose"
    topic: str = "pose"
    lookahead_frames: int = Field(60, ge=MIN_LOOKAHEAD_FRAMES)
    send_queue_messages: int = Field(2, ge=1)


def load_stream_config(overrides: Sequence[str] | None = None, *, onboard: bool = False) -> StreamConfig:
    """Load ``configs/deploy.yaml`` with optional ``key=value`` overrides.

    Example:
        >>> load_stream_config(["port=0"]).port
        0
    """
    return load_config("deploy_onboard" if onboard else "deploy", overrides, model=StreamConfig)


class RecorderConfig(ConfigModel):
    """Validated ``configs/deploy_recorder.yaml``; each key is documented there.

    Example:
        >>> RecorderConfig(config_version=1).port
        5557
    """

    host: str = "127.0.0.1"
    port: int = Field(5557, ge=1, le=65535)
    topic: str = "g1_debug"
    config_topic: str = "robot_config"
    out_dir: str = "runs/deploy_logs"
    receive_queue_messages: int = Field(1000, ge=1)
    status_every_s: float = Field(5.0, gt=0)


def load_recorder_config(overrides: Sequence[str] | None = None) -> RecorderConfig:
    """Load ``configs/deploy_recorder.yaml`` with optional ``key=value`` overrides.

    Example:
        >>> cfg = load_recorder_config(["host=192.168.123.222"])
        >>> cfg.host, cfg.port, cfg.topic
        ('192.168.123.222', 5557, 'g1_debug')
    """
    return load_config("deploy_recorder", overrides, model=RecorderConfig)
