"""Validated ``library/sensors.yaml`` (skill library, category ``sensor``): one :class:`SensorSpec` per G1 sensor, plus the automatic checks.

Example:
    >>> c = load_sensors_config()
    >>> list(c.sensors)[:3], c.sensors["imu"].thresholds["stable_tilt_deg"], c.checks["standing_stable"].sensors
    (['camera', 'lidar', 'imu'], 10.0, ['imu'])
"""

from __future__ import annotations

import functools
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

__all__ = ["SensorSpec", "CheckSpec", "SensorsConfig", "load_sensors_config", "default_sensors_config"]


class SensorSpec(BaseModel):
    """One sensor entry (see the header of ``library/sensors.yaml``). ``version`` / ``status`` / ``calibration_status`` /
    ``backend_status`` are the skill library's common fields (``library/README.md``).

    Example:
        >>> s = SensorSpec(kind="imu", device="body_imu", description="IMU."); s.tool_name("imu"), s.output_only
        ('read_imu', False)
    """

    model_config = ConfigDict(extra="allow")

    kind: str
    device: str
    description: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    arguments_required: list[str] | None = None
    rate_hz: float = Field(default=10.0, gt=0)
    thresholds: dict[str, float] = Field(default_factory=dict)
    output_only: bool = False
    sectors: int = 8
    plot: dict[str, float] = Field(default_factory=dict)
    sim: dict[str, Any] = Field(default_factory=dict)
    real: dict[str, Any] = Field(default_factory=dict)
    version: int = 1
    status: str = "exists"
    calibration_status: dict[str, str] = Field(default_factory=dict)
    backend_status: dict[str, str] = Field(default_factory=dict)

    def tool_name(self, name: str) -> str:
        """Agent tool name: ``read_<name>``, or ``<name>`` for an output-only device.

        Example:
            >>> SensorSpec(kind="speaker", device="s", description="d", output_only=True).tool_name("speaker")
            'speaker'
        """
        return name if self.output_only else f"read_{name}"


class CheckSpec(BaseModel):
    """An automatic check: the sensors it reads and the conditions that must all hold.

    Example:
        >>> CheckSpec(sensors=["imu"], all=["imu.stable == true"]).all
        ['imu.stable == true']
    """

    sensors: list[str]
    all: list[str] = Field(default_factory=list)


class RealAgentSensors(BaseModel):
    """``agent_real`` block: the sensors the real G1 planner offers Claude (see ``library/sensors.yaml``).

    Example:
        >>> RealAgentSensors().max_reads
        4
    """

    enabled: bool = True
    sensors: list[str] = Field(default_factory=list)
    connect_hands: bool = False
    iface: str | None = None
    max_reads: int = Field(default=4, ge=0)


class SensorsConfig(BaseModel):
    """The whole ``library/sensors.yaml``.

    Example:
        >>> SensorsConfig(sensors={}).checks
        {}
    """

    config_version: int = 1
    category: str = "sensor"
    library_version: int = 1
    sensors: dict[str, SensorSpec]
    checks: dict[str, CheckSpec] = Field(default_factory=dict)
    agent_real: RealAgentSensors = Field(default_factory=RealAgentSensors)

    def real_agent_sensors(self) -> list[str]:
        """``agent_real.sensors`` the real planner may offer now: not ``backend_status: {real: new}`` (no bridge yet:
        lidar, battery, speaker) and, while ``agent_real.connect_hands`` is false, no Inspire hand sensor (driver
        ``inspire_modbus``).

        Example:
            >>> c = load_sensors_config(); c.real_agent_sensors()
            ['camera', 'imu', 'joint_encoders', 'odometry']
            >>> load_sensors_config(["agent_real.connect_hands=true"]).real_agent_sensors()[4:]
            ['hand_force', 'hand_angles']
        """
        ar = self.agent_real
        return [n for n in ar.sensors if n in self.sensors and self.sensors[n].backend_status.get("real") != "new"
                and (ar.connect_hands or self.sensors[n].real.get("driver") != "inspire_modbus")]  # fmt: skip

    def by_tool(self) -> dict[str, str]:
        """``{tool name: sensor name}``.

        Example:
            >>> load_sensors_config().by_tool()["read_imu"]
            'imu'
        """
        return {s.tool_name(n): n for n, s in self.sensors.items()}


def load_sensors_config(overrides: list[str] | None = None) -> SensorsConfig:
    """Load ``library/sensors.yaml`` (overrides like ``sensors.imu.rate_hz=100``; ``$AH_LIBRARY_DIR`` moves the library).

    Example:
        >>> load_sensors_config(["sensors.imu.rate_hz=100"]).sensors["imu"].rate_hz
        100.0
    """
    from agentic_humanoids.common.config import load_config_dict
    from agentic_humanoids.library.paths import library_root

    root = library_root()
    return SensorsConfig(**load_config_dict(root / "sensors.yaml", overrides, root=root))


@functools.lru_cache(maxsize=1)
def default_sensors_config() -> SensorsConfig:
    """Cached :func:`load_sensors_config` without overrides.

    Example:
        >>> default_sensors_config() is default_sensors_config()
        True
    """
    return load_sensors_config()
