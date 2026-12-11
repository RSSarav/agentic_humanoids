"""G1 sensor registry: every robot sensor as one named entry with a SIM and a REAL implementation.

The agent calls them as tools (``read_<name>``; ``orchestrator.agent_env.SkillToolEnv.read_sensor``), each call emits a
``sensor_call`` UI event, and automatic checks read them by name (``library/sensors.yaml`` ``checks``, :func:`run_check`).
See ``registry`` (interface), ``sim`` / ``real`` (implementations), ``lidar`` (ray caster, summary, plot).

Example:
    >>> from agentic_humanoids.perception.sensors import SensorContext, SensorSuite
    >>> SensorSuite(SensorContext()).names()
    ['camera', 'lidar', 'imu', 'joint_encoders', 'odometry', 'hand_force', 'hand_angles', 'battery', 'speaker']
"""

from agentic_humanoids.perception.sensors.config import SensorsConfig, SensorSpec, load_sensors_config
from agentic_humanoids.perception.sensors.registry import (REGISTRY, BoundSensor, SensorContext, SensorReading, SensorSuite,
                                                           register, run_check)  # fmt: skip

__all__ = ["SensorsConfig", "SensorSpec", "load_sensors_config", "REGISTRY", "BoundSensor", "SensorContext", "SensorReading",
           "SensorSuite", "register", "run_check"]  # fmt: skip
