"""Sensor reads for the subtask checks: a minimal :class:`SensorSource` protocol (``read(name, **args) -> dict``).

The sensor registry is being built on branch ``wave7/sensor-tools``; anything with the same ``read(name, **args)``
method replaces :class:`SimSensorSource` without changing a check. Sensor names (and what they return):

* ``camera`` (``object_id``): ``{"pos": [x, y, z] | None, "source"}``: the perceiver's fresh world estimate
  (``perceiver.perceive()`` then ``world_target``); without a camera perceiver the simulator pose (``sim_privileged``);
* ``joint_encoders`` (``side``): ``{"q", "palm_w", "palm_rot"}``: forward kinematics of the measured joints at the
  measured pelvis (the sim's ``palm_pose``);
* ``odometry``: ``{"pelvis_w", "yaw_rad"}``; ``imu``: ``{"tilt_deg"}`` (pelvis tilt from vertical);
* ``hand_force`` (``side``): ``{"finger_forces_n": {finger: N} | None, "attached": id | None, "source"}``; finger
  forces only on a runtime with articulated fingers (``finger_contact_forces``); the attachment grasp reports its weld;
* ``container`` (``container_id``): ``{"inner_aabb": [[lo], [hi]] | None}`` (scene layout).

:class:`GroundTruthSensorSource` reads the same names from privileged simulator state; it grades every check.

Example:
    >>> s = FakeSensorSource({"imu": {"tilt_deg": 1.0}})
    >>> s.read("imu"), isinstance(s, SensorSource)
    ({'tilt_deg': 1.0}, True)
"""

from __future__ import annotations

from typing import Any, Callable, Protocol, runtime_checkable

import numpy as np

__all__ = ["SensorSource", "SimSensorSource", "GroundTruthSensorSource", "FakeSensorSource", "SENSOR_NAMES"]

#: sensor names the checks read (``configs/orchestrator/subtask_checks.yaml`` ``checks.*.sensors``)
SENSOR_NAMES = ("camera", "joint_encoders", "odometry", "imu", "hand_force", "container")


@runtime_checkable
class SensorSource(Protocol):
    """Anything with ``read(name, **args) -> dict`` (the wave7 sensor registry has this shape).

    Example:
        >>> isinstance(FakeSensorSource({}), SensorSource)
        True
    """

    def read(self, name: str, **args: Any) -> dict[str, Any]: ...


def _tilt_deg(quat_wxyz: Any) -> float:
    w, x, y, z = (float(v) for v in quat_wxyz)
    zz = 1.0 - 2.0 * (x * x + y * y)  # body z-axis . world z
    return float(np.degrees(np.arccos(np.clip(zz, -1.0, 1.0))))


class SimSensorSource:
    """Adapter over a pick runtime's sim (``KinematicPickRuntime`` / ``IsaacPickRuntime``) and an optional camera
    perceiver. ``allow_privileged_camera``: a camera miss falls back to the simulator pose (labelled ``sim_privileged``).

    Example:
        >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
        >>> from agentic_humanoids.orchestrator.pick.fakes import KinematicPickRuntime
        >>> from agentic_humanoids.orchestrator.pick.scenes import task_scene
        >>> sim = KinematicPickRuntime(load_pick_config(), task_scene(load_pick_config(), "t061")); _ = sim.reset(0)
        >>> s = SimSensorSource(sim)
        >>> s.read("camera", object_id="mug_red")["source"], round(s.read("imu")["tilt_deg"], 3)
        ('sim_privileged', 0.0)
    """

    privileged = False

    def __init__(self, sim: Any, perceiver: Any = None, *, allow_privileged_camera: bool = False) -> None:
        self.sim, self.perceiver, self.allow_privileged_camera = sim, perceiver, bool(allow_privileged_camera)

    def read(self, name: str, **args: Any) -> dict[str, Any]:
        """One sensor read (see module docstring); unknown names raise ``KeyError``.

        Example: see the class docstring.
        """
        fn: Callable[..., dict[str, Any]] | None = getattr(self, "_" + name, None)
        if fn is None or name not in SENSOR_NAMES:
            raise KeyError(f"unknown sensor {name!r} (known: {SENSOR_NAMES})")
        return fn(**args)

    def _sim_object(self, object_id: str) -> list[float] | None:
        o = self.sim.objects().get(object_id)
        return None if o is None else [float(v) for v in o["pos"]]

    def _camera(self, object_id: str) -> dict[str, Any]:
        wt = getattr(self.perceiver, "world_target", None)
        if not self.privileged and callable(wt):
            try:
                self.perceiver.perceive()
                t = wt(object_id)
            except Exception:  # noqa: BLE001 - a failed capture is a miss, reported as such
                t = None
            if t is not None:
                return {"pos": [float(v) for v in t["pos"]], "source": f"camera ({t.get('source')})"}
            if not self.allow_privileged_camera:
                return {"pos": None, "source": "camera (not perceived)"}
        return {"pos": self._sim_object(object_id), "source": "sim_privileged"}

    def _joint_encoders(self, side: str = "right") -> dict[str, Any]:
        from agentic_humanoids.frames import quat_to_mat

        p = self.sim.palm_pose(side)
        return {"q": np.asarray(self.sim.robot_state()["q"], dtype=float).tolist(), "palm_w": np.asarray(p.pos, float).tolist(),
                "palm_rot": quat_to_mat(p.quat).tolist(), "source": "fk(measured joints, measured pelvis)"}  # fmt: skip

    def _odometry(self) -> dict[str, Any]:
        from agentic_humanoids.frames import quat_yaw

        p = self.sim.pelvis_pose()
        return {"pelvis_w": np.asarray(p.pos, float).tolist(), "yaw_rad": float(quat_yaw(p.quat)), "quat_wxyz": np.asarray(p.quat, float).tolist()}

    def _imu(self) -> dict[str, Any]:
        return {"tilt_deg": round(_tilt_deg(self.sim.pelvis_pose().quat), 3)}

    def _hand_force(self, side: str = "right") -> dict[str, Any]:
        att = self.sim.attached() if hasattr(self.sim, "attached") else None
        f = getattr(self.sim, "finger_contact_forces", None)
        forces = None
        if callable(f):
            try:
                forces = {str(k): float(v) for k, v in (f(side) or {}).items()}
            except Exception:  # noqa: BLE001
                forces = None
        return {"finger_forces_n": forces, "attached": att,
                "source": "finger contact sensors" if forces is not None else "attachment weld (no finger sensors)"}

    def _container(self, container_id: str) -> dict[str, Any]:
        ex = getattr(getattr(self.sim, "spec", None), "extras", None) or {}
        c = (ex.get("containers") or {}).get(container_id)
        aabb = c.get("inner_aabb") if isinstance(c, dict) else ex.get("basket_inner_aabb")
        return {"inner_aabb": None if aabb is None else [list(map(float, aabb[0])), list(map(float, aabb[1]))]}


class GroundTruthSensorSource(SimSensorSource):
    """Privileged simulator state under the same sensor names (the grader of every check).

    Example:
        >>> GroundTruthSensorSource(object()).privileged
        True
    """

    privileged = True

    def __init__(self, sim: Any) -> None:
        super().__init__(sim, None, allow_privileged_camera=True)


class FakeSensorSource:
    """Fixed readings for tests: ``{name: dict | callable(**args) -> dict}``.

    Example:
        >>> FakeSensorSource({"camera": lambda object_id: {"pos": [1, 0, 0], "id": object_id}}).read("camera", object_id="c")["id"]
        'c'
    """

    def __init__(self, readings: dict[str, Any]) -> None:
        self.readings = dict(readings)

    def read(self, name: str, **args: Any) -> dict[str, Any]:
        """The stored reading (called with ``args`` when callable).

        Example: see the class docstring.
        """
        v = self.readings[name]
        return dict(v(**args) if callable(v) else v)
