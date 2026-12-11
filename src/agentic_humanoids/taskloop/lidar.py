"""The head LiDAR in the task loop: the read-only ``lidar`` tool and the walk step's measured displacement.

:class:`LidarCorridor` reads the ``lidar`` real sensor (``perception.sensors``: Livox MID-360 UDP packets, posed in
``robot_base`` with the joints + IMU of the run's StateReader at that moment) and keeps the corridor numbers the loop
uses: ``nearest_surface_ahead_m``, ``table_edge_ahead_m``, the corridor obstacles, ``floor_z_m``.
:func:`walk_displacement` turns a before / after pair into the walk's measured forward displacement (the distance to
the same surface ahead shrank by that much). Receive-only toward the LiDAR; never moves the robot.

Example (an injected capture: a table edge 1.0 m ahead, then 0.7 m after a walk):
    >>> import asyncio, numpy as np
    >>> from agentic_humanoids.perception.sensors.livox import LidarCapture
    >>> def table(x):
    ...     g = np.mgrid[0:40, 0:20].reshape(2, -1).T * [0.02, 0.03]
    ...     return LidarCapture(np.c_[x + g[:, 0], g[:, 1] - 0.3, np.full(len(g), 0.75)], 10, 0.5, "local")
    >>> cfg = {"mount_xyz_m": [0, 0, 0], "mount_rpy_rad": [0, 0, 0], "corridor": {"table_z_m": [0.5, 1.1]}}
    >>> xs = iter([1.0, 0.7])
    >>> lc = LidarCorridor(cfg, capture=lambda: table(next(xs)), sensor_frame_is_base=True)
    >>> a, b = asyncio.run(lc.read()), asyncio.run(lc.read())
    >>> a["table_edge_ahead_m"], b["table_edge_ahead_m"], walk_displacement(a, b)["measured_dx_m"]
    (1.0, 0.7, 0.3)
"""

from __future__ import annotations

import asyncio
from typing import Any

import numpy as np

__all__ = ["LidarCorridor", "walk_displacement"]

_KEYS = ("nearest_surface_ahead_m", "table_edge_ahead_m", "table_top_z_m", "floor_z_m", "points_per_s", "route")


class LidarCorridor:
    """``await read() -> dict``: ``ok``, ``text`` (the reading's one-line summary, or why it failed), the corridor
    numbers of the module docstring and ``obstacles``. ``state``: the run's StateReader (``RobotStateObs`` ``q`` +
    ``imu_rpy_rad``; None = the DreamControl stance, level, noted). ``real_cfg`` / ``hosts``: ``lidar.real`` of
    ``library/sensors.yaml`` and ``configs/real/hosts.env`` (loaded when None). ``capture``: an injected
    ``() -> LidarCapture`` (tests); ``sensor_frame_is_base`` skips the FK (tests: points already in robot_base).

    Example: see the module docstring.
    """

    def __init__(self, real_cfg: dict[str, Any] | None = None, hosts: dict[str, str] | None = None, state: Any = None,
                 capture: Any = None, sensor_frame_is_base: bool = False) -> None:  # fmt: skip
        from agentic_humanoids.perception.sensors import SensorSuite
        from agentic_humanoids.perception.sensors.config import default_sensors_config
        from agentic_humanoids.perception.sensors.real import livox_lidar_source
        from agentic_humanoids.perception.sensors.registry import SensorContext

        scfg = default_sensors_config()
        base = dict(scfg.sensors["lidar"].real)
        self.cfg = base | dict(real_cfg or {})
        if real_cfg is not None:  # the injected block's own sub-settings win, the yaml fills the rest
            scfg = scfg.model_copy(deep=True)
            scfg.sensors["lidar"].real = self.cfg
        self.state, self._now = state, None
        src = livox_lidar_source(self.cfg, hosts, lowstate=lambda: self._now, capture=capture)
        if sensor_frame_is_base:
            def src() -> dict[str, Any]:
                c = capture()
                return {"points_rb": np.asarray(c.points), "points_per_s": c.points_per_s, "route": c.route, "pose_source": "rt/lowstate"}
        self.suite = SensorSuite(SensorContext(mode="real", real={"lidar": src}), scfg)
        self.last: dict[str, Any] | None = None

    async def read(self) -> dict[str, Any]:
        """One reading (class docstring); never raises.

        Example: see the module docstring.
        """
        if self.state is not None:
            try:
                s = await self.state.read()
                self._now = {"q": list(s.q), "imu_rpy": list(s.imu_rpy_rad)}
            except Exception as e:  # noqa: BLE001 - a state failure must not hide the LiDAR: posed on the stance, noted
                self._now = None
                note = f"state not read ({e}): posed on the DreamControl stance"
            else:
                note = ""
        else:
            note = ""
        r = await asyncio.to_thread(self.suite.read, "lidar")
        out: dict[str, Any] = {"ok": r.status == "ok", "text": r.summary, "error_code": r.error_code,
                               "notes": list(r.notes) + ([note] if note else []), "obstacles": r.values.get("corridor_obstacles") or []}  # fmt: skip
        out |= {k: r.values.get(k) for k in _KEYS}
        if out["notes"]:
            out["text"] += " (" + "; ".join(out["notes"]) + ")"
        self.last = out
        return out


def walk_displacement(before: dict[str, Any] | None, after: dict[str, Any] | None) -> dict[str, Any]:
    """Measured forward displacement of a walk from two :meth:`LidarCorridor.read` results: the drop of the distance to
    the table edge ahead (else to the nearest surface ahead). Only meaningful for a walk without a turn toward a
    surface that stays in the corridor; ``None`` when either side has no such surface.

    Example:
        >>> walk_displacement({"ok": True, "table_edge_ahead_m": 1.2, "nearest_surface_ahead_m": 1.2},
        ...                   {"ok": True, "table_edge_ahead_m": 0.85, "nearest_surface_ahead_m": 0.85})
        {'lidar_ref': 'table_edge_ahead_m', 'before_m': 1.2, 'after_m': 0.85, 'measured_dx_m': 0.35}
        >>> walk_displacement(None, {"ok": True})["measured_dx_m"] is None
        True
    """
    for key in ("table_edge_ahead_m", "nearest_surface_ahead_m"):
        a, b = (before or {}).get(key), (after or {}).get(key)
        if a is not None and b is not None:
            return {"lidar_ref": key, "before_m": a, "after_m": b, "measured_dx_m": round(float(a) - float(b), 3)}
    return {"lidar_ref": None, "before_m": None, "after_m": None, "measured_dx_m": None}
