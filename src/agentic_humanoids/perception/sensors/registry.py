"""Sensor registry: one entry per G1 sensor, a SIM and a REAL implementation each, one interface.

* :class:`SensorReading` - what every read returns: ``summary`` (one line for the LLM), ``data`` (small, downsampled,
  the tool result and the checks' input), ``values`` (the UI's table), ``images`` (UI pictures, e.g. the LiDAR
  top-down plot; written to the run folder by ``orchestrator.sensor_calls.reading_sensor_call``), ``simulated``
  (fields that are nominal stand-ins, not measurements), ``notes`` (fallbacks used, stated plainly);
* :class:`SensorContext` - where readings come from: ``mode`` ``sim`` (``sim`` = the pick runtime's simulator twin,
  ``perceiver`` = the camera perceiver) or ``real`` (``real`` = injected real-robot sources, see ``sensors.real``);
* :func:`register` / :data:`REGISTRY` - ``name -> {"sim": fn, "real": fn}``, ``fn(ctx, spec, **args) -> SensorReading``;
* :class:`SensorSuite` - ``suite.get("imu").read()`` / ``suite.read("hand_force", hand="left")`` (never raises: a broken
  sensor is a ``failed`` reading with an ``error_code``); :func:`run_check` - an automatic check of ``library/sensors.yaml``.

Example (pure-Python kinematic simulator twin, no GPU):
    >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
    >>> from agentic_humanoids.orchestrator.pick.fakes import KinematicPickRuntime
    >>> from agentic_humanoids.orchestrator.pick.scenes import task_scene
    >>> sim = KinematicPickRuntime(load_pick_config(), task_scene(load_pick_config(), "t_sort_probe", layout=0))
    >>> _ = sim.reset(0, (-0.5, 0.0, 0.0))
    >>> suite = SensorSuite(SensorContext(mode="sim", sim=sim))
    >>> r = suite.get("imu").read(); r.status, r.data["stable"], r.data["pelvis"]["tilt_deg"]
    ('ok', True, 0.0)
    >>> run_check("standing_stable", suite)["passed"]
    True
"""

from __future__ import annotations

import operator
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from agentic_humanoids.perception.sensors.config import SensorsConfig, SensorSpec, default_sensors_config

__all__ = ["SensorReading", "SensorContext", "SensorSuite", "BoundSensor", "REGISTRY", "register", "run_check",
           "parse_condition"]  # fmt: skip


class SensorReading(BaseModel):
    """One read of one sensor (see the module docstring).

    Example:
        >>> r = SensorReading(sensor="imu", kind="imu", device="body_imu", mode="sim", summary="upright")
        >>> r.status, r.tool_data()
        ('ok', {'summary': 'upright', 'mode': 'sim'})
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    sensor: str
    kind: str
    device: str
    mode: str
    status: str = "ok"
    summary: str = ""
    data: dict[str, Any] = Field(default_factory=dict)
    values: dict[str, Any] = Field(default_factory=dict)
    images: dict[str, Any] = Field(default_factory=dict, exclude=True)
    simulated: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    privileged: bool = False
    error_code: str | None = None
    duration_s: float | None = None

    def tool_data(self) -> dict[str, Any]:
        """What the agent sees: summary, mode, data, and the simulated fields / notes when there are any.

        Example:
            >>> SensorReading(sensor="b", kind="power", device="b", mode="sim", data={"soc_pct": 100.0},
            ...               simulated=["soc_pct"]).tool_data()["simulated"]
            ['soc_pct']
        """
        out: dict[str, Any] = {"summary": self.summary, "mode": self.mode, **({"data": self.data} if self.data else {})}
        if self.simulated:
            out["simulated"] = list(self.simulated)
        if self.notes:
            out["notes"] = list(self.notes)
        return out


@dataclass
class SensorContext:
    """Where readings come from (see the module docstring); ``cache`` keeps per-sensor state between reads.

    Example:
        >>> SensorContext().mode
        'sim'
    """

    mode: str = "sim"
    sim: Any = None
    perceiver: Any = None
    real: dict[str, Any] = field(default_factory=dict)
    cache: dict[str, Any] = field(default_factory=dict)


Reader = Callable[..., SensorReading]
#: ``sensor name -> {"sim": reader, "real": reader}`` (filled by ``sensors.sim`` / ``sensors.real`` on import)
REGISTRY: dict[str, dict[str, Reader]] = {}


def register(name: str, mode: str) -> Callable[[Reader], Reader]:
    """Decorator: register ``fn(ctx, spec, **args) -> SensorReading`` as sensor ``name``'s ``mode`` implementation
    (also in the skill library's registry, ``library.registry.REGISTRY[name][mode]``: sensors are library entries of
    category ``sensor``; they are still read through :class:`SensorSuite`, which passes the spec).

    Example:
        >>> @register("_doc_probe", "sim")
        ... def _probe(ctx, spec): return SensorReading(sensor="_doc_probe", kind="x", device="x", mode="sim")
        >>> sorted(REGISTRY["_doc_probe"])
        ['sim']
    """

    def deco(fn: Reader) -> Reader:
        from agentic_humanoids.library.registry import register as library_register

        REGISTRY.setdefault(name, {})[mode] = fn
        library_register(name, backend=mode)(fn)
        return fn

    return deco


def _ensure_loaded() -> None:
    from agentic_humanoids.perception.sensors import real, sim  # noqa: F401 - registers the implementations


@dataclass
class BoundSensor:
    """One sensor bound to a context: ``read(**args) -> SensorReading``.

    Example: see the module docstring (``suite.get("imu").read()``).
    """

    name: str
    spec: SensorSpec
    suite: SensorSuite

    def read(self, **args: Any) -> SensorReading:
        """Read once (never raises).

        Example: see the module docstring.
        """
        return self.suite.read(self.name, **args)


class SensorSuite:
    """Every configured sensor over one :class:`SensorContext`.

    Example:
        >>> s = SensorSuite(SensorContext(mode="real")); r = s.read("imu")
        >>> r.status, r.error_code
        ('failed', 'SENSOR_NOT_CONNECTED')
        >>> s.read("nope").error_code
        'UNKNOWN_SENSOR'
    """

    def __init__(self, ctx: SensorContext, cfg: SensorsConfig | None = None) -> None:
        _ensure_loaded()
        self.ctx, self.cfg = ctx, cfg or default_sensors_config()

    def names(self) -> list[str]:
        """Configured sensors with an implementation for this context's mode, except those whose backend for the mode is
        declared ``new`` (``backend_status``: not built yet, so no tool there).

        Example:
            >>> SensorSuite(SensorContext()).names()[:4], "lidar" in SensorSuite(SensorContext(mode="real")).names()
            (['camera', 'lidar', 'imu', 'joint_encoders'], False)
        """
        mode = self.ctx.mode
        return [n for n, sp in self.cfg.sensors.items() if mode in REGISTRY.get(n, {}) and sp.backend_status.get(mode) != "new"]

    def get(self, name: str) -> BoundSensor:
        """The sensor ``name`` bound to this suite (KeyError when not configured).

        Example:
            >>> SensorSuite(SensorContext()).get("lidar").spec.device
            'livox_mid360'
        """
        return BoundSensor(name, self.cfg.sensors[name], self)

    def read(self, name: str, **args: Any) -> SensorReading:
        """Read sensor ``name`` (never raises; failures are ``failed`` readings).

        Example: see the class docstring.
        """
        spec = self.cfg.sensors.get(name)
        if spec is None:
            return SensorReading(sensor=name, kind="unknown", device=name, mode=self.ctx.mode, status="failed",
                                 summary=f"unknown sensor {name!r}", error_code="UNKNOWN_SENSOR")  # fmt: skip
        fn = REGISTRY.get(name, {}).get(self.ctx.mode)
        t0 = time.time()
        if fn is None:
            r = _failed(name, spec, self.ctx.mode, "SENSOR_UNAVAILABLE", f"no {self.ctx.mode} implementation")
        else:
            try:
                r = fn(self.ctx, spec, **args)
            except Exception as e:  # noqa: BLE001 - a sensor fault is a failed reading, never a crash
                code = getattr(e, "code", None) or "SENSOR_FAULT"
                r = _failed(name, spec, self.ctx.mode, str(code), f"{type(e).__name__}: {e}"[:200])
        return r.model_copy(update={"duration_s": round(time.time() - t0, 4)})

    def read_many(self, names: list[str]) -> dict[str, SensorReading]:
        """``{name: reading}`` (what an automatic check declaring ``sensors: [...]`` gets).

        Example:
            >>> sorted(SensorSuite(SensorContext(mode="real")).read_many(["imu", "battery"]))
            ['battery', 'imu']
        """
        return {n: self.read(n) for n in names}


class SensorUnavailable(RuntimeError):
    """A sensor source is missing (driver not installed, simulator does not expose it).

    Example:
        >>> SensorUnavailable("x").code
        'SENSOR_UNAVAILABLE'
    """

    code = "SENSOR_UNAVAILABLE"


def _failed(name: str, spec: SensorSpec, mode: str, code: str, msg: str) -> SensorReading:
    return SensorReading(sensor=name, kind=spec.kind, device=spec.device, mode=mode, status="failed", summary=msg,
                         error_code=code)  # fmt: skip


_OPS = {"==": operator.eq, "!=": operator.ne, "<=": operator.le, ">=": operator.ge, "<": operator.lt, ">": operator.gt}


def parse_condition(text: str) -> tuple[str, str, str, Any]:
    """``"<sensor>.<key> <op> <value>"`` -> ``(sensor, key, op, value)`` (value parsed as YAML: true, 0.5, "x").

    Example:
        >>> parse_condition("imu.pelvis.tilt_deg < 10")
        ('imu', 'pelvis.tilt_deg', '<', 10)
    """
    import yaml

    lhs, op, rhs = text.split(None, 2)
    if op not in _OPS:
        raise ValueError(f"unknown operator {op!r} in {text!r}")
    sensor, key = lhs.split(".", 1)
    return sensor, key, op, yaml.safe_load(rhs)


def _lookup(data: dict[str, Any], key: str) -> Any:
    cur: Any = data
    for part in key.split("."):
        cur = cur.get(part) if isinstance(cur, dict) else None
    return cur


def run_check(name: str, suite: SensorSuite) -> dict[str, Any]:
    """Run automatic check ``name`` of ``library/sensors.yaml``: read its sensors, test every condition.

    ``passed`` is None when a sensor failed or a value is missing (undecided, never a silent pass).

    Example: see the module docstring.
    """
    chk = suite.cfg.checks[name]
    readings = suite.read_many(chk.sensors)
    results, passed = [], True
    for cond in chk.all:
        s, key, op, want = parse_condition(cond)
        r = readings.get(s)
        got = None if r is None or r.status != "ok" else _lookup(r.data, key)
        ok = None if got is None else bool(_OPS[op](got, want))
        results.append({"condition": cond, "value": got, "ok": ok})
        passed = None if ok is None or passed is None else (passed and ok)
    return {"check": name, "passed": passed, "conditions": results,
            "readings": {n: r.tool_data() for n, r in readings.items()}}  # fmt: skip
