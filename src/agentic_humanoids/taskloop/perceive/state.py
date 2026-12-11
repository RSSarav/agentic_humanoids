"""The task loop's :class:`~agentic_humanoids.taskloop.interfaces.StateReader`: one ``rt/lowstate`` (+ Inspire hand)
snapshot with both palm points by FK in ``robot_base`` (:mod:`.kinematics`).

Read-only: nothing here publishes a command. The sources are injected (any sync or async callable), so the reader is
tested without hardware:

* ``lowstate() -> dict``: ``q`` (29, MuJoCo/SDK order, rad), optional ``dq``, the pelvis IMU as ``imu_rpy`` (rad) or
  ``imu_quat`` / ``imu_quat_wxyz`` (wxyz), optional ``stamp`` (wall-clock s) and ``base_pos_w`` / ``base_yaw_rad`` (an
  odometry estimate; without it ``base_yaw_rad`` is the IMU yaw and ``base_pos_w`` zero). Real sources:
  :func:`capture_lowstate_source` (one ``scripts/real/g1_task.sh capture-lowstate`` over ssh: ``capture_lowstate.py``
  on the robot, read-only, the same path the live UI's sensor cards use), the sensors registry's
  ``perception.sensors.real.unitree_lowstate_source(iface)`` (live DDS when this computer is on the robot network), or
  :func:`npz_lowstate_source` (a saved ``lowstate.npz``: dry runs, replays);
* ``hands() -> {"force_n": {hand: [6]}, "angles": {hand: [6]}}`` (Inspire order little, ring, middle, index, thumb
  bend, thumb rotation; angles as closing 0..1): :func:`hands_from_suite` over the sensors registry (``hand_force`` /
  ``hand_angles`` readings of ``real.gripper`` hands).

Example (a fake lowstate, zero pose):
    >>> import asyncio, numpy as np
    >>> r = LowstateReader(lambda: {"q": np.zeros(29), "imu_rpy": [0.0, 0.0, 0.3], "stamp": 5.0})
    >>> s = asyncio.run(r.read()); s.stamp, round(s.base_yaw_rad, 2), [round(v, 3) for v in s.palm("left")]
    (5.0, 0.3, [0.361, 0.136, 0.887])
    >>> r.last_pelvis_height_m, round(s.tilt_deg(), 1)
    (0.792, 0.0)
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from agentic_humanoids.taskloop.interfaces import RobotStateObs
from agentic_humanoids.taskloop.perceive.config import PerceiveConfig

log = logging.getLogger(__name__)
from agentic_humanoids.taskloop.perceive.kinematics import BaseKinematics, camera_config, quat_to_rpy

__all__ = ["LowstateReader", "capture_lowstate_source", "npz_lowstate_source", "hands_from_suite", "call_source",
           "INSPIRE_ORDER"]  # fmt: skip

#: ``RobotStateObs.hand_force_n`` / ``hand_angles`` order
INSPIRE_ORDER = ("little", "ring", "middle", "index", "thumb", "thumb_rotation")


async def call_source(src: Callable[[], Any]) -> Any:
    """Await a source: an async callable directly, a sync one on a daemon thread (never blocks the loop).

    Example:
        >>> import asyncio
        >>> async def a(): return 4
        >>> asyncio.run(call_source(lambda: 3)), asyncio.run(call_source(a))
        (3, 4)
    """
    if inspect.iscoroutinefunction(src):
        return await src()
    from agentic_humanoids.real.robot_link import in_daemon_thread

    r = await in_daemon_thread(src)
    return await r if inspect.isawaitable(r) else r


def _imu_rpy(d: dict[str, Any]) -> tuple[float, float, float]:
    if d.get("imu_rpy") is not None:
        r = [float(v) for v in d["imu_rpy"]]
        return (r[0], r[1], r[2])
    q = d.get("imu_quat", d.get("imu_quat_wxyz"))
    if q is None:
        raise ValueError("lowstate has no pelvis IMU (imu_rpy / imu_quat / imu_quat_wxyz)")
    return quat_to_rpy(q)


class LowstateReader:
    """:class:`~agentic_humanoids.taskloop.interfaces.StateReader` (module docstring). ``clock``: wall clock for the
    stamp when the source gives none. ``last_kinematics`` keeps the FK of the newest read (camera pose for
    :mod:`.locate`).

    Example: see the module docstring.
    """

    def __init__(self, lowstate: Callable[[], Any], hands: Callable[[], Any] | None = None, pcfg: PerceiveConfig | None = None,
                 clock: Callable[[], float] = time.time, source: str = "lowstate") -> None:  # fmt: skip
        self.lowstate, self.hands, self.clock, self.source = lowstate, hands, clock, source
        self.pcfg = pcfg or PerceiveConfig()
        c = self.pcfg.camera
        self.cam_cfg = camera_config(c.mount, c.pitch_correction_deg, c.mount_offset_m)
        self.last_kinematics: BaseKinematics | None = None
        self.last_pelvis_height_m: float | None = None
        self.last_hands_error: str | None = None

    def kinematics(self, s: RobotStateObs) -> BaseKinematics:
        """FK of a state (``robot_base``), with this reader's camera mount and palm definition.

        Example:
            >>> k = LowstateReader(lambda: {}).kinematics(RobotStateObs(stamp=0.0, q=[0.0] * 29)); round(k.pelvis_height_m, 3)
            0.792
        """
        return BaseKinematics(s.q, s.imu_rpy_rad, self.cam_cfg, self.pcfg.state.palm_from)

    async def read(self) -> RobotStateObs:
        """One snapshot: joints + IMU (+ hands), palms by FK. Each source read is bounded by ``state.read_timeout_s`` /
        ``state.hands_timeout_s``; a lowstate timeout raises ``RuntimeError`` (callers report it as not found /
        refused). A hand sensor fault or timeout does NOT: the camera pose and palms need only joints + IMU, so the
        hands are left unknown (empty ``hand_force_n`` / ``hand_angles``, never stale values), the reason is kept in
        ``last_hands_error`` and appended to ``source``, and a warning is logged.

        Example: see the module docstring.
        """
        sc = self.pcfg.state
        try:
            d = dict(await asyncio.wait_for(call_source(self.lowstate), timeout=sc.read_timeout_s))
        except asyncio.TimeoutError:
            raise RuntimeError(f"lowstate read timed out after {sc.read_timeout_s:g} s (state.read_timeout_s)") from None
        stamp = self.clock()
        q = [float(v) for v in np.asarray(d["q"], float).reshape(-1)]
        rpy = _imu_rpy(d)
        st = d.get("stamp")
        stamp = float(st) if isinstance(st, (int, float)) else stamp
        hf: dict[str, list[float]] = {}
        ha: dict[str, list[float]] = {}
        source = str(d.get("source", self.source))
        if self.hands is not None:
            try:
                h = await asyncio.wait_for(call_source(self.hands), timeout=sc.hands_timeout_s)
                hf = {k: [float(x) for x in v] for k, v in (h.get("force_n") or {}).items()}
                ha = {k: [float(x) for x in v] for k, v in (h.get("angles") or {}).items()}
                self.last_hands_error = None
            except asyncio.TimeoutError:
                self.last_hands_error = f"hand sensor read timed out after {sc.hands_timeout_s:g} s (state.hands_timeout_s)"
            except Exception as e:  # noqa: BLE001 - a hand fault degrades the state, never the joints / camera pose
                self.last_hands_error = f"hand sensors unavailable: {type(e).__name__}: {e}"[:200]
            if self.last_hands_error:
                log.warning("state: hands unknown (%s); joints + IMU read", self.last_hands_error)
                source += f"; hands unknown ({self.last_hands_error})"
        s = RobotStateObs(stamp=stamp, q=q, dq=None if d.get("dq") is None else [float(v) for v in np.asarray(d["dq"]).reshape(-1)],
                          base_pos_w=tuple(float(v) for v in d.get("base_pos_w", (0.0, 0.0, 0.0))),  # type: ignore[arg-type]
                          base_yaw_rad=float(d.get("base_yaw_rad", rpy[2])), imu_rpy_rad=rpy,
                          hand_force_n=hf, hand_angles=ha, source=source)  # fmt: skip
        k = self.kinematics(s)
        self.last_kinematics, self.last_pelvis_height_m = k, round(k.pelvis_height_m, 3)
        return s.model_copy(update={"palm_rb": {"left": k.palm("left"), "right": k.palm("right")}})


def npz_lowstate_source(path: str | Path) -> Callable[[], dict[str, Any]]:
    """A saved ``lowstate.npz`` (``capture_lowstate.py``: ``q``, ``dq``, ``imu_quat_wxyz``, ``imu_rpy``) as a source.
    Its ``stamp`` is the file's modification time.

    Example:
        >>> import tempfile, os
        >>> p = os.path.join(tempfile.mkdtemp(), "lowstate.npz"); np.savez(p, q=np.zeros(29), imu_quat_wxyz=[1.0, 0, 0, 0])
        >>> d = npz_lowstate_source(p)(); d["q"].shape, d["imu_quat_wxyz"].tolist()
        ((29,), [1.0, 0.0, 0.0, 0.0])
    """
    p = Path(path)

    def read() -> dict[str, Any]:
        z = np.load(p)
        out = {k: z[k] for k in ("q", "dq", "imu_quat_wxyz", "imu_rpy") if k in z.files}
        return out | {"stamp": p.stat().st_mtime, "source": f"lowstate.npz {p.name}"}

    return read


def capture_lowstate_source(runs_dir: str | Path, name_prefix: str = "tl_state", *, timeout_s: float = 60.0,
                            env: dict[str, str] | None = None, argv: list[str] | None = None,
                            log_file: Path | None = None) -> Callable[[], Any]:  # fmt: skip
    """Async source: one READ-ONLY ``g1_task.sh capture-lowstate <name>`` (``capture_lowstate.py`` on the robot over
    the configured ssh hosts; ``real.robot_link.run_local``: timeout, process group killed on cancel, logged), then
    ``<runs_dir>/<name>/lowstate.npz``. Raises ``RuntimeError`` with the command's cause when it fails. Never run in
    the tests (needs the robot).

    Example::

        src = capture_lowstate_source(REPO / "runs/real", env=env)
        state = await LowstateReader(src).read()
    """
    from agentic_humanoids.common.runs import repo_root

    n = [0]
    cmd = list(argv or ["bash", "scripts/real/g1_task.sh", "capture-lowstate"])

    async def read() -> dict[str, Any]:
        from agentic_humanoids.real.robot_link import run_local

        n[0] += 1
        name = f"{name_prefix}_{time.strftime('%Y%m%d_%H%M%S')}_{n[0]}"
        t0 = time.time()
        r = await run_local([*cmd, name], step="lowstate", timeout=timeout_s, cwd=repo_root(), env=env, log_file=log_file)
        f = Path(runs_dir) / name / "lowstate.npz"
        if not r.ok or not f.exists():
            raise RuntimeError(f"capture-lowstate failed: {r.short()}: {r.cause()}"[:300])
        d = npz_lowstate_source(f)()
        return d | {"stamp": t0 + 0.5 * (time.time() - t0), "source": "rt/lowstate (ssh capture)"}

    return read


def hands_from_suite(suite: Any, hands: tuple[str, ...] = ("left", "right")) -> Callable[[], dict[str, Any]]:
    """Source of Inspire forces / angles through the sensors registry (``SensorSuite`` with ``real["hands"]``).
    Missing channels (e.g. thumb rotation force) are ``nan``.

    Example (fake Modbus hands):
        >>> from agentic_humanoids.real.gripper import DEFAULTS, FakeModbus, InspireHand
        >>> from agentic_humanoids.perception.sensors.registry import SensorContext, SensorSuite
        >>> s = SensorSuite(SensorContext(mode="real", real={"hands": {h: InspireHand(FakeModbus(), DEFAULTS) for h in ("left", "right")}}))
        >>> d = hands_from_suite(s)(); len(d["force_n"]["left"]), d["angles"]["right"][:2]
        (6, [0.0, 0.0])
    """

    def read() -> dict[str, Any]:
        f = suite.read("hand_force", hand="both")
        a = suite.read("hand_angles", hand="both")
        if f.status != "ok" or a.status != "ok":
            raise RuntimeError(f"hand sensors: {f.error_code or ''} {a.error_code or ''}".strip())
        nan = float("nan")
        force = {h: [nan if f.data["forces_n"][h].get(k) is None else float(f.data["forces_n"][h][k]) for k in INSPIRE_ORDER]
                 for h in hands if h in f.data["forces_n"]}  # fmt: skip
        ang = {h: [float(a.data["closing"][h].get(k, nan)) for k in INSPIRE_ORDER] for h in hands if h in a.data["closing"]}
        return {"force_n": force, "angles": ang}

    return read
