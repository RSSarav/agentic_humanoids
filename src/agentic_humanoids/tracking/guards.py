"""Runtime execution guards (issue 058): stop deterministically with a structured error on a fault.

Pure numpy; evaluated by :class:`~agentic_humanoids.tracking.sonic_tracker.SonicTracker` after every
50 Hz control step on the ground-truth state.  Guards never change the policy's actions; on a trip the
tracker either refuses further steps until ``reset`` (``on_trip: stop``) or freezes the reference at the
current pose (``on_trip: hold``).

Guards (thresholds in ``configs/tracking.yaml`` ``guards:``):

* ``fall``     pelvis z < ``fall_z_m`` or pelvis tilt > ``fall_tilt_deg`` for > ``fall_hold_s``  -> ``ROBOT_FELL``;
               when the reference root is known, the robot must also be ``fall_ref_margin_m`` lower / ``fall_ref_tilt_deg``
               more tilted than the reference (so a commanded squat/sit/ground-pick is not a "fall")
* ``nan``      NaN/Inf in action, q, qd or root pose                                       -> ``TRACKING_FAULT``
* ``limit``    any joint beyond its MJCF limit by > ``limit_margin_rad`` for > ``limit_hold_s`` -> ``TRACKING_FAULT``
* ``timeout``  sim-time or wall-clock budget exceeded (:meth:`GuardSet.timeout`)          -> ``TIMEOUT``
* ``sonic_termination`` SONIC's own eval termination fired (anchor/ee height > 0.25 m)    -> ``ROBOT_FELL``

Example:
    >>> import numpy as np
    >>> g = GuardSet(GuardConfig(fall_hold_s=0.04))
    >>> st = dict(q=np.zeros(29), qd=np.zeros(29), root_pos=np.array([0, 0, 0.30]),
    ...           root_quat=np.array([1.0, 0, 0, 0]), action=np.zeros(29))
    >>> [g.check(st, step=k) is None for k in range(2)]      # needs > 0.04 s (2 steps) below 0.45 m
    [True, True]
    >>> ev = g.check(st, step=2); ev.guard, ev.code
    ('fall', 'ROBOT_FELL')
    >>> g.reset(); squat = dict(st, ref_root_pos=np.array([0, 0, 0.35]), ref_root_quat=np.array([1.0, 0, 0, 0]))
    >>> [g.check(squat, step=k) for k in range(5)]           # the reference is low too: not a fall
    [None, None, None, None, None]
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from agentic_humanoids.common.errors import ErrorCode, make_error
from agentic_humanoids.schemas.g1 import JOINT_LOWER, JOINT_UPPER

STEP_DT = 0.02

#: integer codes stored in telemetry ``guard_code`` (0 = no event)
GUARD_CODES = {"fall": 1, "nan": 2, "limit": 3, "timeout": 4, "sonic_termination": 5}

_ERR = {
    "fall": ErrorCode.ROBOT_FELL,
    "sonic_termination": ErrorCode.ROBOT_FELL,
    "nan": ErrorCode.TRACKING_FAULT,
    "limit": ErrorCode.TRACKING_FAULT,
    "timeout": ErrorCode.TIMEOUT,
}


@dataclass
class GuardConfig:
    """Guard thresholds (defaults = issue 058 / ``configs/tracking.yaml``).

    Example:
        >>> GuardConfig().fall_z_m, GuardConfig().on_trip
        (0.45, 'stop')
    """

    fall_z_m: float = 0.45
    fall_tilt_deg: float = 45.0
    fall_hold_s: float = 0.2
    fall_ref_margin_m: float = 0.2
    fall_ref_tilt_deg: float = 30.0
    limit_margin_rad: float = 0.05
    limit_hold_s: float = 0.1
    check_nan: bool = True
    on_trip: str = "stop"

    def __post_init__(self):
        if self.on_trip not in ("stop", "hold"):
            raise ValueError("guards.on_trip must be 'stop' or 'hold'")


@dataclass
class GuardEvent:
    """One guard trip.

    Attributes:
        guard: ``fall`` | ``nan`` | ``limit`` | ``timeout`` | ``sonic_termination``.
        code: ``ErrorCode`` value string (``ROBOT_FELL``, ``TRACKING_FAULT``, ``TIMEOUT``).
        message: human-readable detail.
        step: control step (since reset) at which it fired.
        time_s: ``step * 0.02``.

    Example:
        >>> e = GuardEvent("nan", "TRACKING_FAULT", "NaN in action", 3, 0.06)
        >>> e.to_error()["code"], e.as_dict()["guard"]
        ('TRACKING_FAULT', 'nan')
    """

    guard: str
    code: str
    message: str
    step: int
    time_s: float

    def as_dict(self) -> dict:
        """Plain dict (JSON-safe).

        Example:
            >>> GuardEvent("fall", "ROBOT_FELL", "z", 1, 0.02).as_dict()["code"]
            'ROBOT_FELL'
        """
        return asdict(self)

    def to_error(self) -> dict:
        """The structured ``ErrorInfo`` (as a dict) for this event (stage ``tracking``).

        Example:
            >>> GuardEvent("timeout", "TIMEOUT", "sim budget 1 s", 50, 1.0).to_error()["retryable"]
            True
        """
        info = make_error(ErrorCode(self.code), self.message, stage="tracking",
                          detail={"guard": self.guard, "step": self.step, "time_s": self.time_s})
        return info.model_dump(mode="json")


def tilt_deg(quat_wxyz: np.ndarray) -> float:
    """Angle (deg) between the body z axis of a wxyz quaternion and world z.

    Example:
        >>> import numpy as np
        >>> round(tilt_deg(np.array([np.cos(np.pi / 8), np.sin(np.pi / 8), 0, 0])), 1)   # 45 deg roll
        45.0
    """
    w, x, y, z = (float(v) for v in quat_wxyz)
    n = w * w + x * x + y * y + z * z
    zz = 1.0 - 2.0 * (x * x + y * y) / (n if n > 0 else 1.0)  # R[2,2]
    return float(np.degrees(np.arccos(np.clip(zz, -1.0, 1.0))))


class GuardSet:
    """Stateful per-step evaluation of all guards (counters reset with :meth:`reset`).

    Args:
        cfg: :class:`GuardConfig`.

    Example:
        >>> import numpy as np
        >>> g = GuardSet(GuardConfig())
        >>> ok = dict(q=np.zeros(29), qd=np.zeros(29), root_pos=np.array([0, 0, 0.76]),
        ...           root_quat=np.array([1.0, 0, 0, 0]), action=np.zeros(29))
        >>> g.check(ok, step=1) is None
        True
        >>> bad = dict(ok, action=np.full(29, np.nan))
        >>> g.check(bad, step=2).guard
        'nan'
    """

    def __init__(self, cfg: GuardConfig | None = None):
        self.cfg = cfg or GuardConfig()
        self._fall_n = 0
        self._limit_n = 0
        self.tripped: GuardEvent | None = None

    def reset(self) -> None:
        """Clear counters and the latched event.

        Example:
            >>> g = GuardSet(); g.tripped = GuardEvent("nan", "TRACKING_FAULT", "x", 1, 0.02); g.reset()
            >>> g.tripped is None, g._fall_n
            (True, 0)
        """
        self._fall_n = 0
        self._limit_n = 0
        self.tripped = None

    def _event(self, guard: str, msg: str, step: int) -> GuardEvent:
        ev = GuardEvent(guard, _ERR[guard].value, msg, int(step), round(step * STEP_DT, 6))
        self.tripped = ev
        return ev

    def check(self, state: dict, step: int) -> GuardEvent | None:
        """Evaluate the guards on one step's state; return the first event (and latch it) or ``None``.

        Args:
            state: dict with ``q (29), qd (29), root_pos (3), root_quat (4, wxyz)`` and optional
                ``action (29)``, ``ref_root_pos (3)``, ``ref_root_quat (4)``.  Joint order MuJoCo.
            step: control step index since reset.

        Example:
            >>> import numpy as np
            >>> g = GuardSet(GuardConfig(limit_hold_s=0.0))
            >>> q = np.zeros(29); q[3] = 3.2                    # knee upper limit is 2.8798 rad
            >>> st = dict(q=q, qd=np.zeros(29), root_pos=np.array([0, 0, 0.76]), root_quat=np.array([1.0, 0, 0, 0]))
            >>> g.check(st, step=5).message[:30]
            'joint left_knee_joint beyond l'
        """
        c = self.cfg
        if c.check_nan:
            for k in ("action", "q", "qd", "root_pos", "root_quat"):
                v = state.get(k)
                if v is not None and not np.isfinite(np.asarray(v, dtype=np.float64)).all():
                    return self._event("nan", f"non-finite values in {k}", step)
        z = float(state["root_pos"][2])
        tilt = tilt_deg(state["root_quat"])
        low, tilted = z < c.fall_z_m, tilt > c.fall_tilt_deg
        if state.get("ref_root_pos") is not None:
            low = low and float(state["ref_root_pos"][2]) - z > c.fall_ref_margin_m
        if state.get("ref_root_quat") is not None:
            tilted = tilted and tilt - tilt_deg(state["ref_root_quat"]) > c.fall_ref_tilt_deg
        if low or tilted:
            self._fall_n += 1
            if self._fall_n * STEP_DT > c.fall_hold_s:
                return self._event("fall", f"pelvis z {z:.3f} m / tilt {tilt:.1f} deg for "
                                           f"{self._fall_n * STEP_DT:.2f} s", step)
        else:
            self._fall_n = 0
        q = np.asarray(state["q"], dtype=np.float64)
        over = np.maximum(JOINT_LOWER - q, q - JOINT_UPPER)
        j = int(np.argmax(over))
        if over[j] > c.limit_margin_rad:
            self._limit_n += 1
            if self._limit_n * STEP_DT > c.limit_hold_s:
                from agentic_humanoids.schemas.g1 import G1_JOINT_NAMES

                return self._event("limit", f"joint {G1_JOINT_NAMES[j]} beyond limit by {over[j]:.3f} rad", step)
        else:
            self._limit_n = 0
        return None

    def sonic_termination(self, step: int) -> GuardEvent:
        """Record SONIC's own termination (the env auto-reset already happened) as ``ROBOT_FELL``.

        Example:
            >>> GuardSet().sonic_termination(40).code
            'ROBOT_FELL'
        """
        return self._event("sonic_termination", "SONIC tracking termination (anchor/end-effector height error "
                                                "> 0.25 m or tilt > 1 rad)", step)

    def timeout(self, step: int, what: str) -> GuardEvent:
        """Record a timeout (``what`` says which budget).

        Example:
            >>> GuardSet().timeout(100, "sim budget 2.0 s").code
            'TIMEOUT'
        """
        return self._event("timeout", f"timeout: {what}", step)
