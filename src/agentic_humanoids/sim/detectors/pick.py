"""Picking success detector (issue 086), same ``update`` / ``result`` shape as the button detector (085).

Per control step it gets the object position (and lowest point), whether the hand touches it, and whether the
attachment grasp (141) holds it. ``lift = z - rest_z`` (rest z = the first update's z unless given: the object after
settle). A hold window is a run of consecutive steps with ``lift >= lift_m``, the object off the table (lowest point
> table top + clearance) and held (attached or hand contact); any dip below ``lift_m`` ends the window.
``success`` iff the longest window lasts >= ``hold_s``. ``dropped``: after the lift was reached the object went
below ``lift_m - hysteresis`` while nobody held it (lowering it while held and releasing it at rest is not a drop). ``grasp_mode``: "attach" if the object was attached during the
best window (or ever, when no window), "contact" for a physical-contact lift, else "none" - attachment-grasp
successes must be disclosed as such (ADR-08).

Note on the spec: 086 says a window "breaks below threshold - hysteresis", which would make its own scripted case
(g) (lift oscillating 9.5-10.5 cm) a success; to satisfy (g) the window needs ``lift >= lift_m`` throughout and the
hysteresis is used only for the drop decision.

Example:
    >>> import numpy as np
    >>> det = PickDetector(table_top_z=0.86)
    >>> for k in range(100):                         # 12 cm lift held 2 s while attached
    ...     z = 0.91 if k < 10 else 1.03
    ...     _ = det.update(PickState(k, np.array([0.5, 0, z]), obj_bottom_z=z - 0.05, attached=k >= 5))
    >>> r = det.result(); r["success"], r["grasp_mode"], round(r["max_lift_m"], 3), round(r["hold_time_s"], 2)
    (True, 'attach', 0.12, 1.8)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import PickDetectorConfig


@dataclass
class PickState:
    """One control step of pick-relevant sim state.

    Attributes:
        step: control step index.
        obj_pos: (3,) object centre, world.
        obj_bottom_z: lowest point of the object (None: off-table test skipped).
        hand_contact: a hand body touches the object.
        attached: the attachment grasp holds the object.

    Example:
        >>> PickState(0, np.array([0.5, 0, 0.9])).attached
        False
    """

    step: int
    obj_pos: np.ndarray
    obj_bottom_z: float | None = None
    hand_contact: bool = False
    attached: bool = False


class PickDetector:
    """Stateful pick detector (see module docstring).

    Args:
        cfg: thresholds.
        rest_z: object rest height (default: z of the first update).
        table_top_z: table top height for the off-table test (None: skipped).
        dt_s: control period.

    Example:
        >>> PickDetector(rest_z=0.9).rest_z
        0.9
    """

    def __init__(self, cfg: PickDetectorConfig | None = None, rest_z: float | None = None,
                 table_top_z: float | None = None, dt_s: float = 0.02) -> None:
        self.cfg = cfg or PickDetectorConfig()
        self.rest_z0, self.table_top_z, self.dt = rest_z, table_top_z, dt_s
        self.reset()

    def reset(self) -> None:
        """Clear the state (new episode).

        Example:
            >>> d = PickDetector(); d.reset(); d.result()['success']
            False
        """
        self.rest_z = self.rest_z0
        self.max_lift = 0.0
        self.first_lift_step: int | None = None
        self.run, self.run_attached = 0, False
        self.best, self.best_attached = 0, False
        self.ever_attached = self.ever_contact = self.dropped = False
        self.above = False          # lift reached and not yet back below lift_m - hysteresis
        self.n = 0

    def update(self, s: PickState) -> dict:
        """Consume one step; returns ``{lift_m, in_window, window_s}``.

        Example:
            >>> d = PickDetector(rest_z=0.9)
            >>> d.update(PickState(0, np.array([0.5, 0.0, 1.05]), attached=True))
            {'lift_m': 0.15000000000000002, 'in_window': True, 'window_s': 0.02}
        """
        z = float(np.asarray(s.obj_pos)[2])
        if self.rest_z is None:
            self.rest_z = z
        lift = z - self.rest_z
        self.max_lift = max(self.max_lift, lift)
        held = bool(s.attached or s.hand_contact)
        self.ever_attached |= bool(s.attached)
        self.ever_contact |= bool(s.hand_contact)
        if lift >= self.cfg.lift_m:
            self.above = True
            if self.first_lift_step is None:
                self.first_lift_step = s.step
        off = True
        if self.table_top_z is not None and s.obj_bottom_z is not None:
            off = s.obj_bottom_z > self.table_top_z + self.cfg.table_clearance_m
        if lift >= self.cfg.lift_m and off and held:
            self.run += 1
            self.run_attached |= bool(s.attached)
        else:
            self.run, self.run_attached = 0, False
        if self.run > self.best:
            self.best, self.best_attached = self.run, self.run_attached
        if self.above and lift < self.cfg.lift_m - self.cfg.hysteresis_m:
            self.dropped |= not held            # fell while free = drop; lowered while held = put down
            self.above = False
        self.n += 1
        return {"lift_m": lift, "in_window": self.run > 0, "window_s": self.run * self.dt}

    def result(self) -> dict:
        """``PickResult`` dict: success, max_lift_m, hold_time_s, attached, dropped, grasp_mode, first_lift_time_s,
        thresholds (echoed config).

        Example:
            >>> PickDetector().result()['grasp_mode']
            'none'
        """
        hold = self.best * self.dt
        success = hold >= self.cfg.hold_s - 1e-9
        if success:
            mode = "attach" if self.best_attached else "contact"
        else:
            mode = "attach" if self.ever_attached else ("contact" if self.ever_contact else "none")
        return {"success": bool(success), "max_lift_m": float(self.max_lift), "hold_time_s": float(hold),
                "attached": bool(self.ever_attached), "dropped": bool(self.dropped),
                "grasp_mode": mode,
                "first_lift_time_s": None if self.first_lift_step is None else self.first_lift_step * self.dt,
                "rest_z_m": self.rest_z, "thresholds": self.cfg.model_dump()}
