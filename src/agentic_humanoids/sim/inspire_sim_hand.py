"""A simulated Inspire hand with the real hand's read/write API, so real-robot hand code runs unchanged in sim.

:class:`SimInspireHand` answers both interfaces the real code uses:

* field level (``scripts/real/robot/inspire_hand.py`` ``Hand``, used by ``hand_skill.py``: ``power/pinch/tripod/hook/
  clamp`` staged closes, ``held_when`` and the contact stop): ``read("angle_act")``, ``write("angle_set", [6])``,
  ``clear_errors()``, ``snapshot()``, ``name``, ``spec``, ``moved``;
* register level (``real.gripper.InspireHand(transport, cfg)``): ``read(addr, n)``, ``write(addr, values)``.

Behind it is a *plant* (``hold_registers(side, regs)``, ``measured_registers(side)``, ``force_registers(side)``): in
Isaac :class:`agentic_humanoids.sim.inspire_isaac.InspireFingerDriver` (PD targets on the articulated fingers, forces
from the contact sensor); in tests :class:`KinematicInspirePlant`. :meth:`SimInspireHand.step` (called every control
step by the driver) moves the commanded angles toward ``angle_set`` at ``speed_set`` (1000 = full stroke in
``full_stroke_s``, as the real hand) and refreshes ``angle_act`` / ``force_act``.

Example (kinematic plant, an object stops the index at register 300):
    >>> cfg = _cfg()
    >>> h = SimInspireHand(KinematicInspirePlant(cfg, block={"right": {3: 300}}), "right", cfg)
    >>> h.write("angle_set", [0, 0, 0, 0, 200, 0]); h.step(2.0); h.read("angle_act")
    [0, 0, 0, 300, 200, 0]
    >>> h.read(1546, 6) == h.read("angle_act"), h.read("force_act")[3] > 0
    (True, True)
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from .inspire_registers import REGISTERS

if TYPE_CHECKING:  # pydantic-free at run time: scripts/real/sim/sim_robot.py imports this module
    from .inspire_hand import InspireHandConfig

#: register addresses of the RH56DFTP (``scripts/real/robot/inspire_hand.py`` WORD_FIELDS / BYTE_FIELDS)
WORD_FIELDS = {"pos_set": 1474, "angle_set": 1486, "force_set": 1498, "speed_set": 1522, "pos_act": 1534,
               "angle_act": 1546, "force_act": 1582, "current": 1594}  # fmt: skip
BYTE_FIELDS = {"err": 1606, "status": 1612, "temp": 1618}
REG_HAND_ID, REG_CLEAR_ERROR, REG_FORCE_CALIBRATE = 1000, 1004, 1009


def _cfg() -> InspireHandConfig:
    """The repository's hand config (doctests; needs pydantic, unlike the rest of this module)."""
    from .inspire_hand import InspireHandConfig

    return InspireHandConfig.from_yaml()


class KinematicInspirePlant:
    """Test plant: fingers sit at their held register at once; ``block={side: {register_index: angle}}`` puts an
    object there (the finger stops at ``angle`` and reads a force that grows by ``force_step`` per read while held past
    it, as on the real hand).

    Example:
        >>> p = KinematicInspirePlant(_cfg(), block={"left": {0: 500}})
        >>> p.hold_registers("left", [0] * 6); p.measured_registers("left")[:2], p.force_registers("left")[0]
        ([500, 0], 60)
    """

    def __init__(self, cfg: InspireHandConfig, block: dict | None = None, force_step: int = 60) -> None:
        self.cfg, self.block, self.force_step = cfg, block or {}, force_step
        self._held = {s: list(cfg.open_registers) for s in ("left", "right")}
        self._force = {s: [0] * 6 for s in ("left", "right")}

    def hold_registers(self, side: str, regs: Any) -> None:
        """PD target of ``side`` (6 registers)."""
        self._held[side] = [int(round(v)) for v in regs]

    def measured_registers(self, side: str) -> list[int]:
        """Finger angles reached (blocked fingers stop at their object)."""
        out = list(self._held[side])
        for i, a in self.block.get(side, {}).items():
            out[i] = max(out[i], a)
        return out

    def force_registers(self, side: str) -> list[int]:
        """Force registers: rising while a blocked finger is held past its object, 0 otherwise."""
        for i in range(6):
            a = self.block.get(side, {}).get(i)
            self._force[side][i] = self._force[side][i] + self.force_step if a is not None and self._held[side][i] < a else 0
        return list(self._force[side])


class SimInspireHand:
    """One simulated RH56DFTP hand over a plant (module docstring).

    Args:
        plant: object with ``hold_registers``, ``measured_registers``, ``force_registers``.
        side: ``left`` / ``right``.
        cfg: :class:`InspireHandConfig`.
        hand_id: value of register 1000.

    Example:
        >>> cfg = _cfg()
        >>> h = SimInspireHand(KinematicInspirePlant(cfg), "left", cfg); h.name, h.spec, h.read("angle_act")
        ('left', 'sim:left', [1000, 1000, 1000, 1000, 1000, 0])
    """

    def __init__(self, plant: Any, side: str, cfg: InspireHandConfig, hand_id: int = 1) -> None:
        self.plant, self.side, self.cfg = plant, side, cfg
        self.name, self.spec, self.kind, self.moved = side, f"sim:{side}", "sim", False
        self.regs = [0] * 2000
        self.regs[REG_HAND_ID] = hand_id
        act = plant.measured_registers(side)
        self._set_words("angle_set", act)
        self._set_words("angle_act", act)
        self._set_words("speed_set", [1000] * 6)
        self._set_words("force_set", [500] * 6)
        self._cmd = np.asarray(act, float)  # angle the plant is commanded to now (paced toward angle_set)
        self.clears = 0
        self._stop = np.full(6, np.nan)  # force stop: angle latched when force_act reached force_set

    # ---------------------------------------------------------------- registers
    def _words(self, field: str) -> list[int]:
        a = WORD_FIELDS[field]
        return list(self.regs[a : a + 6])

    def _set_words(self, field: str, values: Any) -> None:
        a = WORD_FIELDS[field]
        self.regs[a : a + 6] = [int(v) for v in values]

    def read(self, what: str | int, n: int = 6) -> list[int]:
        """``read(field)`` (6 values, as ``Hand.read``) or ``read(addr, n)`` (registers, as ``ModbusTCP.read``).

        Example:
            >>> cfg = _cfg(); h = SimInspireHand(KinematicInspirePlant(cfg), "right", cfg)
            >>> h.read("force_act"), h.read(1000, 1)
            ([0, 0, 0, 0, 0, 0], [1])
        """
        if isinstance(what, str):
            if what in WORD_FIELDS:
                return self._words(what)
            a = BYTE_FIELDS[what]
            return list(self.regs[a : a + 6])
        return list(self.regs[int(what) : int(what) + int(n)])

    def write(self, what: str | int, values: Any) -> None:
        """``write(field, 6 values)`` or ``write(addr, values)``; an ``angle_set`` write starts a move.

        Example:
            >>> cfg = _cfg(); h = SimInspireHand(KinematicInspirePlant(cfg), "right", cfg)
            >>> h.write(1486, [500] * 6); h.step(1.0); h.read("angle_act")
            [500, 500, 500, 500, 500, 500]
        """
        vals = [int(v) for v in values]
        addr = WORD_FIELDS[what] if isinstance(what, str) and what in WORD_FIELDS else what
        if isinstance(addr, str):
            raise KeyError(f"read-only or unknown field {what!r}")
        if addr == REG_CLEAR_ERROR:
            self.clears += 1
            self.regs[BYTE_FIELDS["err"] : BYTE_FIELDS["err"] + 6] = [0] * 6
            return
        self.regs[addr : addr + len(vals)] = vals
        if addr == WORD_FIELDS["angle_set"]:
            self.moved = True

    def read_words(self, addr: int, n: int) -> list[int]:
        """Protocol-object API of ``inspire_hand.py`` (``Hand.proto``)."""
        return self.read(addr, n)

    def write_words(self, addr: int, values: Any) -> None:
        """Protocol-object API of ``inspire_hand.py`` (``Hand.proto``)."""
        self.write(addr, values)

    def clear_errors(self) -> None:
        """Clear latched faults (none are simulated).

        Example:
            >>> cfg = _cfg(); h = SimInspireHand(KinematicInspirePlant(cfg), "right", cfg)
            >>> h.clear_errors(); h.clears
            1
        """
        self.write(REG_CLEAR_ERROR, [1])

    def snapshot(self) -> dict[str, list[int]]:
        """Same keys as ``Hand.snapshot``.

        Example:
            >>> cfg = _cfg(); sorted(SimInspireHand(KinematicInspirePlant(cfg), "right", cfg).snapshot())[:2]
            ['angle_act', 'current']
        """
        return {f: self.read(f) for f in ("angle_act", "force_act", "current", "err", "status", "temp")}

    def close(self) -> None:
        """Nothing to close (API parity)."""

    # ---------------------------------------------------------------- dynamics
    def step(self, dt: float) -> None:
        """Advance ``dt`` seconds: pace the command toward ``angle_set`` (``-1`` = hold) at ``speed_set``, hold it on the
        plant, read back ``angle_act`` (= ``pos_act``), ``force_act`` and the status bytes. A finger whose last
        ``force_act`` reached its ``force_set`` does not close further, and backs off above it (the real hand's force stop;
        status 3).

        Example:
            >>> cfg = _cfg(); h = SimInspireHand(KinematicInspirePlant(cfg), "right", cfg)
            >>> h.write("angle_set", [0] * 6); h.step(0.2); h.read("angle_act")[0]   # speed 1000: 250 per 0.2 s
            750
            >>> h = SimInspireHand(KinematicInspirePlant(cfg, block={"right": {3: 600}}), "right", cfg)
            >>> h.write("force_set", [120] * 6); h.write("angle_set", [0] * 6)
            >>> for _ in range(40): h.step(0.01)
            >>> held = h.plant._held["right"][3]; h.step(0.2)
            >>> h.plant._held["right"][3] == held, h.read("status")[3]   # force_set reached: the command stops closing
            (True, 3)
            >>> h.write("angle_set", [1000] * 6); h.step(0.2); h.plant._held["right"][3] > held   # opening still moves
            True
        """
        goal = np.asarray(self._words("angle_set"), float)
        goal = np.where(goal < 0, self._cmd, goal)
        rate = np.asarray(self._words("speed_set"), float) / 1000.0 * 1000.0 / self.cfg.full_stroke_s
        move = np.clip(goal - self._cmd, -rate * dt, rate * dt)
        # FORCE_SET, as the real hand ("the finger stops moving when its force exceeds force_set"): a closing finger
        # whose force_act has reached force_set stops where it is - the angle it had then (latched) - and does not
        # press further. The sim finger is a position servo whose command runs ahead of a blocked finger, so freezing
        # the command alone is not a stop (measured: the thumb then climbed to 2x force_set): above force_set the
        # command backs off (proportional to the excess, at most the stroke rate) but never past the latched stop
        # angle, so the finger holds there like the real non-backdrivable drive. Opening is never blocked and
        # clears the latch.
        force = np.asarray(self._words("force_act"), float)
        fset = np.maximum(np.asarray(self._words("force_set"), float), 1.0)
        act = np.asarray(self._words("angle_act"), float)
        closing = goal < self._cmd
        over = closing & (force >= fset)
        self._stop = np.where(~closing, np.nan, np.where(over & np.isnan(self._stop), act, self._stop))
        room = np.maximum(np.nan_to_num(self._stop, nan=-1e9) - self._cmd, 0.0)
        back = np.minimum(rate * dt * np.clip(force / fset - 1.0, 0.0, 1.0), room)
        move = np.where(over, back, move)
        self._cmd = self._cmd + move
        self.plant.hold_registers(self.side, self._cmd)
        act = self.plant.measured_registers(self.side)
        force = self.plant.force_registers(self.side)
        self._set_words("angle_act", act)
        self._set_words("pos_act", act)
        self._set_words("force_act", force)
        st = []
        for i in range(len(REGISTERS)):
            if force[i] >= self._words("force_set")[i]:
                st.append(3)  # force reached
            elif abs(goal[i] - act[i]) < 1.0:
                st.append(2)  # position reached
            else:
                st.append(1 if goal[i] < act[i] else 0)
        a = BYTE_FIELDS["status"]
        self.regs[a : a + 6] = st
