"""Squat detector (issue 161) from simulator pelvis height.

``squatted`` iff the pelvis origin went at least ``min_drop_m`` below its standing height (the first recorded height,
unless ``standing_z`` is given) or below an explicit ``target_z``; ``recovered`` iff, after the lowest point, the
pelvis stayed within ``recover_margin_m`` of the standing height for ``recover_hold_s``. ``success`` = both. Falls
are reported by the tracker's guards, not here: a fallen robot never recovers, so it is never a success.
Thresholds: ``configs/sim/detectors.yaml`` ``squat`` (proposals). Pure numpy; any env.

Example:
    >>> import numpy as np
    >>> d = SquatDetector()
    >>> z = np.concatenate([np.full(20, 0.79), np.linspace(0.79, 0.30, 50), np.linspace(0.30, 0.79, 50), np.full(40, 0.79)])
    >>> for t, zz in enumerate(z):
    ...     _ = d.update(t, [0.0, 0.0, zz])
    >>> r = d.result(); r["success"], round(r["drop_m"], 2), round(r["recover_time_s"], 2)
    (True, 0.49, 2.76)
"""

from __future__ import annotations

import numpy as np

from .config import SquatDetectorConfig


class SquatDetector:
    """Pelvis-height squat detector.

    Args:
        cfg: thresholds. dt_s: control period. standing_z: standing pelvis height (default: first update).
        target_z: absolute pelvis height the squat must reach (default: standing - ``min_drop_m``).

    Example:
        >>> SquatDetector(standing_z=0.79).bottom_limit()
        0.64
    """

    def __init__(self, cfg: SquatDetectorConfig | None = None, dt_s: float = 0.02, standing_z: float | None = None,
                 target_z: float | None = None) -> None:  # fmt: skip
        self.cfg = cfg or SquatDetectorConfig()
        self.dt = dt_s
        self._standing0, self.target_z = standing_z, target_z
        self.reset()

    def reset(self) -> None:
        """Clear the state.

        Example:
            >>> d = SquatDetector(); d.reset(); d.result()["success"]
            False
        """
        self.standing_z = self._standing0
        self.min_z = np.inf
        self.min_step: int | None = None
        self.reached_step: int | None = None
        self.run = 0
        self.recover_step: int | None = None

    def bottom_limit(self) -> float | None:
        """Pelvis height that counts as squatted (None before the standing height is known).

        Example:
            >>> SquatDetector(target_z=0.4).bottom_limit()
            0.4
        """
        if self.target_z is not None:
            return float(self.target_z)
        return None if self.standing_z is None else round(float(self.standing_z) - self.cfg.min_drop_m, 6)

    def update(self, step: int, pelvis_pos) -> dict:
        """Consume one step; returns ``{pelvis_z, squatted, recovered}`` so far.

        Example:
            >>> d = SquatDetector(); d.update(0, [0, 0, 0.79])
            {'pelvis_z': 0.79, 'squatted': False, 'recovered': False}
        """
        z = float(np.asarray(pelvis_pos, float)[2])
        if self.standing_z is None:
            self.standing_z = z
        if z < self.min_z:
            self.min_z, self.min_step = z, step
            self.run, self.recover_step = 0, None  # a new low point restarts the recovery window
        lim = self.bottom_limit()
        if self.reached_step is None and lim is not None and z <= lim:
            self.reached_step = step
        if self.reached_step is not None and self.recover_step is None:
            if z >= self.standing_z - self.cfg.recover_margin_m:
                self.run += 1
                if self.run * self.dt >= self.cfg.recover_hold_s - 1e-9:
                    self.recover_step = step
            else:
                self.run = 0
        return {"pelvis_z": z, "squatted": self.reached_step is not None, "recovered": self.recover_step is not None}

    def result(self) -> dict:
        """``{success, squatted, recovered, standing_z, min_z, drop_m, bottom_time_s, recover_time_s, thresholds}``.

        Example:
            >>> sorted(SquatDetector().result())[:3]
            ['bottom_time_s', 'drop_m', 'min_z']
        """
        sq, rec = self.reached_step is not None, self.recover_step is not None
        has = self.standing_z is not None and np.isfinite(self.min_z)
        return {"success": bool(sq and rec), "squatted": sq, "recovered": rec, "standing_z": self.standing_z,
                "min_z": float(self.min_z) if has else None,
                "drop_m": float(self.standing_z - self.min_z) if has else None,
                "bottom_time_s": None if self.min_step is None else self.min_step * self.dt,
                "recover_time_s": None if self.recover_step is None else self.recover_step * self.dt,
                "target_z": self.target_z, "thresholds": self.cfg.model_dump()}
