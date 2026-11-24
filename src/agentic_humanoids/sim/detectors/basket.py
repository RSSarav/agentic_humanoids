"""Basket placement detector (issue 087).

Release time ``t_r`` = the first step at which the attachment grasp (141) stops holding the ball (attached True ->
False). Success iff for every step in ``[t_r, t_r + window_s]`` the ball is not attached and its centre is inside
the basket inner AABB (066 ground truth) shrunk by the ball radius in x, y and at the floor (``top_open``: the volume
above the rim counts, so a ball falling into the basket is inside), and the speed at ``t_r + window_s`` is below
``max_final_speed_mps``. A ball that leaves the volume after release fails even if it re-enters.

Example:
    >>> import numpy as np
    >>> aabb = [[0.6, -0.6, 0.012], [0.9, -0.3, 0.162]]
    >>> det = BasketDetector(aabb, ball_radius_m=0.04)
    >>> for k in range(150):                       # carried, released at step 10 above the centre, then at rest
    ...     z = 0.312 if k < 10 else 0.052
    ...     _ = det.update(BasketState(k, np.array([0.75, -0.45, z]), np.zeros(3), attached=k < 10))
    >>> r = det.result(); r["success"], r["release_time_s"], r["in_basket_time_s"]
    (True, 0.2, 2.02)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import BasketDetectorConfig


@dataclass
class BasketState:
    """One control step: ball centre (3,), ball linear velocity (3,), attached flag.

    Example:
        >>> BasketState(0, np.zeros(3), np.zeros(3)).attached
        False
    """

    step: int
    ball_pos: np.ndarray
    ball_vel: np.ndarray
    attached: bool = False


class BasketDetector:
    """Stateful basket detector (see module docstring).

    Args:
        inner_aabb: [[xmin, ymin, zmin], [xmax, ymax, zmax]] world (zmin = basket floor top).
        ball_radius_m: ball radius.
        cfg: thresholds.
        dt_s: control period.

    Example:
        >>> BasketDetector([[0, 0, 0], [0.3, 0.3, 0.15]], 0.04).lo.round(3).tolist()
        [0.04, 0.04, 0.037]
    """

    def __init__(self, inner_aabb, ball_radius_m: float, cfg: BasketDetectorConfig | None = None,
                 dt_s: float = 0.02) -> None:
        self.cfg = cfg or BasketDetectorConfig()
        lo, hi = np.asarray(inner_aabb[0], float), np.asarray(inner_aabb[1], float)
        r = ball_radius_m
        self.lo = np.array([lo[0] + r, lo[1] + r, lo[2] + r - self.cfg.floor_tolerance_m])
        self.hi = np.array([hi[0] - r, hi[1] - r, np.inf if self.cfg.top_open else hi[2] - r])
        self.dt, self.r = dt_s, r
        self.reset()

    def reset(self) -> None:
        """Clear the state.

        Example:
            >>> d = BasketDetector([[0, 0, 0], [0.3, 0.3, 0.15]], 0.04); d.reset(); d.result()['released']
            False
        """
        self.prev_attached = False
        self.release_step: int | None = None
        self.inside_run = 0
        self.ok = True
        self.exited = False
        self.entered = False
        self.final_speed: float | None = None
        self.window_done = False

    def inside(self, p: np.ndarray) -> bool:
        """Ball centre inside the shrunk AABB.

        Example:
            >>> BasketDetector([[0, 0, 0], [0.3, 0.3, 0.15]], 0.04).inside(np.array([0.039, 0.15, 0.05]))
            False
        """
        p = np.asarray(p, float)
        return bool(np.all(p >= self.lo) and np.all(p <= self.hi))

    def update(self, s: BasketState) -> dict:
        """Consume one step; returns ``{released, inside, window_done}``.

        Example:
            >>> d = BasketDetector([[0, 0, 0], [0.3, 0.3, 0.15]], 0.04)
            >>> d.update(BasketState(0, np.array([0.15, 0.15, 0.3]), np.zeros(3), attached=True))
            {'released': False, 'inside': True, 'window_done': False}
        """
        ins = self.inside(s.ball_pos)
        if self.release_step is None and self.prev_attached and not s.attached:
            self.release_step = s.step
        self.prev_attached = bool(s.attached)
        if self.release_step is not None and not self.window_done:
            if ins and not s.attached and self.ok:
                self.inside_run += 1
                self.entered = True
            else:
                self.exited |= self.entered and not ins
                self.ok = False
            if (s.step - self.release_step) * self.dt >= self.cfg.window_s - 1e-9:
                self.window_done = True
                self.final_speed = float(np.linalg.norm(s.ball_vel))
        return {"released": self.release_step is not None, "inside": ins, "window_done": self.window_done}

    def result(self) -> dict:
        """``BasketResult``: success, released, release_time_s, in_basket_time_s, final_speed_mps,
        exited_after_entry, thresholds.

        Example:
            >>> BasketDetector([[0, 0, 0], [0.3, 0.3, 0.15]], 0.04).result()['success']
            False
        """
        speed_ok = self.final_speed is not None and self.final_speed < self.cfg.max_final_speed_mps
        success = self.release_step is not None and self.window_done and self.ok and speed_ok
        return {"success": bool(success), "released": self.release_step is not None,
                "release_time_s": None if self.release_step is None else self.release_step * self.dt,
                "in_basket_time_s": round(self.inside_run * self.dt, 6), "final_speed_mps": self.final_speed,
                "exited_after_entry": bool(self.exited), "thresholds": self.cfg.model_dump()}
