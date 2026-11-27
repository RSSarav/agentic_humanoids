"""Punch detector (issue 160) from simulator state: the hand and an (optional) movable pad.

The pad is a box face with centre ``center``, outward normal ``normal`` (pointing at the robot) and face size
``size_yz`` (width, height). A step is a **hand hit** when the hand point is inside the face rectangle (grown by
``contact_m``), at most ``contact_m`` in front of the face (penetration counts), and its velocity INTO the pad
(``-normal``) is at least ``min_hand_speed_mps``. A **pad hit** is the pad centre pushed at least
``min_pad_displacement_m`` along ``-normal`` from its first recorded position (only when pad positions are given).
``hit`` = either. Thresholds: ``configs/sim/detectors.yaml`` ``punch`` (proposals). Pure numpy; any env.

Example:
    >>> import numpy as np
    >>> d = PunchDetector({"center": [0.5, 0.0, 1.2], "normal": [-1, 0, 0], "size_yz": [0.2, 0.3]})
    >>> for t in range(30):                                  # hand moves +x at 2 m/s towards the face at x = 0.5
    ...     _ = d.update(t, hand_pos=[0.2 + 0.04 * t, 0.0, 1.2], hand_vel=[2.0, 0, 0])
    >>> r = d.result(); r["hit"], r["hand_hit"], round(r["hit_time_s"], 2), round(r["max_speed_into_pad_mps"], 1)
    (True, True, 0.14, 2.0)
"""

from __future__ import annotations

import numpy as np

from .config import PunchDetectorConfig


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        raise ValueError("pad normal must be non-zero")
    return v / n


class PunchDetector:
    """Hand-vs-pad hit detector.

    Args:
        pad: ``{"center": (3,), "normal": (3,) outward, "size_yz": (width, height)}`` in world.
        cfg: thresholds. dt_s: control period.

    Example:
        >>> PunchDetector({"center": [0.5, 0, 1.2], "normal": [-2, 0, 0], "size_yz": [0.2, 0.3]}).n.tolist()
        [-1.0, 0.0, 0.0]
    """

    def __init__(self, pad: dict, cfg: PunchDetectorConfig | None = None, dt_s: float = 0.02) -> None:
        self.cfg = cfg or PunchDetectorConfig()
        self.dt = dt_s
        self.c = np.asarray(pad["center"], float)
        self.n = _unit(pad["normal"])
        up = np.array([0.0, 0.0, 1.0]) if abs(self.n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        self.u = _unit(np.cross(up, self.n))           # face width axis
        self.v = np.cross(self.n, self.u)              # face height axis
        self.half = 0.5 * np.asarray(pad.get("size_yz", (0.2, 0.3)), float)
        self.reset()

    def reset(self) -> None:
        """Clear the state.

        Example:
            >>> d = PunchDetector({"center": [0.5, 0, 1.2], "normal": [-1, 0, 0]}); d.reset(); d.result()["hit"]
            False
        """
        self.pad0: np.ndarray | None = None
        self.pad_disp = 0.0
        self.hand_hit_step: int | None = None
        self.pad_hit_step: int | None = None
        self.min_gap = np.inf
        self.max_speed = 0.0

    def face_coords(self, p) -> tuple[float, float, float]:
        """``(gap in front of the face, width offset, height offset)`` of point ``p`` (metres).

        Example:
            >>> d = PunchDetector({"center": [0.5, 0, 1.2], "normal": [-1, 0, 0]})
            >>> [round(x, 3) for x in d.face_coords([0.4, 0.05, 1.3])]
            [0.1, -0.05, 0.1]
        """
        r = np.asarray(p, float) - self.c
        return float(r @ self.n), float(r @ self.u), float(r @ self.v)

    def update(self, step: int, hand_pos, hand_vel, pad_pos=None) -> dict:
        """Consume one step; returns ``{gap_m, speed_into_pad_mps, hit}`` so far.

        Example:
            >>> d = PunchDetector({"center": [0.5, 0, 1.2], "normal": [-1, 0, 0]})
            >>> d.update(0, [0.49, 0, 1.2], [0.5, 0, 0])["hit"]          # touching, but too slow
            False
        """
        gap, a, b = self.face_coords(hand_pos)
        speed = float(-np.asarray(hand_vel, float) @ self.n)
        inside = abs(a) <= self.half[0] + self.cfg.contact_m and abs(b) <= self.half[1] + self.cfg.contact_m
        if inside:
            self.min_gap = min(self.min_gap, gap)
            self.max_speed = max(self.max_speed, speed)
        if (self.hand_hit_step is None and inside and gap <= self.cfg.contact_m
                and speed >= self.cfg.min_hand_speed_mps):
            self.hand_hit_step = step
        if pad_pos is not None:
            p = np.asarray(pad_pos, float)
            if self.pad0 is None:
                self.pad0 = p.copy()
            self.pad_disp = max(self.pad_disp, float(-(p - self.pad0) @ self.n))
            if self.pad_hit_step is None and self.pad_disp >= self.cfg.min_pad_displacement_m:
                self.pad_hit_step = step
        hit = self.hand_hit_step is not None or self.pad_hit_step is not None
        return {"gap_m": gap, "speed_into_pad_mps": speed, "hit": hit}

    def result(self) -> dict:
        """``{hit, hand_hit, pad_hit, hit_time_s, min_gap_m, max_speed_into_pad_mps, pad_displacement_m, thresholds}``.

        Example:
            >>> sorted(PunchDetector({"center": [0.5, 0, 1.2], "normal": [-1, 0, 0]}).result())[:3]
            ['hand_hit', 'hit', 'hit_time_s']
        """
        steps = [s for s in (self.hand_hit_step, self.pad_hit_step) if s is not None]
        return {"hit": bool(steps), "hand_hit": self.hand_hit_step is not None, "pad_hit": self.pad_hit_step is not None,
                "hit_time_s": min(steps) * self.dt if steps else None,
                "min_gap_m": float(self.min_gap) if np.isfinite(self.min_gap) else None,
                "max_speed_into_pad_mps": self.max_speed, "pad_displacement_m": self.pad_disp,
                "thresholds": self.cfg.model_dump()}
