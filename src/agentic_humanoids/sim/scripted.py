"""Scripted kinematic "hand" paths for scene smoke tests (141 grasp, 066 drop, 067.1 push, 067.2 proxy drop).

A :class:`HandScript` is a piecewise-linear path of a kinematic probe (time in seconds from the first control step)
plus an optional grasp window. The builders below derive paths from a scene's object poses, so the same scripts run
in Isaac (``scene_runner``) and in unit tests. Times/speeds are config-free test choices documented per builder.

Example:
    >>> s = grasp_lift_script([0.8, 0.0, 0.91], top_z=0.96)
    >>> s.grasp_active(2.0), s.grasp_active(3.5), [round(v, 3) for v in s.pos(4.6)]
    (False, True, [0.8, 0.0, 1.13])
    >>> s.duration_s
    9.0
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

PARK = (0.0, 0.0, -20.0)        # probe parking pose (env-local, below the ground, kinematic so no contact response)


@dataclass
class HandScript:
    """Piecewise-linear probe path.

    Attributes:
        times: (K,) increasing waypoint times (s).
        points: (K, 3) waypoint positions (env-local world).
        grasp_window: (t_open, t_close) or None.
        kind: script name (for logs).
        meta: extra numbers (release point, etc.).

    Example:
        >>> HandScript([0, 2], [[0, 0, 0], [0, 0, 1]], (0.5, 1.0)).pos(1.0).tolist()
        [0.0, 0.0, 0.5]
    """

    times: np.ndarray
    points: np.ndarray
    grasp_window: tuple[float, float] | None = None
    kind: str = "none"
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.times = np.asarray(self.times, float)
        self.points = np.asarray(self.points, float).reshape(-1, 3)

    @property
    def duration_s(self) -> float:
        """Time of the last waypoint.

        Example:
            >>> HandScript([0, 2], [[0, 0, 0], [0, 0, 1]]).duration_s
            2.0
        """
        return float(self.times[-1])

    def pos(self, t: float) -> np.ndarray:
        """Probe position at time ``t`` (clamped to the first/last waypoint).

        Example:
            >>> HandScript([0, 1], [[0, 0, 0], [1, 0, 0]]).pos(5.0).tolist()
            [1.0, 0.0, 0.0]
        """
        return np.array([np.interp(t, self.times, self.points[:, i]) for i in range(3)])

    def vel(self, t: float) -> np.ndarray:
        """Probe velocity at time ``t`` (segment slope; 0 outside the path).

        Example:
            >>> HandScript([0, 1], [[0, 0, 0], [1, 0, 0]]).vel(0.5).tolist()
            [1.0, 0.0, 0.0]
        """
        i = int(np.searchsorted(self.times, t, side="right")) - 1
        if i < 0 or i >= len(self.times) - 1:
            return np.zeros(3)
        dt = self.times[i + 1] - self.times[i]
        return (self.points[i + 1] - self.points[i]) / dt if dt > 0 else np.zeros(3)

    def grasp_active(self, t: float) -> bool:
        """True inside the grasp window.

        Example:
            >>> HandScript([0, 1], [[0, 0, 0], [1, 0, 0]], (0.2, 0.4)).grasp_active(0.3)
            True
        """
        return self.grasp_window is not None and self.grasp_window[0] <= t < self.grasp_window[1]


def idle_script() -> HandScript:
    """Probe parked for the whole run.

    Example:
        >>> idle_script().pos(5.0).tolist()
        [0.0, 0.0, -20.0]
    """
    return HandScript([0.0, 1.0], [PARK, PARK], None, "idle")


def grasp_lift_script(obj_pos, top_z: float, gap_m: float = 0.02, lift_m: float = 0.15, settle_s: float = 2.0,
                      hold_s: float = 2.0) -> HandScript:
    """Descend above the object, attach (window opens), lift ``lift_m``, hold ``hold_s``, lower back, release, leave.

    Timeline (s): parked until ``settle_s``; 1 s descend from 0.4 m above; window opens at +1.0; 0.3 s still;
    1 s lift; ``hold_s`` hold; 1 s lower; 0.2 s still, release; 0.1 s still; 1 s retreat up.

    Example:
        >>> s = grasp_lift_script([0.8, 0, 0.91], top_z=0.96)
        >>> s.grasp_window
        (3.0, 7.5)
    """
    o = np.asarray(obj_pos, float)
    g = np.array([o[0], o[1], top_z + gap_m])
    up, high = g + [0, 0, 0.4], g + [0, 0, lift_m]
    t0 = settle_s
    times = [0.0, t0 - 0.01, t0, t0 + 1.0, t0 + 1.3, t0 + 2.3, t0 + 2.3 + hold_s, t0 + 3.3 + hold_s, t0 + 3.6 + hold_s,
             t0 + 4.6 + hold_s, t0 + 5.0 + hold_s]
    pts = [PARK, PARK, up, g, g, high, high, g, g, up, up]
    return HandScript(times, pts, (t0 + 1.0, t0 + 3.5 + hold_s), "grasp_lift",
                      {"lift_m": lift_m, "hold_s": hold_s})


def pass_by_script(obj_pos, top_z: float, offset_m: float = 0.10, half_size: float = 0.05,
                   settle_s: float = 2.0) -> HandScript:
    """Grasp window open the whole time while the probe sweeps past the object ``offset_m`` from its side surface
    (expected: no attach).

    Example:
        >>> s = pass_by_script([0.8, 0, 0.91], top_z=0.96, offset_m=0.1, half_size=0.03)
        >>> round(float(s.pos(3.0)[1]), 3), s.grasp_active(3.0)
        (0.13, True)
    """
    o = np.asarray(obj_pos, float)
    z = (top_z + o[2]) / 2
    y = o[1] + half_size + offset_m
    a, b = np.array([o[0] - 0.3, y, z]), np.array([o[0] + 0.3, y, z])
    t0 = settle_s
    return HandScript([0.0, t0 - 0.01, t0, t0 + 3.0, t0 + 4.0], [PARK, PARK, a, b, b], (t0, t0 + 4.0), "pass_by",
                      {"offset_m": offset_m})


def carry_drop_script(ball_pos, radius_m: float, drop_center_xy, drop_height_z: float, gap_m: float = 0.02,
                      settle_s: float = 2.0, carry_z: float | None = None) -> HandScript:
    """Pick a ball from above, carry it over ``drop_center_xy`` and release with the ball centre at ``drop_height_z``.

    Example:
        >>> s = carry_drop_script([0.8, 0.3, 0.79], 0.04, [0.75, -0.45], 0.312)
        >>> round(s.meta["release_t"], 2), [round(v, 3) for v in s.meta["release_ball_center"]]
        (8.35, [0.75, -0.45, 0.312])
    """
    b = np.asarray(ball_pos, float)
    off = radius_m + gap_m                           # palm above the ball centre
    g = b + [0, 0, off]
    cz = carry_z if carry_z is not None else max(b[2], drop_height_z) + 0.25 + off
    lift = np.array([g[0], g[1], cz])
    over = np.array([drop_center_xy[0], drop_center_xy[1], cz])
    rel = np.array([drop_center_xy[0], drop_center_xy[1], drop_height_z + off])
    t0 = settle_s
    times = [0.0, t0 - 0.01, t0, t0 + 1.0, t0 + 1.3, t0 + 2.3, t0 + 4.3, t0 + 6.3, t0 + 6.4, t0 + 7.4]
    pts = [PARK, PARK, g + [0, 0, 0.3], g, g, lift, over, rel, rel, rel + [0, 0, 0.3]]
    return HandScript(times, pts, (t0 + 1.0, t0 + 6.35), "carry_drop",
                      {"release_t": t0 + 6.35, "release_ball_center": (rel - [0, 0, off]).tolist()})


def push_script(ball_pos, radius_m: float, direction, push_m: float = 0.3, speed_mps: float = 1.0,
                probe_half_m: float = 0.04, settle_s: float = 2.0) -> HandScript:
    """Kinematic push through the ball along ``direction`` (contact moves the ball about ``push_m``).

    Example:
        >>> s = push_script([0.3, 0, 0.07], 0.07, [1, 0, 0])
        >>> [round(v, 3) for v in s.pos(2.5)]
        [0.04, 0.0, 0.07]
    """
    b = np.asarray(ball_pos, float)
    d = np.asarray(direction, float)
    d = d / np.linalg.norm(d)
    start = b - d * (radius_m + probe_half_m + 0.15)
    contact = b - d * (radius_m + probe_half_m)
    end = contact + d * push_m
    t0 = settle_s
    t1 = t0 + 0.5
    t2 = t1 + 0.15 / speed_mps
    t3 = t2 + push_m / speed_mps
    return HandScript([0.0, t0 - 0.01, t0, t1, t2, t3, t3 + 0.5, t3 + 0.51], [PARK, PARK, start, start, contact, end,
                                                                               end, PARK], None, "push",
                      {"push_m": push_m})
