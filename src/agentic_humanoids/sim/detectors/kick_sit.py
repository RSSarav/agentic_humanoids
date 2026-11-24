"""Kick (067.1) and seated (067.2) detectors from simulator state.

* :class:`KickDetector`: ``kicked`` iff the ball centre moved >= ``min_displacement_m`` in the HORIZONTAL plane along the
  kick direction (its z component is dropped and the rest renormalised; with no usable horizontal direction, the
  horizontal displacement magnitude is used) from its first recorded position. Vertical motion never counts: a
  floating ball that is nudged and then falls (the motion-placed kick ball) must not be reported as kicked.
* :class:`SeatedDetector`: a step is "seated" when the pelvis is over the seat (xy inside the seat rectangle, tested in
  the SEAT's own yawed frame, grown by ``xy_margin_m``), 0 <= pelvis z - seat top <= reference pelvis height above the
  seat + ``height_margin_m``, pelvis speed <= ``max_speed_mps`` and, when a seat force is measured, force >=
  ``min_seat_force_n``; ``seated`` iff such a run lasts >= ``min_seated_s``. The reference height is the seated
  reference pelvis origin above the seat top (``build_sit(...).extras["pelvis_above_seat_ref_m"]``, from the Sit motion);
  without one, ``fallback_pelvis_above_seat_m`` is used.

Example:
    >>> import numpy as np
    >>> k = KickDetector(direction=[1, 0, 0])
    >>> for t in range(50):
    ...     _ = k.update(t, np.array([0.3 + 0.01 * max(t - 20, 0), 0, 0.07]), np.zeros(3))
    >>> r = k.result(); r["kicked"], round(r["displacement_m"], 2)
    (True, 0.29)
    >>> s = SeatedDetector({"center_xy": [-0.3, 0.0], "yaw": 0.0, "size_xy": [0.42, 0.45], "top_z": 0.45,
    ...                     "pelvis_above_seat_ref_m": 0.166})
    >>> for t in range(80):
    ...     _ = s.update(t, np.array([-0.3, 0.0, 0.56]))
    >>> s.result()["seated"], s.result()["seat_time_s"], round(s.result()["max_pelvis_above_seat_m"], 3)
    (True, 1.6, 0.196)
"""

from __future__ import annotations

import numpy as np

from .config import KickDetectorConfig, SitDetectorConfig


def horizontal_direction(direction, min_norm: float = 1e-3) -> np.ndarray | None:
    """Unit horizontal kick direction ``[dx, dy, 0]`` (z dropped, renormalised); None if absent or (nearly) vertical.

    Example:
        >>> horizontal_direction([0.408, 0.541, -0.736]).round(3).tolist()
        [0.602, 0.798, 0.0]
        >>> horizontal_direction([0.0, 0.0, -1.0]) is None, horizontal_direction(None) is None
        (True, True)
    """
    if direction is None:
        return None
    d = np.asarray(direction, float).reshape(-1)
    n = float(np.linalg.norm(d[:2]))
    return None if n < min_norm else np.array([d[0] / n, d[1] / n, 0.0])


class KickDetector:
    """Ball displacement detector (horizontal plane only).

    Args:
        direction: kick direction (2 or 3 components; z is ignored) or None for the horizontal displacement magnitude.
        cfg: threshold.
        dt_s: control period.

    Example:
        >>> KickDetector(direction=[2, 0, -5]).d.tolist()
        [1.0, 0.0, 0.0]
    """

    def __init__(self, direction=None, cfg: KickDetectorConfig | None = None, dt_s: float = 0.02) -> None:
        self.cfg = cfg or KickDetectorConfig()
        self.d = horizontal_direction(direction)
        self.dt = dt_s
        self.reset()

    def reset(self) -> None:
        """Clear the state.

        Example:
            >>> k = KickDetector(); k.reset(); k.result()['kicked']
            False
        """
        self.p0: np.ndarray | None = None
        self.disp = 0.0
        self.max_speed = 0.0
        self.first_move: int | None = None

    def update(self, step: int, ball_pos, ball_vel) -> dict:
        """Consume one step; returns ``{displacement_m}`` (horizontal, along the direction when one is set).

        Example:
            >>> k = KickDetector([1, 0, 0]); _ = k.update(0, [0, 0, 0.5], [0, 0, 0])
            >>> k.update(1, [0.2, 0, 0.07], [1, 0, 0])           # 0.43 m of fall does not count
            {'displacement_m': 0.2}
        """
        p = np.asarray(ball_pos, float)
        if self.p0 is None:
            self.p0 = p.copy()
        dp = p - self.p0
        disp = float(dp[:2] @ self.d[:2]) if self.d is not None else float(np.linalg.norm(dp[:2]))
        self.disp = max(self.disp, disp)
        self.max_speed = max(self.max_speed, float(np.linalg.norm(ball_vel)))
        if self.first_move is None and np.linalg.norm(dp) > 0.005:
            self.first_move = step
        return {"displacement_m": disp}

    def result(self) -> dict:
        """``{kicked, displacement_m, max_speed_mps, first_move_time_s, direction_xy, thresholds}``.

        Example:
            >>> sorted(KickDetector().result())[:3]
            ['direction_xy', 'displacement_m', 'first_move_time_s']
        """
        return {"kicked": bool(self.disp >= self.cfg.min_displacement_m), "displacement_m": self.disp,
                "max_speed_mps": self.max_speed,
                "first_move_time_s": None if self.first_move is None else self.first_move * self.dt,
                "direction_xy": None if self.d is None else self.d[:2].tolist(),
                "thresholds": self.cfg.model_dump()}


class SeatedDetector:
    """Pelvis-on-seat detector (seat rectangle in its own frame, reference-derived height limit).

    Args:
        seat: ``{center_xy (2,), yaw, size_xy (depth, width), top_z, pelvis_above_seat_ref_m (optional)}`` — the seat
            slab (``build_sit(...).extras["seat_box"]`` plus ``extras["pelvis_above_seat_ref_m"]``; see :meth:`from_spec`).
        cfg: thresholds.
        dt_s: control period.

    Example:
        >>> s = SeatedDetector({"center_xy": [0.2, 0.2], "yaw": 0.0, "size_xy": [0.4, 0.4], "top_z": 0.45})
        >>> round(s.max_above_m, 3)
        0.196
    """

    def __init__(self, seat: dict, cfg: SitDetectorConfig | None = None, dt_s: float = 0.02) -> None:
        self.cfg = cfg or SitDetectorConfig()
        self.center = np.asarray(seat["center_xy"], float)[:2]
        self.yaw = float(seat.get("yaw", 0.0))
        self.half = np.asarray(seat["size_xy"], float)[:2] / 2
        self.top_z = float(seat["top_z"])
        ref = seat.get("pelvis_above_seat_ref_m")
        self.ref_above_m = float(self.cfg.fallback_pelvis_above_seat_m if ref is None else ref)
        self.max_above_m = self.ref_above_m + self.cfg.height_margin_m
        self.dt = dt_s
        self.reset()

    @classmethod
    def from_spec(cls, spec, cfg: SitDetectorConfig | None = None, dt_s: float = 0.02) -> SeatedDetector:
        """Detector for a sit ``SceneSpec`` (``extras["seat_box"]``, else derived from the chair's seat part).

        Example:
            >>> from agentic_humanoids.sim.scenes import build_scene
            >>> d = SeatedDetector.from_spec(build_scene("sit"))
            >>> d.center.round(3).tolist(), d.half.round(3).tolist(), d.top_z
            ([-0.3, 0.0], [0.21, 0.225], 0.45)
        """
        ex = spec.extras
        seat = dict(ex["seat_box"]) if "seat_box" in ex else None
        if seat is None:                                     # older plans: the chair's seat part
            chair = next(o for o in spec.objects if o.class_name == "chair")
            part = next(p for p in chair.parts if p.name == "seat")
            seat = {"center_xy": list(chair.pos[:2]), "yaw": chair.yaw, "size_xy": list(part.size[:2]),
                    "top_z": ex["seat_top_z"]}
        seat.setdefault("pelvis_above_seat_ref_m", ex.get("pelvis_above_seat_ref_m"))
        return cls(seat, cfg, dt_s)

    def reset(self) -> None:
        """Clear the state.

        Example:
            >>> s = SeatedDetector({"center_xy": [0, 0], "size_xy": [0.4, 0.4], "top_z": 0.45}); s.reset()
            >>> s.result()['seated']
            False
        """
        self.prev: np.ndarray | None = None
        self.run = self.best = 0
        self.first: int | None = None
        self.run_start = 0

    def seat_local_xy(self, pelvis_pos) -> np.ndarray:
        """Pelvis xy in the seat frame (x = seat depth axis = chair facing, y = width axis).

        Example:
            >>> s = SeatedDetector({"center_xy": [1.0, 0.0], "yaw": np.pi / 2, "size_xy": [0.4, 0.4], "top_z": 0.4})
            >>> s.seat_local_xy([1.0, 0.1, 0.5]).round(3).tolist()
            [0.1, 0.0]
        """
        dxy = np.asarray(pelvis_pos, float)[:2] - self.center
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        return np.array([c * dxy[0] + s * dxy[1], -s * dxy[0] + c * dxy[1]])

    def is_seated_step(self, pelvis_pos, speed: float, seat_force_n: float | None) -> bool:
        """Instantaneous seated test (see module docstring).

        Example:
            >>> s = SeatedDetector({"center_xy": [0.2, 0.2], "size_xy": [0.4, 0.4], "top_z": 0.45})
            >>> s.is_seated_step([0.2, 0.2, 0.55], 0.0, None), s.is_seated_step([0.2, 0.2, 0.70], 0.0, None)
            (True, False)
        """
        p = np.asarray(pelvis_pos, float)
        over = bool(np.all(np.abs(self.seat_local_xy(p)) <= self.half + self.cfg.xy_margin_m))
        h = p[2] - self.top_z
        low = 0.0 <= h <= self.max_above_m
        force_ok = seat_force_n is None or seat_force_n >= self.cfg.min_seat_force_n
        return over and low and speed <= self.cfg.max_speed_mps and force_ok

    def update(self, step: int, pelvis_pos, pelvis_vel=None, seat_force_n: float | None = None) -> dict:
        """Consume one step (velocity by finite difference when ``pelvis_vel`` is None).

        Example:
            >>> SeatedDetector({"center_xy": [0.2, 0.2], "size_xy": [0.4, 0.4], "top_z": 0.45}).update(0, [0.2, 0.2, 1.0])
            {'seated_step': False}
        """
        p = np.asarray(pelvis_pos, float)
        if pelvis_vel is None:
            v = 0.0 if self.prev is None else float(np.linalg.norm(p - self.prev) / self.dt)
        else:
            v = float(np.linalg.norm(pelvis_vel))
        self.prev = p
        ok = self.is_seated_step(p, v, seat_force_n)
        if ok:
            if self.run == 0:
                self.run_start = step
            self.run += 1
            if self.run > self.best:
                self.best = self.run
            if self.first is None and self.run * self.dt >= self.cfg.min_seated_s - 1e-9:
                self.first = self.run_start
        else:
            self.run = 0
        return {"seated_step": ok}

    def result(self) -> dict:
        """``{seated, seat_time_s, first_seated_time_s, max_pelvis_above_seat_m, pelvis_above_seat_ref_m, thresholds}``.

        Example:
            >>> SeatedDetector({"center_xy": [0.2, 0.2], "size_xy": [0.4, 0.4], "top_z": 0.45}).result()['seat_time_s']
            0.0
        """
        t = self.best * self.dt
        return {"seated": bool(t >= self.cfg.min_seated_s - 1e-9), "seat_time_s": round(t, 6),
                "first_seated_time_s": None if self.first is None else self.first * self.dt,
                "max_pelvis_above_seat_m": self.max_above_m, "pelvis_above_seat_ref_m": self.ref_above_m,
                "thresholds": self.cfg.model_dump()}
