"""Container placement detector: "placed" = the released object comes to REST inside the container's inner volume.

Release time ``t_r`` = the first step at which the attachment grasp stops holding the object (attached True -> False).
After it, every step the object counts as **inside** when its oriented bounding box (any orientation: the world
half extents are ``|R| @ half_extents``) lies within the inner walls in x and y (``wall_tol_m`` of slack for contact),
its lowest point is above the inner floor (``floor_tol_m`` of slack) and its centre is below the rim. It is **settled**
when its speed has stayed below ``settle_speed_mps`` for ``settle_s``. Bounces are allowed: only the rest pose counts.

* Success as soon as the object is settled inside (``reason: inside``).
* Settled outside is not final (an object resting on the fixed fingers or the rim may still fall in); at ``timeout_s``
  after release the detector stops with ``reason`` = ``still_moving`` (not settled), ``rim_resting`` (settled with its
  centre over the opening but not inside: on the rim / a wall, or held up by the hand) or ``bounced_out`` (settled
  outside the opening).

Unlike :class:`~.basket.BasketDetector` (the 087 rule: inside a box shrunk by one radius from the release step on), a
cube released near a wall that drops in, or one that tips onto its side on the floor, counts.

Example:
    >>> import numpy as np
    >>> aabb = [[0.21, -0.57, 0.012], [0.51, -0.27, 0.162]]
    >>> det = ContainerRestDetector(aabb, half_extents=(0.03, 0.03, 0.05))
    >>> for k in range(120):                       # carried, released at step 10, falls in, rests on the floor
    ...     z = 0.30 if k < 10 else max(0.062, 0.30 - 0.1 * (k - 10))
    ...     v = 0.0 if (k < 10 or z <= 0.062) else 5.0
    ...     _ = det.update(ContainerState(k, np.array([0.36, -0.42, z]), np.array([1.0, 0, 0, 0]), np.array([0, 0, -v]), attached=k < 10))
    >>> r = det.result(); r["success"], r["reason"], r["settle_time_s"]
    (True, 'inside', 0.54)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from agentic_humanoids.frames import quat_to_mat

from .config import ContainerDetectorConfig


@dataclass
class ContainerState:
    """One control step: object centre (3,), orientation (wxyz), linear velocity (3,), attached flag.

    Example:
        >>> ContainerState(0, np.zeros(3), np.array([1.0, 0, 0, 0]), np.zeros(3)).attached
        False
    """

    step: int
    pos: np.ndarray
    quat: np.ndarray
    vel: np.ndarray
    attached: bool = False


class ContainerRestDetector:
    """Stateful rest-inside detector (see module docstring).

    Args:
        inner_aabb: [[xmin, ymin, zmin], [xmax, ymax, zmax]] world (zmin = floor top, zmax = rim).
        half_extents: the object's half extents in its own frame (``sim.grasp.primitive_half_extents``).
        cfg: thresholds (``configs/sim/detectors.yaml`` ``container``).
        dt_s: control period.

    Example:
        >>> d = ContainerRestDetector([[0, 0, 0], [0.3, 0.3, 0.15]], (0.03, 0.03, 0.05))
        >>> d.inside(np.array([0.15, 0.15, 0.05]), np.array([1.0, 0, 0, 0])), d.inside(np.array([0.29, 0.15, 0.05]), np.array([1.0, 0, 0, 0]))
        (True, False)
    """

    def __init__(self, inner_aabb, half_extents, cfg: ContainerDetectorConfig | None = None, dt_s: float = 0.02) -> None:
        self.cfg = cfg or ContainerDetectorConfig()
        self.lo, self.hi = np.asarray(inner_aabb[0], float), np.asarray(inner_aabb[1], float)
        self.half = np.asarray(half_extents, float).reshape(3)
        self.dt = dt_s
        self.reset()

    def reset(self) -> None:
        """Clear the state.

        Example:
            >>> d = ContainerRestDetector([[0, 0, 0], [0.3, 0.3, 0.15]], (0.03, 0.03, 0.03)); d.reset(); d.result()["released"]
            False
        """
        self.prev_attached = False
        self.release_step: int | None = None
        self.slow_run = 0
        self.done = False
        self.success = False
        self.reason = "not_released"
        self.settle_step: int | None = None
        self.ever_inside = False
        self.inside_at_release: bool | None = None
        self.last: dict | None = None

    def world_half(self, quat) -> np.ndarray:
        """World axis-aligned half extents of the oriented object.

        Example:
            >>> d = ContainerRestDetector([[0, 0, 0], [0.3, 0.3, 0.15]], (0.03, 0.03, 0.05))
            >>> d.world_half(np.array([np.cos(np.pi / 4), np.sin(np.pi / 4), 0, 0])).round(3).tolist()   # on its side
            [0.03, 0.05, 0.03]
        """
        return np.abs(quat_to_mat(np.asarray(quat, float))) @ self.half

    def inside(self, pos, quat) -> bool:
        """Oriented box inside the inner walls, above the floor, centre below the rim.

        Example:
            >>> d = ContainerRestDetector([[0, 0, 0], [0.3, 0.3, 0.15]], (0.03, 0.03, 0.05))
            >>> d.inside(np.array([0.15, 0.15, 0.25]), np.array([1.0, 0, 0, 0]))     # above the rim
            False
        """
        p, h = np.asarray(pos, float), self.world_half(quat)
        c = self.cfg
        xy = np.all(p[:2] - h[:2] >= self.lo[:2] - c.wall_tol_m) and np.all(p[:2] + h[:2] <= self.hi[:2] + c.wall_tol_m)
        return bool(xy and p[2] - h[2] >= self.lo[2] - c.floor_tol_m and p[2] <= self.hi[2])

    def over_opening(self, pos) -> bool:
        """Centre over the opening footprint (any height).

        Example:
            >>> ContainerRestDetector([[0, 0, 0], [0.3, 0.3, 0.15]], (0.03, 0.03, 0.03)).over_opening([0.1, 0.1, 0.5])
            True
        """
        p = np.asarray(pos, float)
        return bool(np.all(p[:2] >= self.lo[:2]) and np.all(p[:2] <= self.hi[:2]))

    def update(self, s: ContainerState) -> dict:
        """Consume one step; returns ``{released, inside, settled, done}``.

        Example:
            >>> d = ContainerRestDetector([[0, 0, 0], [0.3, 0.3, 0.15]], (0.03, 0.03, 0.03))
            >>> d.update(ContainerState(0, np.array([0.15, 0.15, 0.3]), np.array([1.0, 0, 0, 0]), np.zeros(3), attached=True))
            {'released': False, 'inside': False, 'settled': False, 'done': False}
        """
        ins = self.inside(s.pos, s.quat)
        if self.release_step is None and self.prev_attached and not s.attached:
            self.release_step = s.step
            self.inside_at_release = ins
        self.prev_attached = bool(s.attached)
        settled = False
        if self.release_step is not None and not self.done:
            speed = float(np.linalg.norm(np.asarray(s.vel, float)))
            self.slow_run = self.slow_run + 1 if (speed < self.cfg.settle_speed_mps and not s.attached) else 0
            settled = self.slow_run * self.dt >= self.cfg.settle_s - 1e-9
            self.ever_inside |= ins
            self.last = {"pos": np.round(np.asarray(s.pos, float), 4).tolist(), "speed": round(speed, 4), "inside": ins,
                         "settled": settled, "over_opening": self.over_opening(s.pos)}  # fmt: skip
            t = (s.step - self.release_step) * self.dt
            if settled and ins:
                self.done, self.success, self.reason, self.settle_step = True, True, "inside", s.step
            elif t >= self.cfg.timeout_s - 1e-9:
                self.done = True
                if not settled:
                    self.reason = "still_moving"
                else:
                    self.reason = "rim_resting" if self.last["over_opening"] else "bounced_out"
                    self.settle_step = s.step
            else:
                self.reason = "pending"
        return {"released": self.release_step is not None, "inside": ins, "settled": settled, "done": self.done}

    def result(self) -> dict:
        """``{success, done, released, reason, release_time_s, settle_time_s, inside_at_release, ever_inside, final,
        thresholds}`` (``settle_time_s`` = time from release to the deciding step).

        Example:
            >>> ContainerRestDetector([[0, 0, 0], [0.3, 0.3, 0.15]], (0.03, 0.03, 0.03)).result()["reason"]
            'not_released'
        """
        st = None if (self.settle_step is None or self.release_step is None) else round((self.settle_step - self.release_step) * self.dt, 4)
        return {"success": bool(self.success), "done": bool(self.done), "released": self.release_step is not None, "reason": self.reason,
                "release_time_s": None if self.release_step is None else round(self.release_step * self.dt, 4), "settle_time_s": st,
                "inside_at_release": self.inside_at_release, "ever_inside": bool(self.ever_inside), "final": self.last,
                "half_extents": self.half.round(4).tolist(), "thresholds": self.cfg.model_dump()}  # fmt: skip
