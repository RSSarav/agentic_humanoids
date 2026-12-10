"""Sort detector (plan M5): how many objects rest in the container of their colour.

Fed every control step with every object's pose, velocity and the held object. At :meth:`SortDetector.result` each
object gets one status:

* ``held`` - the attachment grasp still holds it;
* ``moving`` - not held and not yet settled (speed >= ``settle_speed_mps`` within the last ``settle_s``);
* ``correct`` - at rest inside the inner volume of a container of its colour (the rule of
  :class:`~.container.ContainerRestDetector`: oriented box inside the walls, above the floor, centre below the rim; any
  orientation, bounces allowed: only the rest pose counts);
* ``swapped`` - at rest inside a container of another colour;
* ``on_rim`` - at rest with its centre over an opening but not inside (on a rim / wall);
* ``dropped`` - was held at some point and now rests outside every container;
* ``not_placed`` - never held and outside every container (still on the table, or knocked off it).

``n_correct`` counts ``correct``; ``success`` = every object correct.

Example:
    >>> import numpy as np
    >>> det = SortDetector({"bucket_red": {"inner_aabb": [[0.2, -0.5, 0.51], [0.42, -0.28, 0.66]], "color": "red"}},
    ...                    {"cube_red": {"half_extents": (0.03, 0.03, 0.05), "color": "red"}})
    >>> for k in range(40):
    ...     _ = det.update(k, {"cube_red": (np.array([0.31, -0.39, 0.562]), np.array([1.0, 0, 0, 0]))}, {"cube_red": np.zeros(3)}, None)
    >>> r = det.result(); r["n_correct"], r["success"], r["per_object"]["cube_red"]["status"]
    (1, True, 'correct')
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .config import ContainerDetectorConfig, SortDetectorConfig
from .container import ContainerRestDetector

__all__ = ["SortDetector", "SORT_STATUSES"]

SORT_STATUSES = ("correct", "swapped", "on_rim", "dropped", "held", "moving", "not_placed")


class SortDetector:
    """Stateful per-object sort classification (module docstring).

    Args:
        containers: ``{id: {"inner_aabb": [[xmin, ymin, floor_top], [xmax, ymax, rim]], "color": str}}`` (world).
        objects: ``{id: {"half_extents": (3,), "color": str}}``.
        cfg: settle thresholds (``configs/sim/detectors.yaml`` ``sort``). container_cfg: wall / floor slack of the
            inside test (``container``). dt_s: control period.

    Example:
        >>> d = SortDetector({}, {"c": {"half_extents": (0.03, 0.03, 0.03), "color": "red"}}); d.result()["per_object"]["c"]["status"]
        'not_placed'
    """

    def __init__(self, containers: dict[str, dict], objects: dict[str, dict], cfg: SortDetectorConfig | None = None,
                 container_cfg: ContainerDetectorConfig | None = None, dt_s: float = 0.02) -> None:  # fmt: skip
        self.cfg = cfg or SortDetectorConfig()
        self.ccfg = container_cfg or ContainerDetectorConfig()
        self.dt = float(dt_s)
        self.containers = {k: dict(v) for k, v in containers.items()}
        self.objects = {k: dict(v) for k, v in objects.items()}
        # one geometry test per (object, container): ContainerRestDetector.inside / over_opening
        self._geo = {(o, c): ContainerRestDetector(v["inner_aabb"], self.objects[o]["half_extents"], self.ccfg, dt_s=self.dt)
                     for o in self.objects for c, v in self.containers.items()}  # fmt: skip
        self.reset()

    def reset(self) -> None:
        """Clear the per-object state.

        Example:
            >>> d = SortDetector({}, {"c": {"half_extents": (0.03, 0.03, 0.03)}}); d.reset(); d.slow_run["c"]
            0
        """
        self.slow_run = {o: 0 for o in self.objects}
        self.ever_held = {o: False for o in self.objects}
        self.held_now: str | None = None
        self.last: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.start: dict[str, np.ndarray] = {}
        self.n_steps = 0

    def update(self, step: int, poses: dict[str, tuple[Any, Any]], vels: dict[str, Any], held: str | None) -> dict[str, str]:
        """Consume one step: ``poses`` ``{id: (pos (3,), quat wxyz (4,))}``, ``vels`` ``{id: (3,)}``, ``held`` the held id.
        Returns the current status of every object.

        Example:
            >>> d = SortDetector({}, {"c": {"half_extents": (0.03, 0.03, 0.03)}})
            >>> d.update(0, {"c": (np.zeros(3), np.array([1.0, 0, 0, 0]))}, {"c": np.zeros(3)}, held="c")
            {'c': 'held'}
        """
        self.n_steps += 1
        self.held_now = held
        for o in self.objects:
            if o not in poses:
                continue
            p, q = np.array(poses[o][0], dtype=float), np.array(poses[o][1], dtype=float)
            self.start.setdefault(o, p.copy())
            self.last[o] = (p, q)
            if held == o:
                self.ever_held[o] = True
            speed = float(np.linalg.norm(np.asarray(vels.get(o, np.zeros(3)), float)))
            self.slow_run[o] = self.slow_run[o] + 1 if (held != o and speed < self.cfg.settle_speed_mps) else 0
        return {o: self.status(o)["status"] for o in self.objects}

    def status(self, o: str) -> dict[str, Any]:
        """``{status, container, moved_m}`` of object ``o`` now.

        Example:
            >>> SortDetector({}, {"c": {"half_extents": (0.03, 0.03, 0.03)}}).status("c")["status"]
            'not_placed'
        """
        moved = None if o not in self.last or o not in self.start else round(float(np.linalg.norm(self.last[o][0] - self.start[o])), 4)
        if self.held_now == o:
            return {"status": "held", "container": None, "moved_m": moved}
        if o not in self.last:
            return {"status": "not_placed", "container": None, "moved_m": None}
        p, q = self.last[o]
        settled = self.slow_run[o] * self.dt >= self.cfg.settle_s - 1e-9
        inside = [c for c in self.containers if self._geo[(o, c)].inside(p, q)]
        over = [c for c in self.containers if self._geo[(o, c)].over_opening(p)]
        if not settled:
            st, c = "moving", (inside or over or [None])[0]
        elif inside:
            c = inside[0]
            col = self.objects[o].get("color")
            st = "correct" if (col is not None and self.containers[c].get("color") == col) else "swapped"
        elif over:
            st, c = "on_rim", over[0]
        else:
            st, c = ("dropped" if self.ever_held[o] else "not_placed"), None
        return {"status": st, "container": c, "moved_m": moved}

    def result(self) -> dict[str, Any]:
        """``{success, n_correct, n_objects, counts, per_object, thresholds}``.

        Example:
            >>> SortDetector({}, {"c": {"half_extents": (0.03, 0.03, 0.03)}}).result()["counts"]["not_placed"]
            1
        """
        per = {o: self.status(o) for o in self.objects}
        counts = {s: sum(1 for v in per.values() if v["status"] == s) for s in SORT_STATUSES}
        n = len(per)
        return {"success": n > 0 and counts["correct"] == n, "n_correct": counts["correct"], "n_objects": n, "counts": counts,
                "per_object": per, "thresholds": self.cfg.model_dump() | {"wall_tol_m": self.ccfg.wall_tol_m, "floor_tol_m": self.ccfg.floor_tol_m}}  # fmt: skip
