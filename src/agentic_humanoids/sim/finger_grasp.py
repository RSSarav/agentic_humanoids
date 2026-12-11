"""Physics finger grasp (``grasp_mode: physics``) - the pure state machine.

With the articulated Dex3 hands (tracking ``hand_model: dex3``, :mod:`.dex3_hand`) the object is NOT attached: it is a
free PhysX rigid body with gravity on, held only by the contact and friction of the fingers. This machine only decides
WHEN the fingers close / open and REPORTS whether an object is held:

* the grasp window opens -> command ``close`` (the fingers ramp to the close pose and stop where they touch);
* the window closes (release / place) -> command ``open``;
* ``held`` = the fingers are closing or closed, the finger links carry at least ``physics.contact_min_n`` of contact
  force, and the object's centre lies in the hand box ``physics.region_palm_m`` (palm frame, y mirrored for the left
  hand). It is a report for detectors and banners; it never moves the object.

Events (``GraspEvent``, ``grasp_mode="physics"``): ``close``, ``open``, ``held``, ``lost``.

Example:
    >>> import numpy as np
    >>> from agentic_humanoids.frames import Pose
    >>> from agentic_humanoids.sim.grasp import GraspConfig
    >>> g = FingerGrasp(GraspConfig(grasp_mode="physics"), {"cube": ("box", (0.06, 0.06, 0.06))})
    >>> palm, cube = Pose([0.5, 0.0, 0.95]), {"cube": Pose([0.585, 0.06, 0.95])}
    >>> g.update(0, True, palm, cube, 0.0)[1], g.held
    ('close', None)
    >>> [e.kind for e in g.update(1, True, palm, cube, 3.0)[0]], g.held
    (['held'], 'cube')
    >>> ev, cmd = g.update(2, False, palm, cube, 3.0); [e.kind for e in ev], cmd, g.held
    (['open', 'lost'], 'open', None)
"""

from __future__ import annotations

from typing import Any

import numpy as np

from agentic_humanoids.frames import Pose

from .grasp import GraspConfig, GraspEvent, in_region, surface_distance


class FingerGrasp:
    """Close / open commands and the held report of one hand (see module docstring).

    Args:
        cfg: grasp config (``physics_region_palm_m``, ``physics_contact_min_n``).
        objects: graspable ``object_id -> (shape, size)``.
        side: hand (``left`` mirrors the region's y).

    Example:
        >>> FingerGrasp(GraspConfig(), {}).closing
        False
    """

    def __init__(self, cfg: GraspConfig, objects: dict[str, tuple[str, Any]], side: str = "right") -> None:
        self.cfg, self.objects, self.side = cfg, dict(objects), side
        self.closing = False
        self.held: str | None = None
        self.held_steps = 0
        self.close_step: int | None = None

    def candidates(self, palm_pose: Pose, obj_poses: dict[str, Pose]) -> list[tuple[float, str, np.ndarray]]:
        """Objects whose centre is in the hand box, nearest first: ``(distance to the palm point, id, centre in palm)``.

        Example:
            >>> g = FingerGrasp(GraspConfig(), {"cube": ("box", (0.06, 0.06, 0.06))})
            >>> [c[1] for c in g.candidates(Pose([0, 0, 0]), {"cube": Pose([0.08, 0.05, 0.0])})]
            ['cube']
        """
        inv = palm_pose.inverse()
        out = []
        for oid in self.objects:
            if oid not in obj_poses:
                continue
            c = inv.apply(obj_poses[oid].pos)
            if in_region(c, self.side, self.cfg.physics_region_palm_m):
                out.append((float(np.linalg.norm(c)), oid, c))
        return sorted(out, key=lambda t: t[0])

    def update(self, step: int, active: bool, palm_pose: Pose, obj_poses: dict[str, Pose],
               finger_contact_n: float) -> tuple[list[GraspEvent], str | None]:
        """One control step: returns ``(events, command)`` with command ``"close"``, ``"open"`` or None.

        Example:
            >>> g = FingerGrasp(GraspConfig(), {"cube": ("box", (0.06, 0.06, 0.06))})
            >>> g.update(0, False, Pose([0, 0, 0]), {"cube": Pose([0.08, 0.05, 0.0])}, 0.0)
            ([], None)
        """
        ev: list[GraspEvent] = []
        cmd = None
        if active and not self.closing:
            self.closing, self.close_step, cmd = True, step, "close"
            near = self._nearest(palm_pose, obj_poses)
            if near is not None:
                ev.append(self._event(step, "close", near, palm_pose, obj_poses))
        elif not active and self.closing:
            self.closing, cmd = False, "open"
            ev.append(self._event(step, "open", self.held or self._nearest(palm_pose, obj_poses) or "", palm_pose, obj_poses))
        held = None
        if self.closing and finger_contact_n >= self.cfg.physics_contact_min_n:
            c = self.candidates(palm_pose, obj_poses)
            held = c[0][1] if c else None
        if held != self.held:
            if self.held is not None:
                ev.append(self._event(step, "lost", self.held, palm_pose, obj_poses))
            if held is not None:
                ev.append(self._event(step, "held", held, palm_pose, obj_poses))
            self.held, self.held_steps = held, 0
        if held is not None:
            self.held_steps += 1
        return ev, cmd

    def _nearest(self, palm_pose: Pose, obj_poses: dict[str, Pose]) -> str | None:
        d = {k: surface_distance(palm_pose.pos, *self.objects[k], obj_poses[k]) for k in self.objects if k in obj_poses}
        return min(d, key=d.get) if d else None

    def _event(self, step: int, kind: str, oid: str, palm_pose: Pose, obj_poses: dict[str, Pose]) -> GraspEvent:
        if oid not in obj_poses:
            return GraspEvent(step, kind, oid, float("nan"), 0.0, grasp_mode="physics", rule="fingers")
        c = palm_pose.inverse().apply(obj_poses[oid].pos)
        dist = surface_distance(palm_pose.pos, *self.objects[oid], obj_poses[oid])
        return GraspEvent(step, kind, oid, round(float(dist), 5), 0.0, grasp_mode="physics", rule="fingers",
                          obj_in_palm_m=np.round(c, 5).tolist())
