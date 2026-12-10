"""Multi-container helpers of the ``engineered_place`` kind (plan M5): which container a ``place`` request means.

The place executor (``orchestrator.pick.place_exec``) asks :func:`container_inner_aabb` for the inner box of the
requested container, in this order:

1. ``scene.extras["containers"][req.object_id]["inner_aabb"]`` (the sort scene: one entry per bucket);
2. ``scene.extras["basket_inner_aabb"]`` (the single basket of 083 / M0b: unchanged behaviour);
3. the request target ± ``half_m`` in x / y, from ``floor_z`` up to the target height (no scene geometry).

A scene that lists ``containers`` but not the requested id answers ``unknown_container`` (no silent fallback onto a
wrong bucket).

Example:
    >>> from agentic_humanoids.schemas import SkillRequest
    >>> ex = {"containers": {"bucket_red": {"inner_aabb": [[0.2, -0.5, 0.51], [0.4, -0.3, 0.66]]}}}
    >>> container_inner_aabb(SkillRequest(skill_id="place", object_id="bucket_red"), ex, 0.1, 0.0)
    ([[0.2, -0.5, 0.51], [0.4, -0.3, 0.66]], 'containers', None)
    >>> container_inner_aabb(SkillRequest(skill_id="place", object_id="bucket_pink"), ex, 0.1, 0.0)[2]
    'unknown_container'
    >>> container_inner_aabb(SkillRequest(skill_id="place", object_id="basket"), {"basket_inner_aabb": [[0, 0, 0], [1, 1, 1]]}, 0.1, 0.0)[1]
    'basket_inner_aabb'
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["container_inner_aabb"]


def container_inner_aabb(req: Any, extras: dict | None, half_m: float, floor_z: float) -> tuple[list | None, str | None, str | None]:
    """``(inner_aabb | None, source, error_reason | None)`` for a place request (module docstring).

    Example:
        >>> from agentic_humanoids.schemas import SkillRequest
        >>> r = SkillRequest(skill_id="place", object_id="x", target={"position": [0.5, 0.0, 0.3], "frame": "world"})
        >>> container_inner_aabb(r, {}, 0.1, 0.0)
        ([[0.4, -0.1, 0.0], [0.6, 0.1, 0.3]], 'target', None)
        >>> container_inner_aabb(SkillRequest(skill_id="place"), {}, 0.1, 0.0)
        (None, None, 'no_container')
    """
    ex = extras or {}
    conts = ex.get("containers")
    if conts:
        c = conts.get(req.object_id)
        if c is None:
            return None, None, "unknown_container"
        return [list(map(float, c["inner_aabb"][0])), list(map(float, c["inner_aabb"][1]))], "containers", None
    if ex.get("basket_inner_aabb") is not None:
        return ex["basket_inner_aabb"], "basket_inner_aabb", None
    if req.target is None:
        return None, None, "no_container"
    t = req.target
    c = np.asarray(t.to_world() if t.frame == "world" else t.frame_pose_world.to_pose().apply(t.position), dtype=np.float64)
    hw = float(half_m)
    return ([[round(c[0] - hw, 6), round(c[1] - hw, 6), float(floor_z)], [round(c[0] + hw, 6), round(c[1] + hw, 6), round(float(c[2]), 6)]],
            "target", None)  # fmt: skip
