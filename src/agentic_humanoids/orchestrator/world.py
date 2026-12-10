"""Build and refresh the :class:`~agentic_humanoids.schemas.world_state.WorldState` from a pick runtime (plan M4).

``world_state(sim)`` reads the runtime's live object poses (``sim.objects()``), the scene's containers
(``spec.extras["containers"]``, or the single ``basket_inner_aabb`` of 083 as ``basket``), the attachment grasp
(``sim.attached()`` + ``sim.side``) and the pelvis. An object is ``in_container`` when its oriented box lies inside the
container's inner volume (:meth:`agentic_humanoids.sim.detectors.ContainerRestDetector.inside`; no rest requirement:
the sort detector decides success). ``scene_version`` increments on every refresh. Object poses here are the
simulator's ground truth (privileged); a perception backend would fill the same model.

Example (CPU kinematic fake, sort scene):
    >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
    >>> from agentic_humanoids.orchestrator.pick.fakes import KinematicPickRuntime
    >>> from agentic_humanoids.orchestrator.pick.scenes import sort_scene
    >>> pcfg = load_pick_config()
    >>> sim = KinematicPickRuntime(pcfg, sort_scene(pcfg, 0))
    >>> ws = world_state(sim); sorted(ws.containers), ws.held(), ws.scene_version
    (['bucket_blue', 'bucket_green', 'bucket_red'], None, 1)
    >>> ws.objects["cube_red"].color, ws.objects["cube_red"].in_container, world_state(sim, ws).scene_version
    ('red', None, 2)
"""

from __future__ import annotations

from typing import Any

import numpy as np

from agentic_humanoids.schemas.api import PoseModel
from agentic_humanoids.schemas.world_state import WorldContainer, WorldObject, WorldState

__all__ = ["world_state", "containers_of"]


def containers_of(spec: Any) -> dict[str, dict[str, Any]]:
    """``{id: {"inner_aabb", "color"}}`` of a scene (``extras["containers"]``, else the 083 ``basket``).

    Example:
        >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
        >>> from agentic_humanoids.orchestrator.pick.scenes import task_scene
        >>> list(containers_of(task_scene(load_pick_config(), "t083")))
        ['basket']
    """
    ex = getattr(spec, "extras", None) or {}
    if ex.get("containers"):
        return {k: {"inner_aabb": v["inner_aabb"], "color": v.get("color")} for k, v in ex["containers"].items()}
    if ex.get("basket_inner_aabb") is not None:
        b = next((o for o in spec.objects if o.object_id == "basket"), None)
        return {"basket": {"inner_aabb": ex["basket_inner_aabb"], "color": None if b is None else b.color_name}}
    return {}


def world_state(sim: Any, prev: WorldState | None = None) -> WorldState:
    """WorldState of a pick runtime now (module docstring); ``prev`` keeps its facts and bumps its version.

    Example:
        >>> world_state.__name__
        'world_state'
    """
    from agentic_humanoids.sim.detectors import ContainerRestDetector
    from agentic_humanoids.sim.grasp import primitive_half_extents

    conts = containers_of(sim.spec)
    held = sim.attached() if hasattr(sim, "attached") else None
    side = getattr(sim, "side", "right")
    objs: dict[str, WorldObject] = {}
    for oid, o in sim.objects().items():
        p = np.asarray(o["pos"], dtype=np.float64)
        q = np.asarray(o.get("quat", [1.0, 0.0, 0.0, 0.0]), dtype=np.float64)
        half = primitive_half_extents(o["shape"], o["size"])
        inside = None
        if held != oid:
            inside = next((c for c, v in conts.items() if ContainerRestDetector(v["inner_aabb"], half).inside(p, q)), None)
        objs[oid] = WorldObject(object_id=oid, class_name=o.get("class_name") or "object", color=o.get("color_name"),
                                pos=[round(float(v), 5) for v in p], quat_wxyz=[float(v) for v in q], in_container=inside,
                                held_by=side if held == oid else None)  # fmt: skip
    pel = sim.pelvis_pose()
    ws = WorldState(holding={"left": held if (held and side == "left") else None, "right": held if (held and side == "right") else None},
                    robot_pose_world=PoseModel(pos=[float(v) for v in pel.pos], quat_wxyz=[float(v) for v in pel.quat]),
                    objects=objs, containers={k: WorldContainer(object_id=k, color=v.get("color"), inner_aabb=v["inner_aabb"]) for k, v in conts.items()},
                    scene_version=(prev.scene_version + 1) if prev is not None else 1,
                    last_reference_id=None if prev is None else prev.last_reference_id)  # fmt: skip
    ws.facts = ws.derive_facts()
    return ws
