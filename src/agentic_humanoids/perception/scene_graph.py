"""Scene-graph builder (issue 143): world-frame estimates -> foundation ``SceneGraph`` in ``robot_base``.

``robot_base`` is the yaw-only frame at the pelvis xy (z = 0 = ground) taken from the simulator pelvis pose at
capture time (user decision: simulator pelvis first; the perceived pelvis is the C3p ablation). ``distance_m`` is the
horizontal distance from the robot_base origin and ``bearing_deg = atan2(y, x)`` (left positive). Objects are sorted
by ``object_id`` so the JSON is deterministic. ``extents`` is an axis-aligned box size in ``robot_base`` for every backend
(``TargetEstimate.extents`` is already in robot_base: ``gt`` rotates the object-frame box, sensing backends take the
spread of the visible face points). ``visible_fraction`` comes from the estimate (1.0 for ``gt``). World coordinates of
each target are kept in ``PerceptionResult`` (re-grounding re-expresses them later in the measured pelvis frame).

``reachable`` (issue 143, from issue 037): for buttons it is the reachability **after the standard forward approach**,
i.e. :func:`motiongen.ik.reachable_set.button_reachability` of the tip at ``benchmark.standoff_m`` ahead with the
button's current lateral offset and height. The approach clips walk straight forward, so lateral offset is kept: a
button far to the side is reported unreachable, matching API-2's known limitation. ``None`` for other classes (tabletop
objects carry their own verdict in ``localize_tabletop``) and when the IK package cannot load.

Example:
    >>> import numpy as np
    >>> from agentic_humanoids.frames import Pose
    >>> from agentic_humanoids.perception.localize import TargetEstimate
    >>> est = TargetEstimate("button_1", "button", np.array([1.2, -0.3, 1.1]), np.array([-1.0, 0, 0]), "red",
    ...                      extents=np.array([0.0, 0.08, 0.08]))
    >>> g = build_scene_graph([est], Pose([0.0, 0.0, 0.76]), stamp_s=2.0)
    >>> o = g.objects[0]; o.centroid, round(o.distance_m, 3), round(o.bearing_deg, 1)
    ([1.2, -0.3, 1.1], 1.237, -14.0)
    >>> summarize(g)
    'button_1: red button, 1.24 m away, bearing -14 deg, height 1.10 m'
"""

from __future__ import annotations

import json

import numpy as np

from agentic_humanoids.common.errors import AHError, perception_failed
from agentic_humanoids.frames import Pose, make_robot_base, quat_yaw
from agentic_humanoids.perception.localize import TargetEstimate
from agentic_humanoids.schemas.scene import RobotSummary, SceneGraph, SceneObject


def _r(v, nd: int = 4) -> list[float]:
    return [round(float(x), nd) + 0.0 for x in np.asarray(v).reshape(-1)]


def build_scene_graph(estimates: list[TargetEstimate], pelvis_w: Pose, stamp_s: float, *,
                      reachability: bool = True) -> SceneGraph:
    """Express estimates in ``robot_base`` (from ``pelvis_w``) and wrap them into a ``SceneGraph``.

    Positions and normals are rotated from world; ``extents`` and ``visible_fraction`` are taken as they are.
    ``reachability=False`` leaves every ``reachable`` as ``None`` (no IK lookup).

    Example:
        >>> build_scene_graph([], Pose([0, 0, 0.76]), 0.0).robot.pelvis_height
        0.76
    """
    rb = make_robot_base(pelvis_w).inverse()
    objs = []
    for e in sorted(estimates, key=lambda x: x.object_id):
        c = rb.apply(e.position_w)
        n = None if e.normal_w is None else _r(rb.rotate(e.normal_w))
        objs.append(SceneObject(
            object_id=e.object_id, class_name=e.class_name, color_name=e.color_name, centroid=_r(c),
            extents=_r(np.abs(e.extents)), normal=n, distance_m=round(float(np.hypot(c[0], c[1])), 4),
            bearing_deg=round(float(np.degrees(np.arctan2(c[1], c[0]))), 2),
            reachable=button_reach_after_approach(c) if (reachability and e.class_name == "button") else None,
            visible_fraction=round(float(np.clip(e.visible_fraction, 0.0, 1.0)), 3)))
    robot = RobotSummary(pelvis_height=round(float(pelvis_w.pos[2]), 4), heading_rad=round(float(quat_yaw(pelvis_w.quat)), 4))
    return SceneGraph(stamp_s=float(stamp_s), objects=objs, robot=robot)


def button_reach_after_approach(centroid_rb) -> bool | None:
    """Issue 143 reachability of a button (``robot_base`` centroid) after the standard forward approach (issue 037).

    The tip is placed ``benchmark.standoff_m`` ahead (``configs/motiongen/ik.yaml``) with the button's lateral offset
    and height, and checked with ``button_reachability`` (right hand for y <= 0, mirrored left hand for y > 0).
    Returns ``None`` if the IK package cannot load.

    Example:
        >>> button_reach_after_approach([1.6, -0.2, 1.0]), button_reach_after_approach([1.6, -0.2, 1.5])
        (True, False)
    """
    try:
        from agentic_humanoids.motiongen.ik.config import default_config
        from agentic_humanoids.motiongen.ik.reachable_set import button_reachability
    except Exception:  # noqa: BLE001  (optional dependency path; perception must still run)
        return None
    c = np.asarray(centroid_rb, dtype=np.float64).reshape(3)
    tip = [default_config().benchmark.standoff_m, float(c[1]), float(c[2])]
    return bool(button_reachability(tip, "robot_base", "auto").reachable)


def summarize(graph: SceneGraph) -> str:
    """One line per object, for prompts and logs.

    Example:
        >>> summarize(SceneGraph(stamp_s=0.0))
        '(no objects)'
    """
    lines = []
    for o in graph.objects:
        col = f"{o.color_name} " if o.color_name else ""
        lines.append(f"{o.object_id}: {col}{o.class_name}, {o.distance_m:.2f} m away, bearing {o.bearing_deg:.0f} deg,"
                     f" height {o.centroid[2]:.2f} m")
    return "\n".join(lines) if lines else "(no objects)"


def to_json(graph: SceneGraph, max_bytes: int = 2048) -> str:
    """Compact JSON (``class`` alias); raises if larger than ``max_bytes`` (issue 143 bound).

    Example:
        >>> len(to_json(SceneGraph(stamp_s=0.0))) < 200
        True
    """
    s = json.dumps(graph.model_dump(mode="json", by_alias=True), separators=(",", ":"))
    if len(s.encode()) > max_bytes:
        raise ValueError(f"scene graph JSON is {len(s.encode())} B > {max_bytes} B")
    return s


def require_object(graph: SceneGraph, object_id: str):
    """Return the object or raise ``PERCEPTION_FAILED`` (what downstream does when perception found nothing).

    Example:
        >>> try:
        ...     require_object(SceneGraph(stamp_s=0.0), "button_1")
        ... except AHError as e:
        ...     e.code.value
        'PERCEPTION_FAILED'
    """
    for o in graph.objects:
        if o.object_id == object_id:
            return o
    raise AHError(perception_failed(f"object {object_id!r} not perceived", stage="perception",
                                    detail={"object_id": object_id, "available": graph.ids()}))
