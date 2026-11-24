"""Ground-truth object poses for perception's ``gt`` / ``oracle`` backends (ADR-14, issue 154; 065 step 4).

:class:`SceneGroundTruth` is the simulator's answer to "where is every object": per object its id, class, colour,
``instance_id`` and Isaac rigid-body prim paths, its pose / centroid / world AABB in the env-local **world** frame and in
**robot_base** (yaw-only pelvis frame at z = 0, ``frames`` 006), plus the robot pelvis pose and scene extras
(``table_top_z``, ``basket_inner_aabb``, ``seat_aabb``, ...).
:meth:`SceneGroundTruth.to_scene_graph` returns exactly the ``SceneGraph`` the ``gt`` backend must produce.

Segmentation: ``instance_id`` is the object's index in the scene spec (1..N, 0 reserved for background). It is NOT
bound to any Isaac semantic label or Replicator segmentation id. To label a segmentation output, match each segment's
prim path against ``prim_paths`` (:meth:`SceneGroundTruth.object_for_prim`: prefix match, so the ``/visuals`` child
of a link resolves too). Props live at ``/World/envs/env_<e>/Prop_<name>``; the button is the cap link of the
``ButtonScene`` articulation (``/World/envs/env_<e>/ButtonScene/button_cap``; the wall link ``button_base`` is listed in
``extras["static_prim_paths"]["button_wall"]``).
It is JSON-serialisable (``save_json`` / ``load_json``, schema ``sim_gt/1``) so perception can run as a separate
batch process. Live poses come from ``scene_handle.PropSceneHandle.ground_truth()`` inside Isaac; this module is pure.

Example:
    >>> import numpy as np
    >>> from agentic_humanoids.frames import Pose, quat_from_yaw
    >>> from agentic_humanoids.sim.scenes import build_scene
    >>> spec = build_scene("tabletop", seed=0)
    >>> pelvis = Pose([0.0, 0.0, 0.79], quat_from_yaw(0.0))
    >>> gt = compute_ground_truth(spec, {o.object_id: o.pose() for o in spec.objects}, pelvis)
    >>> o = gt.get("box_blue"); o.instance_id, o.class_name, [round(v, 3) for v in o.centroid_rb]
    (3, 'box', [0.682, -0.346, 0.911])
    >>> g = gt.to_scene_graph(); g.frame, g.ids()[:2]
    ('robot_base', ['table', 'mug_red'])
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel

from agentic_humanoids.frames import Pose, make_robot_base, quat_yaw
from agentic_humanoids.schemas.scene import RobotSummary, SceneGraph, SceneObject

from .button_urdf import ASSET_PRIM, BASE_LINK, CAP_LINK
from .scenes.base import SceneSpec

GT_SCHEMA = "sim_gt/1"
PRIM_TEMPLATE = "/World/envs/env_{env}/Prop_{name}"
BUTTON_CAP_TEMPLATE = f"/World/envs/env_{{env}}/{ASSET_PRIM}/{CAP_LINK}"
BUTTON_WALL_TEMPLATE = f"/World/envs/env_{{env}}/{ASSET_PRIM}/{BASE_LINK}"


class ObjectGT(BaseModel):
    """Ground truth of one object (lengths m, quaternions wxyz).

    Attributes:
        object_id, class_name, color_name, shape, size: from the scene spec.
        instance_id: index of the object in the scene spec (1..N; 0 = background). Not an Isaac segmentation id.
        prim_paths: Isaac prim paths of the object's rigid bodies (one per primitive part; button: the cap link).
        pos_w, quat_w: object-frame pose in the env-local world frame.
        centroid_w: centre of the object's world AABB; aabb_w: [[min], [max]] world AABB.
        extents: object-frame bounding-box size.
        pos_rb, quat_rb, centroid_rb: the same in ``robot_base``.
        normal_w / normal_rb: surface normal for planar targets (button face), else None.
        static, graspable: physics flags.

    Example:
        >>> gt = compute_ground_truth(*button_scene_spec([0.6, 0, 1.2], 0.0, 0.04, 0.015)[:1], {}, Pose([0, 0, 0.79]))
        >>> gt.objects[0].class_name, gt.objects[0].instance_id
        ('button', 1)
    """

    object_id: str
    class_name: str
    color_name: str | None = None
    shape: str
    size: list[float]
    instance_id: int
    prim_paths: list[str]
    pos_w: list[float]
    quat_w: list[float]
    centroid_w: list[float]
    aabb_w: list[list[float]]
    extents: list[float]
    pos_rb: list[float]
    quat_rb: list[float]
    centroid_rb: list[float]
    normal_w: list[float] | None = None
    normal_rb: list[float] | None = None
    static: bool = True
    graspable: bool = False


class SceneGroundTruth(BaseModel):
    """Ground truth of a whole scene at one sim step (JSON schema ``sim_gt/1``).

    Example:
        >>> spec, n = button_scene_spec([0.6, 0, 1.2], 0.0, 0.04, 0.015)
        >>> compute_ground_truth(spec, {}, Pose([0, 0, 0.79]), normals_w=n).schema_version
        'sim_gt/1'
    """

    schema_version: Literal["sim_gt/1"] = GT_SCHEMA
    scene: str
    seed: int = 0
    env_id: int = 0
    stamp_s: float = 0.0
    sim_step: int = 0
    frame: Literal["world"] = "world"
    pelvis_w: dict
    robot_base_w: dict
    objects: list[ObjectGT]
    extras: dict = {}

    def get(self, object_id: str) -> ObjectGT:
        """Object by id (KeyError if unknown).

        Example:
            >>> spec, n = button_scene_spec([0.6, 0, 1.2], 0.0, 0.04, 0.015)
            >>> compute_ground_truth(spec, {}, Pose([0, 0, 0.79]), normals_w=n).get('button').normal_rb[0]
            -1.0
        """
        for o in self.objects:
            if o.object_id == object_id:
                return o
        raise KeyError(object_id)

    def object_for_prim(self, prim_path: str) -> str | None:
        """Object id whose rigid-body prim is ``prim_path`` or an ancestor of it (segmentation labels); None otherwise.

        Example:
            >>> spec, n = button_scene_spec([0.6, 0, 1.2], 0.0, 0.04, 0.015)
            >>> gt = compute_ground_truth(spec, {}, Pose([0, 0, 0.79]), normals_w=n)
            >>> gt.object_for_prim("/World/envs/env_0/ButtonScene/button_cap/visuals")
            'button'
            >>> gt.object_for_prim("/World/envs/env_0/ButtonScene/button_base/visuals") is None
            True
        """
        for o in self.objects:
            for root in o.prim_paths:
                if prim_path == root or prim_path.startswith(root.rstrip("/") + "/"):
                    return o.object_id
        return None

    def instance_map(self) -> dict[int, str]:
        """``instance_id -> object_id`` (0 = background is not listed).

        Example:
            >>> from agentic_humanoids.sim.scenes import build_scene
            >>> s = build_scene("kick"); gt = compute_ground_truth(s, {"ball_kick": s.objects[0].pose()}, Pose([0, 0, .79]))
            >>> gt.instance_map()
            {1: 'ball_kick'}
        """
        return {o.instance_id: o.object_id for o in self.objects}

    def to_scene_graph(self, exclude_classes: tuple[str, ...] = ()) -> SceneGraph:
        """The ``SceneGraph`` (robot_base frame) a perfect perception backend would output.

        ``distance_m`` / ``bearing_deg`` are measured in the horizontal plane of ``robot_base`` to the centroid.

        Example:
            >>> spec, n = button_scene_spec([0.6, 0, 1.2], 0.0, 0.04, 0.015)
            >>> g = compute_ground_truth(spec, {}, Pose([0, 0, 0.79]), normals_w=n).to_scene_graph()
            >>> g.objects[0].object_id, round(g.objects[0].distance_m, 4)
            ('button', 0.6075)
        """
        objs = []
        for o in self.objects:
            if o.class_name in exclude_classes:
                continue
            c = np.asarray(o.centroid_rb)
            objs.append(SceneObject(object_id=o.object_id, class_name=o.class_name, color_name=o.color_name,
                                    centroid=c.tolist(), extents=o.extents, normal=o.normal_rb,
                                    distance_m=float(np.linalg.norm(c[:2])),
                                    bearing_deg=float(np.degrees(np.arctan2(c[1], c[0])))))
        pel = Pose.from_dict(self.pelvis_w)
        rb = Pose.from_dict(self.robot_base_w)
        return SceneGraph(stamp_s=self.stamp_s, objects=objs,
                          robot=RobotSummary(pelvis_height=float(pel.pos[2]), heading_rad=float(quat_yaw(rb.quat))))

    def save_json(self, path: str | Path) -> Path:
        """Write JSON; returns the path.

        Example:
            >>> import tempfile, os
            >>> spec, n = button_scene_spec([0.6, 0, 1.2], 0.0, 0.04, 0.015)
            >>> p = compute_ground_truth(spec, {}, Pose([0, 0, 0.79])).save_json(os.path.join(tempfile.mkdtemp(), 'gt.json'))
            >>> p.name
            'gt.json'
        """
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.model_dump_json(indent=1))
        return p

    @classmethod
    def load_json(cls, path: str | Path) -> SceneGroundTruth:
        """Inverse of :meth:`save_json`.

        Example:
            >>> import tempfile, os
            >>> spec, n = button_scene_spec([0.6, 0, 1.2], 0.0, 0.04, 0.015)
            >>> p = compute_ground_truth(spec, {}, Pose([0, 0, 0.79])).save_json(os.path.join(tempfile.mkdtemp(), 'gt.json'))
            >>> SceneGroundTruth.load_json(p).scene
            'button'
        """
        return cls(**json.loads(Path(path).read_text()))


def _aabb_world(spec_obj, pose: Pose) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = spec_obj.local_aabb()
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    w = pose.apply(corners)
    return w.min(axis=0), w.max(axis=0)


def compute_ground_truth(spec: SceneSpec, poses_w: dict[str, Pose], pelvis_w: Pose, *, env_id: int = 0,
                         stamp_s: float = 0.0, sim_step: int = 0, normals_w: dict[str, np.ndarray] | None = None,
                         extras: dict | None = None) -> SceneGroundTruth:
    """Build :class:`SceneGroundTruth` from object poses (env-local world) and the pelvis pose.

    Args:
        spec: the scene spec (ids, classes, sizes, instance ids).
        poses_w: object_id -> object-frame pose in the env-local world (objects missing here use the spec pose).
        pelvis_w: robot pelvis pose in the env-local world (``robot_base`` is derived from it).
        env_id: Isaac env index (for prim paths; templates: ``PRIM_TEMPLATE`` or ``spec.extras["prim_templates"]``).
        stamp_s / sim_step: time stamp.
        normals_w: optional object_id -> world surface normal (button face).
        extras: merged over ``spec.extras``.

    Returns:
        :class:`SceneGroundTruth`.

    Example:
        >>> spec, n = button_scene_spec([0.6, 0, 1.2], 0.0, 0.04, 0.015)
        >>> gt = compute_ground_truth(spec, {}, Pose([0.1, 0, 0.79]), normals_w=n, sim_step=7)
        >>> gt.sim_step, [round(v, 4) for v in gt.get('button').centroid_rb]
        (7, [0.5075, 0.0, 1.2])
    """
    rb = make_robot_base(pelvis_w)
    rb_inv = rb.inverse()
    normals_w = normals_w or {}
    merged = {**spec.extras, **(extras or {})}
    templates = merged.pop("prim_templates", {}) or {}
    static_t = merged.pop("static_prim_templates", {}) or {}
    if static_t:
        merged["static_prim_paths"] = {k: t.format(env=env_id) for k, t in static_t.items()}
    out = []
    for o in spec.objects:
        pw = poses_w.get(o.object_id, o.pose())
        lo, hi = _aabb_world(o, pw)
        cen = (lo + hi) / 2
        prb = rb_inv @ pw
        n = normals_w.get(o.object_id)
        out.append(ObjectGT(
            object_id=o.object_id, class_name=o.class_name, color_name=o.color_name, shape=o.shape,
            size=list(o.size), instance_id=o.instance_id,
            prim_paths=([t.format(env=env_id) for t in templates[o.object_id]] if o.object_id in templates
                        else [PRIM_TEMPLATE.format(env=env_id, name=n_) for n_ in o.prop_names()]),
            pos_w=pw.pos.tolist(), quat_w=pw.quat.tolist(), centroid_w=cen.tolist(),
            aabb_w=[lo.tolist(), hi.tolist()], extents=o.extents().tolist(),
            pos_rb=prb.pos.tolist(), quat_rb=prb.quat.tolist(), centroid_rb=rb_inv.apply(cen).tolist(),
            normal_w=None if n is None else np.asarray(n, float).tolist(),
            normal_rb=None if n is None else rb_inv.rotate(np.asarray(n, float)).tolist(),
            static=o.static, graspable=o.graspable))
    return SceneGroundTruth(scene=spec.name, seed=spec.seed, env_id=env_id, stamp_s=stamp_s, sim_step=sim_step,
                            pelvis_w=pelvis_w.to_dict(), robot_base_w=rb.to_dict(), objects=out, extras=merged)


def button_scene_spec(face_center_w, yaw: float, radius_m: float, protrusion_m: float) -> tuple[SceneSpec, dict]:
    """A one-object spec for the button and its world face normal (toward the robot, ``-press_dir``).

    The visible cap (between its rest face and the wall face) is described by its bounding box: centre
    ``protrusion/2`` behind the rest face along the press direction, extents ``(protrusion, 2r, 2r)`` in the wall frame.
    ``extras["button_face_center_w"]`` is the press target (rest-face centre). Prim paths: the button object maps to the
    cap link ``/World/envs/env_<e>/ButtonScene/button_cap``; the wall link (``button_base``) is reported in the GT's
    ``extras["static_prim_paths"]["button_wall"]``.

    Example:
        >>> spec, normals = button_scene_spec([0.6, 0.0, 1.2], 0.0, 0.04, 0.015)
        >>> [round(v, 4) for v in spec.objects[0].pos], spec.objects[0].extents().tolist(), normals["button"].tolist()
        ([0.6075, 0.0, 1.2], [0.015, 0.08, 0.08], [-1.0, -0.0, -0.0])
        >>> gt = compute_ground_truth(spec, {}, Pose([0, 0, 0.79]), env_id=3, normals_w=normals)
        >>> gt.get("button").prim_paths, gt.extras["static_prim_paths"]["button_wall"]
        (['/World/envs/env_3/ButtonScene/button_cap'], '/World/envs/env_3/ButtonScene/button_base')
    """
    from .scenes.base import SceneObjectSpec

    c = np.asarray(face_center_w, float)
    d = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    ctr = c + d * protrusion_m / 2
    obj = SceneObjectSpec(object_id="button", class_name="button", color_name="red", shape="box",
                          size=(protrusion_m, 2 * radius_m, 2 * radius_m), pos=tuple(float(x) for x in ctr),
                          yaw=float(yaw), static=True)
    extras = {"button_face_center_w": c.tolist(), "prim_templates": {"button": [BUTTON_CAP_TEMPLATE]},
              "static_prim_templates": {"button_wall": BUTTON_WALL_TEMPLATE}}
    return SceneSpec(name="button", objects=[obj], extras=extras), {"button": -d}
