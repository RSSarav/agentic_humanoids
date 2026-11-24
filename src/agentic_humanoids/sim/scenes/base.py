"""Scene specification shared by every task scene (issues 065, 066, 067.1, 067.2).

A :class:`SceneSpec` is a pure-python description: a list of :class:`SceneObjectSpec` (one per semantic object, e.g.
``mug_red`` or ``basket``) with their env-local world poses after a seeded reset, plus scene ``extras`` (table-top
height, basket inner AABB, ...). Compound objects (basket, chair, table legs) are made of primitive
:class:`PartSpec` boxes. The same spec drives three consumers:

* Isaac Lab: :meth:`SceneSpec.prop_specs` -> ``PropSpec`` list for ``scene_builder.install_scene_patch``
  (scene keys ``prop_<object_id>`` or ``prop_<object_id>__<part>``), poses via :meth:`SceneSpec.prop_poses`;
* the MuJoCo render twin: :meth:`SceneSpec.render_objects` (``agentic_humanoids.render`` scene-object dicts);
* ground truth for perception: ``sim.ground_truth.compute_ground_truth``.

Frames: env-local world (z-up, x forward from the robot spawn), quaternions wxyz, metres.

Example:
    >>> box = SceneObjectSpec(object_id="box_blue", class_name="box", color_name="blue", shape="box",
    ...                       size=(0.06, 0.06, 0.1), pos=(0.5, 0.0, 0.91), static=False, mass_kg=0.2)
    >>> spec = SceneSpec(name="demo", objects=[box])
    >>> [p.name for p in spec.prop_specs()], spec.get("box_blue").instance_id
    (['box_blue'], 1)
    >>> spec.get("box_blue").extents().tolist()
    [0.06, 0.06, 0.1]
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, Field, model_validator

from agentic_humanoids.frames import Pose, quat_from_yaw

from ..scene_builder import PropSpec

Shape = Literal["box", "sphere", "cylinder"]
COLORS = {"red": (0.85, 0.15, 0.12), "green": (0.15, 0.7, 0.2), "blue": (0.15, 0.3, 0.85),
          "yellow": (0.95, 0.85, 0.1), "orange": (0.95, 0.5, 0.1), "white": (0.92, 0.92, 0.92),
          "brown": (0.45, 0.3, 0.18), "gray": (0.55, 0.55, 0.58), "black": (0.1, 0.1, 0.1),
          "purple": (0.5, 0.2, 0.7)}


def primitive_extents(shape: str, size) -> np.ndarray:
    """Axis-aligned extents (x, y, z) of a primitive in its own frame.

    Example:
        >>> primitive_extents("cylinder", (0.04, 0.1, 0)).tolist()
        [0.08, 0.08, 0.1]
    """
    s = np.asarray(size, dtype=np.float64)
    if shape == "box":
        return s.copy()
    if shape == "sphere":
        return np.full(3, 2 * s[0])
    if shape == "cylinder":
        return np.array([2 * s[0], 2 * s[0], s[1]])
    raise ValueError(f"unknown shape {shape!r}")


class PartSpec(BaseModel):
    """One primitive of a compound object, offset in the object frame (yaw-rotated with the object).

    Example:
        >>> PartSpec(name="floor", shape="box", size=(0.3, 0.3, 0.01), offset=(0, 0, -0.1)).offset
        (0.0, 0.0, -0.1)
    """

    name: str
    shape: Shape = "box"
    size: tuple[float, float, float]
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)


class SceneObjectSpec(BaseModel):
    """One semantic object (what perception and the agent see).

    ``pos`` is the object-frame origin in the env-local world frame; for primitives it is the shape centre, for
    compound objects the centre of the parts' bounding box. ``instance_id`` (1..N, 0 = background) is assigned
    by :class:`SceneSpec` in object order and is the id used for segmentation masks.

    Example:
        >>> o = SceneObjectSpec(object_id="ball_1", class_name="ball", shape="sphere", size=(0.04, 0, 0),
        ...                     pos=(0.6, 0.2, 0.9), static=False)
        >>> o.local_aabb()[1].tolist()
        [0.04, 0.04, 0.04]
    """

    object_id: str = Field(min_length=1, pattern=r"^[A-Za-z0-9_]+$")
    class_name: str
    color_name: str | None = None
    rgb: tuple[float, float, float] | None = None
    shape: Literal["box", "sphere", "cylinder", "compound"]
    size: tuple[float, float, float] = (0.0, 0.0, 0.0)
    parts: list[PartSpec] = []
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    yaw: float = 0.0
    static: bool = True
    mass_kg: float = 0.2
    friction: tuple[float, float] = (0.8, 0.6)
    restitution: float = 0.0
    linear_damping: float = 0.0
    angular_damping: float = 0.05
    graspable: bool = False
    disable_gravity: bool = False
    instance_id: int = 0

    @model_validator(mode="after")
    def _check(self) -> SceneObjectSpec:
        if self.shape == "compound" and not self.parts:
            raise ValueError(f"{self.object_id}: compound object needs parts")
        if self.shape == "compound" and not self.static:
            raise ValueError(f"{self.object_id}: compound objects are static (kinematic parts)")
        return self

    def color(self) -> tuple[float, float, float]:
        """RGB 0..1 (explicit ``rgb`` or the named colour).

        Example:
            >>> SceneObjectSpec(object_id='a', class_name='box', color_name='red', shape='box').color()
            (0.85, 0.15, 0.12)
        """
        return tuple(self.rgb) if self.rgb else COLORS.get(self.color_name or "gray", COLORS["gray"])

    def local_aabb(self) -> tuple[np.ndarray, np.ndarray]:
        """(min, max) corners in the object frame.

        Example:
            >>> SceneObjectSpec(object_id='a', class_name='box', shape='box', size=(0.2, 0.1, 0.1)).local_aabb()[0].tolist()
            [-0.1, -0.05, -0.05]
        """
        if self.shape != "compound":
            h = primitive_extents(self.shape, self.size) / 2
            return -h, h
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for p in self.parts:
            h = primitive_extents(p.shape, p.size) / 2
            lo, hi = np.minimum(lo, np.asarray(p.offset) - h), np.maximum(hi, np.asarray(p.offset) + h)
        return lo, hi

    def extents(self) -> np.ndarray:
        """Object-frame bounding-box size (x, y, z).

        Example:
            >>> SceneObjectSpec(object_id='a', class_name='mug', shape='cylinder', size=(0.04, 0.1, 0)).extents().tolist()
            [0.08, 0.08, 0.1]
        """
        lo, hi = self.local_aabb()
        return hi - lo

    def pose(self) -> Pose:
        """Object pose in the env-local world frame (yaw only).

        Example:
            >>> SceneObjectSpec(object_id='a', class_name='box', shape='box', pos=(1, 2, 3)).pose().pos.tolist()
            [1.0, 2.0, 3.0]
        """
        return Pose(self.pos, quat_from_yaw(self.yaw))

    def prop_names(self) -> list[str]:
        """Isaac scene keys are ``prop_<name>`` for each returned name.

        Example:
            >>> SceneObjectSpec(object_id="b", class_name="basket", shape="compound",
            ...                 parts=[PartSpec(name="floor", size=(0.3, 0.3, 0.01))]).prop_names()
            ['b__floor']
        """
        if self.shape != "compound":
            return [self.object_id]
        return [f"{self.object_id}__{p.name}" for p in self.parts]

    def part_poses(self, pose: Pose | None = None) -> dict[str, Pose]:
        """World pose of every prop of this object for an object pose (default: the spec pose).

        Example:
            >>> o = SceneObjectSpec(object_id='t', class_name='table', shape='compound', pos=(1, 0, 0.4),
            ...                     parts=[PartSpec(name='top', size=(1, 1, 0.04), offset=(0, 0, 0.38))])
            >>> o.part_poses()['t__top'].pos.tolist()
            [1.0, 0.0, 0.78]
        """
        pose = pose or self.pose()
        if self.shape != "compound":
            return {self.object_id: pose}
        return {f"{self.object_id}__{p.name}": pose @ Pose(p.offset) for p in self.parts}

    def prop_specs(self) -> list[PropSpec]:
        """``PropSpec`` per prop at the spec pose.

        Example:
            >>> SceneObjectSpec(object_id='b', class_name='ball', shape='sphere', size=(0.04, 0, 0), static=False).prop_specs()[0].shape
            'sphere'
        """
        common = dict(static=self.static, mass=self.mass_kg, color=self.color(), friction=self.friction,
                      restitution=self.restitution, linear_damping=self.linear_damping,
                      angular_damping=self.angular_damping, disable_gravity=self.disable_gravity)
        poses = self.part_poses()
        if self.shape != "compound":
            ps = poses[self.object_id]
            return [PropSpec(self.object_id, self.shape, tuple(self.size), tuple(ps.pos), quat=tuple(ps.quat), **common)]
        out = []
        for p in self.parts:
            ps = poses[f"{self.object_id}__{p.name}"]
            out.append(PropSpec(f"{self.object_id}__{p.name}", p.shape, tuple(p.size), tuple(ps.pos),
                                quat=tuple(ps.quat), **common))
        return out


class SceneSpec(BaseModel):
    """A complete task scene after a seeded reset.

    Example:
        >>> s = SceneSpec(name="x", objects=[SceneObjectSpec(object_id="a", class_name="box", shape="box",
        ...               size=(0.1, 0.1, 0.1), pos=(1, 0, 0.05))])
        >>> s.render_objects()[0]["size"]
        [0.05, 0.05, 0.05]
    """

    name: str
    seed: int = 0
    objects: list[SceneObjectSpec]
    extras: dict = {}

    @model_validator(mode="after")
    def _ids(self) -> SceneSpec:
        ids = [o.object_id for o in self.objects]
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate object ids in {ids}")
        for i, o in enumerate(self.objects):
            o.instance_id = i + 1
        return self

    def get(self, object_id: str) -> SceneObjectSpec:
        """Object by id (KeyError if unknown).

        Example:
            >>> SceneSpec(name='x', objects=[SceneObjectSpec(object_id='a', class_name='box', shape='box')]).get('a').instance_id
            1
        """
        for o in self.objects:
            if o.object_id == object_id:
                return o
        raise KeyError(object_id)

    def prop_specs(self) -> list[PropSpec]:
        """All Isaac props (stable order: objects, then parts).

        Example:
            >>> len(SceneSpec(name='x', objects=[SceneObjectSpec(object_id='a', class_name='box', shape='box')]).prop_specs())
            1
        """
        return [p for o in self.objects for p in o.prop_specs()]

    def prop_poses(self) -> dict[str, Pose]:
        """Env-local world pose of every prop name.

        Example:
            >>> SceneSpec(name='x', objects=[SceneObjectSpec(object_id='a', class_name='box', shape='box', pos=(1, 0, 0))]).prop_poses()['a'].pos.tolist()
            [1.0, 0.0, 0.0]
        """
        return {k: v for o in self.objects for k, v in o.part_poses().items()}

    def prop_owner(self) -> dict[str, str]:
        """prop name -> object id.

        Example:
            >>> SceneSpec(name='x', objects=[SceneObjectSpec(object_id='a', class_name='box', shape='box')]).prop_owner()
            {'a': 'a'}
        """
        return {n: o.object_id for o in self.objects for n in o.prop_names()}

    def render_objects(self) -> list[dict]:
        """Scene-object dicts for ``agentic_humanoids.render`` (MuJoCo half-sizes, mocap bodies).

        Example:
            >>> SceneSpec(name='x', objects=[SceneObjectSpec(object_id='a', class_name='ball', shape='sphere', size=(0.04, 0, 0))]).render_objects()[0]['size']
            [0.04]
        """
        out = []
        for o in self.objects:
            shapes = ([(o.object_id, o.shape, o.size)] if o.shape != "compound"
                      else [(f"{o.object_id}__{p.name}", p.shape, p.size) for p in o.parts])
            poses = o.part_poses()
            for name, shape, size in shapes:
                if shape == "box":
                    mj = [s / 2 for s in size]
                elif shape == "sphere":
                    mj = [size[0]]
                else:
                    mj = [size[0], size[1] / 2]
                out.append({"name": name, "type": shape, "pos": poses[name].pos.tolist(), "size": mj,
                            "rgba": [*o.color(), 1.0], "quat": poses[name].quat.tolist()})
        return out


def sample_xy_non_overlapping(rng: np.random.Generator, lo, hi, radii, min_gap: float = 0.02,
                              max_tries: int = 2000) -> np.ndarray:
    """Rejection-sample xy centres in the box [lo, hi] so footprint circles keep ``min_gap`` between them.

    Args:
        rng: numpy Generator (seeded by the caller; same seed -> same layout).
        lo, hi: (2,) region corners.
        radii: footprint radius per object.
        min_gap: clearance between footprints.
        max_tries: attempts per object before giving up.

    Returns:
        (N, 2) centres.

    Raises:
        ValueError: when the region cannot fit the objects.

    Example:
        >>> xy = sample_xy_non_overlapping(np.random.default_rng(0), [0, 0], [0.5, 0.5], [0.05, 0.05])
        >>> bool(np.linalg.norm(xy[0] - xy[1]) >= 0.12)
        True
    """
    lo, hi, out = np.asarray(lo, float), np.asarray(hi, float), []
    for i, r in enumerate(radii):
        for _ in range(max_tries):
            c = rng.uniform(lo + r, hi - r)
            if all(np.linalg.norm(c - out[j]) >= r + radii[j] + min_gap for j in range(i)):
                out.append(c)
                break
        else:
            raise ValueError(f"could not place object {i} in region {lo.tolist()}..{hi.tolist()}")
    return np.asarray(out)
