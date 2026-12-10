"""WorldState (plan M4): what the executor and the agent know about the task world between skills.

Which object is where (and in which container), which hand holds what, where the containers are, the robot pose, a
version counter and plain-text facts (``holding(cube_red)``, ``in(cube_red,bucket_red)``). Pure pydantic, importable
from both envs; JSON golden ``schemas/json/WorldState.json``. The orchestrator builds and refreshes it from a runtime
(``orchestrator.world``); this module only holds the data model and pure helpers.

Example:
    >>> ws = WorldState(objects={"cube_red": WorldObject(object_id="cube_red", color="red", pos=[0.6, -0.1, 0.89])},
    ...                 containers={"bucket_red": WorldContainer(object_id="bucket_red", color="red",
    ...                                                          inner_aabb=[[0.3, -0.5, 0.51], [0.5, -0.3, 0.66]])})
    >>> ws.held(), ws.container_for_color("red")
    (None, 'bucket_red')
    >>> ws.holding["right"] = "cube_red"; ws.held(), ws.hand_of("cube_red")
    ('cube_red', 'right')
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from agentic_humanoids.schemas.api import PoseModel
from agentic_humanoids.schemas.base import AHModel, Vec3

__all__ = ["WorldState", "WorldObject", "WorldContainer", "Hand"]

Hand = Literal["left", "right"]


class WorldObject(AHModel):
    """A movable object: id, class, colour, centre (world, m), and where it is.

    ``in_container`` = the container whose inner volume holds it (None = not in one); ``held_by`` = the hand that holds
    it (None = free).

    Example:
        >>> WorldObject(object_id="cube_red", pos=[0.6, 0.0, 0.9]).in_container is None
        True
    """

    object_id: str
    class_name: str = "object"
    color: str | None = None
    pos: Vec3
    quat_wxyz: list[float] = Field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0], min_length=4, max_length=4)
    in_container: str | None = None
    held_by: Hand | None = None


class WorldContainer(AHModel):
    """A container (bucket / basket): id, colour, world inner box ``[[xmin, ymin, floor_top], [xmax, ymax, rim]]``.

    Example:
        >>> c = WorldContainer(object_id="bucket_blue", color="blue", inner_aabb=[[0, 0, 0.5], [0.2, 0.2, 0.65]]); c.center_xy()
        [0.1, 0.1]
    """

    object_id: str
    color: str | None = None
    inner_aabb: list[Vec3] = Field(min_length=2, max_length=2)

    def center_xy(self) -> list[float]:
        """Centre of the opening (world xy).

        Example:
            >>> WorldContainer(object_id="b", inner_aabb=[[0, 0, 0], [1, 2, 1]]).center_xy()
            [0.5, 1.0]
        """
        lo, hi = self.inner_aabb
        return [round((lo[0] + hi[0]) / 2, 6), round((lo[1] + hi[1]) / 2, 6)]


class WorldState(AHModel):
    """Executor-side world model (see module docstring).

    Example:
        >>> WorldState().holding
        {'left': None, 'right': None}
    """

    holding: dict[str, str | None] = Field(default_factory=lambda: {"left": None, "right": None})
    robot_pose_world: PoseModel | None = None
    objects: dict[str, WorldObject] = Field(default_factory=dict)
    containers: dict[str, WorldContainer] = Field(default_factory=dict)
    scene_version: int = 0
    last_reference_id: str | None = None
    facts: list[str] = Field(default_factory=list)

    def held(self) -> str | None:
        """The held object (either hand), or None.

        Example:
            >>> WorldState(holding={"left": "cube_green", "right": None}).held()
            'cube_green'
        """
        return next((v for v in self.holding.values() if v), None)

    def hand_of(self, object_id: str) -> str | None:
        """The hand holding ``object_id`` (None = not held).

        Example:
            >>> WorldState(holding={"left": "cube_green", "right": None}).hand_of("cube_green")
            'left'
        """
        return next((h for h, v in self.holding.items() if v == object_id), None)

    def container_for_color(self, color: str | None) -> str | None:
        """Id of the (first) container of ``color``.

        Example:
            >>> WorldState(containers={"b": WorldContainer(object_id="b", color="red", inner_aabb=[[0, 0, 0], [1, 1, 1]])}).container_for_color("blue") is None
            True
        """
        return next((k for k, c in self.containers.items() if color is not None and c.color == color), None)

    def derive_facts(self) -> list[str]:
        """Facts implied by the state: ``holding(<obj>)``, ``hand_free(<hand>)``, ``in(<obj>,<container>)``.

        Example:
            >>> ws = WorldState(objects={"c": WorldObject(object_id="c", pos=[0, 0, 0], in_container="b")})
            >>> ws.derive_facts()
            ['hand_free(left)', 'hand_free(right)', 'in(c,b)']
        """
        out = [f"holding({v})" if v else f"hand_free({h})" for h, v in sorted(self.holding.items())]
        out += [f"in({k},{o.in_container})" for k, o in sorted(self.objects.items()) if o.in_container]
        return out
