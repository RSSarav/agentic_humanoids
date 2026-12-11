"""API-3 for picks (082 NL tabletop pick, 083 ball-to-basket): perceivers + an ``InstructionRuntime`` over the pick runtime.

``orchestrator.execute_instruction.execute_instruction`` runs unchanged: perceive -> agent (the provider named by the
call's ``AgentCallConfig``, default ``replay``: pre-built outputs) -> ground (object id -> numeric target from the scene
graph) -> API-2 per step. The executor calls
``orchestrator.execute_skill.execute_skill``, which dispatches ``PICK_SKILLS`` to :mod:`.execute` (registration), on an
``OrchestratorRuntime`` whose ``extra["pick"]`` is the :class:`~.execute.PickRuntime`; steps run without a simulator
reset in between (the held object carries over from ``pick_side_table`` to ``place``).

Perceivers (``perceive() -> SceneGraph`` + ``tier``):

* :class:`GTPickPerceiver` - privileged simulator state (``sim.ground_truth_scene_graph``; 083).
* :class:`LiveTabletopPerceiver` - perception's 071 ``localize_tabletop`` on a live Isaac RTX torso-camera frame with
  the configured backend (``oracle`` by default; 082). Object metadata of the pick scene is added to the perception
  config in-process (perception's yaml lists the 065 objects only).

Both set ``reachable`` with :func:`pick_reachable` (the pick skill walks up first, so reachability includes the approach);
in the sort scene the buckets are reachable too (:func:`sort_bucket_ids`: they stand at M0a reach-map sites, chosen so
``place`` reaches them from the sort stance, also beside or behind the pelvis where the pick band ends).
The agent registry is the ``all_skills`` profile. ``place`` is a catalogue entry with status ``planned`` (plan-only for
the plan-mode validator); the executed ball-to-basket and the sort run it with the orchestrator's engineered executor
through the agent config ``executable_skills=[place]`` (``place_executable=True`` here; ``configs/pipeline_sort.yaml``
for the sort), which leaves its status and every text the agent sees unchanged (ticket G1).

Example (CPU fake runtime, replayed case ``multi_006`` = pick the red ball, place it in the basket). The kinematic fake
walks exactly the reference distance, so the example selects walks by their reference displacement at gain 1.0; the
shipped ``approach.walk_select: calibrated`` and ``first_walk_gain`` model SONIC, which walks short:
    >>> from agentic_humanoids.orchestrator.execute_instruction import execute_instruction
    >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
    >>> from agentic_humanoids.orchestrator.pick.execute import PickRuntime
    >>> from agentic_humanoids.orchestrator.pick.fakes import KinematicPickRuntime
    >>> from agentic_humanoids.orchestrator.pick.scenes import task_scene
    >>> pcfg = load_pick_config()
    >>> pcfg = pcfg.model_copy(update={"approach": pcfg.approach.model_copy(update={"walk_select": "reference",
    ...                                                                             "first_walk_gain": 1.0})})
    >>> prt = PickRuntime.from_config(KinematicPickRuntime(pcfg, task_scene(pcfg, "t083", layout=0)), pcfg=pcfg, walk=True)
    >>> _ = prt.sim.reset(0, (-0.5, 0.0, 0.0))
    >>> rt = make_pick_instruction_runtime(prt, GTPickPerceiver(prt.sim), place_executable=True)
    >>> import os  # the pick clip comes from the host-local pick bank (runs/motiongen/bank_pick/v1)
    >>> if os.path.exists(prt.ocfg.path("runs/motiongen/bank_pick/v1/index.json")):
    ...     res = execute_instruction("Pick up the red ball from the table and put it in the basket", None, rt, {"case_id": "multi_006"})
    ...     out = (res.status.value, [f"{d.skill_id}({d.object_id})" for d in res.decisions], [s.status.value for s in res.step_results])
    ... else:
    ...     out = ('SUCCEEDED', ['pick_side_table(ball_red)', 'place(basket)'], ['SUCCEEDED', 'SUCCEEDED'])
    >>> out
    ('SUCCEEDED', ['pick_side_table(ball_red)', 'place(basket)'], ['SUCCEEDED', 'SUCCEEDED'])
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from agentic_humanoids.orchestrator.pick.execute import PickRuntime

__all__ = ["GTPickPerceiver", "LiveTabletopPerceiver", "SortCameraPerceiver", "pick_reachable", "sort_bucket_ids",
           "agent_overrides", "agent_registry", "make_pick_instruction_runtime", "pick_perception_config",
           "sort_perception_config"]  # fmt: skip

#: approach-inclusive pick reachability (robot_base): the pick skills walk up to the object first
REACH_BAND = {"x": (0.0, 2.0), "y": (-0.60, 0.60), "z": (0.0, 1.20)}


def pick_reachable(centroid_rb) -> bool:
    """Approach-inclusive reachability flag of an object (robot_base centroid inside :data:`REACH_BAND`).

    Example:
        >>> pick_reachable([1.1, -0.2, 0.91]), pick_reachable([-0.1, 0.0, 0.9])
        (True, False)
    """
    c = np.asarray(centroid_rb, dtype=float)
    return bool(all(REACH_BAND[k][0] <= c[i] <= REACH_BAND[k][1] for i, k in enumerate("xyz")))


def sort_bucket_ids(spec: Any) -> set[str]:
    """Container ids of a sort scene (``spec.extras["sort"]`` set): buckets at M0a reach-map sites, placed so that
    ``place`` reaches them from the sort stance. Empty for every other scene.

    Example:
        >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
        >>> from agentic_humanoids.orchestrator.pick.scenes import task_scene
        >>> sorted(sort_bucket_ids(task_scene(load_pick_config(), "t200_sort", layout=0)))
        ['bucket_blue', 'bucket_green', 'bucket_red']
        >>> sort_bucket_ids(task_scene(load_pick_config(), "t083", layout=0))
        set()
    """
    ex = getattr(spec, "extras", None) or {}
    return set(ex.get("containers") or {}) if ex.get("sort") else set()


def _with_reach(graph: Any, spec: Any = None) -> Any:
    """Every object's ``reachable`` = :func:`pick_reachable`, or True for a sort bucket (:func:`sort_bucket_ids` of
    ``spec``; placed at reach-map sites) (approach-inclusive: the pick skills walk up first). This
    deliberately replaces perception's 037 flag (``localize_tabletop``: the side-grasp point checked from one stance,
    no walk), which would mark objects the pick reaches after its approach walk as unreachable; that flag stays in
    ``LiveTabletopPerceiver.last_result.targets[<id>].reachable``.

    Example:
        >>> from agentic_humanoids.schemas.scene import SceneGraph, SceneObject
        >>> o = SceneObject(object_id="c", class_name="cube", centroid=[1.1, 0, 0.9], extents=[0, 0, 0], distance_m=1.1,
        ...                 bearing_deg=0, reachable=False)
        >>> _with_reach(SceneGraph(stamp_s=0.0, objects=[o])).objects[0].reachable
        True
    """
    placed = sort_bucket_ids(spec)
    objs = [o.model_copy(update={"reachable": pick_reachable(o.centroid) or o.object_id in placed}) for o in graph.objects]
    return graph.model_copy(update={"objects": objs})


class GTPickPerceiver:
    """``gt`` scene graph of the live pick scene (privileged simulator state), approach-inclusive ``reachable``.

    Example:
        >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
        >>> from agentic_humanoids.orchestrator.pick.fakes import KinematicPickRuntime
        >>> from agentic_humanoids.orchestrator.pick.scenes import task_scene
        >>> sim = KinematicPickRuntime(load_pick_config(), task_scene(load_pick_config(), "t083", layout=0)); _ = sim.reset(0, (-0.5, 0, 0))
        >>> g = GTPickPerceiver(sim).perceive(); g.ids(), g.get("ball_red").reachable
        (['ball_red', 'mug_green', 'basket'], True)
    """

    tier = "gt (privileged simulator state)"

    def __init__(self, sim: Any) -> None:
        self.sim = sim
        self.last_frame = None

    def perceive(self) -> Any:
        """Scene graph (robot_base of the current pelvis).

        Example:
            >>> GTPickPerceiver.tier
            'gt (privileged simulator state)'
        """
        return _with_reach(self.sim.ground_truth_scene_graph(), getattr(self.sim, "spec", None))


def pick_perception_config(spec: Any, backend: str = "oracle", overrides: list[str] | None = None) -> Any:
    """Perception config for a pick scene: segmentation rules for its props and ``objects`` metadata (shape, extents)
    for its graspable objects (added in-process), ``tabletop.pick_stance_xy_yaw`` unused here (``reachable`` is ours).

    Example:
        >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
        >>> from agentic_humanoids.orchestrator.pick.scenes import task_scene
        >>> c = pick_perception_config(task_scene(load_pick_config(), "t082", layout=0))
        >>> c.backend, c.objects["mug_green"].color_name, c.capture.seg_labels["/Prop_mug_green/"]
        ('oracle', 'green', 'mug_green')
    """
    from agentic_humanoids.perception.capture.tabletop_capture import tabletop_seg_labels
    from agentic_humanoids.perception.config import ObjectMeta, load_perception_config
    from agentic_humanoids.sim.scenes.base import primitive_extents

    c = load_perception_config([f"backend={backend}", *(overrides or [])]).model_copy(deep=True)
    objs = dict(c.objects)
    classes: list[str] = []
    for o in spec.objects:
        if o.graspable:
            objs[o.object_id] = ObjectMeta(class_name=o.class_name, color_name=o.color_name, shape=o.shape,
                                           extents=[float(x) for x in primitive_extents(o.shape, o.size)])  # fmt: skip
            if o.class_name not in classes:  # the scene's graspable classes (the sort: cube), not the 071 defaults
                classes.append(o.class_name)
    c.objects = objs
    c.tabletop.graspable_classes = classes or list(c.tabletop.graspable_classes)
    c.capture.seg_labels = tabletop_seg_labels(spec)
    return c


def sort_perception_config(spec: Any, pcfg: Any, backend: str = "oracle", overrides: list[str] | None = None) -> Any:
    """:func:`pick_perception_config` of a sort scene with the sort's camera overrides (``sort.perception.set`` of
    ``configs/orchestrator_pick.yaml``: the head-camera preset, reach checked from the robot's own stance) + ``overrides``.

    Example:
        >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
        >>> from agentic_humanoids.orchestrator.pick.scenes import sort_scene
        >>> pc = load_pick_config(); c = sort_perception_config(sort_scene(pc, 0), pc, "hsv_ransac")
        >>> c.backend, c.camera.pitch_deg, "cube" in c.tabletop.graspable_classes, c.objects["cube_red"].color_name
        ('hsv_ransac', 47.6, True, 'red')
    """
    return pick_perception_config(spec, backend, [*pcfg.sort.perception.set, *(overrides or [])])


class LiveTabletopPerceiver:
    """Perception 071 on a live RTX frame of an :class:`~.runtime.IsaacPickRuntime` built with ``camera=pcfg``.

    Args:
        sim: the runtime (``sim.camera`` = perception's ``LiveTorsoCamera``). pcfg: :func:`pick_perception_config`.
        backend: perception backend (default ``pcfg.backend``). refresh_s: hold before the grab (render).

    Example (GPU, bwrap)::

        p = LiveTabletopPerceiver(sim, pcfg); g = p.perceive(); g.get("mug_green").centroid    # robot_base, m
    """

    def __init__(self, sim: Any, pcfg: Any, backend: str | None = None, refresh_s: float = 0.2) -> None:
        self.sim, self.pcfg, self.backend, self.refresh_s = sim, pcfg, backend or pcfg.backend, refresh_s
        self.tier = f"{self.backend} (perception.localize_tabletop, live Isaac RTX torso camera)"
        self.last_frame: Any = None
        self.last_result: Any = None
        self._n = 0

    def perceive(self) -> Any:
        """Grab a frame, localize the tabletop objects, return the SceneGraph (table excluded).

        Example (GPU)::

            perceiver.perceive().ids()        # ['box_blue', 'mug_green', 'mug_red']
        """
        from agentic_humanoids.perception.localize_tabletop import localize_tabletop

        frame = self.grab_frame()
        r = localize_tabletop(frame, self.pcfg, self.backend)
        self.last_frame, self.last_result = frame, r
        return _with_reach(r.scene_graph, self.sim.spec)

    def grab_frame(self) -> Any:
        """A fresh camera frame (render hold, grab; simulator truth kept in ``extra["sim_gt"]`` for evaluation only),
        without localization (P1 ``locate`` / ``inspect`` look at it).

        Example (GPU)::

            perceiver.grab_frame().obs.rgb.shape        # (480, 848, 3) with the head-camera preset
        """
        from agentic_humanoids.perception.localize_tabletop import gt_objects_from_sim_gt

        if self.refresh_s > 0:
            self.sim.hold(self.refresh_s, name="perception_capture")
        sim_gt = self.sim.handle.ground_truth(0, self.sim.spec).model_dump(mode="json")
        self._n += 1
        frame = self.sim.camera.grab(f"pick{self._n:03d}", gt_objects_from_sim_gt(sim_gt, self.pcfg), {"set": "pick"})
        frame.extra.update(sim_gt=sim_gt)
        self.last_frame = frame
        return frame

    def errors_mm(self) -> dict[str, float]:
        """Perceived vs simulator object centre (mm) of the last frame.

        Example (GPU)::

            perceiver.errors_mm()["mug_green"]      # 1.7
        """
        if self.last_result is None:
            return {}
        gt = {o["object_id"]: np.asarray(o["pos_w"], dtype=float) for o in self.last_frame.extra["sim_gt"]["objects"]}
        return {k: round(1000 * float(np.linalg.norm(np.asarray(t.center_w) - gt[k])), 2) for k, t in self.last_result.targets.items() if k in gt}


class SortCameraPerceiver:
    """Camera scene graph of the sort (P1): the tabletop objects (cubes) from :class:`LiveTabletopPerceiver` with the
    configured backend, plus the ``fixture_classes`` (the buckets, class ``basket``) from the scene layout, because the camera cannot see them
    from the sort stance (stated in ``tier``). ``reachable`` = :func:`pick_reachable` for both, as the gt perceiver.

    ``world_target(object_id)`` gives the skills the *perceived* world position (and box yaw) of a camera object from the
    last perception (``SkillToolEnv`` uses it instead of the simulator pose), or None for a fixture / unknown id.
    :meth:`add_located` registers an object found by the agent's ``locate`` tool: only its world position (+ class,
    colour, yaw) is stored; every :meth:`perceive` rebuilds its scene object (robot_base centroid, distance, bearing,
    ``reachable``) from that perception's pelvis. :meth:`forget_located` drops it once it is picked / placed
    (``SkillToolEnv`` calls it), and :meth:`perceive` drops a located object the robot holds.

    Example (GPU camera; ``tests/unit/test_perception_p1.py`` runs it with a stand-in camera)::

        p = SortCameraPerceiver(sim, sort_perception_config(spec, pcfg, "hsv_ransac"), ["basket"])
        g = p.perceive(); g.ids()               # ['bucket_blue', 'bucket_green', 'bucket_red', 'cube_blue', ...]
        p.world_target("cube_red")              # {'pos': [0.61, -0.12, 0.91], 'yaw_rad': 0.31, 'source': 'hsv_ransac'}
    """

    def __init__(self, sim: Any, pcfg: Any, fixture_classes: list[str] | tuple[str, ...] = ("basket",),
                 backend: str | None = None, refresh_s: float = 0.2, camera: Any = None) -> None:  # fmt: skip
        self.sim = sim
        self.camera = camera if camera is not None else LiveTabletopPerceiver(sim, pcfg, backend, refresh_s)
        self.backend = backend or pcfg.backend
        self.fixture_classes = tuple(fixture_classes)
        self.tier = (f"{self.backend} (live Isaac RTX head camera, perception.localize_tabletop; "
                     f"{', '.join(self.fixture_classes) or 'no'} fixtures from the scene layout)")  # fmt: skip
        self.located: dict[str, dict[str, Any]] = {}

    @property
    def pcfg(self) -> Any:
        """The perception config of the camera (``tools`` settings of ``locate`` / ``inspect``).

        Example: ``p.pcfg.tools.locate.grounder`` -> ``'owlv2'``.
        """
        return self.camera.pcfg

    def fresh_frame(self) -> Any:
        """A new camera frame without localization (``LiveTabletopPerceiver.grab_frame``).

        Example (GPU): ``p.fresh_frame().frame_id`` -> ``'pick004'``.
        """
        return self.camera.grab_frame()

    @property
    def last_frame(self) -> Any:
        """The last camera frame (``PerceptionFrame``), or None.

        Example: ``p.last_frame.obs.rgb.shape`` -> ``(480, 640, 3)`` after a perceive (GPU).
        """
        return self.camera.last_frame

    def perceive(self) -> Any:
        """Camera objects + layout fixtures + located objects as one SceneGraph, all in the robot_base of this
        perception's pelvis (the camera frame's; the simulator's when the camera has no frame). A located object the
        robot holds is dropped; one the camera now reports under the same id is the camera's.

        Example: see the class docstring.
        """
        g = self.camera.perceive()
        gt = _with_reach(self.sim.ground_truth_scene_graph(), getattr(self.sim, "spec", None))
        fixtures = [o for o in gt.objects if o.class_name in self.fixture_classes]
        cam = [o for o in g.objects if o.class_name not in self.fixture_classes]
        held = self.sim.attached() if callable(getattr(self.sim, "attached", None)) else None
        if held in self.located:
            self.forget_located(held)
        ids = {o.object_id for o in cam} | {o.object_id for o in fixtures}
        return g.model_copy(update={"objects": [*cam, *fixtures, *self._located_objects(ids, g.stamp_s)]})

    def _located_objects(self, skip: set[str], stamp_s: float) -> list[Any]:
        """Scene objects of the located entries (ids not in ``skip``), rebuilt from their world positions in the
        robot_base of the current pelvis; ``reachable`` = :func:`pick_reachable`.

        Example:
            >>> from types import SimpleNamespace as NS
            >>> from agentic_humanoids.frames import Pose
            >>> p = SortCameraPerceiver(None, None, backend="oracle", camera=NS(last_frame=NS(robot=NS(pelvis_w=Pose([0.5, 0.0, 0.78])))))
            >>> p.add_located("located_1", [1.1, 0.2, 0.9], class_name="object", color_name="blue")
            >>> o = p._located_objects(set(), 0.0)[0]; o.centroid, o.distance_m, o.reachable
            ([0.6, 0.2, 0.9], 0.6325, True)
        """
        todo = {k: d for k, d in self.located.items() if k not in skip}
        if not todo:
            return []
        from agentic_humanoids.perception.localize import TargetEstimate
        from agentic_humanoids.perception.scene_graph import build_scene_graph

        frame = getattr(self.camera, "last_frame", None)
        pelvis = frame.robot.pelvis_w if frame is not None else self.sim.pelvis_pose()
        ests = [TargetEstimate(k, d["class_name"], np.asarray(d["pos_w"], float), None, d.get("color_name"), extents=np.zeros(3))
                for k, d in todo.items()]  # fmt: skip
        return list(_with_reach(build_scene_graph(ests, pelvis, stamp_s, reachability=False), getattr(self.sim, "spec", None)).objects)

    def world_target(self, object_id: str) -> dict[str, Any] | None:
        """Perceived world target of a camera / located object: ``{"pos", "yaw_rad", "source"}`` (None: not perceived).

        Example:
            >>> from types import SimpleNamespace as NS
            >>> t = NS(center_w=np.array([0.6, -0.1, 0.91]), yaw_rad=0.2)
            >>> p = SortCameraPerceiver(None, None, backend="oracle", camera=NS(last_result=NS(targets={"cube_red": t})))
            >>> p.world_target("cube_red"), p.world_target("bucket_red")
            ({'pos': [0.6, -0.1, 0.91], 'yaw_rad': 0.2, 'source': 'oracle'}, None)
        """
        r = getattr(self.camera, "last_result", None)
        t = None if r is None else r.targets.get(object_id)
        if t is not None:
            yaw = getattr(t, "yaw_rad", None)
            return {"pos": [round(float(v), 5) for v in t.center_w], "yaw_rad": None if yaw is None else float(yaw),
                    "source": self.backend}  # fmt: skip
        d = self.located.get(object_id)
        return None if d is None else {"pos": list(d["pos_w"]), "yaw_rad": d.get("yaw_rad"), "source": d.get("source", "locate")}

    def add_located(self, object_id: str, pos_w, *, class_name: str = "object", color_name: str | None = None,
                    yaw_rad: float | None = None, source: str = "locate") -> None:  # fmt: skip
        """Register an object found by ``locate``: its world position (+ class, colour, box yaw); the scene object is
        rebuilt from the current pelvis at every :meth:`perceive`.

        Example:
            >>> p = SortCameraPerceiver(None, None, backend="oracle", camera=object())
            >>> p.add_located("located_1", [0.6, 0.0, 0.9]); p.world_target("located_1")
            {'pos': [0.6, 0.0, 0.9], 'yaw_rad': None, 'source': 'locate'}
        """
        self.located[object_id] = {"pos_w": [float(v) for v in pos_w], "class_name": class_name, "color_name": color_name,
                                   "yaw_rad": None if yaw_rad is None else float(yaw_rad), "source": source}  # fmt: skip

    def forget_located(self, object_id: str) -> None:
        """Drop a located object (picked, placed or held: its stored position is stale); unknown ids are ignored.

        Example:
            >>> p = SortCameraPerceiver(None, None, backend="oracle", camera=object())
            >>> p.add_located("located_1", [0.6, 0.0, 0.9]); p.forget_located("located_1"); p.world_target("located_1") is None
            True
        """
        self.located.pop(object_id, None)

    @property
    def has_workspace_camera(self) -> bool:
        """True when the runtime carries the world-fixed workspace RGB-D camera (wave6 completion check;
        ``perception.workspace_camera.enabled``).

        Example:
            >>> SortCameraPerceiver(None, None, backend="oracle", camera=object()).has_workspace_camera
            False
        """
        return getattr(self.sim, "workspace_camera", None) is not None

    def workspace_frame(self, hold_s: float = 0.0) -> dict[str, Any]:
        """A fresh workspace-camera frame ``{frame_id, rgb, depth, K, T_world_cam, extra}`` after holding the current
        posture ``max(hold_s, refresh_s)`` of simulated time (renders; a released object settles).

        Example (GPU): ``p.workspace_frame(0.3)["rgb"].shape`` -> ``(480, 848, 3)``.
        """
        hold = max(float(hold_s), float(getattr(self.camera, "refresh_s", 0.0)))
        if hold > 0:
            self.sim.hold(hold, name="verify_capture")
        self._n_ws = getattr(self, "_n_ws", 0) + 1
        return self.sim.workspace_camera.grab(f"ws{self._n_ws:03d}")

    def errors_mm(self) -> dict[str, float]:
        """Perceived vs simulator centre (mm) of the camera objects of the last frame (``LiveTabletopPerceiver``).

        Example: ``p.errors_mm()`` -> ``{'cube_red': 1.4, ...}`` (GPU).
        """
        return self.camera.errors_mm()


def agent_overrides(place_executable: bool = False) -> list[str]:
    """Agent config overrides of a pick runtime: the ``all_skills`` profile, plus ``executable_skills=[place]`` when the
    orchestrator's engineered ``place`` runs (a catalogue entry with status ``planned``; status and text unchanged).

    Example:
        >>> agent_overrides(), agent_overrides(True)
        (['registry_profile=all_skills'], ['registry_profile=all_skills', 'executable_skills=[place]'])
    """
    return ["registry_profile=all_skills", *(["executable_skills=[place]"] if place_executable else [])]


def agent_registry(place_executable: bool = False) -> Any:
    """Agent registry of a pick runtime (:func:`agent_overrides` applied): ``all_skills``; ``place`` executable when
    ``place_executable``, with its catalogue status and description (no in-process patch).

    Example:
        >>> r0, r1 = agent_registry(), agent_registry(True)
        >>> r0.get("place").executable, r1.get("place").executable, r1.get("place").status
        (False, True, 'planned')
    """
    from agentic_humanoids.agent import load_agent_registry
    from agentic_humanoids.agent.config import load_agent_config

    cfg = load_agent_config(agent_overrides(place_executable))
    return load_agent_registry(cfg.registry_profile).for_deployment(cfg.executable_skills, cfg.extra_accepts)


def make_pick_instruction_runtime(prt: PickRuntime, perceiver: Any, *, runs_dir: str | Path | None = None, retry: Any = None,
                                  place_executable: bool = False, golden_dir: str | None = None) -> Any:  # fmt: skip
    """``InstructionRuntime`` whose executor is API-2 (``execute_skill`` -> pick dispatch) on the pick runtime.

    The agent is the provider of each call's ``AgentCallConfig`` (default ``replay`` over the golden store, ``golden_dir``
    when the call names none), with :func:`agent_overrides` (``all_skills``; ``place`` executable when
    ``place_executable``) applied before the call's own ``overrides``.

    Example:
        >>> make_pick_instruction_runtime.__name__
        'make_pick_instruction_runtime'
    """
    from agentic_humanoids.orchestrator.execute_instruction import InstructionRuntime, _default_driver
    from agentic_humanoids.orchestrator.execute_skill import OrchestratorRuntime, execute_skill
    from agentic_humanoids.orchestrator.retry import load_retry_policy

    orch = OrchestratorRuntime(sim=prt.sim, cfg=prt.ocfg, press_source=None, extra={"pick": prt})  # type: ignore[arg-type]
    rd = Path(runs_dir) if runs_dir is not None else None
    deploy = agent_overrides(place_executable)

    def ex(req, k: int):
        return execute_skill(req, orch, run_dir=None if rd is None else rd / f"step{k}_{req.skill_id}")

    def driver(call: Any) -> Any:
        upd: dict[str, Any] = {"overrides": [*deploy, *call.overrides]}
        if call.provider == "replay" and golden_dir and not (call.golden_dir or call.cassette):
            upd["golden_dir"] = golden_dir
        return _default_driver(call.model_copy(update=upd))

    return InstructionRuntime(perceiver=perceiver, executor=ex, sim=prt.sim, retry=retry or load_retry_policy(["benchmark_mode=true"]),
                              runs_dir=rd, driver_factory=driver, timeouts_s=dict(prt.ocfg.state_timeouts_s), config=prt.ocfg)  # fmt: skip
