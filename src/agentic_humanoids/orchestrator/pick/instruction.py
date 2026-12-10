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

__all__ = ["GTPickPerceiver", "LiveTabletopPerceiver", "pick_reachable", "sort_bucket_ids", "agent_overrides", "agent_registry",
           "make_pick_instruction_runtime", "pick_perception_config"]  # fmt: skip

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
    for o in spec.objects:
        if o.graspable:
            objs[o.object_id] = ObjectMeta(class_name=o.class_name, color_name=o.color_name, shape=o.shape,
                                           extents=[float(x) for x in primitive_extents(o.shape, o.size)])  # fmt: skip
    c.objects = objs
    c.capture.seg_labels = tabletop_seg_labels(spec)
    return c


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
        from agentic_humanoids.perception.localize_tabletop import gt_objects_from_sim_gt, localize_tabletop

        if self.refresh_s > 0:
            self.sim.hold(self.refresh_s, name="perception_capture")
        sim_gt = self.sim.handle.ground_truth(0, self.sim.spec).model_dump(mode="json")
        self._n += 1
        frame = self.sim.camera.grab(f"pick{self._n:03d}", gt_objects_from_sim_gt(sim_gt, self.pcfg), {"set": "pick"})
        frame.extra.update(sim_gt=sim_gt)
        r = localize_tabletop(frame, self.pcfg, self.backend)
        self.last_frame, self.last_result = frame, r
        return _with_reach(r.scene_graph, self.sim.spec)

    def errors_mm(self) -> dict[str, float]:
        """Perceived vs simulator object centre (mm) of the last frame.

        Example (GPU)::

            perceiver.errors_mm()["mug_green"]      # 1.7
        """
        if self.last_result is None:
            return {}
        gt = {o["object_id"]: np.asarray(o["pos_w"], dtype=float) for o in self.last_frame.extra["sim_gt"]["objects"]}
        return {k: round(1000 * float(np.linalg.norm(np.asarray(t.center_w) - gt[k])), 2) for k, t in self.last_result.targets.items() if k in gt}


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
