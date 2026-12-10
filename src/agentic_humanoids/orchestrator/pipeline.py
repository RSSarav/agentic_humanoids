"""Plug-and-play wiring of the whole API-3 pipeline from one config (``configs/pipeline.yaml``).

``task`` picks the runtime: ``button`` (default; the press scene) or ``pick`` / ``sort`` (the pick runtime of
``orchestrator.pick`` on a ``configs/orchestrator_pick.yaml`` task scene, default ``t083`` ball-to-basket / ``t200_sort``
the 3-colour sort; ``pick.task_id``, ``pick.layout``, ``pick.overrides``; ``configs/pipeline_sort.yaml`` is the sort).
Three switches, each independent of the others:

* ``agent.provider``: ``replay`` (pre-built outputs, default), ``mock``, any name registered with
  ``agent.llm.registry.register_provider``, or an import path ``"package.module:factory"`` (a live LLM plugs in here).
* ``perception.backend``: ``gt`` (privileged simulator state, CPU-safe) or a perception backend (``oracle`` /
  ``hybrid`` / ``learned`` / ``hsv_ransac``) on the live Isaac RTX torso camera (GPU, run with ``AH_ISOLATE=bwrap``).
* ``motion.source``: ``auto`` / ``bank`` (DreamControl stand bank), ``ik``, or ``api1`` (motion generated live by API-1,
  DreamControl diffusion over the HTTP service at ``motion.api1_url``).

:func:`build_pipeline` returns a :class:`Pipeline` whose :meth:`Pipeline.runtime` gives the ``InstructionRuntime`` for one
API-3 call and :meth:`Pipeline.agent_cfg` the matching ``AgentCallConfig``. Nothing else in the code path changes with
the switches.

Example (CPU, kinematic fake, replayed agent, gt perception):
    >>> from agentic_humanoids.orchestrator.execute_instruction import execute_instruction
    >>> p = build_pipeline(load_pipeline_config(), fake=True)
    >>> p.orch.sim.place_button([0.47, -0.17, 0.97], 0.0)
    >>> res = execute_instruction("Dance", None, p.runtime(), p.agent_cfg("play_001"))
    >>> res.status.value, res.provenance.extra["agent_source"], p.describe()["motion_source"]
    ('SUCCEEDED', 'replay (pre-built outputs)', 'auto')
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict

from agentic_humanoids.motiongen.config import repo_root

__all__ = ["PipelineConfig", "load_pipeline_config", "orchestrator_overrides", "build_pipeline", "Pipeline"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AgentSection(_Strict):
    """Example:
    >>> AgentSection().provider
    'replay'
    """

    provider: str = "replay"
    provider_kwargs: dict[str, Any] = {}
    overrides: list[str] = []


class PerceptionSection(_Strict):
    """Example:
    >>> PerceptionSection().backend
    'gt'
    """

    backend: str = "gt"
    overrides: list[str] = []  # dotted configs/perception.yaml overrides (camera lens etc.), live backends only


class MotionSection(_Strict):
    """Example:
    >>> MotionSection().source, MotionSection().num_candidates
    ('auto', 8)
    """

    source: Literal["auto", "bank", "api1", "ik"] = "auto"
    api1_url: str = "http://127.0.0.1:8799"
    num_candidates: int = 8
    timeout_s: float = 1500.0
    execute_timeout_s: float = 2400.0  # EXECUTE_SKILL budget when API-1 generates live (diffusion + IK inside the step)


class PickSection(_Strict):
    """The pick runtime of ``task: pick | sort`` (``configs/orchestrator_pick.yaml``).

    Example:
    >>> PickSection().task_id is None, PickSection().layout
    (True, 0)
    """

    task_id: str | None = None  # orchestrator_pick.yaml tasks key; None = t083 (task pick) / t200_sort (task sort)
    layout: int = 0  # scene layout of that task
    overrides: list[str] = []  # dotted configs/orchestrator_pick.yaml overrides


#: default ``configs/orchestrator_pick.yaml`` task of each pick-runtime ``task``
PICK_TASKS = {"pick": "t083", "sort": "t200_sort"}


class PipelineConfig(_Strict):
    """``configs/pipeline.yaml`` (``configs/pipeline_sort.yaml`` for the sort).

    Example:
        >>> c = load_pipeline_config(["perception.backend=oracle", "motion.source=api1"])
        >>> c.task, c.agent.provider, c.perception.backend, c.motion.source
        ('button', 'replay', 'oracle', 'api1')
        >>> load_pipeline_config(path="configs/pipeline_sort.yaml").task
        'sort'
    """

    task: Literal["button", "pick", "sort"] = "button"
    pick: PickSection = PickSection()
    agent: AgentSection = AgentSection()
    perception: PerceptionSection = PerceptionSection()
    motion: MotionSection = MotionSection()
    orchestrator_overrides: list[str] = []  # extra dotted configs/orchestrator.yaml overrides


def load_pipeline_config(overrides: list[str] | None = None, path: str | Path | None = None) -> PipelineConfig:
    """Load ``configs/pipeline.yaml`` (or ``path``, relative to the repo root) with dotted ``a.b=value`` overrides
    (values parsed as YAML).

    Example:
        >>> load_pipeline_config(["motion.num_candidates=4"]).motion.num_candidates
        4
        >>> load_pipeline_config(path="configs/pipeline_full.yaml").agent.provider_kwargs["model"]
        'claude-fable-5-2'
    """
    p = Path(path) if path else Path("configs/pipeline.yaml")
    p = p if p.is_absolute() else repo_root() / p
    d = yaml.safe_load(p.read_text()) or {}
    for o in overrides or []:
        key, _, val = o.partition("=")
        node = d
        *parents, leaf = key.split(".")
        for k in parents:
            node = node.setdefault(k, {})
        node[leaf] = yaml.safe_load(val)
    return PipelineConfig(**d)


def orchestrator_overrides(pc: PipelineConfig) -> list[str]:
    """``configs/orchestrator.yaml`` overrides implied by the pipeline config.

    Example:
        >>> orchestrator_overrides(load_pipeline_config())
        ['regrounding.motion_source=auto']
        >>> orchestrator_overrides(load_pipeline_config(["motion.source=api1"]))[:3]
        ['regrounding.motion_source=api1', 'api1.transport=http', 'api1.mode=live']
    """
    m = pc.motion
    out = [f"regrounding.motion_source={m.source}"]
    if m.source == "api1":
        out += ["api1.transport=http", "api1.mode=live", f"api1.num_candidates={m.num_candidates}", f"api1.url={m.api1_url}",
                f"api1.timeout_s={m.timeout_s}", f"state_timeouts_s.EXECUTE_SKILL={m.execute_timeout_s}"]  # fmt: skip
    return out + list(pc.orchestrator_overrides)


@dataclass
class Pipeline:
    """A wired pipeline: the API-2 runtime, the perceiver and the agent settings.

    Example:
        >>> p = build_pipeline(load_pipeline_config(), fake=True)
        >>> p.perceiver.tier
        'gt (privileged simulator state)'
    """

    pc: PipelineConfig
    orch: Any
    perceiver: Any
    extra: dict[str, Any] = field(default_factory=dict)

    def runtime(self, runs_dir: str | Path | None = None) -> Any:
        """``InstructionRuntime`` for one API-3 call (fresh per call; the perceiver is shared). A pick / sort task gets
        the pick runtime's (:func:`~.pick.instruction.make_pick_instruction_runtime`: API-2 pick dispatch, no reset
        between steps).

        Example:
            >>> build_pipeline(load_pipeline_config(), fake=True).runtime().timeouts_s["EXECUTE_SKILL"]
            900.0
        """
        from agentic_humanoids.orchestrator.execute_instruction import InstructionRuntime

        if self.pc.task != "button":
            from agentic_humanoids.orchestrator.pick.instruction import make_pick_instruction_runtime

            return make_pick_instruction_runtime(self.orch.extra["pick"], self.perceiver, runs_dir=runs_dir)
        return InstructionRuntime.from_orchestrator(self.orch, runs_dir=runs_dir, perceiver=self.perceiver)

    def agent_cfg(self, case_id: str | None = None) -> Any:
        """``AgentCallConfig`` for one call (``case_id`` selects the replayed answer; live providers ignore it).

        Example:
            >>> build_pipeline(load_pipeline_config(), fake=True).agent_cfg("play_001").provider
            'replay'
        """
        from agentic_humanoids.orchestrator.execute_instruction import AgentCallConfig

        return AgentCallConfig(provider=self.pc.agent.provider, provider_kwargs=dict(self.pc.agent.provider_kwargs),
                               overrides=list(self.pc.agent.overrides),
                               case_id=case_id, perception_tier=getattr(self.perceiver, "tier", self.pc.perception.backend))  # fmt: skip

    def describe(self) -> dict[str, Any]:
        """What runs at each stage (for summaries and video cards).

        Example:
            >>> build_pipeline(load_pipeline_config(), fake=True).describe()["agent_provider"]
            'replay'
        """
        from agentic_humanoids.orchestrator.execute_instruction import agent_source_label

        m = self.pc.motion
        return {"task": self.pc.task, "agent_provider": self.pc.agent.provider, "agent_source": agent_source_label(self.pc.agent.provider),
                "perception_backend": self.pc.perception.backend, "perception_tier": getattr(self.perceiver, "tier", None),
                "motion_source": m.source, "api1": {"url": m.api1_url, "k": m.num_candidates} if m.source == "api1" else None,
                **self.extra}  # fmt: skip


def build_pipeline(pc: PipelineConfig, *, fake: bool = False, runs_dir: str | Path | None = None,
                   tracker_overrides: dict | None = None, video: Any = None) -> Pipeline:  # fmt: skip
    """Wire the pipeline. ``fake=True``: kinematic fake simulator on CPU (``gt`` perception only). Otherwise Isaac Lab on
    the visible GPU; a live perception backend installs the torso camera **before** Isaac starts (run under bwrap).
    ``video``: the Isaac runtime's run video (``IsaacButtonRuntime(video=...)``: None = off, ``"auto"``); with a live
    perception backend it is dropped unless ``video.record.with_perception`` is true.

    Example (CPU):
        >>> build_pipeline(load_pipeline_config(), fake=True).orch.sim.__class__.__name__
        'KinematicRuntime'
        >>> p = build_pipeline(load_pipeline_config(path="configs/pipeline_sort.yaml"), fake=True)
        >>> p.orch.sim.__class__.__name__, p.perceiver.perceive().ids()[3:], p.describe()["pick_task"]
        ('KinematicPickRuntime', ['cube_red', 'cube_green', 'cube_blue'], 't200_sort')
    """
    from agentic_humanoids.orchestrator.config import load_orchestrator_config
    from agentic_humanoids.orchestrator.execute_instruction import GTButtonPerceiver
    from agentic_humanoids.orchestrator.execute_skill import OrchestratorRuntime

    cfg = load_orchestrator_config(orchestrator_overrides(pc))
    live = pc.perception.backend != "gt"
    if fake and live:
        raise ValueError(f"perception backend {pc.perception.backend!r} needs the Isaac camera; the fake supports 'gt' only")
    if pc.task != "button":
        return _build_pick_pipeline(pc, cfg, fake=fake, runs_dir=runs_dir, tracker_overrides=tracker_overrides, video=video)
    extra: dict[str, Any] = {}
    if fake:
        from agentic_humanoids.orchestrator.fakes import KinematicRuntime

        sim = KinematicRuntime(walk_gain=0.65)
    elif live:
        from agentic_humanoids.orchestrator.isaac_runtime import IsaacButtonRuntime
        from agentic_humanoids.orchestrator.live_perception import install_live_camera

        if os.environ.get("AH_ISOLATE") == "bwrap":
            os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # the bwrap namespace exposes exactly one GPU (ordinal 0)
        pcfg = install_live_camera(pc.perception.backend, list(pc.perception.overrides))
        sim = IsaacButtonRuntime(cfg, inject_scene=False, tracker_overrides=tracker_overrides or {"gpu": 0}, video=video)
        extra["perception_config"] = pcfg
    elif video is not None:
        from agentic_humanoids.orchestrator.isaac_runtime import IsaacButtonRuntime

        sim = IsaacButtonRuntime(cfg, tracker_overrides=tracker_overrides, video=video)
    else:
        sim = None  # OrchestratorRuntime.from_config launches Isaac with the default scene
    orch = OrchestratorRuntime.from_config(cfg, sim=sim, runs_dir=runs_dir, tracker_overrides=tracker_overrides)
    if live:
        from agentic_humanoids.orchestrator.live_perception import LivePerceiver

        perceiver = LivePerceiver(orch.sim, extra.pop("perception_config"))
    else:
        perceiver = GTButtonPerceiver(orch.sim)
    return Pipeline(pc=pc, orch=orch, perceiver=perceiver, extra=extra)


def _build_pick_pipeline(pc: PipelineConfig, cfg: Any, *, fake: bool, runs_dir: str | Path | None,
                         tracker_overrides: dict | None, video: Any) -> Pipeline:  # fmt: skip
    """``task: pick | sort``: the pick runtime (:class:`~.pick.execute.PickRuntime` in ``orch.extra["pick"]``) on the
    task's scene, reset (seed 0) to the task's ``spawn_xy_yaw`` (a sort: :func:`~.pick.scenes.sort_spawn_xy_yaw`);
    ``gt`` perception (:class:`~.pick.instruction.GTPickPerceiver`) or a live backend on the torso camera
    (:class:`~.pick.instruction.LiveTabletopPerceiver`, Isaac only).

    Example (CPU):
        >>> p = _build_pick_pipeline(load_pipeline_config(["task=pick"]), None, fake=True, runs_dir=None,
        ...                          tracker_overrides=None, video=None)
        >>> p.describe()["pick_task"], sorted(p.perceiver.perceive().ids())
        ('t083', ['ball_red', 'basket', 'mug_green'])
    """
    from agentic_humanoids.orchestrator.config import load_orchestrator_config
    from agentic_humanoids.orchestrator.execute_skill import OrchestratorRuntime
    from agentic_humanoids.orchestrator.pick.config import load_pick_config
    from agentic_humanoids.orchestrator.pick.execute import PickRuntime
    from agentic_humanoids.orchestrator.pick.instruction import GTPickPerceiver, LiveTabletopPerceiver, pick_perception_config
    from agentic_humanoids.orchestrator.pick.scenes import sort_spawn_xy_yaw, task_scene

    cfg = cfg or load_orchestrator_config(orchestrator_overrides(pc))
    pcfg = load_pick_config(list(pc.pick.overrides))
    task_id = pc.pick.task_id or PICK_TASKS[pc.task]
    if task_id not in pcfg.tasks:
        raise ValueError(f"pick.task_id {task_id!r} is not a task of configs/orchestrator_pick.yaml")
    tc = pcfg.tasks[task_id]
    spec = task_scene(pcfg, task_id, layout=pc.pick.layout)
    live = pc.perception.backend != "gt"
    cam = None
    if fake:
        from agentic_humanoids.orchestrator.pick.fakes import KinematicPickRuntime

        sim = KinematicPickRuntime(pcfg, spec)
    else:
        from agentic_humanoids.orchestrator.pick.runtime import IsaacPickRuntime

        if live:
            cam = pick_perception_config(spec, pc.perception.backend, list(pc.perception.overrides))
        if os.environ.get("AH_ISOLATE") == "bwrap":
            os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # the bwrap namespace exposes exactly one GPU (ordinal 0)
        sim = IsaacPickRuntime(cfg, pcfg, spec, tracker_overrides=tracker_overrides or {"gpu": 0}, camera=cam, video=video)
    prt = PickRuntime.from_config(sim, pcfg=pcfg, ocfg=cfg, walk=tc.scene != "ground", runs_dir=runs_dir)
    spawn = sort_spawn_xy_yaw(pcfg) if tc.scene == "sort" else tuple(float(v) for v in tc.spawn_xy_yaw)
    sim.reset(0, spawn)
    orch = OrchestratorRuntime(sim=sim, cfg=cfg, press_source=None, extra={"pick": prt})  # type: ignore[arg-type]
    perceiver = LiveTabletopPerceiver(sim, cam) if cam is not None else GTPickPerceiver(sim)
    return Pipeline(pc=pc, orch=orch, perceiver=perceiver, extra={"pick_task": task_id, "layout": pc.pick.layout})
