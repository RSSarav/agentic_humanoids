"""Plug-and-play wiring of the whole API-3 pipeline from one config (``configs/pipeline.yaml``).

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


class PipelineConfig(_Strict):
    """``configs/pipeline.yaml``.

    Example:
        >>> c = load_pipeline_config(["perception.backend=oracle", "motion.source=api1"])
        >>> c.agent.provider, c.perception.backend, c.motion.source
        ('replay', 'oracle', 'api1')
    """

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
        """``InstructionRuntime`` for one API-3 call (fresh per call; the perceiver is shared).

        Example:
            >>> build_pipeline(load_pipeline_config(), fake=True).runtime().timeouts_s["EXECUTE_SKILL"]
            900.0
        """
        from agentic_humanoids.orchestrator.execute_instruction import InstructionRuntime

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
        return {"agent_provider": self.pc.agent.provider, "agent_source": agent_source_label(self.pc.agent.provider),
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
    """
    from agentic_humanoids.orchestrator.config import load_orchestrator_config
    from agentic_humanoids.orchestrator.execute_instruction import GTButtonPerceiver
    from agentic_humanoids.orchestrator.execute_skill import OrchestratorRuntime

    cfg = load_orchestrator_config(orchestrator_overrides(pc))
    live = pc.perception.backend != "gt"
    if fake and live:
        raise ValueError(f"perception backend {pc.perception.backend!r} needs the Isaac camera; the fake supports 'gt' only")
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
