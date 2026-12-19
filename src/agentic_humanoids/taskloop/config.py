"""Settings of the generic task loop: ``configs/taskloop.yaml``, validated here. Every tolerance, cap, window and
threshold of :mod:`agentic_humanoids.taskloop` comes from :class:`TaskloopConfig`; none is inlined in code.

Example:
    >>> c = load_taskloop_config()
    >>> c.tolerances.position_m, c.hero.shift_gain, c.hero.ik_max_m, c.retries.max_tries_per_gate, c.generation.host
    (0.02, 1.6, 0.1, 3, 'local')
    >>> try:
    ...     HeroCfg(pass_m=0.05, ik_max_m=0.04)
    ... except ValueError as e:
    ...     print(str(e).splitlines()[1].strip()[:69])
    Value error, need 0 < pass_m < ik_max_m <= abort_m, got 0.05 / 0.04 /
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field, model_validator

from agentic_humanoids.common.runs import repo_root
from agentic_humanoids.schemas.base import AHModel

__all__ = [
    "TaskloopConfig", "TolerancesCfg", "RetriesCfg", "HeroCfg", "StandoffCfg", "ExploreCfg", "StanceCfg",
    "PerceptionCfg", "MonitorsCfg", "GenerationCfg", "SshGenCfg", "IkCfg", "ContextCfg", "LoggingCfg", "AutonomyCfg",
    "load_taskloop_config", "DEFAULT_PATH",
]  # fmt: skip

#: repository-relative path of the config file
DEFAULT_PATH = "configs/taskloop.yaml"

_Pos = Field(gt=0.0, allow_inf_nan=False)


class TolerancesCfg(AHModel):
    """``tolerances``: ``position_m`` palm-to-target error that counts as reached.

    Example:
        >>> TolerancesCfg().position_m
        0.02
    """

    position_m: float = Field(default=0.02, gt=0.0)


class RetriesCfg(AHModel):
    """``retries`` (R12), all PER STRATEGY (a spent budget starts a new strategy, it never ends the task): per-gate
    cap, identical failure codes in a row before Claude must change the plan, replans, wall clock.

    Example:
        >>> RetriesCfg().identical_failures_escalate
        3
    """

    max_tries_per_gate: int = Field(default=3, ge=1)
    identical_failures_escalate: int = Field(default=3, ge=1)
    max_replans: int = Field(default=3, ge=0)
    wall_clock_s: float = Field(default=900.0, gt=0.0)


class HeroCfg(AHModel):
    """``hero`` (R4 HERO window + the IK-vs-regenerate rule): ``pass_m`` < ``ik_max_m`` <= ``abort_m``.

    Example:
        >>> HeroCfg().abort_m
        0.15
    """

    pass_m: float = Field(default=0.02, gt=0.0)
    shift_gain: float = Field(default=1.6, gt=0.0, le=3.0)
    ik_max_m: float = Field(default=0.10, gt=0.0)
    abort_m: float = Field(default=0.15, gt=0.0)

    @model_validator(mode="after")
    def _order(self) -> HeroCfg:
        if not (0 < self.pass_m < self.ik_max_m <= self.abort_m):
            raise ValueError(f"need 0 < pass_m < ik_max_m <= abort_m, got {self.pass_m:g} / {self.ik_max_m:g} / {self.abort_m:g}")
        return self


class StandoffCfg(AHModel):
    """``standoff``: stop distance = half depth along the approach + clearance + grasp extra, Claude-adjustable.

    Example:
        >>> StandoffCfg().grasp_extra_m["pinch"]
        0.01
    """

    palm_clearance_m: float = Field(default=0.03, ge=0.0)
    grasp_extra_m: dict[str, float] = Field(default_factory=lambda: {"power": 0.0, "pinch": 0.01, "top": 0.0, "touch": -0.02})
    default_depth_m: float = Field(default=0.06, gt=0.0)
    min_m: float = Field(default=0.02, ge=0.0)
    max_m: float = Field(default=0.25, gt=0.0)
    claude_adjust_max_m: float = Field(default=0.05, ge=0.0)

    @model_validator(mode="after")
    def _order(self) -> StandoffCfg:
        if self.min_m > self.max_m:
            raise ValueError(f"standoff min_m {self.min_m:g} > max_m {self.max_m:g}")
        return self


class ExploreCfg(AHModel):
    """``explore``: step-0 retry knobs and the caps of the small explore moves.

    Example:
        >>> ExploreCfg().max_turn_deg
        90.0
    """

    retry_score_scale: float = Field(default=0.6, gt=0.0, le=1.0)
    retry_methods: list[str] = Field(default_factory=lambda: ["colour", "claude"])
    max_hypotheses: int = Field(default=4, ge=1)
    max_moves: int = Field(default=8, ge=0)
    max_displacement_m: float = Field(default=2.0, ge=0.0)
    max_step_m: float = Field(default=0.5, gt=0.0)
    max_sidestep_m: float = Field(default=0.3, gt=0.0)
    max_turn_deg: float = Field(default=90.0, gt=0.0, le=180.0)
    max_walk_m: float = Field(default=1.5, gt=0.0)
    max_look_lower_m: float = Field(default=0.25, gt=0.0)


class StanceCfg(AHModel):
    """``stance`` (R5 Being-0): the target's band in ``robot_base`` for manipulation from the current stance.

    Example:
        >>> StanceCfg().band_x_m
        (0.25, 0.55)
    """

    band_x_m: tuple[float, float] = (0.25, 0.55)
    band_y_m: tuple[float, float] = (-0.35, 0.35)
    band_z_m: tuple[float, float] = (0.55, 1.20)


class PerceptionCfg(AHModel):
    """``perception``: C0 freshness, R9 self-verification of an ambiguous detection (resolved by sensing, never by
    asking) and the Claude-vision (VLM) locate fallback.

    ``same_object_overlap`` / ``same_object_margin_m``: two detections whose robot_base boxes (centre +- extents / 2,
    grown by the margin) overlap by at least that fraction of the smaller box, or whose centre lies inside the other
    box, are ONE physical object: merged before the ambiguity test. ``disambiguate``: what code tries, in order, when
    two DISTINCT objects still score within ``ambiguity_margin``: ``fresh_frame`` (locate again on a new frame),
    ``claude`` (the Claude-vision locate: its box picks the candidate). ``track_radius_m``: after a motion toward a
    located object, the candidate within this distance of where it was is that object.

    Example:
        >>> PerceptionCfg().ambiguity_margin, PerceptionCfg().vlm_fallback, PerceptionCfg().disambiguate
        (0.1, True, ['fresh_frame', 'claude'])
    """

    min_confidence: float = Field(default=0.15, ge=0.0, le=1.0)  # OWLv2 scale (configs/taskloop.yaml)
    ambiguity_margin: float = Field(default=0.10, ge=0.0, le=1.0)
    max_age_s: float = Field(default=2.0, gt=0.0)
    vlm_fallback: bool = True
    vlm_disagree_iou: float = Field(default=0.30, ge=0.0, le=1.0)
    vlm_compare_min_score: float = Field(default=0.10, ge=0.0, le=1.0)
    same_object_overlap: float = Field(default=0.25, gt=0.0, le=1.0)
    same_object_margin_m: float = Field(default=0.02, ge=0.0, le=0.2)
    disambiguate: list[Literal["fresh_frame", "claude"]] = Field(default_factory=lambda: ["fresh_frame", "claude"])
    track_radius_m: float = Field(default=0.15, gt=0.0, le=1.0)


class AutonomyCfg(AHModel):
    """``autonomy``: the agent plans and recovers on its own (user directive 2026-12-18).

    ``ask_user`` false (default): the ``ask_user`` tool is not offered, the prompt never mentions it and the static
    check refuses ``ask_user`` plan nodes; doubt is resolved by sensing. ``max_strategies`` 0 (default): no cap, the run
    ends only on success, the user's Stop / a rejected card, or a safety stop; > 0 is an opt-in cap (tests,
    unattended runs). ``brain_retries`` / ``brain_retry_wait_s``: LLM call errors in a row before the run ends as
    ``error`` (the planner itself is unreachable). ``max_reflections_chars``: the REFLECT summaries of earlier
    strategies kept in Claude's prompt.

    Example:
        >>> AutonomyCfg().ask_user, AutonomyCfg().max_strategies
        (False, 0)
    """

    ask_user: bool = False
    max_strategies: int = Field(default=0, ge=0)
    brain_retries: int = Field(default=3, ge=0)
    brain_retry_wait_s: float = Field(default=5.0, ge=0.0)
    max_reflections_chars: int = Field(default=2400, ge=200)


class MonitorsCfg(AHModel):
    """``monitors`` (R8 DoReMi / Code-as-Monitor).

    Example:
        >>> MonitorsCfg().tilt_deg
        12.0
    """

    poll_hz: float = Field(default=50.0, gt=0.0)
    grace_s: float = Field(default=0.3, ge=0.0)
    tilt_deg: float = Field(default=12.0, gt=0.0)
    unexpected_force_n: float = Field(default=8.0, gt=0.0)
    tracking_error_rad: float = Field(default=0.35, gt=0.0)


class SshGenCfg(AHModel):
    """``generation.ssh``: the NAMES of the ``configs/real/hosts.env`` keys of the remote GPU host.

    Example:
        >>> SshGenCfg().host_env
        'AH_TASKLOOP_GEN_HOST'
    """

    host_env: str = "AH_TASKLOOP_GEN_HOST"
    repo_env: str = "AH_TASKLOOP_GEN_REPO"
    python_env: str = "AH_TASKLOOP_GEN_PY"


class IkCfg(AHModel):
    """``generation.ik``: end-effector of the IK correction (the Inspire palm point of the hand model).

    Example:
        >>> IkCfg().end_effector
        'inspire_palm'
    """

    end_effector: Literal["inspire_palm"] = "inspire_palm"
    hand_model: str = "configs/real/inspire_hand_model.yaml"


class GenerationCfg(AHModel):
    """``generation``: where DreamControl runs (``local`` default, or ``ssh``), timeouts, the IK end-effector.

    Example:
        >>> g = GenerationCfg(host="ssh"); g.host, g.ssh.repo_env
        ('ssh', 'AH_TASKLOOP_GEN_REPO')
        >>> g.resolve_ssh({"AH_TASKLOOP_GEN_HOST": "me@gpu", "AH_TASKLOOP_GEN_REPO": "~/ah", "AH_TASKLOOP_GEN_PY": "py"})
        ('me@gpu', '~/ah', 'py')
    """

    host: Literal["local", "ssh"] = "local"
    local_python: str = ".envs/trajgen/bin/python"
    min_free_gpu_gb: float = Field(default=4.0, ge=0.0)
    timeout_s: float = Field(default=300.0, gt=0.0)
    ssh: SshGenCfg = Field(default_factory=SshGenCfg)
    ik: IkCfg = Field(default_factory=IkCfg)

    def resolve_ssh(self, hosts: dict[str, str]) -> tuple[str, str, str]:
        """``(login, repo, python)`` of the remote host from a ``load_hosts()`` dict; ``ValueError`` names a missing key.

        Example: see the class docstring.
        """
        keys = (self.ssh.host_env, self.ssh.repo_env, self.ssh.python_env)
        missing = [k for k in keys if not hosts.get(k)]
        if missing:
            raise ValueError(f"generation.host ssh needs {', '.join(missing)} in configs/real/hosts.env")
        return hosts[keys[0]], hosts[keys[1]], hosts[keys[2]]


class ContextCfg(AHModel):
    """``context`` (R3 Inner Monologue, R10 CaP-X context hygiene).

    Example:
        >>> ContextCfg().step_text_max_chars
        600
    """

    step_text_max_chars: int = Field(default=600, ge=40)
    max_history_chars: int = Field(default=8000, ge=200)
    images_after_first_look: bool = False


class LoggingCfg(AHModel):
    """``logging`` (R13): gate-verdict log file name in the run folder.

    Example:
        >>> LoggingCfg().gate_log
        'gate_verdicts.jsonl'
    """

    gate_log: str = "gate_verdicts.jsonl"


class TaskloopConfig(AHModel):
    """The whole ``configs/taskloop.yaml`` (defaults match the file).

    Example:
        >>> TaskloopConfig().explore.max_moves
        8
    """

    config_version: int = 1
    tolerances: TolerancesCfg = Field(default_factory=TolerancesCfg)
    retries: RetriesCfg = Field(default_factory=RetriesCfg)
    hero: HeroCfg = Field(default_factory=HeroCfg)
    standoff: StandoffCfg = Field(default_factory=StandoffCfg)
    explore: ExploreCfg = Field(default_factory=ExploreCfg)
    stance: StanceCfg = Field(default_factory=StanceCfg)
    perception: PerceptionCfg = Field(default_factory=PerceptionCfg)
    monitors: MonitorsCfg = Field(default_factory=MonitorsCfg)
    generation: GenerationCfg = Field(default_factory=GenerationCfg)
    context: ContextCfg = Field(default_factory=ContextCfg)
    logging: LoggingCfg = Field(default_factory=LoggingCfg)
    autonomy: AutonomyCfg = Field(default_factory=AutonomyCfg)


def load_taskloop_config(path: str | Path | None = None) -> TaskloopConfig:
    """Load and validate ``configs/taskloop.yaml`` (``path`` or ``$AH_TASKLOOP_CONFIG`` overrides; relative paths are
    taken from the repository root).

    Example:
        >>> load_taskloop_config().standoff.palm_clearance_m
        0.03
    """
    p = Path(path or os.environ.get("AH_TASKLOOP_CONFIG") or DEFAULT_PATH)
    if not p.is_absolute():
        p = repo_root() / p
    return TaskloopConfig.model_validate(yaml.safe_load(p.read_text()) or {})
