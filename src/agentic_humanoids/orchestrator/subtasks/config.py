"""Subtask chain configuration (``configs/orchestrator/subtask_checks.yaml``) as a validated pydantic model.

Example:
    >>> cfg = load_subtask_config()
    >>> cfg.enabled, [s.name for s in cfg.skills["pick_side_table"]]
    (False, ['stance', 'approach', 'pre_grasp', 'close', 'lift'])
    >>> cfg.checks["pre_grasp"].check, cfg.checks["pre_grasp"].sensors, cfg.checks["pre_grasp"].params["max_error_cm"]
    ('palm_to_target', ['joint_encoders', 'camera'], 3.0)
"""

from __future__ import annotations

from typing import Any, Literal, Sequence

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agentic_humanoids.common.config import ConfigModel, load_config

__all__ = ["SubtaskConfig", "SubtaskSpec", "CheckSpec", "LimitsCfg", "MotionCfg", "RealCfg", "load_subtask_config"]


class _Sub(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LimitsCfg(_Sub):
    """Code-enforced retry limits.

    Example:
        >>> LimitsCfg().max_replans_per_object
        3
    """

    max_replans_per_object: int = 3
    max_identical_failures: int = 3
    min_target_change_m: float = 0.01
    min_stance_change_m: float = 0.02
    min_stance_change_deg: float = 3.0


class MotionCfg(_Sub):
    """Per-subtask motion numbers.

    Example:
        >>> MotionCfg().pre_grasp_standoff_m
        0.08
    """

    pre_grasp_standoff_m: float = 0.08
    ik_move_s: float = 1.0
    ik_hold_s: float = 0.4
    close_stroke_s: float = 1.0
    close_dwell_s: float = 0.6
    lift_m: float = 0.06
    transport_clearance_m: float = 0.15
    lower_clearance_m: float = 0.03
    retreat_m: float = 0.08
    release_hold_s: float = 0.8
    approach_hold_s: float = 0.5
    pass_motion_prompt: bool = True


class RealCfg(_Sub):
    """Real G1 numbers (``real`` block).

    Example:
        >>> RealCfg().held_min_fingers
        2
    """

    reach_box_x_m: list[float] = Field(default=[0.26, 0.37], min_length=2, max_length=2)
    reach_abs_y_m: list[float] = Field(default=[0.04, 0.29], min_length=2, max_length=2)
    max_object_rb_z_m: float = 1.10
    held_min_fingers: int = 2
    evidence_dir: str = "runs/real/subtasks"


class SubtaskSpec(_Sub):
    """One subtask of a chain.

    Example:
        >>> SubtaskSpec(name="lift", motion="ik", stage="track", checks=["lift"]).motion
        'ik'
    """

    name: str
    motion: Literal["dreamcontrol", "ik", "hand", "walk", "none"]
    stage: str
    checks: list[str] = Field(default_factory=list)


class CheckSpec(BaseModel):
    """One check entry: verifier name, sensors, when, error code; every other key is a threshold (``params``).

    Example:
        >>> c = CheckSpec.model_validate({"check": "lift", "sensors": ["camera"], "min_rise_cm": 3.0})
        >>> c.when, c.params
        ('post', {'min_rise_cm': 3.0})
    """

    model_config = ConfigDict(extra="allow")
    check: str
    sensors: list[str] = Field(default_factory=list)
    when: Literal["pre", "post"] = "post"
    error_code: str = "TRACKING_FAULT"

    @property
    def params(self) -> dict[str, Any]:
        """Thresholds (the extra keys).

        Example:
            >>> CheckSpec(check="x", max_cm=2.0).params
            {'max_cm': 2.0}
        """
        return dict(self.model_extra or {})


class SubtaskConfig(ConfigModel):
    """``configs/orchestrator/subtask_checks.yaml``.

    Example:
        >>> load_subtask_config(["limits.max_replans_per_object=1"]).limits.max_replans_per_object
        1
    """

    enabled: bool = False
    limits: LimitsCfg = Field(default_factory=LimitsCfg)
    motion: MotionCfg = Field(default_factory=MotionCfg)
    real: RealCfg = Field(default_factory=RealCfg)
    skills: dict[str, list[SubtaskSpec]]
    checks: dict[str, CheckSpec]

    @model_validator(mode="after")
    def _known_checks(self) -> "SubtaskConfig":
        from agentic_humanoids.orchestrator.subtasks.checks import CHECKS

        for sk, subs in self.skills.items():
            for s in subs:
                for c in s.checks:
                    if c not in self.checks:
                        raise ValueError(f"skills.{sk}.{s.name}: unknown check id {c!r}")
        for k, c in self.checks.items():
            if c.check not in CHECKS:
                raise ValueError(f"checks.{k}: unknown verifier {c.check!r} (known: {sorted(CHECKS)})")
        return self

    def subtask_names(self, skill_id: str) -> list[str]:
        """Subtask names of a skill's chain.

        Example:
            >>> load_subtask_config().subtask_names("place")
            ['transport', 'lower', 'release', 'retreat']
        """
        return [s.name for s in self.skills.get(skill_id, [])]


def load_subtask_config(overrides: Sequence[str] | None = None) -> SubtaskConfig:
    """Load ``configs/orchestrator/subtask_checks.yaml`` with dotted overrides.

    Example:
        >>> load_subtask_config(["enabled=true"]).enabled
        True
    """
    return load_config("orchestrator/subtask_checks", overrides, model=SubtaskConfig)  # type: ignore[return-value]
