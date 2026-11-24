"""Typed view of ``configs/eval_gates.yaml`` (metric parameters, statistics settings, tiered gates).

Nothing numeric is hard-coded in the metric code: functions take one of these small models and default to
:func:`load_eval_config` (the repo file, or ``$AH_CONFIG_DIR/eval_gates.yaml``). The pydantic defaults below mirror the yaml
and a unit test asserts they stay identical.

Example:
    >>> cfg = load_eval_config()
    >>> cfg.stability.fall_z_m, cfg.stability.fall_hold_s, cfg.stats.bootstrap_resamples
    (0.45, 0.2, 10000)
    >>> [g.id for g in cfg.gates if g.tier == "T3"][:2]
    ['t3.press_rate', 't3.press_wilson_lower']
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, model_validator

from agentic_humanoids.common.config import ConfigModel, load_config

__all__ = [
    "StabilityCfg",
    "JitterCfg",
    "EeCfg",
    "StatsCfg",
    "GateSpec",
    "EvalGatesConfig",
    "load_eval_config",
]


class _Sub(BaseModel):
    model_config = ConfigDict(extra="forbid")


class StabilityCfg(_Sub):
    """Fall / stepping parameters (issue 090). Defaults = the 058 fall guard.

    Example:
        >>> StabilityCfg().fall_tilt_deg
        45.0
    """

    fall_z_m: float = 0.45
    fall_tilt_deg: float = 45.0
    fall_hold_s: float = 0.2
    stance_height_margin_m: float = 0.03
    stance_speed_mps: float = 0.1
    step_lift_m: float = 0.03


class JitterCfg(_Sub):
    """Jitter parameters (issue 091).

    Example:
        >>> JitterCfg().savgol_window
        9
    """

    savgol_window: int = 9
    savgol_polyorder: int = 4
    hf_cutoff_hz: float = 5.0
    welch_nperseg: int = 128


class EeCfg(_Sub):
    """End-effector metric parameters (issue 089).

    Example:
        >>> EeCfg().dwell_s
        0.3
    """

    dwell_s: float = 0.3
    interaction_pre_s: float = 0.5
    interaction_post_s: float = 0.5
    press_normal_lookback: int = 15
    underreach_window: int = 5
    dwell_radius_m: float = 0.010


class StatsCfg(_Sub):
    """Statistics settings (issue 098).

    Example:
        >>> StatsCfg().seed
        20261123
    """

    bootstrap_resamples: int = 10000
    seed: int = 20261123
    confidence: float = 0.95
    min_n_task_claim: int = 50
    low_n_pairs: int = 5


class GateSpec(_Sub):
    """One gate (see the header of ``configs/eval_gates.yaml`` for field meanings).

    Example:
        >>> g = GateSpec(id="x", tier="T2", metric="mpjpe_l_mm", op="<=", gate=30.0)
        >>> g.stat, g.applies
        ('value', '.*')
    """

    id: str
    tier: Literal["T1", "T2", "T3"]
    metric: str
    op: Literal["<=", ">=", "==", "in"]
    gate: float | list[float]
    goal: float | list[float] | None = None
    stat: Literal["value", "mean", "median", "p90", "p95", "max", "min", "rate", "wilson_lower"] = (
        "value"
    )
    applies: str = ".*"
    exclude: str | None = None
    requires: dict[str, Any] | None = None
    min_n: int = 1
    provisional: bool = False
    basis: str = ""

    @model_validator(mode="after")
    def _check(self) -> GateSpec:
        if (self.op == "in") != isinstance(self.gate, list):
            raise ValueError(
                f"gate {self.id}: op 'in' needs a [lo, hi] list and only 'in' may use one"
            )
        return self


class EvalGatesConfig(ConfigModel):
    """The whole ``eval_gates.yaml``.

    Example:
        >>> load_eval_config().stats.min_n_task_claim
        50
    """

    stability: StabilityCfg = StabilityCfg()
    jitter: JitterCfg = JitterCfg()
    ee: EeCfg = EeCfg()
    stats: StatsCfg = StatsCfg()
    report_only: list[str] = []
    gates: list[GateSpec] = []


_CACHE: dict[str, EvalGatesConfig] = {}


def load_eval_config(
    name: str = "eval_gates", overrides: list[str] | None = None
) -> EvalGatesConfig:
    """Load ``configs/<name>.yaml`` as an :class:`EvalGatesConfig` (cached when no overrides).

    Example:
        >>> load_eval_config(overrides=["stability.fall_z_m=0.40"]).stability.fall_z_m
        0.4
    """
    if overrides:
        return load_config(name, overrides, model=EvalGatesConfig)  # type: ignore[return-value]
    if name not in _CACHE:
        _CACHE[name] = load_config(name, model=EvalGatesConfig)  # type: ignore[assignment]
    return _CACHE[name]
