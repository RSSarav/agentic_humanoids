"""Configurable numbers of the scene smoke runs (``configs/sim/m3a_smoke.yaml``: ``scripted`` + ``acceptance`` blocks).

``scene_plan`` reads :class:`ScriptedConfig` (probe / pelvis-proxy geometry, drop height, script defaults);
``scene_analysis`` reads :class:`AcceptanceConfig` (settle step and the verdict thresholds). Other keys of the YAML
(``runs``, ``button_tiers``, ``clip`` ...) belong to ``scripts/sim/make_m3a_configs.py`` / ``render_m3a_clip.py``.

Example:
    >>> c = SmokeConfig.from_yaml()
    >>> c.scripted.proxy_mass_kg, c.scripted.drop_height_m, c.acceptance.settle_step, c.acceptance.max_follow_err_m
    (10.0, 0.3, 99, 0.005)
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

from .paths import repo_root

DEFAULT_YAML = repo_root() / "configs" / "sim" / "m3a_smoke.yaml"


class ScriptedConfig(BaseModel):
    """Scripted probe / pelvis-proxy numbers (env-local world, metres, kg).

    Example:
        >>> ScriptedConfig().probe_size_m
        (0.08, 0.08, 0.08)
    """

    probe_size_m: tuple[float, float, float] = (0.08, 0.08, 0.08)
    proxy_size_m: tuple[float, float, float] = (0.30, 0.25, 0.12)
    proxy_mass_kg: float = 10.0
    proxy_park: tuple[float, float, float] = (-0.8, 0.9, 0.061)
    proxy_drop_gap_m: float = 0.05
    proxy_beside_m: float = 0.6
    drop_height_m: float = 0.30
    lift_m: float = 0.15
    hold_s: float = 2.0
    pass_by_offset_m: float = 0.10
    push_m: float = 0.30


class AcceptanceConfig(BaseModel):
    """Verdict thresholds of ``scene_analysis`` (spec acceptance numbers).

    Example:
        >>> AcceptanceConfig().settle_max_disp_m, AcceptanceConfig().ball_speed_from_step
        (0.005, 49)
    """

    settle_step: int = 99
    settle_max_disp_m: float = 0.005
    settle_max_penetration_m: float = 0.002
    ball_speed_from_step: int = 49
    settle_max_ball_speed_mps: float = 0.01
    max_follow_err_m: float = 0.005
    basket_stay_s: float = 3.0


class SmokeConfig(BaseModel):
    """The two blocks (other YAML keys are ignored here).

    Example:
        >>> SmokeConfig().acceptance.basket_stay_s
        3.0
    """

    model_config = ConfigDict(extra="ignore")
    scripted: ScriptedConfig = ScriptedConfig()
    acceptance: AcceptanceConfig = AcceptanceConfig()

    @classmethod
    def from_yaml(cls, path: str | Path = DEFAULT_YAML) -> SmokeConfig:
        """Load ``configs/sim/m3a_smoke.yaml`` (cached for the default path).

        Example:
            >>> SmokeConfig.from_yaml().scripted.proxy_size_m
            (0.3, 0.25, 0.12)
        """
        return _load(str(path))


@lru_cache(maxsize=4)
def _load(path: str) -> SmokeConfig:
    with open(path) as f:
        return SmokeConfig(**(yaml.safe_load(f) or {}))
