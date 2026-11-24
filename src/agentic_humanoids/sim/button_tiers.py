"""Button tiers (main / stress) and the penetration x spring-stiffness sweep grid (user decision).

* **main** (generous): radius 40 mm, travel 10 mm, activation threshold 5 mm.
* **stress** (realistic): radius 10-19 mm (default 15 mm), travel 2-3 mm (default 2.5 mm), threshold 1.5 mm.

The tier values are overrides on top of ``configs/scenes/button.yaml``; they live in
``configs/sim/button_tiers.yaml`` together with the commanded press (15-20 mm penetration, 0.3-0.5 s dwell) and the
per-tier stiffness grid. Spring stiffness can also be changed per environment at run time
(``ButtonSceneHandle.set_spring``), so one Isaac launch covers a whole stiffness column.

Example:
    >>> cfg = tier_config("stress")
    >>> cfg.tier, cfg.button.radius_m, cfg.button.travel_m, cfg.detector.press_threshold_m
    ('stress', 0.015, 0.0025, 0.0015)
    >>> cells = sweep_cells("main")
    >>> len(cells), cells[0].penetration_m, cells[0].stiffness_n_per_m, round(cells[0].damping_ns_per_m, 2)
    (12, 0.015, 150.0, 5.48)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import BaseModel

from .config import DEFAULT_YAML, ButtonSceneConfig
from .paths import repo_root

TIERS_YAML = repo_root() / "configs" / "sim" / "button_tiers.yaml"


class ButtonTier(BaseModel):
    """One tier: overrides for :class:`ButtonSceneConfig` plus the allowed ranges and its stiffness grid.

    Example:
        >>> load_tiers()["main"].radius_range_m
        (0.03, 0.05)
    """

    name: str
    button: dict = {}
    detector: dict = {}
    radius_range_m: tuple[float, float]
    travel_range_m: tuple[float, float]
    sweep_stiffness_n_per_m: list[float]


def _load(path: str | Path = TIERS_YAML) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def load_tiers(path: str | Path = TIERS_YAML) -> dict[str, ButtonTier]:
    """All tiers from ``configs/sim/button_tiers.yaml``.

    Example:
        >>> sorted(load_tiers())
        ['main', 'stress']
    """
    return {k: ButtonTier(name=k, **v) for k, v in _load(path)["tiers"].items()}


def tier_config(name: str = "main", base_yaml: str | Path = DEFAULT_YAML, tiers_yaml: str | Path = TIERS_YAML,
                **button_overrides: float) -> ButtonSceneConfig:
    """Scene config of one tier (base YAML + tier overrides + optional per-call button overrides).

    Per-call ``radius_m`` / ``travel_m`` must stay inside the tier's documented range.

    Args:
        name: "main" or "stress".
        base_yaml: base scene YAML (wall, placement, detector defaults).
        tiers_yaml: tier file.
        **button_overrides: extra ``ButtonConfig`` fields (e.g. ``radius_m=0.010``, ``stiffness_n_per_m=2000``).

    Returns:
        :class:`ButtonSceneConfig` with ``tier`` set.

    Example:
        >>> tier_config("stress", radius_m=0.010).button.radius_m
        0.01
        >>> tier_config("stress", radius_m=0.030)
        Traceback (most recent call last):
        ...
        ValueError: radius_m=0.03 outside the stress tier range (0.01, 0.019)
    """
    tiers = load_tiers(tiers_yaml)
    if name not in tiers:
        raise ValueError(f"unknown button tier {name!r}; known: {sorted(tiers)}")
    t = tiers[name]
    for key, rng in (("radius_m", t.radius_range_m), ("travel_m", t.travel_range_m)):
        v = button_overrides.get(key)
        if v is not None and not (rng[0] - 1e-12 <= v <= rng[1] + 1e-12):
            raise ValueError(f"{key}={v} outside the {name} tier range {tuple(rng)}")
    base = ButtonSceneConfig.from_yaml(base_yaml).model_dump()
    base["button"].update(t.button)
    base["button"].update(button_overrides)
    base["detector"].update(t.detector)
    base["tier"] = name
    return ButtonSceneConfig(**base)


def critical_damping(stiffness_n_per_m: float, mass_kg: float, ratio: float = 1.0) -> float:
    """Damping coefficient ``2 * ratio * sqrt(k m)`` (Ns/m) of a spring-mass cap.

    Example:
        >>> round(critical_damping(300.0, 0.05), 3)
        7.746
    """
    return 2.0 * ratio * math.sqrt(stiffness_n_per_m * mass_kg)


@dataclass(frozen=True)
class SweepCell:
    """One cell of the penetration x stiffness sweep.

    Attributes:
        tier: tier name.
        penetration_m: commanded hand penetration past the cap's rest face at the contact frame.
        stiffness_n_per_m: spring stiffness of the cap.
        damping_ns_per_m: damping (``damping_ratio`` of critical for this stiffness and the tier's cap mass).
        dwell_s: commanded hold at full penetration.

    Example:
        >>> c = sweep_cells('main')[1]; (c.penetration_m, c.stiffness_n_per_m)
        (0.015, 300.0)
    """

    tier: str
    penetration_m: float
    stiffness_n_per_m: float
    damping_ns_per_m: float
    dwell_s: float

    def scene_config(self) -> ButtonSceneConfig:
        """The tier config with this cell's spring.

        Example:
            >>> sweep_cells("stress")[0].scene_config().button.stiffness_n_per_m
            500.0
        """
        return tier_config(self.tier, stiffness_n_per_m=self.stiffness_n_per_m,
                           damping_ns_per_m=self.damping_ns_per_m)


def sweep_cells(tier: str = "main", tiers_yaml: str | Path = TIERS_YAML) -> list[SweepCell]:
    """All (penetration, stiffness) cells of a tier, penetration-major order.

    Example:
        >>> [(c.penetration_m, c.stiffness_n_per_m) for c in sweep_cells("stress")][:2]
        [(0.015, 500.0), (0.015, 1000.0)]
    """
    raw = _load(tiers_yaml)
    t = load_tiers(tiers_yaml)[tier]
    mass = tier_config(tier, tiers_yaml=tiers_yaml).button.cap_mass_kg
    ratio = float(raw["sweep"]["damping_ratio"])
    dwell = float(raw["sweep"]["dwell_s"])
    return [SweepCell(tier, float(p), float(k), critical_damping(float(k), mass, ratio), dwell)
            for p in raw["press_command"]["penetration_m"] for k in t.sweep_stiffness_n_per_m]


def press_command(tiers_yaml: str | Path = TIERS_YAML) -> dict:
    """Commanded press parameters ``{penetration_m: [...], dwell_s: [lo, hi]}`` for the motion side.

    Example:
        >>> press_command()["dwell_s"]
        [0.3, 0.5]
    """
    return dict(_load(tiers_yaml)["press_command"])
