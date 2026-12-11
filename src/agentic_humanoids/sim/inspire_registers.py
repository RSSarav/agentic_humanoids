"""Register <-> joint maths of the Inspire RH56DFTP hand, pydantic-free: the gear_sonic sim interpreter that runs
``scripts/real/sim/sim_robot.py`` (unitree_sdk2py, MuJoCo, no pydantic) imports it with a plain-attribute config.

``cfg`` is any object with the :class:`~agentic_humanoids.sim.inspire_hand.InspireHandConfig` attributes used here
(``actuated[name].joint / lower / upper``, ``mimic[name].parent / multiplier``, ``open_registers``,
``close_registers``, ``force_links``, ``force_register_per_n``); :mod:`.inspire_hand` re-exports every name.

Example:
    >>> from types import SimpleNamespace as N
    >>> c = N(actuated={r: N(joint=r, lower=0.0, upper=1.0) for r in REGISTERS}, mimic={})
    >>> registers_to_radians([1000, 0, 500, 1000, 1000, 1000], c).tolist()
    [0.0, 1.0, 0.5, 0.0, 0.0, 0.0]
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from .inspire_hand import InspireHandConfig

REGISTERS = ("pinky", "ring", "middle", "index", "thumb_bend", "thumb_rot")


def _cfg() -> InspireHandConfig:
    """The repository's hand config (doctests; needs pydantic)."""
    from .inspire_hand import InspireHandConfig

    return InspireHandConfig.from_yaml()


def registers_to_radians(regs: Any, cfg: InspireHandConfig) -> np.ndarray:
    """Register angles (6, 0..1000, clipped) -> actuated joint angles (rad, register order).

    Example:
        >>> registers_to_radians([1000] * 5 + [0], _cfg()).round(4).tolist()
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.1641]
    """
    r = np.clip(np.asarray(regs, float), 0.0, 1000.0)
    lo = np.array([cfg.actuated[n].lower for n in REGISTERS])
    hi = np.array([cfg.actuated[n].upper for n in REGISTERS])
    return hi - r / 1000.0 * (hi - lo)


def radians_to_registers(q: Any, cfg: InspireHandConfig) -> list[int]:
    """Inverse of :func:`registers_to_radians` (rounded, clipped to 0..1000).

    Example:
        >>> radians_to_registers([0.0, 1.4381, 0.0, 0.0, 0.2932, 1.1641], _cfg())
        [1000, 0, 1000, 1000, 500, 0]
    """
    lo = np.array([cfg.actuated[n].lower for n in REGISTERS])
    hi = np.array([cfg.actuated[n].upper for n in REGISTERS])
    r = (hi - np.asarray(q, float)) / (hi - lo) * 1000.0
    return [int(v) for v in np.clip(np.rint(r), 0, 1000)]


def full_targets(q_act: Any, cfg: InspireHandConfig) -> np.ndarray:
    """Actuated targets (6, register order) -> all 12 joint targets (:func:`all_joint_names` order): each mimic joint
    gets ``multiplier * parent target`` (chains such as thumb_4 <- thumb_3 <- thumb_2 resolved in order).

    Example:
        >>> full_targets([0, 0, 0, 1.0, 0.5, 0], _cfg()).round(4).tolist()[6:]
        [0.4012, 0.3806, 1.0843, 0.0, 0.0, 0.0]
    """
    val = {cfg.actuated[r].joint: float(v) for r, v in zip(REGISTERS, np.asarray(q_act, float))}
    for m, spec in cfg.mimic.items():
        val[m] = spec.multiplier * val[spec.parent]
    return np.array([val[cfg.actuated[r].joint] for r in REGISTERS] + [val[m] for m in cfg.mimic])


def closure_registers(closure: float, cfg: InspireHandConfig) -> np.ndarray:
    """Registers at ``closure`` (0 = ``open_registers``, 1 = ``close_registers``, linear).

    Example:
        >>> closure_registers(0.5, _cfg()).tolist()
        [500.0, 500.0, 500.0, 500.0, 600.0, 0.0]
    """
    w = float(np.clip(closure, 0.0, 1.0))
    return (1 - w) * np.asarray(cfg.open_registers, float) + w * np.asarray(cfg.close_registers, float)


def forces_to_registers(force_n: dict[str, float], cfg: InspireHandConfig) -> list[int]:
    """Per-link contact force magnitudes (N, keyed by short link name e.g. ``index_2``) -> 6 force registers.

    Example:
        >>> forces_to_registers({"index_2": 1.0, "index_1": 0.5, "thumb_4": 2.0}, _cfg())
        [0, 0, 0, 153, 204, 0]
    """
    out = []
    for r in REGISTERS:
        f = sum(float(force_n.get(link, 0.0)) for link in cfg.force_links.get(r, []))
        out.append(int(min(32767, round(f * cfg.force_register_per_n))))
    return out
