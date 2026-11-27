"""Task scenes (issues 065, 066, 067.1, 067.2, 160): pure-python specs built from ``configs/sim/scenes/*.yaml``.

``build_scene(name, seed, **kw)`` dispatches to the scene builders; every builder returns a
:class:`~agentic_humanoids.sim.scenes.base.SceneSpec`.

Example:
    >>> from agentic_humanoids.sim.scenes import build_scene, SCENES
    >>> SCENES
    ('tabletop', 'ball_basket', 'kick', 'sit', 'punch')
    >>> build_scene("ball_basket", seed=2).name
    'ball_basket'
"""

from __future__ import annotations

from .base import PartSpec, SceneObjectSpec, SceneSpec, sample_xy_non_overlapping

SCENES = ("tabletop", "ball_basket", "kick", "sit", "punch")


def build_scene(name: str, seed: int = 0, config_path: str | None = None, **kw) -> SceneSpec:
    """Build a scene by name from its YAML (``configs/sim/scenes/<name>.yaml`` unless ``config_path``).

    Extra keyword arguments go to the builder (kick: ``center``, ``direction``; sit: ``placement``;
    punch: ``face_center``, ``direction``).

    Example:
        >>> build_scene("kick").get("ball_kick").shape
        'sphere'
    """
    if name == "tabletop":
        from .tabletop import TabletopConfig, build_tabletop

        cfg = TabletopConfig.from_yaml(config_path) if config_path else TabletopConfig.from_yaml()
        return build_tabletop(cfg, seed)
    if name == "ball_basket":
        from .ball_basket import BallBasketConfig, build_ball_basket

        cfg = BallBasketConfig.from_yaml(config_path) if config_path else BallBasketConfig.from_yaml()
        return build_ball_basket(cfg, seed)
    if name == "kick":
        from .kick import KickConfig, build_kick

        cfg = KickConfig.from_yaml(config_path) if config_path else KickConfig.from_yaml()
        return build_kick(cfg, **kw)
    if name == "sit":
        from .sit import SitConfig, build_sit

        cfg = SitConfig.from_yaml(config_path) if config_path else SitConfig.from_yaml()
        return build_sit(cfg, **kw)
    if name == "punch":
        from .punch import PunchConfig, build_punch

        cfg = PunchConfig.from_yaml(config_path) if config_path else PunchConfig.from_yaml()
        return build_punch(cfg, **kw)
    raise ValueError(f"unknown scene {name!r}; known: {SCENES}")


__all__ = ["SCENES", "build_scene", "PartSpec", "SceneObjectSpec", "SceneSpec", "sample_xy_non_overlapping"]
