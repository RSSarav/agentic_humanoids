"""Loads ``configs/motiongen/pick.yaml`` (every pick number lives there). Pure python (pyyaml); any env.

The file has ``skills`` (registry id -> ``variants`` {variant: profile} + ``default``) and ``profiles`` (one generation
pipeline each: kind, adapter variant, template, filters, refine switches, reach model, optional prompt override).

Example:
    >>> c = load_pick_config()
    >>> c["skills"]["pick_side_table"]["variants"], c["profiles"]["side_stand"]["kind"]
    ({'stand': 'side_stand', 'approach': 'side_approach'}, 'side')
    >>> profile_cfg("ground")["reach"]
    'ground'
"""

from __future__ import annotations

import copy
from functools import lru_cache
from typing import Any

import yaml

from ..config import _merge, load_config, repo_root

__all__ = ["load_pick_config", "profile_cfg", "pick_motiongen_cfg", "pick_path", "hint_cfg", "profile_spec"]


def pick_path():
    """Path of ``configs/motiongen/pick.yaml``.

    Example:
        >>> pick_path().name
        'pick.yaml'
    """
    return repo_root() / "configs" / "motiongen" / "pick.yaml"


@lru_cache(maxsize=1)
def _raw() -> dict[str, Any]:
    with open(pick_path()) as f:
        return yaml.safe_load(f)


def load_pick_config(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """The pick config (YAML read once per process) with ``overrides`` merged recursively on top.

    Example:
        >>> load_pick_config({"bank": {"version": "v9"}})["bank"]["version"]
        'v9'
    """
    return _merge(copy.deepcopy(_raw()), overrides)


def profile_cfg(profile: str, pcfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Settings of one generation profile; raises ``KeyError`` for an unknown name.

    Example:
        >>> profile_cfg("top_stand")["kind"], profile_cfg("side_approach")["variant"]
        ('top', 'approach')
    """
    return (pcfg or load_pick_config())["profiles"][profile]


def pick_motiongen_cfg(cfg: dict[str, Any] | None = None, pcfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """The motiongen config with the pick config attached under ``pick`` (so ``config_hash`` of a pick request covers
    ``pick.yaml``, while button requests keep their hash).

    Example:
        >>> pick_motiongen_cfg()["pick"]["bank"]["dir"]
        'runs/motiongen/bank_pick'
    """
    base = copy.deepcopy(cfg) if cfg is not None else load_config()
    base["pick"] = pcfg or load_pick_config()
    return base


def hint_cfg(cfg: dict[str, Any], profile: str) -> dict[str, Any]:
    """``cfg`` whose GLOBAL ``hint_frame`` map is the profile's map (``pick.yaml`` ``hint_frame.<profile>``), for
    :func:`agentic_humanoids.motiongen.hint_frame.to_hint_frame` called with ``skill=None``.

    Example:
        >>> c = hint_cfg(pick_motiongen_cfg(), "side_approach")
        >>> c["hint_frame"]["profile"], c["hint_frame"]["calibration_file"].endswith("calib_pick_side_approach.yaml")
        ('file', True)
    """
    pm = (cfg.get("pick") or load_pick_config())["hint_frame"][profile]
    return _merge(cfg, {"hint_frame": {**pm, "per_skill": {}}})


def profile_spec(spec: Any, profile: str, pcfg: dict[str, Any] | None = None) -> Any:
    """Registry :class:`SkillSpec` with the profile's prompt (when it overrides), hint template and hint box.

    Example:
        >>> from agentic_humanoids.motiongen.registry import load_registry
        >>> s = profile_spec(load_registry().get("pick_side_table"), "side_stand")
        >>> s.hint_template, s.variant, s.text_prompt.startswith("a person stands in place")
        ('wrist_lift_stand', 'stand', True)
    """
    from ..registry import HintBox

    p = profile_cfg(profile, pcfg)
    upd: dict[str, Any] = {"hint_template": p["hint_template"], "variant": p["variant"]}
    if p.get("text_prompt"):
        upd["text_prompt"] = p["text_prompt"]
    box = p.get("hint_box_hml")
    upd["hint_box_hml"] = HintBox(**box) if box else None
    return spec.model_copy(update=upd)
