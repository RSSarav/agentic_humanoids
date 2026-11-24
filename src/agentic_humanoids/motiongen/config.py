"""Loads ``configs/motiongen/motiongen.yaml`` and resolves repository paths.

Pure python (pyyaml only): importable in every environment, no torch/jax.

Example:
    >>> from agentic_humanoids.motiongen.config import load_config, repo_root
    >>> cfg = load_config()
    >>> cfg["sampler"]["n_frames"], cfg["sampler"]["default_num_candidates"]
    (196, 8)
    >>> (repo_root() / "pyproject.toml").is_file()
    True
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

__all__ = ["repo_root", "load_config", "resolve_path", "trajgen_root"]


def repo_root() -> Path:
    """Repository root (``AH_ROOT`` env var overrides the location derived from this file).

    Example:
        >>> (repo_root() / "configs").is_dir()
        True
    """
    env = os.environ.get("AH_ROOT")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[3]


def _merge(base: dict, over: dict | None) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return the motiongen config (YAML file, then ``overrides`` merged recursively on top).

    Example:
        >>> cfg = load_config({"sampler": {"cfg_scale": 3.0}})
        >>> cfg["sampler"]["cfg_scale"], cfg["sampler"]["fps"]
        (3.0, 20)
    """
    path = repo_root() / "configs" / "motiongen" / "motiongen.yaml"
    with open(path) as f:
        cfg = yaml.safe_load(f)
    return _merge(cfg, overrides)


def resolve_path(p: str | os.PathLike) -> Path:
    """Resolve a config path against the repo root (absolute paths are returned unchanged).

    Example:
        >>> resolve_path("configs").is_absolute()
        True
    """
    p = Path(p)
    return p if p.is_absolute() else repo_root() / p


def trajgen_root(cfg: dict[str, Any] | None = None) -> Path:
    """Absolute path of the read-only upstream ``TrajGen`` directory.

    Example:
        >>> trajgen_root().name
        'TrajGen'
    """
    cfg = cfg or load_config()
    return resolve_path(cfg["paths"]["trajgen_root"])
