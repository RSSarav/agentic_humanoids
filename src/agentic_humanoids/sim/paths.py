"""Repository-relative paths for the sim module (never host-specific absolute paths).

The repository root is ``$AH_ROOT`` when set, otherwise derived from this file's location
(``src/agentic_humanoids/sim/paths.py`` -> three levels up). SONIC's checkout is
``$AH_SONIC_DIR`` or ``<root>/submodules/GR00T-WholeBodyControl``.

Example:
    >>> (repo_root() / "src" / "agentic_humanoids" / "sim" / "paths.py").exists()
    True
    >>> sonic_dir().name
    'GR00T-WholeBodyControl'
    >>> resolve("configs/scenes/button.yaml") == repo_root() / "configs/scenes/button.yaml"
    True
"""

from __future__ import annotations

import os
from pathlib import Path


def repo_root() -> Path:
    """Repository root: ``$AH_ROOT`` or the directory three levels above ``src/agentic_humanoids/sim``.

    Example:
        >>> (repo_root() / "pyproject.toml").exists()
        True
    """
    env = os.environ.get("AH_ROOT")
    return Path(env).resolve() if env else Path(__file__).resolve().parents[3]


def sonic_dir() -> Path:
    """SONIC (GR00T-WholeBodyControl) checkout: ``$AH_SONIC_DIR`` or ``<root>/submodules/GR00T-WholeBodyControl``.

    Example:
        >>> sonic_dir().parent.name
        'submodules'
    """
    env = os.environ.get("AH_SONIC_DIR")
    return Path(env).resolve() if env else repo_root() / "submodules" / "GR00T-WholeBodyControl"


def resolve(path: str | os.PathLike) -> Path:
    """Absolute paths are returned unchanged; relative paths are taken relative to :func:`repo_root`.

    Example:
        >>> resolve("/abs/x").as_posix()
        '/abs/x'
        >>> resolve("runs/sim").relative_to(repo_root()).as_posix()
        'runs/sim'
    """
    p = Path(path)
    return p if p.is_absolute() else repo_root() / p
