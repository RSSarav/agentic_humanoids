"""Where the skill library lives: ``library/`` at the repository root (``$AH_LIBRARY_DIR`` overrides it).

Example:
    >>> library_root().name, (library_root() / "perception.yaml").is_file()
    ('library', True)
"""

from __future__ import annotations

import os
from pathlib import Path

__all__ = ["library_root", "CATEGORY_FILES"]

#: one YAML per category (``library/README.md``); categories without a file yet are simply absent
CATEGORY_FILES = {"sensor": "sensors.yaml", "perception": "perception.yaml"}


def library_root() -> Path:
    """``$AH_LIBRARY_DIR``, else ``<repo>/library`` (repo root from ``common.runs.repo_root``: ``$AH_ROOT`` or the source tree).

    Example:
        >>> library_root().is_dir()
        True
    """
    env = os.environ.get("AH_LIBRARY_DIR")
    if env:
        return Path(env)
    from agentic_humanoids.common.runs import repo_root

    return repo_root() / "library"
