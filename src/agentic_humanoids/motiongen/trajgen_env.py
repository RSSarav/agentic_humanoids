"""Make the read-only upstream ``TrajGen`` importable and handle its cwd-relative file reads.

TrajGen's packages (``model``, ``diffusion``, ``utils``, ...) are namespace packages resolved from the
current directory, and ``GaussianDiffusion.__init__`` reads ``./dataset/...`` relative to the cwd. We never
edit the submodule; instead we put it on ``sys.path`` and briefly ``chdir`` into it while those files are read.
Bytecode writing is disabled so no ``__pycache__`` appears inside the submodule.

Runs only in the ``trajgen`` environment when torch is needed; this module itself imports nothing heavy.

Example:
    >>> from agentic_humanoids.motiongen.trajgen_env import ensure_trajgen_on_path, in_trajgen_cwd
    >>> root = ensure_trajgen_on_path()
    >>> root.name
    'TrajGen'
    >>> import os
    >>> with in_trajgen_cwd():
    ...     os.path.isdir("dataset")
    True
"""

from __future__ import annotations

import contextlib
import os
import sys
from pathlib import Path

from .config import load_config, trajgen_root

__all__ = ["ensure_trajgen_on_path", "in_trajgen_cwd", "ensure_retarget_helpers_on_path"]


def ensure_trajgen_on_path(cfg: dict | None = None) -> Path:
    """Put the upstream TrajGen root on ``sys.path`` (idempotent) and disable bytecode writing.

    Example:
        >>> import sys
        >>> str(ensure_trajgen_on_path()) in sys.path
        True
    """
    sys.dont_write_bytecode = True
    root = trajgen_root(cfg or load_config())
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def ensure_retarget_helpers_on_path(cfg: dict | None = None) -> Path:
    """Put ``TrajGen/sample`` (home of ``retarget_helpers``) on ``sys.path``; also adds the TrajGen root.

    Example:
        >>> p = ensure_retarget_helpers_on_path()
        >>> (p / "retarget_helpers" / "_utils.py").exists()
        True
    """
    root = ensure_trajgen_on_path(cfg)
    sample = root / "sample"
    if str(sample) not in sys.path:
        sys.path.append(str(sample))
    return sample


@contextlib.contextmanager
def in_trajgen_cwd(cfg: dict | None = None):
    """Context manager that ``chdir``s into the TrajGen root and restores the previous cwd on exit.

    Example:
        >>> import os
        >>> before = os.getcwd()
        >>> with in_trajgen_cwd():
        ...     inside = os.getcwd()
        >>> inside.endswith("TrajGen") and os.getcwd() == before
        True
    """
    root = ensure_trajgen_on_path(cfg)
    prev = os.getcwd()
    os.chdir(root)
    try:
        yield root
    finally:
        os.chdir(prev)
