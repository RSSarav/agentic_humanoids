"""Provenance stamped on every library result (the fields that are cheap to get today; spec section 1 lists the rest:
config hash, seed, weight sha256, determinism state, cache hit, capture id, extrinsics).

Example:
    >>> from agentic_humanoids.library.schema import default_library
    >>> lib = default_library(); p = stamp(lib, lib.entries["detect"], {"phrase": "cup", "max_n": 3}, "real", model=["owlv2"])
    >>> sorted(p), p["entry_id"], p["library_version"], len(p["params_hash"])
    (['backend', 'entry_id', 'entry_version', 'git_sha', 'library_version', 'model', 'params_hash'], 'detect', 1, 16)
"""

from __future__ import annotations

import functools
from typing import Any

__all__ = ["stamp", "git_sha"]


@functools.lru_cache(maxsize=1)
def git_sha() -> str | None:
    """HEAD of the code (once per process; ``common.runs.git_info``), None outside a git checkout.

    Example:
        >>> git_sha() is None or len(git_sha()) == 40
        True
    """
    from agentic_humanoids.common.runs import git_info

    return git_info().get("git_sha")


def stamp(library: Any, entry: Any, resolved: dict[str, Any], backend: str, *, model: Any = None) -> dict[str, Any]:
    """``{library_version, entry_id, entry_version, backend, params_hash, git_sha, model}`` (``params_hash``:
    ``common.config.config_hash`` of the resolved parameters).

    Example: see the module docstring.
    """
    from agentic_humanoids.common.config import config_hash

    return {"library_version": library.versions.get(entry.category, 0), "entry_id": entry.id, "entry_version": entry.version,
            "backend": backend, "params_hash": config_hash({k: v for k, v in resolved.items() if v is not None}),
            "git_sha": git_sha(), "model": model}  # fmt: skip
