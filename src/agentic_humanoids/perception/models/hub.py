"""Model-loading environment for the learned backend: local HF cache, offline mode, device, lazy cache.

User decision: models live in ``HF_HOME=$HOME/.cache/hf`` and are used offline (``HF_HUB_OFFLINE=1``). Loading failures
become ``AHError(PERCEPTION_FAILED)`` so a backend without models fails typed, never with a raw exception.

Example:
    >>> hf_env(offline=True)["HF_HUB_OFFLINE"]
    '1'
    >>> cached("_doc_key", lambda: 41 + 1), cached("_doc_key", lambda: 0)   # second call hits the cache
    (42, 42)
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from agentic_humanoids.common.errors import AHError, perception_failed

_CACHE: dict[str, Any] = {}


def hf_env(offline: bool = True) -> dict[str, str]:
    """Set (if unset) and return ``HF_HOME`` (``~/.cache/hf``) and the offline flags.

    Example:
        >>> hf_env()["HF_HOME"].endswith(os.path.join(".cache", "hf")) or "HF_HOME" in os.environ
        True
    """
    os.environ.setdefault("HF_HOME", str(Path.home() / ".cache" / "hf"))
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    return {k: os.environ[k] for k in ("HF_HOME", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE") if k in os.environ}


def cached(key: str, loader: Callable[[], Any]) -> Any:
    """Process-wide lazy cache (each model loads once per process).

    Example:
        >>> cached("_doc_cached", lambda: [1, 2]) is cached("_doc_cached", lambda: [3])
        True
    """
    if key not in _CACHE:
        _CACHE[key] = loader()
    return _CACHE[key]


def resolve_device(want: str) -> str:
    """``cuda`` if requested and available, else ``cpu``.

    Example:
        >>> resolve_device("cpu")
        'cpu'
    """
    if want.startswith("cuda"):
        import torch

        return want if torch.cuda.is_available() else "cpu"
    return "cpu"


def load_or_fail(what: str, fn: Callable[[], Any]) -> Any:
    """Run a model loader; any exception becomes ``AHError(PERCEPTION_FAILED)`` naming the model.

    Example:
        >>> try:
        ...     load_or_fail("demo-model", lambda: 1 / 0)
        ... except AHError as e:
        ...     e.code.value, e.info.detail["model"]
        ('PERCEPTION_FAILED', 'demo-model')
    """
    try:
        return fn()
    except AHError:
        raise
    except Exception as exc:  # noqa: BLE001  (typed error at the module boundary)
        raise AHError(perception_failed(f"cannot load learned model {what}: {type(exc).__name__}: {exc}",
                                        stage="perception", detail={"model": what})) from exc
