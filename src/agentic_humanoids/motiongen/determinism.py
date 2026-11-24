"""GPU determinism switch for live generation (047.1 "identical requests give identical joints").

Measured (``scripts/motiongen/determinism_probe.py``, runs/motiongen/determinism/): only the PyRoki/JAX retarget solve
differs between identical calls (XLA GPU scatter/reductions use atomics; ~1e-4 rad, amplified to ~0.04 rad by the refine);
the sampler and the batched stand refine repeat bit-exactly on identical inputs. Two switches:

* ``xla``: appends ``--xla_gpu_deterministic_ops=true`` to ``XLA_FLAGS``. XLA reads the flag once, when the JAX GPU
  backend starts, so it must be applied before the first JAX computation of the process (``load_models`` does).
* ``torch``: ``torch.use_deterministic_algorithms(True, warn_only=True)``, deterministic cuDNN, and
  ``CUBLAS_WORKSPACE_CONFIG=:4096:8`` (read when the first cuBLAS handle is created, i.e. before the first matmul).

The configured switch lives in ``configs/motiongen/motiongen.yaml`` under ``generation.deterministic`` (default both off:
XLA deterministic ops make the retarget ~4.6x slower, about +40 s per K=8 request); ``load_models`` and the lazily built
process engine apply it. ``xla`` alone makes identical requests byte-identical (``torch`` is not needed).

Example:
    >>> plan = determinism_plan({"generation": {"deterministic": {"torch": False, "xla": False}}})
    >>> plan
    {'torch': False, 'xla': False}
    >>> enable_determinism(**plan)["applied"]
    []
"""

from __future__ import annotations

import os
from typing import Any

__all__ = ["XLA_DET_FLAG", "CUBLAS_WORKSPACE", "determinism_plan", "enable_determinism", "jax_backend_started",
           "determinism_state"]  # fmt: skip

#: XLA flag that makes GPU scatter/reductions deterministic (read when the JAX GPU backend starts)
XLA_DET_FLAG = "--xla_gpu_deterministic_ops=true"
#: cuBLAS workspace setting required for deterministic cuBLAS (read when the first cuBLAS handle is created)
CUBLAS_WORKSPACE = ":4096:8"


def determinism_plan(cfg: dict) -> dict[str, bool]:
    """Read ``generation.deterministic`` from a motiongen config: a bool (both switches) or ``{torch, xla}``.

    Example:
        >>> determinism_plan({"generation": {"deterministic": True}})
        {'torch': True, 'xla': True}
        >>> determinism_plan({"generation": {}})
        {'torch': False, 'xla': False}
    """
    d = (cfg.get("generation") or {}).get("deterministic", False)
    if isinstance(d, dict):
        return {"torch": bool(d.get("torch", False)), "xla": bool(d.get("xla", False))}
    return {"torch": bool(d), "xla": bool(d)}


def jax_backend_started() -> bool:
    """True when a JAX backend has already been created in this process (then a new ``XLA_FLAGS`` has no effect).

    Example:
        >>> isinstance(jax_backend_started(), bool)
        True
    """
    import sys

    if "jax" not in sys.modules:
        return False
    try:
        from jax._src import xla_bridge

        return bool(getattr(xla_bridge, "_backends", {}))
    except Exception:  # noqa: BLE001 - private API moved: assume started (the caller then reports 'late')
        return True


def enable_determinism(torch: bool = True, xla: bool = True) -> dict[str, Any]:
    """Turn the requested switches on (idempotent; never turns anything off). Returns what was applied.

    ``late`` lists switches applied after the backend they configure had started (they are then only partly or not
    effective; the caller should apply them earlier).

    Example:
        >>> enable_determinism(torch=False, xla=False)
        {'applied': [], 'late': [], 'XLA_FLAGS': None, 'CUBLAS_WORKSPACE_CONFIG': None}
    """
    applied: list[str] = []
    late: list[str] = []
    if xla:
        if jax_backend_started() and XLA_DET_FLAG not in os.environ.get("XLA_FLAGS", ""):
            late.append("xla")
        cur = os.environ.get("XLA_FLAGS", "")
        if XLA_DET_FLAG not in cur:
            os.environ["XLA_FLAGS"] = f"{cur} {XLA_DET_FLAG}".strip()
        applied.append("xla")
    if torch:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", CUBLAS_WORKSPACE)
        import torch as _torch

        _torch.use_deterministic_algorithms(True, warn_only=True)
        _torch.backends.cudnn.deterministic = True
        _torch.backends.cudnn.benchmark = False
        applied.append("torch")
    return {"applied": applied, "late": late, "XLA_FLAGS": os.environ.get("XLA_FLAGS") if xla else None,
            "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG") if torch else None}


def determinism_state() -> dict[str, Any]:
    """What is in effect now (for provenance): torch deterministic flag and whether the XLA flag is set.

    Example:
        >>> sorted(determinism_state())
        ['torch', 'xla']
    """
    import sys

    t = None
    if "torch" in sys.modules:
        t = bool(sys.modules["torch"].are_deterministic_algorithms_enabled())
    return {"torch": t, "xla": XLA_DET_FLAG in os.environ.get("XLA_FLAGS", "")}
