"""API-1: motion generation as a library call, a localhost HTTP job service and an HTTP client (issues 047.1-047.3, 048).

* trajgen env (GPU): ``generate_motion(MotionRequest) -> MotionResult`` (:mod:`.api`), the job service (:mod:`.server`).
* any env (sonic: orchestrator): ``MotionGenClient`` / ``generate_motion`` over HTTP (:mod:`.client`; httpx + schemas only).

Names are imported lazily so ``from agentic_humanoids.motiongen.service import MotionGenClient`` never pulls torch/jax.

Example:
    >>> from agentic_humanoids.motiongen.service import MotionGenClient, CancelToken
    >>> MotionGenClient("http://127.0.0.1:1").base_url
    'http://127.0.0.1:1'
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY = {
    "generate_motion": ".api",
    "load_models": ".api",
    "LoadedModels": ".api",
    "MotionGenClient": ".client",
    "client_generate_motion": ".client",
    "CancelToken": ".errors",
    "StageAbort": ".errors",
    "load_service_config": ".config",
    "parse_request": ".validation",
    "check_request": ".validation",
    "JobManager": ".jobs",
    "ServiceApp": ".server",
}

__all__ = sorted(_LAZY)


def __getattr__(name: str) -> Any:
    mod = _LAZY.get(name)
    if mod is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    target = "generate_motion" if name == "client_generate_motion" else name
    return getattr(importlib.import_module(mod, __name__), target)
