"""Arm-backend contract (issue 094 step 2): ``ArmBackend.run(RunSpec, ArmConfig, run_dir) -> RunOutcome``.

A backend executes one run and returns what goes into ``result.json`` / ``metrics.json``. It never decides exclusion: the
worker classifies the error code with the protocol's exclusion rule. One backend instance lives for one worker process
(``setup`` once, e.g. start the simulator; ``close`` at exit); ``process_key`` says which runs may share a process (e.g.
SONIC's startup DR and encoder are fixed per process, so runs are grouped by them).

Backends are named in ``REGISTRY`` (``stub``, ``execute_skill``, ``track_motion``); :func:`get_backend` imports lazily so a
CPU-only process never imports Isaac.

Example:
    >>> b = get_backend("stub", {})
    >>> b.name, b.process_key(None, None)
    ('stub', ())
    >>> load_entry("json:dumps")({"a": 1})
    '{"a": 1}'
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = ["RunOutcome", "ArmBackend", "REGISTRY", "get_backend", "load_entry", "error_info"]

REGISTRY = {
    "stub": "agentic_humanoids.eval.backends.stub:StubBackend",
    "execute_skill": "agentic_humanoids.eval.backends.execute_skill_backend:ExecuteSkillBackend",
    "track_motion": "agentic_humanoids.eval.backends.track_motion:TrackMotionBackend",
}


@dataclass
class RunOutcome:
    """What one run produced. ``error`` is an ``ErrorInfo``-shaped dict (``code``, ``message``, ``stage`` ...) or ``None``.

    ``metrics`` must carry ``success`` (bool) for completed runs; task failures (e.g. ``ROBOT_FELL``) are completed runs with
    ``success=False`` and an ``error`` whose code is a result code.

    Example:
        >>> RunOutcome(result={"status": "SUCCEEDED"}, metrics={"success": True}).error_code
    """

    result: dict[str, Any]
    metrics: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    restart: bool = False
    artifacts: dict[str, str] = field(default_factory=dict)

    @property
    def error_code(self) -> str | None:
        """The error code or ``None``.

        Example:
            >>> RunOutcome(result={}, error={"code": "SIM_ERROR"}).error_code
            'SIM_ERROR'
        """
        return (self.error or {}).get("code")


def error_info(code: str, message: str, stage: str = "orchestrator", **details: Any) -> dict[str, Any]:
    """ErrorInfo-shaped dict (issue 125 field names).

    Example:
        >>> error_info("TIMEOUT", "run exceeded 600 s")["retryable"]
        True
    """
    from agentic_humanoids.common.errors import RETRYABLE_DEFAULTS, ErrorCode

    try:
        retry = RETRYABLE_DEFAULTS.get(ErrorCode(code), False)
    except ValueError:
        retry = False
    return {"code": code, "message": message, "stage": stage, "retryable": retry, "details": details}


class ArmBackend:
    """Base class. Subclasses implement :meth:`run`; ``cfg`` is the backend block of ``configs/experiments/sweep.yaml``.

    Example:
        >>> class Echo(ArmBackend):
        ...     name = "echo"
        ...     def run(self, spec, arm, run_dir):
        ...         return RunOutcome(result={"status": "SUCCEEDED"}, metrics={"success": True})
        >>> Echo({}).run(None, None, Path(".")).metrics
        {'success': True}
    """

    name = "base"

    def __init__(self, cfg: dict[str, Any] | None = None, job: dict[str, Any] | None = None) -> None:
        self.cfg = dict(cfg or {})
        self.job = dict(job or {})

    def process_key(self, spec, arm) -> tuple:
        """Runs with equal keys may share one worker process (default: any).

        Example:
            >>> ArmBackend().process_key(None, None)
            ()
        """
        return ()

    def preflight(self, spec, arm) -> str | None:
        """Reason this run cannot start (e.g. a missing input file), checked before any job is launched; ``None`` = OK.

        Example:
            >>> ArmBackend().preflight(None, None) is None
            True
        """
        return None

    def setup(self, key: tuple = ()) -> None:
        """Start expensive resources for runs with process key ``key`` (simulator, models). Default: nothing.

        Example:
            >>> ArmBackend().setup(("on",)) is None
            True
        """
        return None

    def run(self, spec, arm, run_dir: Path) -> RunOutcome:
        """Execute one run (must not raise for task failures; exceptions are mapped to ``INTERNAL`` by the worker).

        Example:
            >>> try:
            ...     ArmBackend().run(None, None, Path("."))
            ... except NotImplementedError as e:
            ...     print(e)
            base backend has no run()
        """
        raise NotImplementedError(f"{self.name} backend has no run()")

    def close(self) -> None:
        """Release resources (called at worker exit and before a SIM_ERROR restart).

        Example:
            >>> ArmBackend().close() is None
            True
        """
        return None


def load_entry(path: str) -> Any:
    """Import ``"package.module:attribute"``.

    Example:
        >>> load_entry("math:pi") > 3
        True
    """
    mod, _, attr = path.partition(":")
    if not attr:
        raise ValueError(f"entry {path!r} must look like 'module:attribute'")
    return getattr(importlib.import_module(mod), attr)


def get_backend(name: str, cfg: dict[str, Any] | None = None, job: dict[str, Any] | None = None) -> ArmBackend:
    """Instantiate a registered backend (or ``"module:Class"``).

    Example:
        >>> get_backend("stub").name
        'stub'
    """
    cls = load_entry(REGISTRY.get(name, name))
    return cls(cfg or {}, job or {})
