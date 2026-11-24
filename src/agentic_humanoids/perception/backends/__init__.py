"""Perception backends (ADR-14): importing this package registers ``gt``, ``oracle``, ``learned``, ``hybrid``.

Example:
    >>> from agentic_humanoids.perception.backends import available_backends
    >>> available_backends()
    ['gt', 'hybrid', 'learned', 'oracle']
"""

from agentic_humanoids.perception.backends import gt, sensing  # noqa: F401  (registration side effects)
from agentic_humanoids.perception.backends.base import (
    BackendBase,
    PerceptionBackend,
    PerceptionResult,
    available_backends,
    make_backend,
    register_backend,
)
from agentic_humanoids.perception.backends.sensing import SensingBackend

__all__ = ["BackendBase", "PerceptionBackend", "PerceptionResult", "SensingBackend", "available_backends",
           "make_backend", "register_backend"]
