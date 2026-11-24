"""Arm backends for the sweep runner (issue 094): ``stub`` (synthetic, CI / dry runs), ``execute_skill`` (API-2, skill arms),
``track_motion`` (SONIC tracker, E6 / R153). See :mod:`agentic_humanoids.eval.backends.base` for the contract."""

from .base import REGISTRY, ArmBackend, RunOutcome, error_info, get_backend, load_entry

__all__ = ["REGISTRY", "ArmBackend", "RunOutcome", "error_info", "get_backend", "load_entry"]
