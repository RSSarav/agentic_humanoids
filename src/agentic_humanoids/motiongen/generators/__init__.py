"""Motion generators behind API-1 (plan_generalist_mvp M2): a name -> factory registry.

A profiles.yaml bundle names its generator (``generator: dreamcontrol``); ``motiongen.api`` gets it with
:func:`get_generator`. Built-ins: ``dreamcontrol`` (:class:`.dreamcontrol.DreamControlGenerator`: OmniControl + PyRoki,
trajgen env) and ``fake`` (:class:`.fake.FakeGenerator`: deterministic CPU motions for contract tests) and ``kimodo``
(:class:`.kimodo.KimodoGenerator`, M12: a stub that raises a structured ``not_implemented`` error until a Kimodo repo or
API is integrated). Any other generator plugs in with :func:`register_generator` and a bundle that names it;
``api._post`` is untouched (``tests/unit/test_generator_registry.py``).

Example:
    >>> sorted(registered_generators())
    ['dreamcontrol', 'fake', 'kimodo']
    >>> get_generator("fake").caps().name
    'fake'
"""

from __future__ import annotations

import importlib
from typing import Any, Callable

from .base import CANDIDATE_KEYS, REQUIRED_KEYS, GenerationJob, GeneratorCaps, MotionGenerator, check_run

__all__ = ["register_generator", "get_generator", "registered_generators", "GenerationJob", "GeneratorCaps",
           "MotionGenerator", "CANDIDATE_KEYS", "REQUIRED_KEYS", "check_run"]

#: name -> factory ``(models=None, cfg=None) -> MotionGenerator`` (or a lazy "module:attr" path)
_GENERATORS: dict[str, Any] = {
    "dreamcontrol": "agentic_humanoids.motiongen.generators.dreamcontrol:DreamControlGenerator",
    "fake": "agentic_humanoids.motiongen.generators.fake:FakeGenerator",
    "kimodo": "agentic_humanoids.motiongen.generators.kimodo:KimodoGenerator",   # M12 stub: not_implemented
}


def register_generator(name: str, factory: Callable[..., Any] | str, *, override: bool = False) -> None:
    """Register a generator factory ``(models=None, cfg=None) -> MotionGenerator`` under ``name``.

    Example:
        >>> from agentic_humanoids.motiongen.generators.fake import FakeGenerator
        >>> register_generator("fake2", lambda models=None, cfg=None: FakeGenerator(num_frames=40))
        >>> get_generator("fake2").num_frames
        40
        >>> _ = _GENERATORS.pop("fake2")
    """
    if name in _GENERATORS and not override:
        raise ValueError(f"generator {name!r} is already registered (pass override=True to replace it)")
    _GENERATORS[name] = factory


def registered_generators() -> list[str]:
    """Registered generator names.

    Example:
        >>> "dreamcontrol" in registered_generators()
        True
    """
    return sorted(_GENERATORS)


def get_generator(name: str, models: Any = None, cfg: dict[str, Any] | None = None) -> Any:
    """A generator instance from its factory (``models`` = warm models of :func:`motiongen.api.load_models`).

    Raises ``KeyError`` for an unregistered name.

    Example:
        >>> try:
        ...     get_generator("teleport")
        ... except KeyError as e:
        ...     "not registered" in str(e)
        True
    """
    f = _GENERATORS.get(name)
    if f is None:
        raise KeyError(f"generator {name!r} is not registered (have {registered_generators()})")
    if isinstance(f, str):
        mod, attr = f.split(":", 1)
        f = getattr(importlib.import_module(mod), attr)
        _GENERATORS[name] = f
    return f(models=models, cfg=cfg)
