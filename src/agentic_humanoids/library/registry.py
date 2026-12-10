"""Backend registry of the skill library: ``@register(entry_id, backend="sim"|"real")`` and one way to call an entry.

The sensor registry's ``@register(name, mode)`` (``perception.sensors.registry``) generalised to every category: a
backend is a function ``fn(ctx, **params) -> dict`` (sensors: ``fn(ctx, spec, **args) -> SensorReading``), registered
from the module that owns the code (``perception/sensors/{sim,real}.py``, ``real/library_backends.py``); the library
YAML declares what exists, this registry holds what is built.

* :data:`REGISTRY` - ``entry_id -> {backend: fn}``; :func:`register`, :func:`get_backend`, :func:`ensure_loaded`;
* :func:`resolve_params` - the entry's defaults + Claude's arguments + bounded overrides, validated against the
  declared ``enum`` / ``minimum`` / ``maximum`` (an override outside the bounds is refused, never clamped);
* :func:`call_entry` - resolve, call the backend, stamp the provenance (``_provenance`` in the result). Never raises:
  errors are ``{"error": ...}``.

Example:
    >>> @register("_doc_echo", backend="real")
    ... def _echo(ctx, n=1): return {"n": n}
    >>> from agentic_humanoids.library.schema import LibraryEntry, Library, ParamSpec, BackendDecl
    >>> e = LibraryEntry(id="_doc_echo", category="perception", description="echo", backends={"real": BackendDecl(impl="x._echo")},
    ...                  parameters={"n": ParamSpec(type="integer", default=2, minimum=1, maximum=5)}, agent_parameters=["n"])
    >>> lib = Library(entries={"_doc_echo": e}, versions={"perception": 1})
    >>> r = call_entry("_doc_echo", "real", None, {}, library=lib); r["n"], r["_provenance"]["entry_version"]
    (2, 1)
    >>> call_entry("_doc_echo", "real", None, {"n": 9}, library=lib)["error"]
    'n=9 is above its maximum 5.0'
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

__all__ = ["REGISTRY", "register", "get_backend", "ensure_loaded", "resolve_params", "call_entry", "registered_backends"]

Backend = Callable[..., Any]
#: ``entry_id -> {"sim": fn, "real": fn}`` (filled on import of the backend modules: :func:`ensure_loaded`)
REGISTRY: dict[str, dict[str, Backend]] = {}
#: modules whose import registers backends (sensor readers, real perception primitives)
BACKEND_MODULES = ("agentic_humanoids.perception.sensors.sim", "agentic_humanoids.perception.sensors.real",
                   "agentic_humanoids.real.library_backends")  # fmt: skip


def register(entry_id: str, backend: str = "sim") -> Callable[[Backend], Backend]:
    """Decorator: register ``fn`` as ``entry_id``'s ``backend`` (``sim`` | ``real``) implementation.

    Example:
        >>> @register("_doc_probe", backend="sim")
        ... def _p(ctx): return {}
        >>> sorted(REGISTRY["_doc_probe"])
        ['sim']
    """
    if backend not in ("sim", "real"):
        raise ValueError(f"backend must be sim or real, not {backend!r}")

    def deco(fn: Backend) -> Backend:
        REGISTRY.setdefault(entry_id, {})[backend] = fn
        return fn

    return deco


def ensure_loaded() -> None:
    """Import every backend module (registers their functions). Idempotent.

    Example:
        >>> ensure_loaded(); "locate" in REGISTRY and "imu" in REGISTRY
        True
    """
    import importlib

    for m in BACKEND_MODULES:
        importlib.import_module(m)


def get_backend(entry_id: str, backend: str) -> Backend | None:
    """The registered function, or None.

    Example:
        >>> get_backend("detect", "real").__name__, get_backend("detect", "sim")
        ('detect', None)
    """
    ensure_loaded()
    return REGISTRY.get(entry_id, {}).get(backend)


def registered_backends(entry_id: str) -> list[str]:
    """Backends registered for ``entry_id``.

    Example:
        >>> registered_backends("imu")
        ['real', 'sim']
    """
    ensure_loaded()
    return sorted(REGISTRY.get(entry_id, {}))


def _check(name: str, p: Any, v: Any) -> tuple[Any, str | None]:
    """Coerce + validate one value against its :class:`~agentic_humanoids.library.schema.ParamSpec`."""
    if v is None:
        return v, None
    if p.type == "integer":
        if isinstance(v, bool) or not isinstance(v, (int, float)) or float(v) != int(v):
            return v, f"{name}={v!r} is not an integer"
        v = int(v)
    elif p.type == "number":
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return v, f"{name}={v!r} is not a number"
        v = float(v)
    elif p.type == "string" and not isinstance(v, str):
        return v, f"{name}={v!r} is not a string"
    if p.enum is not None and v not in p.enum:
        return v, f"{name}={v!r} is not one of {p.enum}"
    if p.minimum is not None and isinstance(v, (int, float)) and v < p.minimum:
        return v, f"{name}={v!r} is below its minimum {float(p.minimum)}"
    if p.maximum is not None and isinstance(v, (int, float)) and v > p.maximum:
        return v, f"{name}={v!r} is above its maximum {float(p.maximum)}"
    if p.minLength is not None and isinstance(v, str) and len(v) < p.minLength:
        return v, f"{name} is shorter than {p.minLength}"
    if p.maxLength is not None and isinstance(v, str) and len(v) > p.maxLength:
        return v, f"{name} is longer than {p.maxLength}"
    return v, None


def resolve_params(entry: Any, args: dict[str, Any] | None = None, overrides: dict[str, Any] | None = None,
                   ) -> tuple[dict[str, Any], list[str], list[str]]:  # fmt: skip
    """``(resolved, errors, ignored)``: defaults <- ``args`` (only ``agent_parameters``; other names are ``ignored``)
    <- ``overrides`` (Claude's threshold overrides, decision (b): any parameter that declares BOTH ``minimum`` and
    ``maximum``, within them; a parameter without bounds cannot be overridden). Missing ``required`` -> an error.

    Example:
        >>> from agentic_humanoids.library.schema import default_library
        >>> e = default_library().entries["detect"]
        >>> resolve_params(e, {"phrase": "cup", "colour": "red"})
        ({'max_n': 3, 'min_score': 0.1, 'phrase': 'cup'}, [], ['colour'])
        >>> resolve_params(e, {"phrase": "cup"}, {"min_score": 0.3})[0]["min_score"]
        0.3
        >>> resolve_params(e, {"phrase": "cup"}, {"min_score": 1.5})[1], resolve_params(e, {"phrase": "cup"}, {"phrase": "x"})[1]
        (['min_score=1.5 is above its maximum 1.0'], ['phrase cannot be overridden: it declares no minimum and maximum'])
        >>> resolve_params(e, {})[1]
        ['missing required argument phrase']
    """
    out, errs, ignored = entry.defaults(), [], []
    for k, v in (args or {}).items():
        if k not in entry.agent_parameters:
            ignored.append(k)
            continue
        v, err = _check(k, entry.parameters[k], v)
        errs += [err] if err else []
        out[k] = v
    for k, v in (overrides or {}).items():
        p = entry.parameters.get(k)
        if p is None:
            errs.append(f"unknown parameter {k} of {entry.id}")
            continue
        if p.minimum is None or p.maximum is None:
            errs.append(f"{k} cannot be overridden: it declares no minimum and maximum")
            continue
        v, err = _check(k, p, v)
        errs += [err] if err else []
        out[k] = v
    errs += [f"missing required argument {r}" for r in entry.required if out.get(r) is None]
    return out, errs, ignored


def call_entry(entry_id: str, backend: str, ctx: Any, args: dict[str, Any] | None = None, *, library: Any = None,
               overrides: dict[str, Any] | None = None, model: Any = None) -> dict[str, Any]:  # fmt: skip
    """Run entry ``entry_id`` on ``backend`` with context ``ctx`` (never raises). The backend gets the resolved
    parameters its signature accepts. The result carries ``_provenance`` (:func:`~agentic_humanoids.library.provenance.stamp`).

    Example: see the module docstring.
    """
    from agentic_humanoids.library.provenance import stamp
    from agentic_humanoids.library.schema import default_library

    lib = library or default_library()
    e = lib.entries.get(entry_id)
    if e is None or e.status == "new" or not e.backend(backend).available:
        known = [k for k, x in lib.entries.items() if x.status != "new" and x.backend(backend).available and get_backend(k, backend)]
        return {"error": f"unknown tool {entry_id!r}; tools: {', '.join(known)}"}
    fn = REGISTRY.get(entry_id, {}).get(backend) or get_backend(entry_id, backend)
    if fn is None:
        return {"error": f"{entry_id} has no registered {backend} backend"}
    resolved, errs, ignored = resolve_params(e, args, overrides)
    if errs:
        return {"error": "; ".join(errs)}
    sig = inspect.signature(fn).parameters
    kw = {k: v for k, v in resolved.items() if k in sig}
    try:
        out = dict(fn(ctx, **kw))
    except TypeError as ex:
        return {"error": f"bad arguments for {entry_id}: {ex}"[:300]}
    out["_provenance"] = stamp(lib, e, resolved, backend, model=model) | ({"ignored_arguments": ignored} if ignored else {})
    return out
