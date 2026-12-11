"""Claude tool specs derived from the library: one tool per enabled entry, from its ``description`` and
``agent_parameters`` (nothing else reaches Claude), for one backend.

An entry is a tool on backend B when (:func:`is_tool`): its ``status`` is not ``new``, its declared backend B is not
``new``, and a function is registered for (id, B) (``library.registry``). Entries that fail are left out. Every derived
tool, sensors included, runs through ``library.registry.call_entry`` by its tool name.

Example:
    >>> t = derive_tools(backend="real", enabled=["detect", "locate", "inspect", "read_imu"])
    >>> [x.name for x in t], t[1].parameters["properties"]["method"]["enum"], t[1].parameters["required"]
    (['detect', 'locate', 'read_imu'], ['auto', 'detect_segment', 'colour'], ['phrase'])
"""

from __future__ import annotations

from typing import Any

__all__ = ["is_tool", "derive_tools", "ask_tool_specs"]


def is_tool(entry: Any, backend: str) -> bool:
    """Whether ``entry`` is offered as a tool on ``backend`` (module docstring).

    Example:
        >>> from agentic_humanoids.library.schema import default_library
        >>> lib = default_library(); is_tool(lib.entries["locate"], "real"), is_tool(lib.entries["locate"], "sim")
        (True, False)
        >>> is_tool(lib.entries["inspect"], "real"), is_tool(lib.entries["speaker"], "real")
        (False, False)
    """
    from agentic_humanoids.library.registry import get_backend

    return entry.status != "new" and entry.backend(backend).available and get_backend(entry.id, backend) is not None


def _schema(entry: Any) -> dict[str, Any]:
    from agentic_humanoids.agent.tools import SCHEMA_URI

    props = {k: entry.parameters[k].to_json_schema() for k in entry.agent_parameters}
    return {"$schema": SCHEMA_URI, "type": "object", "properties": props, "required": list(entry.required), "additionalProperties": False}


def derive_tools(library: Any = None, backend: str = "real", enabled: list[str] | None = None) -> list[Any]:
    """``agent.tools.ToolSpec`` per entry that :func:`is_tool` on ``backend``; ``enabled`` (entry ids or tool names)
    picks and orders them (None = every entry, in library order).

    Example: see the module docstring.
    """
    from agentic_humanoids.agent.tools import ToolSpec
    from agentic_humanoids.library.schema import default_library

    lib = library or default_library()
    by_tool = {e.tool_name: k for k, e in lib.entries.items()}
    ids = list(lib.entries) if enabled is None else [n if n in lib.entries else by_tool.get(n, n) for n in enabled]
    return [ToolSpec(name=lib.entries[i].tool_name, description=lib.entries[i].description, parameters=_schema(lib.entries[i]))
            for i in ids if i in lib.entries and is_tool(lib.entries[i], backend)]  # fmt: skip


def ask_tool_specs(library: Any = None, backend: str = "real") -> dict[str, Any]:
    """The live real UI's question tools (``library/perception.yaml`` ``ask``) in the shape ``real.ask`` uses:
    ``{"max_steps", "defaults" (the entries' parameter defaults), "tools" {name: {description, arguments, required,
    overrides}}}``; ``overrides``: the thresholds Claude may override per call (not an agent parameter, declares
    ``minimum`` and ``maximum``) -> ``{minimum, maximum, default}``.

    Example:
        >>> s = ask_tool_specs(); sorted(s["tools"]), s["defaults"]["max_n"], s["defaults"]["mad_k"], s["max_steps"]
        (['colour_of', 'deproject', 'detect', 'locate', 'segment'], 3, 3.0, 8)
        >>> list(s["tools"]["locate"]["arguments"]), s["tools"]["detect"]["overrides"]
        (['phrase', 'max_n', 'method', 'depth_source'], {'min_score': {'minimum': 0.0, 'maximum': 1.0, 'default': 0.1}})
    """
    from agentic_humanoids.library.schema import default_library

    lib = library or default_library()
    tools, defaults = {}, {}
    for t in derive_tools(lib, backend, lib.ask.tools):
        e = lib.entries[t.name]
        defaults.update(e.defaults())
        ovr = {k: {"minimum": p.minimum, "maximum": p.maximum, "default": p.default} for k, p in e.parameters.items()
               if k not in e.agent_parameters and p.minimum is not None and p.maximum is not None}  # fmt: skip
        tools[t.name] = {"description": t.description, "arguments": t.parameters["properties"], "required": t.parameters["required"],
                         "overrides": ovr}  # fmt: skip
    return {"max_steps": lib.ask.max_steps, "defaults": defaults, "tools": tools}
