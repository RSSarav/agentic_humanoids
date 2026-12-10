"""The skill library: ``library/*.yaml`` (one file per category) + backends registered by the code that owns them.

See ``library/README.md`` (schema, how to add an entry) and this package's README. Modules: ``paths`` (where the
library lives), ``schema`` (entry schema, :func:`load_library`), ``registry`` (``@register(entry_id, backend)``,
:func:`call_entry`), ``tools`` (Claude tool specs: :func:`derive_tools`), ``provenance`` (stamped on results).

Example:
    >>> from agentic_humanoids.library import default_library, derive_tools
    >>> [t.name for t in derive_tools(default_library(), "real", ["locate", "read_joint_encoders"])]
    ['locate', 'read_joint_encoders']
"""

from agentic_humanoids.library.paths import library_root
from agentic_humanoids.library.registry import REGISTRY, call_entry, ensure_loaded, get_backend, register, resolve_params
from agentic_humanoids.library.schema import Library, LibraryEntry, ParamSpec, default_library, load_library
from agentic_humanoids.library.tools import ask_tool_specs, derive_tools, is_tool

__all__ = ["library_root", "REGISTRY", "call_entry", "ensure_loaded", "get_backend", "register", "resolve_params", "Library",
           "LibraryEntry", "ParamSpec", "default_library", "load_library", "ask_tool_specs", "derive_tools", "is_tool"]  # fmt: skip
