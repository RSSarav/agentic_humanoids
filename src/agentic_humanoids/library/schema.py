"""The skill library's common entry schema and loader (``library/*.yaml``; ``library/README.md``).

* :class:`ParamSpec` - one parameter: JSON-schema ``type`` / ``enum`` / ``items`` plus ``unit``, ``frame``, ``default``
  and the bounds ``minimum`` / ``maximum`` (what an override must stay within). ``default_from`` /
  ``enum_from`` take the default / enum from their one source instead of a copy (:func:`resolve_ref`);
* :class:`BackendDecl` - one declared backend: ``impl`` (the registered function, for readers) or ``status: new``;
* :class:`LibraryEntry` - one entry (id, category, version, description, parameters, agent_parameters, required,
  returns, sensors, backends, ui_card, status, calibration_status);
* :class:`Library` - every entry of every category file, by id; :func:`load_library` reads ``library/`` (the sensor
  file keeps its own schema, ``perception.sensors.config.SensorsConfig``, and is viewed as entries here).

Example:
    >>> lib = load_library()
    >>> lib.entries["locate"].agent_parameters, lib.entries["locate"].parameters["method"].enum
    (['phrase', 'max_n', 'method', 'depth_source'], ['auto', 'detect_segment', 'colour'])
    >>> lib.entries["imu"].category, lib.entries["imu"].tool_name, lib.versions["perception"]
    ('sensor', 'read_imu', 1)
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

__all__ = ["resolve_ref", "ParamSpec", "BackendDecl", "LibraryEntry", "AskBlock", "PerceptionFile", "Library", "load_library",
           "default_library", "STATUSES", "BACKENDS"]  # fmt: skip

STATUSES = ("exists", "hard-wired", "new", "guess")
BACKENDS = ("sim", "real")
_JSON_KEYS = ("type", "enum", "items", "minimum", "maximum", "minLength", "maxLength", "description", "default")


#: config files a ``default_from`` may name (``<source>:<dotted key>``) -> the loader of its validated model
CONFIG_SOURCES = {"perception": "agentic_humanoids.perception.config:load_perception_config",
                  "perception/interop": "agentic_humanoids.perception.interop.config:load_interop_config"}  # fmt: skip


@functools.lru_cache(maxsize=64)
def _ref_value(ref: str) -> Any:
    import importlib

    src, _, key = ref.partition(":")
    if src in CONFIG_SOURCES:
        mod, fn = CONFIG_SOURCES[src].split(":")
        obj: Any = getattr(importlib.import_module(mod), fn)()
    else:
        obj = importlib.import_module(src)
    for part in key.split("."):
        obj = obj[part] if isinstance(obj, dict) else getattr(obj, part)
    return obj


def resolve_ref(ref: str, as_enum: bool = False) -> Any:
    """The value ``ref`` names: ``<config>:<dotted key>`` of a validated config (``perception`` =
    ``configs/perception.yaml``, ``perception/interop`` = ``configs/perception/interop.yaml``) or ``<module>:<ATTR>``.
    ``as_enum``: a list of unique names (pairs such as ``perception.color.HUE_BINS`` give their second item).

    Example:
        >>> resolve_ref("perception:learned.score_threshold"), resolve_ref("perception/interop:hsv.min_area_px")
        (0.1, 30)
        >>> resolve_ref("agentic_humanoids.perception.color:HUE_BINS", as_enum=True)
        ['red', 'orange', 'yellow', 'green', 'cyan', 'blue', 'purple', 'pink']
    """
    v = _ref_value(ref)
    if not as_enum:
        return v
    names = [x[1] if isinstance(x, (tuple, list)) else x for x in v]
    return list(dict.fromkeys(names))


class ParamSpec(BaseModel):
    """One parameter. ``to_json_schema()`` is what a tool's ``input_schema`` gets (``unit`` / ``frame`` go into the
    description so Claude sees them).

    Example:
        >>> ParamSpec(type="number", unit="m", frame="robot_base", minimum=0.0).to_json_schema()
        {'type': 'number', 'minimum': 0.0, 'description': 'unit m; frame robot_base'}
        >>> ParamSpec(type="number", default_from="perception:learned.min_mask_box_frac").default
        0.2
    """

    model_config = ConfigDict(extra="forbid")

    type: str
    description: str | None = None
    unit: str | None = None
    frame: str | None = None
    default: Any = None
    enum: list[Any] | None = None
    items: dict[str, Any] | None = None
    minimum: float | None = None
    maximum: float | None = None
    minLength: int | None = None  # noqa: N815 - JSON-schema spelling
    maxLength: int | None = None  # noqa: N815
    default_from: str | None = None  # the default's one source (resolve_ref); a differing ``default`` is refused
    enum_from: str | None = None  # the enum's one source (resolve_ref as_enum); a differing ``enum`` is refused

    @model_validator(mode="before")
    @classmethod
    def _refs(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        data = dict(data)
        for key, ref, as_enum in (("default", "default_from", False), ("enum", "enum_from", True)):
            if data.get(ref):
                v = resolve_ref(data[ref], as_enum=as_enum)
                if data.get(key) is not None and data[key] != v:  # a second copy that drifted from the source
                    raise ValueError(f"{key} {data[key]!r} differs from {ref} {data[ref]} = {v!r}; give only {ref}")
                data[key] = v
        return data

    @model_validator(mode="after")
    def _bounds(self) -> ParamSpec:
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ValueError(f"minimum {self.minimum} > maximum {self.maximum}")
        if self.enum is not None and self.default is not None and self.default not in self.enum:
            raise ValueError(f"default {self.default!r} not in enum {self.enum}")
        return self

    def to_json_schema(self) -> dict[str, Any]:
        """JSON-schema of the parameter for a tool (no ``default``: Claude omits what it does not set).

        Example: see the class docstring.
        """
        d = {k: getattr(self, k) for k in _JSON_KEYS if k not in ("description", "default") and getattr(self, k) is not None}
        extra = "; ".join(x for x in (f"unit {self.unit}" if self.unit else "", f"frame {self.frame}" if self.frame else "") if x)
        desc = "; ".join(x for x in (self.description or "", extra) if x)
        return d | ({"description": desc} if desc else {})


class BackendDecl(BaseModel):
    """A declared backend: ``impl`` names the registered function (``module.function``), or ``status: new`` with a
    ``reason`` (declared, not built: the entry is no tool on that backend).

    Example:
        >>> BackendDecl(status="new", reason="not wrapped yet").available, BackendDecl(impl="m.f").available
        (False, True)
    """

    model_config = ConfigDict(extra="forbid")

    impl: str | None = None
    status: Literal["exists", "new"] = "exists"
    reason: str | None = None

    @property
    def available(self) -> bool:
        """Declared as built (``status`` exists and an ``impl`` named).

        Example: see the class docstring.
        """
        return self.status != "new" and bool(self.impl)


class LibraryEntry(BaseModel):
    """One library entry (common schema; see ``library/README.md``).

    Example:
        >>> e = LibraryEntry(id="x", category="perception", description="d",
        ...                  parameters={"n": ParamSpec(type="integer", default=1, minimum=1, maximum=5)}, agent_parameters=["n"])
        >>> e.tool_name, e.defaults(), e.backend("real").available
        ('x', {'n': 1}, False)
    """

    model_config = ConfigDict(extra="forbid")

    id: str
    category: str
    version: int = 1
    description: str
    parameters: dict[str, ParamSpec] = Field(default_factory=dict)
    agent_parameters: list[str] = Field(default_factory=list)
    required: list[str] = Field(default_factory=list)
    returns: dict[str, Any] = Field(default_factory=dict)
    requires: list[str] = Field(default_factory=list)
    effects: list[str] = Field(default_factory=list)
    pre_checks: list[str] = Field(default_factory=list)
    post_checks: list[str] = Field(default_factory=list)
    sensors: list[str] = Field(default_factory=list)
    backends: dict[str, BackendDecl] = Field(default_factory=dict)
    ui_card: str = "none"
    status: Literal["exists", "hard-wired", "new", "guess"] = "exists"
    calibration_status: dict[str, Literal["measured", "guess"]] = Field(default_factory=dict)
    tool_name_override: str | None = None

    @model_validator(mode="after")
    def _consistent(self) -> LibraryEntry:
        miss = [p for p in self.agent_parameters if p not in self.parameters]
        if miss:
            raise ValueError(f"{self.id}: agent_parameters {miss} are not in parameters")
        bad = [p for p in self.required if p not in self.agent_parameters]
        if bad:
            raise ValueError(f"{self.id}: required {bad} are not agent_parameters")
        unknown = [b for b in self.backends if b not in BACKENDS]
        if unknown:
            raise ValueError(f"{self.id}: unknown backends {unknown}; known {list(BACKENDS)}")
        return self

    @property
    def tool_name(self) -> str:
        """The tool name Claude calls (the id, unless the category names tools otherwise: sensors are ``read_<id>``).

        Example: see the class docstring.
        """
        return self.tool_name_override or self.id

    def backend(self, name: str) -> BackendDecl:
        """The declared backend ``name`` (an undeclared one is ``status: new``).

        Example: see the class docstring.
        """
        return self.backends.get(name) or BackendDecl(status="new", reason="not declared")

    def defaults(self) -> dict[str, Any]:
        """``{parameter: default}`` of every parameter with a default.

        Example: see the class docstring.
        """
        return {k: p.default for k, p in self.parameters.items() if p.default is not None}


class AskBlock(BaseModel):
    """``ask`` block of ``library/perception.yaml``: the live real UI's perception questions (``real.ask``).

    Example:
        >>> AskBlock(tools=["detect"]).max_steps
        8
    """

    model_config = ConfigDict(extra="forbid")

    max_steps: int = Field(8, ge=1, le=50)
    tools: list[str] = Field(default_factory=list)


class PerceptionFile(BaseModel):
    """``library/perception.yaml``.

    Example:
        >>> PerceptionFile(entries={}).category
        'perception'
    """

    model_config = ConfigDict(extra="forbid")

    category: Literal["perception"] = "perception"
    library_version: int = 1
    ask: AskBlock = Field(default_factory=AskBlock)
    entries: dict[str, dict[str, Any]]


class Library(BaseModel):
    """Every entry of ``library/``, by id (ids are unique across categories), plus each category file's version.

    Example:
        >>> lib = default_library(); lib.by_category("perception")[:3]
        ['capture_frame', 'camera_extrinsics', 'detect']
    """

    entries: dict[str, LibraryEntry]
    versions: dict[str, int] = Field(default_factory=dict)
    ask: AskBlock = Field(default_factory=AskBlock)

    def by_category(self, category: str) -> list[str]:
        """Entry ids of one category, in file order.

        Example: see the class docstring.
        """
        return [k for k, e in self.entries.items() if e.category == category]

    def version_of(self, entry_id: str) -> int:
        """The library version of the file holding ``entry_id``.

        Example:
            >>> default_library().version_of("detect")
            1
        """
        return self.versions.get(self.entries[entry_id].category, 0)


def _sensor_entries(path: Path) -> tuple[dict[str, LibraryEntry], int]:
    """``library/sensors.yaml`` viewed as entries (its own schema stays the source: ``SensorsConfig``)."""
    from agentic_humanoids.common.config import load_config_dict
    from agentic_humanoids.perception.sensors.config import SensorsConfig

    from agentic_humanoids.perception.sensors.registry import REGISTRY as sensor_impls
    from agentic_humanoids.perception.sensors.registry import _ensure_loaded

    _ensure_loaded()
    cfg = SensorsConfig(**load_config_dict(path, root=path.parent))
    out: dict[str, LibraryEntry] = {}
    for name, sp in cfg.sensors.items():
        req = list(sp.arguments) if sp.arguments_required is None else list(sp.arguments_required)
        params = {k: ParamSpec(**{kk: vv for kk, vv in v.items() if kk in ParamSpec.model_fields}) for k, v in sp.arguments.items()}
        backends = {}
        for b in BACKENDS:
            fn = sensor_impls.get(name, {}).get(b)
            if sp.backend_status.get(b) == "new" or fn is None:
                backends[b] = BackendDecl(status="new", reason="declared new in library/sensors.yaml" if fn else "no implementation")
            else:
                backends[b] = BackendDecl(impl=f"{fn.__module__}.{fn.__name__}")
        out[name] = LibraryEntry(id=name, category="sensor", version=sp.version, description=sp.description, parameters=params,
                                 agent_parameters=list(sp.arguments), required=req, returns={"reading": "SensorReading"},
                                 sensors=[name], backends=backends, ui_card="sensor_call", status=sp.status,  # type: ignore[arg-type]
                                 calibration_status=sp.calibration_status, tool_name_override=sp.tool_name(name))  # type: ignore[arg-type]
    return out, cfg.library_version


def load_library(root: str | Path | None = None) -> Library:
    """Load and validate every category file under ``root`` (default :func:`~agentic_humanoids.library.paths.library_root`).

    Raises ``ValueError`` (pydantic ``ValidationError``) on a schema error, and on an id used twice.

    Example:
        >>> lib = load_library(); sorted({e.category for e in lib.entries.values()}), lib.ask.max_steps
        (['perception', 'sensor'], 8)
    """
    import yaml

    from agentic_humanoids.library.paths import CATEGORY_FILES, library_root

    root = Path(root) if root is not None else library_root()
    entries: dict[str, LibraryEntry] = {}
    versions: dict[str, int] = {}
    ask = AskBlock()

    def add(new: dict[str, LibraryEntry]) -> None:
        dup = sorted(set(new) & set(entries))
        if dup:
            raise ValueError(f"library ids used twice: {dup}")
        entries.update(new)

    sp = root / CATEGORY_FILES["sensor"]
    if sp.is_file():
        se, versions["sensor"] = _sensor_entries(sp)
        add(se)
    pp = root / CATEGORY_FILES["perception"]
    if pp.is_file():
        pf = PerceptionFile(**(yaml.safe_load(pp.read_text()) or {}))
        add({k: LibraryEntry(id=k, **v) for k, v in pf.entries.items()})
        bad = [e for e in pf.entries.values() if e.get("category", "perception") != "perception"]
        if bad:
            raise ValueError("library/perception.yaml holds only category perception")
        miss = [t for t in pf.ask.tools if t not in pf.entries]
        if miss:
            raise ValueError(f"ask.tools {miss} are not perception entries")
        versions["perception"], ask = pf.library_version, pf.ask
    return Library(entries=entries, versions=versions, ask=ask)


@functools.lru_cache(maxsize=1)
def default_library() -> Library:
    """Cached :func:`load_library` of the default root.

    Example:
        >>> default_library() is default_library()
        True
    """
    return load_library()
