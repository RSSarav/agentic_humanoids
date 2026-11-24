"""Versioned YAML + pydantic config loader with dotted overrides (issue 010.1).

Layout: ``configs/<group>/<name>.yaml`` with groups ``motiongen, tracking, sim, scenes, perception, agent, eval``.
Load by ``"group/name"`` (relative to ``configs/``, or ``$AH_CONFIG_DIR``) or by an explicit file path.

Grammar
-------
* **Versioning**: every file has an integer ``config_version``; a model class sets ``CONFIG_VERSION``; a mismatch
  raises :class:`ConfigError` naming ``config_version``.
* **extends**: ``extends: group/base`` (optional, string or list) deep-merges parent file(s) first; dicts merge,
  **lists and scalars replace**.
* **Overrides**: ``"a.b.c=value"`` strings applied after the file(s); the value is parsed with
  ``yaml.safe_load`` (so ``b=true``, ``c=1e-3``, ``d=[1,2]``, ``e=null``, ``f=text`` all work). New keys are allowed
  by the loader but rejected by models with ``extra="forbid"``.
* **Env interpolation**: ``${env:VAR}`` or ``${env:VAR:-default}`` inside string values. If the whole string is a
  single interpolation the substituted text is parsed with ``yaml.safe_load`` (``"${env:N}"`` -> ``3``).
* **Unknown keys / wrong types** (when a pydantic ``model`` is given) raise :class:`ConfigError` whose ``detail['key']``
  is the dotted key.
* Units live in key names (``standoff_m``, ``timeout_s``, ``fps_hz``).

Example:
    >>> from agentic_humanoids.common.config import load_config_dict, apply_overrides
    >>> d = {"config_version": 1, "sim": {"dt_s": 0.005, "gpus": [8]}}
    >>> apply_overrides(d, ["sim.dt_s=0.01", "sim.gpus=[9, 8]", "name=hello"])
    {'config_version': 1, 'sim': {'dt_s': 0.01, 'gpus': [9, 8]}, 'name': 'hello'}
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar, TypeVar

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from agentic_humanoids.common.errors import AHError, invalid_request

__all__ = [
    "ConfigError",
    "ConfigModel",
    "ExampleConfig",
    "config_root",
    "deep_merge",
    "apply_overrides",
    "interpolate_env",
    "load_config_dict",
    "load_config",
    "dump_resolved",
    "config_hash",
    "CONFIG_GROUPS",
]

CONFIG_GROUPS = ("motiongen", "tracking", "sim", "scenes", "perception", "agent", "eval")
_ENV_RE = re.compile(r"\$\{env:([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
T = TypeVar("T", bound="ConfigModel")


class ConfigError(AHError):
    """Config problem; ``code == INVALID_REQUEST`` and ``detail['key']`` names the dotted key (if any).

    Example:
        >>> try:
        ...     apply_overrides({}, ["no_equals_sign"])
        ... except ConfigError as e:
        ...     e.info.detail["key"]
        'no_equals_sign'
    """

    def __init__(self, message: str, key: str | None = None, **detail: Any):
        super().__init__(invalid_request(message, stage="request", detail={"key": key, **detail}))


class ConfigModel(BaseModel):
    """Base class for per-module config models: ``extra='forbid'`` and a required ``config_version``.

    Subclasses set ``CONFIG_VERSION`` (default 1).

    Example:
        >>> class C(ConfigModel):
        ...     standoff_m: float = 0.3
        >>> C(config_version=1).standoff_m
        0.3
    """

    model_config = ConfigDict(extra="forbid")
    CONFIG_VERSION: ClassVar[int] = 1
    config_version: int


class ExampleConfig(ConfigModel):
    """Stub model used by the sample ``configs/<group>/example.yaml`` files (modules define their own).

    Example:
        >>> ExampleConfig(config_version=1, name="demo").seed
        0
    """

    name: str
    seed: int = 0
    params: dict[str, Any] = {}
    paths: list[str] = []


def config_root() -> Path:
    """Directory holding ``configs/`` (``$AH_CONFIG_DIR`` or the repo's ``configs/``).

    Example:
        >>> config_root().name
        'configs'
    """
    env = os.environ.get("AH_CONFIG_DIR")
    if env:
        return Path(env)
    repo = Path(__file__).resolve().parents[3] / "configs"
    return repo if repo.exists() else Path.cwd() / "configs"


def deep_merge(base: Mapping[str, Any], over: Mapping[str, Any]) -> dict[str, Any]:
    """Recursive merge: dicts merge, everything else (incl. lists) in ``over`` replaces ``base``.

    Example:
        >>> deep_merge({"a": {"x": 1, "y": 2}, "l": [1]}, {"a": {"y": 3}, "l": [2, 3]})
        {'a': {'x': 1, 'y': 3}, 'l': [2, 3]}
    """
    out = copy.deepcopy(dict(base))
    for k, v in over.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


_SCI_RE = re.compile(r"[-+]?(\d+\.?\d*|\.\d+)[eE][-+]?\d+")


def _parse_value(raw: str) -> Any:
    """``yaml.safe_load`` plus YAML-1.1 fix-up so ``1e-3`` (no dot) parses as a float, also inside lists/dicts."""

    def fix(v: Any) -> Any:
        if isinstance(v, str) and _SCI_RE.fullmatch(v):
            return float(v)
        if isinstance(v, list):
            return [fix(x) for x in v]
        if isinstance(v, dict):
            return {k: fix(x) for k, x in v.items()}
        return v

    return fix(yaml.safe_load(raw))


def apply_overrides(cfg: dict[str, Any], overrides: Sequence[str] | None) -> dict[str, Any]:
    """Apply ``"a.b=value"`` overrides (values parsed by ``yaml.safe_load``). Returns a new dict.

    Raises:
        ConfigError: malformed override, or a dotted path that traverses a non-mapping.

    Example:
        >>> apply_overrides({"a": {"b": 1}}, ["a.b=2", "a.c=[1, 2]", "d=true"])
        {'a': {'b': 2, 'c': [1, 2]}, 'd': True}
    """
    out = copy.deepcopy(cfg)
    for ov in overrides or []:
        if "=" not in ov:
            raise ConfigError(f"override must look like key=value, got {ov!r}", key=ov)
        key, raw = ov.split("=", 1)
        key = key.strip()
        if not key or any(not p for p in key.split(".")):
            raise ConfigError(f"bad override key {key!r}", key=key)
        try:
            val = _parse_value(raw)
        except yaml.YAMLError as e:
            raise ConfigError(f"cannot parse override value for {key}: {e}", key=key) from e
        node = out
        parts = key.split(".")
        for i, p in enumerate(parts[:-1]):
            nxt = node.get(p)
            if nxt is None:
                nxt = node[p] = {}
            if not isinstance(nxt, dict):
                raise ConfigError(
                    f"override path {'.'.join(parts[: i + 1])} is not a mapping", key=key
                )
            node = nxt
        node[parts[-1]] = val
    return out


def interpolate_env(obj: Any, environ: Mapping[str, str] | None = None, _path: str = "") -> Any:
    """Resolve ``${env:VAR}`` / ``${env:VAR:-default}`` in all string values (recursively).

    Raises:
        ConfigError: variable unset and no default (``detail['key']`` = dotted key of the value).

    Example:
        >>> interpolate_env({"n": "${env:N}", "p": "/x/${env:D:-dd}/y"}, {"N": "3"})
        {'n': 3, 'p': '/x/dd/y'}
    """
    env = os.environ if environ is None else environ
    if isinstance(obj, dict):
        return {
            k: interpolate_env(v, env, f"{_path}.{k}" if _path else str(k)) for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [interpolate_env(v, env, f"{_path}[{i}]") for i, v in enumerate(obj)]
    if isinstance(obj, str) and "${env:" in obj:

        def sub(m: re.Match) -> str:
            name, default = m.group(1), m.group(2)
            if name in env:
                return env[name]
            if default is not None:
                return default
            raise ConfigError(
                f"environment variable {name} is not set (key {_path})", key=_path, var=name
            )

        whole = _ENV_RE.fullmatch(obj)
        text = _ENV_RE.sub(sub, obj)
        return _parse_value(text) if whole else text
    return obj


def _resolve_path(name: str | os.PathLike, root: Path) -> Path:
    p = Path(name)
    if p.suffix in (".yaml", ".yml") and (p.is_absolute() or p.exists()):
        return p
    q = root / f"{name}.yaml"
    if q.exists():
        return q
    if p.suffix in (".yaml", ".yml") and (root / p).exists():
        return root / p
    raise ConfigError(f"config {str(name)!r} not found under {root}", key=str(name))


def _load_file(path: Path, root: Path, seen: tuple[str, ...] = ()) -> dict[str, Any]:
    if str(path) in seen:
        raise ConfigError(f"extends cycle at {path}", key="extends")
    try:
        data = yaml.safe_load(path.read_text()) or {}
    except yaml.YAMLError as e:
        raise ConfigError(f"invalid YAML in {path}: {e}", key=str(path)) from e
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a mapping", key=str(path))
    parents = data.pop("extends", None)
    if parents is None:
        return data
    merged: dict[str, Any] = {}
    for par in [parents] if isinstance(parents, str) else list(parents):
        merged = deep_merge(merged, _load_file(_resolve_path(par, root), root, (*seen, str(path))))
    return deep_merge(merged, data)


def load_config_dict(
    name: str | os.PathLike,
    overrides: Sequence[str] | None = None,
    *,
    root: str | os.PathLike | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Load, merge (``extends``), override, then env-interpolate a config into a plain dict.

    Example:
        >>> d = load_config_dict("tracking/example", ["seed=7"]); d["seed"], d["config_version"]
        (7, 1)
    """
    r = Path(root) if root is not None else config_root()
    data = _load_file(_resolve_path(name, r), r)
    data = apply_overrides(data, overrides)
    return interpolate_env(data, environ)


def _dotted(loc: Sequence[Any]) -> str:
    return ".".join(str(x) for x in loc)


def load_config(
    name: str | os.PathLike,
    overrides: Sequence[str] | None = None,
    *,
    model: type[T] | None = None,
    root: str | os.PathLike | None = None,
    environ: Mapping[str, str] | None = None,
) -> T | dict[str, Any]:
    """Load a config; with ``model`` returns a validated pydantic object, else the plain dict.

    Raises:
        ConfigError: unknown key / wrong type (``detail['key']`` = dotted key) or ``config_version`` mismatch.

    Example:
        >>> cfg = load_config("agent/example", ["params.temperature=0.0"], model=ExampleConfig)
        >>> cfg.name, cfg.params["temperature"]
        ('agent_example', 0.0)
    """
    data = load_config_dict(name, overrides, root=root, environ=environ)
    if model is None:
        return data
    want = getattr(model, "CONFIG_VERSION", 1)
    got = data.get("config_version")
    if got != want:
        raise ConfigError(
            f"config_version mismatch: file has {got!r}, model expects {want}",
            key="config_version",
            got=got,
            expected=want,
        )
    try:
        return model.model_validate(data)
    except ValidationError as e:
        first = e.errors()[0]
        key = _dotted(first["loc"])
        raise ConfigError(f"{first['msg']} (key {key})", key=key, errors=len(e.errors())) from e


def _plain(cfg: BaseModel | Mapping[str, Any]) -> dict[str, Any]:
    return (
        cfg.model_dump(mode="json") if isinstance(cfg, BaseModel) else json.loads(json.dumps(cfg))
    )


def dump_resolved(cfg: BaseModel | Mapping[str, Any], path: str | os.PathLike) -> Path:
    """Write the fully resolved config as YAML (reloads to an equal dict).

    Example:
        >>> import tempfile, os
        >>> p = dump_resolved({"config_version": 1, "a": [1, 2]}, os.path.join(tempfile.mkdtemp(), "r.yaml"))
        >>> yaml.safe_load(p.read_text())
        {'a': [1, 2], 'config_version': 1}
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(_plain(cfg), sort_keys=True, default_flow_style=False))
    return p


def config_hash(cfg: BaseModel | Mapping[str, Any]) -> str:
    """Stable sha256 (hex, first 16 chars) of the canonical JSON of a resolved config.

    Example:
        >>> config_hash({"a": 1, "b": 2}) == config_hash({"b": 2, "a": 1})
        True
    """
    s = json.dumps(_plain(cfg), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(s.encode()).hexdigest()[:16]
