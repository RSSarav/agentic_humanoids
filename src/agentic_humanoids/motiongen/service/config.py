"""Typed config of the API-1 service (``configs/motiongen_service.yaml``).

Pure python (pydantic + yaml): imports in every env, including the ``sonic`` client side.

Example:
    >>> cfg = load_service_config()
    >>> cfg.server.host, cfg.server.port, cfg.client.poll_max_s
    ('127.0.0.1', 8765, 2.0)
    >>> load_service_config(["server.port=0"]).server.port
    0
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator

from agentic_humanoids.common.config import ConfigModel, config_hash, load_config

__all__ = [
    "ServerCfg",
    "ApiCfg",
    "ClientCfg",
    "ServiceConfig",
    "load_service_config",
    "repo_root",
    "repo_path",
    "repo_relative",
    "service_config_hash",
    "LOCAL_HOSTS",
    "check_local_host",
]

CONFIG_NAME = "motiongen_service"

#: the only bind addresses the service accepts (047.2: localhost, no auth)
LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1")


def check_local_host(host: str) -> str:
    """Return ``host`` if it is a loopback bind address, else raise ``ValueError`` (the service has no auth).

    Example:
        >>> check_local_host("127.0.0.1")
        '127.0.0.1'
        >>> check_local_host("0.0.0.0")
        Traceback (most recent call last):
        ...
        ValueError: refusing to bind '0.0.0.0': localhost only (127.0.0.1, localhost, ::1); the service has no auth
    """
    if host not in LOCAL_HOSTS:
        raise ValueError(f"refusing to bind {host!r}: localhost only ({', '.join(LOCAL_HOSTS)}); the service has no auth")
    return host


class _Sub(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ServerCfg(_Sub):
    """HTTP job-service settings (047.2). ``host`` must be a loopback address (validated).

    Example:
        >>> ServerCfg().backend
        'real'
        >>> ServerCfg(host="0.0.0.0")  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        ...
        pydantic_core._pydantic_core.ValidationError: 1 validation error for ServerCfg
        ...
    """

    host: str = "127.0.0.1"
    port: int = Field(8765, ge=0, le=65535)
    backend: str = Field("real", pattern="^(real|fake)$")
    load_models_at_startup: bool = True
    warmup: bool = False
    jobs_dir: str = "runs/motiongen/jobs"
    max_queue: int = Field(16, ge=1)
    watchdog_s: float = Field(0.25, gt=0)
    max_body_bytes: int = Field(1 << 20, ge=1024)
    keep_finished_jobs: int = Field(256, ge=1)
    deterministic: bool = False

    @field_validator("host")
    @classmethod
    def _local_only(cls, v: str) -> str:
        return check_local_host(v)


class ApiCfg(_Sub):
    """Validation / deadline settings of the service layer (048); generation settings belong to the 047.1 library.

    Example:
        >>> ApiCfg().default_timeout_s
        1800.0
    """

    default_timeout_s: float = Field(1800.0, gt=0)
    supported_end_effectors: list[str] = Field(default_factory=lambda: ["right_rubber_hand", "left_rubber_hand"])
    allowed_options: list[str] = Field(default_factory=lambda: [
        "mode", "sampling", "ik_postpass", "save_candidates", "robot_base_pose_world", "pelvis_pose_world", "out_dir",
        "fake"])  # fmt: skip


class ClientCfg(_Sub):
    """HTTP client settings (047.3).

    Example:
        >>> ClientCfg().connect_timeout_s
        2.0
    """

    base_url: str = "http://127.0.0.1:8765"
    connect_timeout_s: float = Field(2.0, gt=0)
    request_timeout_s: float = Field(30.0, gt=0)
    poll_initial_s: float = Field(0.2, gt=0)
    poll_max_s: float = Field(2.0, gt=0)
    poll_factor: float = Field(1.5, ge=1.0)
    default_timeout_s: float = Field(1800.0, gt=0)
    deadline_grace_s: float = Field(5.0, ge=0)
    download_dir: str = "runs/motiongen/client"


class ServiceConfig(ConfigModel):
    """Whole ``configs/motiongen_service.yaml``.

    Example:
        >>> ServiceConfig(config_version=1).api.default_timeout_s
        1800.0
    """

    server: ServerCfg = Field(default_factory=ServerCfg)
    api: ApiCfg = Field(default_factory=ApiCfg)
    client: ClientCfg = Field(default_factory=ClientCfg)


def load_service_config(overrides: Sequence[str] | None = None) -> ServiceConfig:
    """Load and validate the service config (``key.path=value`` overrides allowed).

    Falls back to the built-in defaults when the YAML file is absent (client installed elsewhere).

    Example:
        >>> load_service_config(["api.default_timeout_s=60"]).api.default_timeout_s
        60.0
    """
    try:
        return load_config(CONFIG_NAME, list(overrides or []), model=ServiceConfig)
    except Exception as exc:  # noqa: BLE001 - only a missing file falls back; bad values re-raise
        if "not found" in str(exc):
            return ServiceConfig(config_version=1)
        raise


def service_config_hash(cfg: ServiceConfig) -> str:
    """Stable 16-hex hash of the resolved config (goes into ``Provenance.config_hash``).

    Example:
        >>> len(service_config_hash(load_service_config()))
        16
    """
    return config_hash(cfg)


def repo_root() -> Path:
    """Repository root: ``$AH_ROOT`` or derived from this file (``src/agentic_humanoids/motiongen/service``).

    Example:
        >>> (repo_root() / "configs").is_dir()
        True
    """
    env = os.environ.get("AH_ROOT")
    return Path(env) if env else Path(__file__).resolve().parents[4]


def repo_path(p: str | os.PathLike) -> Path:
    """Resolve a repo-relative path (absolute paths pass through).

    Example:
        >>> repo_path("configs").name
        'configs'
        >>> str(repo_path("/x/y"))
        '/x/y'
    """
    q = Path(p)
    return q if q.is_absolute() else repo_root() / q


def repo_relative(p: str | os.PathLike) -> str:
    """``p`` as a repo-relative string when it lies under the repo root, else unchanged (no host paths in results).

    Lexical comparison first, so a path inside a code snapshot (``AH_ROOT`` = the snapshot, whose ``runs/`` is a symlink
    to the shared outputs) stays ``runs/...``; then the resolved paths. A lexical match that climbs out with ``..`` does
    not count. Relative inputs are returned unchanged.

    Example:
        >>> repo_relative(repo_root() / "runs" / "x" / "motion.npz")
        'runs/x/motion.npz'
        >>> repo_relative("/elsewhere/motion.npz")
        '/elsewhere/motion.npz'
    """
    q = Path(p)
    if not q.is_absolute():
        return str(q)
    root = repo_root()
    for a, b in ((q, root), (q.resolve(), root.resolve())):
        try:
            r = a.relative_to(b)
        except ValueError:
            continue
        if ".." not in r.parts:
            return str(r)
    return str(q)
