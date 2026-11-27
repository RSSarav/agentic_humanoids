"""Run manifest + artifact layout (issue 010.2).

``runs/<experiment>/<run_id>/`` contains ``manifest.json``, ``motions/``, ``telemetry/``, ``media/``, ``logs/`` and
(on completion) ``metrics.json``. ``run_id`` = ``YYYYMMDDTHHMMSSZ-<8 hex>`` (UTC), unique without locks.

* The manifest is written at start (``status: "running"``) and rewritten atomically (temp file + ``os.replace``) at
  exit, so a killed run leaves a valid ``running`` manifest, never a partial file.
* On clean exit ``status: "ok"`` and one line is appended to ``runs/<experiment>/index.jsonl`` (single ``os.write`` on
  an ``O_APPEND`` fd -> line-atomic). On exception ``status: "error"`` with the :class:`ErrorInfo`.
* Manifest keys: ``run_id, experiment, status, started_utc, finished_utc, git_sha, git_dirty, code_snapshot, submodule_shas,
  versions, config (resolved), config_hash, seeds, host, gpu_id, command, parent_run_id, error, schema_version``.
* Code snapshots (``scripts/eval/snapshot_code.sh``): a snapshot root holds ``SNAPSHOT.json`` (:func:`code_snapshot`). Runs
  from it record its id as ``code_snapshot`` (:func:`code_snapshot_id`, ``None`` in a normal checkout), and ``git_sha`` /
  ``git_dirty`` are the parent repository's values recorded when the snapshot was taken (:func:`git_info`).

Example:
    >>> import tempfile
    >>> from agentic_humanoids.common.runs import RunContext
    >>> root = tempfile.mkdtemp()
    >>> with RunContext("demo", config={"config_version": 1, "a": 1}, seeds={"global": 0}, runs_root=root) as run:
    ...     _ = run.write_metrics({"success": 1.0})
    >>> import json; m = json.load(open(run.dir / "manifest.json")); m["status"], m["seeds"]
    ('ok', {'global': 0})
"""

from __future__ import annotations

import json
import os
import platform
import socket
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agentic_humanoids.common.config import config_hash
from agentic_humanoids.common.errors import from_exception

__all__ = [
    "RunContext",
    "new_run_id",
    "git_info",
    "code_snapshot",
    "code_snapshot_id",
    "submodule_shas",
    "write_manifest",
    "append_index",
    "read_jsonl",
    "dir_size_bytes",
    "MANIFEST_KEYS",
    "SIZE_WARN_BYTES",
    "repo_root",
]

MANIFEST_SCHEMA_VERSION = "1"
SNAPSHOT_FILE = "SNAPSHOT.json"  # written last by scripts/eval/snapshot_code.sh into a code snapshot's root
SNAPSHOT_ENV = "AH_CODE_SNAPSHOT"  # the snapshot id, exported by the snapshot's scripts/eval/run_m4_benchmarks.sh
SIZE_WARN_BYTES = 2 * 1024**3
SUBDIRS = ("motions", "telemetry", "media", "logs")
MANIFEST_KEYS = (
    "schema_version",
    "run_id",
    "experiment",
    "status",
    "started_utc",
    "finished_utc",
    "git_sha",
    "git_dirty",
    "code_snapshot",
    "submodule_shas",
    "versions",
    "config",
    "config_hash",
    "seeds",
    "host",
    "gpu_id",
    "command",
    "parent_run_id",
    "error",
)


def repo_root() -> Path:
    """The repository root (``$AH_ROOT`` or two levels above ``src/``); a code snapshot's own root when run from one.

    Example:
        >>> (repo_root() / "src" / "agentic_humanoids").is_dir()
        True
    """
    env = os.environ.get("AH_ROOT")
    return Path(env) if env else Path(__file__).resolve().parents[3]


def new_run_id() -> str:
    """``YYYYMMDDTHHMMSSZ-<8 hex>`` (UTC).

    Example:
        >>> import re; bool(re.fullmatch(r"\\d{8}T\\d{6}Z-[0-9a-f]{8}", new_run_id()))
        True
    """
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]


def _git(args: list[str], cwd: Path) -> str | None:
    try:
        r = subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def code_snapshot(root: str | os.PathLike | None = None) -> dict[str, Any] | None:
    """The code-snapshot record ``<root>/SNAPSHOT.json`` (default root :func:`repo_root`), or ``None`` in a normal checkout.

    ``scripts/eval/snapshot_code.sh`` writes it last, so it also marks the snapshot complete. Keys: ``id`` (``m4_<hash12>``),
    ``hash``, ``trees``, ``parent_git_sha`` (str or None), ``parent_git_dirty`` (bool or None), ``created_utc``. A file that is
    not a readable JSON object gives ``{}``: the root is still a snapshot, but its id and parent commit are unknown.

    Example:
        >>> import tempfile
        >>> d = Path(tempfile.mkdtemp()); code_snapshot(d) is None
        True
        >>> _ = (d / "SNAPSHOT.json").write_text(json.dumps({"id": "m4_0123456789ab", "hash": "0123456789ab"}))
        >>> code_snapshot(d)
        {'id': 'm4_0123456789ab', 'hash': '0123456789ab'}
    """
    p = Path(root if root is not None else repo_root()) / SNAPSHOT_FILE
    if not (p.exists() or p.is_symlink()):
        return None
    try:
        rec = json.loads(p.read_text())
    except (OSError, ValueError):
        return {}
    return rec if isinstance(rec, dict) else {}


def code_snapshot_id(root: str | os.PathLike | None = None) -> str | None:
    """Id of the code snapshot the code runs from (``m4_<hash12>``), ``None`` in a normal checkout.

    With ``root=None``: ``$AH_CODE_SNAPSHOT`` when set, else the ``id`` in ``<repo_root()>/SNAPSHOT.json``. With an explicit
    ``root``: that root's ``SNAPSHOT.json`` only.

    Example:
        >>> import tempfile
        >>> d = Path(tempfile.mkdtemp()); _ = (d / "SNAPSHOT.json").write_text(json.dumps({"id": "m4_0123456789ab"}))
        >>> code_snapshot_id(d), code_snapshot_id(tempfile.mkdtemp())
        ('m4_0123456789ab', None)
    """
    if root is None and os.environ.get(SNAPSHOT_ENV):
        return os.environ[SNAPSHOT_ENV]
    sid = (code_snapshot(root) or {}).get("id")
    return str(sid) if sid else None


def _same_dir(a: str | os.PathLike, b: str | os.PathLike) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def git_info(root: str | os.PathLike | None = None) -> dict[str, Any]:
    """``{"git_sha": str|None, "git_dirty": bool|None}`` of the code at ``root`` (default :func:`repo_root`).

    * In a code snapshot (``<root>/SNAPSHOT.json``, :func:`code_snapshot`): the parent repository's HEAD and dirty flag
      recorded when the snapshot was taken. Git is not asked: a snapshot has no ``.git``, so git would answer for the
      parent's CURRENT worktree.
    * Otherwise ``git rev-parse HEAD`` and ``git status --porcelain`` (non-empty = dirty). Both are ``None`` when ``root`` is
      not the top level of a git work tree (not a repo, or a directory inside another repo) or has no HEAD (empty repo).

    Example:
        >>> sorted(git_info())
        ['git_dirty', 'git_sha']
        >>> import tempfile
        >>> d = Path(tempfile.mkdtemp()); git_info(d)
        {'git_sha': None, 'git_dirty': None}
        >>> rec = {"id": "m4_0123456789ab", "parent_git_sha": "f932144", "parent_git_dirty": True}
        >>> _ = (d / "SNAPSHOT.json").write_text(json.dumps(rec)); git_info(d)
        {'git_sha': 'f932144', 'git_dirty': True}
    """
    root = Path(root) if root is not None else repo_root()
    snap = code_snapshot(root)
    if snap is not None:
        sha, dirty = snap.get("parent_git_sha"), snap.get("parent_git_dirty")
        return {
            "git_sha": sha if isinstance(sha, str) and sha else None,
            "git_dirty": dirty if isinstance(dirty, bool) else None,
        }
    top = _git(["rev-parse", "--show-toplevel"], root)
    sha = _git(["rev-parse", "HEAD"], root) if top is not None and _same_dir(top, root) else None
    if sha is None:
        return {"git_sha": None, "git_dirty": None}
    status = _git(["--no-optional-locks", "status", "--porcelain"], root)
    return {"git_sha": sha, "git_dirty": None if status is None else bool(status)}


def submodule_shas(
    root: Path | None = None,
    submodules: tuple[str, ...] = ("DreamControl", "GR00T-WholeBodyControl"),
) -> dict[str, str | None]:
    """HEAD SHA of each submodule under ``submodules/`` via ``git rev-parse`` (None if unavailable).

    Example:
        >>> sorted(submodule_shas())
        ['DreamControl', 'GR00T-WholeBodyControl']
    """
    root = root or repo_root()
    return {
        n: _git(["rev-parse", "HEAD"], root / "submodules" / n)
        if (root / "submodules" / n).exists()
        else None
        for n in submodules
    }


def _versions() -> dict[str, str]:
    v = {"python": platform.python_version()}
    for mod in ("numpy", "pydantic", "yaml", "agentic_humanoids"):
        try:
            m = __import__(mod)
            v[mod] = str(getattr(m, "__version__", "?"))
        except Exception:  # noqa: BLE001 - optional
            pass
    return v


def write_manifest(path: str | os.PathLike, manifest: Mapping[str, Any]) -> Path:
    """Atomically write ``manifest`` as JSON (temp file + ``os.replace``).

    Example:
        >>> import tempfile, os
        >>> p = write_manifest(os.path.join(tempfile.mkdtemp(), "m.json"), {"a": 1}); json.load(open(p))
        {'a': 1}
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(p.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(manifest, f, indent=2, sort_keys=True, default=str)
        os.replace(tmp, p)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return p


def append_index(index_path: str | os.PathLike, record: Mapping[str, Any]) -> None:
    """Append one JSON line using a single ``os.write`` on an ``O_APPEND`` fd (atomic for small lines).

    Example:
        >>> import tempfile, os
        >>> p = os.path.join(tempfile.mkdtemp(), "index.jsonl"); append_index(p, {"run_id": "x"}); open(p).read()
        '{"run_id": "x"}\\n'
    """
    p = Path(index_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    line = (json.dumps(record, sort_keys=True, default=str) + "\n").encode()
    fd = os.open(str(p), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, line)
    finally:
        os.close(fd)


def read_jsonl(path: str | os.PathLike) -> list[dict[str, Any]]:
    """Records of a JSON-lines file (empty when the file is absent); unreadable lines (e.g. one cut off when a process
    was killed mid-write) are skipped.

    Example:
        >>> import tempfile, os
        >>> p = os.path.join(tempfile.mkdtemp(), "rows.jsonl"); append_index(p, {"run_id": "a"})
        >>> _ = open(p, "a").write('{"run_id": "b"')
        >>> read_jsonl(p), read_jsonl(p + ".none")
        ([{'run_id': 'a'}], [])
    """
    p = Path(path)
    if not p.is_file():
        return []
    out = []
    for line in p.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def dir_size_bytes(path: str | os.PathLike) -> int:
    """Total size of regular files under ``path``.

    Example:
        >>> dir_size_bytes(".") >= 0
        True
    """
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


class RunContext:
    """Context manager owning one run directory and its manifest.

    Args:
        experiment: experiment name (directory under ``runs_root``).
        config: resolved config (dict or pydantic model); hashed and embedded.
        seeds: ``{"global": 0, ...}``.
        gpu_id: GPU index used (or None).
        parent_run_id: optional parent.
        runs_root: default ``<repo>/runs`` (or ``$AH_RUNS_DIR``).
        command: defaults to ``sys.argv``.

    Attributes: ``run_id``, ``dir`` (Path), ``manifest`` (dict). Helpers: ``path(*parts)``, ``write_metrics``,
    ``write_resolved_config``.

    Example:
        >>> import tempfile
        >>> with RunContext("e", runs_root=tempfile.mkdtemp()) as r:
        ...     sorted(p.name for p in r.dir.iterdir())
        ['logs', 'manifest.json', 'media', 'motions', 'telemetry']
    """

    def __init__(
        self,
        experiment: str,
        *,
        config: Any = None,
        seeds: Mapping[str, int] | None = None,
        gpu_id: int | None = None,
        parent_run_id: str | None = None,
        runs_root: str | os.PathLike | None = None,
        command: list[str] | None = None,
        headline_metric_keys: list[str] | None = None,
    ):
        from pydantic import BaseModel

        self.experiment = experiment
        self.run_id = new_run_id()
        root = (
            Path(runs_root)
            if runs_root
            else Path(os.environ.get("AH_RUNS_DIR", repo_root() / "runs"))
        )
        self.exp_dir = root / experiment
        self.dir = self.exp_dir / self.run_id
        cfg_plain = (
            config.model_dump(mode="json")
            if isinstance(config, BaseModel)
            else json.loads(json.dumps(config, default=str))
            if config is not None
            else {}
        )
        gi = git_info()
        self.manifest: dict[str, Any] = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "run_id": self.run_id,
            "experiment": experiment,
            "status": "running",
            "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "finished_utc": None,
            "git_sha": gi["git_sha"],
            "git_dirty": gi["git_dirty"],
            "code_snapshot": code_snapshot_id(),
            "submodule_shas": submodule_shas(),
            "versions": _versions(),
            "config": cfg_plain,
            "config_hash": config_hash(cfg_plain),
            "seeds": dict(seeds or {}),
            "host": {
                "hostname": socket.gethostname(),
                "platform": platform.platform(),
                "pid": os.getpid(),
            },
            "gpu_id": gpu_id,
            "command": list(command) if command is not None else list(sys.argv),
            "parent_run_id": parent_run_id,
            "error": None,
        }
        self._headline_keys = headline_metric_keys
        self._metrics: dict[str, Any] | None = None

    # -- paths ------------------------------------------------------------------------------------
    def path(self, *parts: str) -> Path:
        """Path inside the run directory.

        Example:
            >>> import tempfile
            >>> RunContext("e", runs_root=tempfile.mkdtemp()).path("motions", "a.npz").name
            'a.npz'
        """
        return self.dir.joinpath(*parts)

    def _write(self) -> None:
        write_manifest(self.dir / "manifest.json", self.manifest)

    def write_metrics(self, metrics: Mapping[str, Any]) -> Path:
        """Write ``metrics.json`` atomically and remember it for the index record."""
        self._metrics = dict(metrics)
        return write_manifest(self.dir / "metrics.json", self._metrics)

    def write_resolved_config(self) -> Path:
        """Write ``config_resolved.yaml`` next to the manifest."""
        from agentic_humanoids.common.config import dump_resolved

        return dump_resolved(self.manifest["config"], self.dir / "config_resolved.yaml")

    # -- context protocol ---------------------------------------------------------------------------
    def __enter__(self) -> RunContext:
        self.dir.mkdir(parents=True, exist_ok=False)
        for s in SUBDIRS:
            (self.dir / s).mkdir()
        self._write()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.manifest["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if exc is None:
            self.manifest["status"] = "ok"
        else:
            self.manifest["status"] = "error"
            self.manifest["error"] = from_exception(exc).model_dump(mode="json")
        size = dir_size_bytes(self.dir)
        self.manifest["size_bytes"] = size
        if size > SIZE_WARN_BYTES:
            self.manifest["size_warning"] = f"run dir exceeds {SIZE_WARN_BYTES // 1024**3} GiB"
            print(f"WARNING: run dir {self.dir} is {size / 1024**3:.1f} GiB", file=sys.stderr)
        self._write()
        keys = (
            self._headline_keys if self._headline_keys is not None else sorted(self._metrics or {})
        )
        append_index(
            self.exp_dir / "index.jsonl",
            {
                "run_id": self.run_id,
                "status": self.manifest["status"],
                "manifest": str(self.dir / "manifest.json"),
                "metrics_keys": keys,
                "metrics": {k: (self._metrics or {}).get(k) for k in keys} if self._metrics else {},
            },
        )
        return False  # never swallow exceptions
