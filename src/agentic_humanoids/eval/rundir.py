"""Sweep run directories (issue 094 steps 3-5, layout of issue 010.2): manifest lifecycle, resume scan, index, status.

``<exp_dir>/<run_id>/`` holds ``manifest.json`` (status ``running`` -> ``ok`` | ``error``), ``result.json``, ``metrics.json``
(``ok`` runs only) and the 010.2 sub-directories. ``ok`` = the run completed (task success OR a task failure such as
``ROBOT_FELL``); ``error`` = infrastructure failure, with ``excluded: true`` when the 084 exclusion rule applies.
``index.jsonl`` is appended line-atomically by workers and rebuilt from the manifests at the end of a sweep (no duplicates).

Restart safety (a launcher can die while its ``run_job.sh`` workers live on): a worker takes an exclusive per-run claim
``<exp_dir>/_claims/<run_id>.json`` (``O_EXCL``, holding pid, host and process start time) before it touches a run dir and
drops it when the run is finished; a claim whose process is gone is stale and is taken over. Workers (and the launcher, for
the processes it starts) register in ``<exp_dir>/_workers/``; :func:`live_workers` lists the ones still alive so a restarted
sweep waits for (or refuses) them instead of deleting the run dirs they are writing.

Example:
    >>> import tempfile
    >>> d = Path(tempfile.mkdtemp())
    >>> run = start_run(d, "r1", {"arm": "A"}, "h1", seeds={"generation": 0, "sim": 1000})
    >>> finish_run(run, "ok", result={"status": "SUCCEEDED"}, metrics={"success": True})["status"]
    'ok'
    >>> completed_ok(d, "r1", "h1"), completed_ok(d, "r1", "other_hash")
    (True, False)
"""

from __future__ import annotations

import json
import os
import shutil
import socket
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

from agentic_humanoids.common.runs import (
    MANIFEST_SCHEMA_VERSION,
    SUBDIRS,
    _versions,
    append_index,
    code_snapshot_id,
    git_info,
    submodule_shas,
    write_manifest,
)

__all__ = [
    "start_run",
    "finish_run",
    "read_json",
    "completed_ok",
    "scan",
    "reset_partial",
    "rebuild_index",
    "write_json_atomic",
    "status_counts",
    "claim_run",
    "release_claim",
    "live_claims",
    "register_worker",
    "unregister_worker",
    "live_workers",
    "proc_identity",
    "identity_alive",
    "reused_from",
]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@lru_cache(maxsize=1)
def _provenance() -> dict[str, Any]:
    """Code provenance of this process (computed once): in a code snapshot (``scripts/eval/snapshot_code.sh``)
    ``code_snapshot`` is its id (``$AH_CODE_SNAPSHOT``, else ``<repo_root()>/SNAPSHOT.json``) and ``git_sha`` / ``git_dirty``
    are the parent repository's values recorded at snapshot time; in a normal checkout ``code_snapshot`` is ``None``."""
    gi = git_info()
    return {
        "git_sha": gi["git_sha"],
        "git_dirty": gi["git_dirty"],
        "code_snapshot": code_snapshot_id(),
        "submodule_shas": submodule_shas(),
        "versions": _versions(),
    }


def write_json_atomic(path: str | Path, obj: Any) -> Path:
    """Atomic JSON write (temp file + ``os.replace``), sorted keys.

    Example:
        >>> import tempfile; p = write_json_atomic(Path(tempfile.mkdtemp()) / "a.json", {"b": 1}); json.loads(p.read_text())
        {'b': 1}
    """
    return write_manifest(path, obj)


def read_json(path: str | Path) -> dict | None:
    """JSON file -> dict, ``None`` when missing or unreadable.

    Example:
        >>> read_json("/nonexistent/x.json") is None
        True
    """
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError):
        return None


def start_run(
    exp_dir: str | Path, run_id: str, config: dict[str, Any], config_hash: str, *, seeds: dict[str, int] | None = None,
    gpu_id: int | str | None = None, extra: dict[str, Any] | None = None,
) -> Path:  # fmt: skip
    """Create ``<exp_dir>/<run_id>/`` (+ 010.2 sub-dirs) and write a ``running`` manifest. Returns the run dir.

    Example:
        >>> import tempfile; r = start_run(tempfile.mkdtemp(), "x", {}, "h"); read_json(r / "manifest.json")["status"]
        'running'
    """
    d = Path(exp_dir) / run_id
    d.mkdir(parents=True, exist_ok=False)
    for s in SUBDIRS:
        (d / s).mkdir()
    man = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "run_id": run_id,
        "experiment": Path(exp_dir).name,
        "status": "running",
        "started_utc": _now(),
        "finished_utc": None,
        **_provenance(),
        "config": config,
        "config_hash": config_hash,
        "seeds": dict(seeds or {}),
        "host": {"pid": os.getpid()},
        "gpu_id": gpu_id,
        "command": "agentic_humanoids.eval.worker",
        "parent_run_id": None,
        "error": None,
        "attempts": 0,
        "excluded": False,
        **(extra or {}),
    }
    write_manifest(d / "manifest.json", man)
    return d


def finish_run(
    run_dir: str | Path, status: str, *, result: dict | None = None, metrics: dict | None = None, error: dict | None = None,
    attempts: int = 1, excluded: bool = False, index: bool = True,
) -> dict[str, Any]:  # fmt: skip
    """Write ``result.json`` / ``metrics.json`` and the final manifest; append one ``index.jsonl`` line.

    Example:
        >>> import tempfile; r = start_run(tempfile.mkdtemp(), "x", {}, "h")
        >>> m = finish_run(r, "error", result={"status": "ERROR"}, error={"code": "SIM_ERROR"}, attempts=2, excluded=True)
        >>> m["status"], m["excluded"], (r / "metrics.json").exists()
        ('error', True, False)
    """
    d = Path(run_dir)
    if result is not None:
        write_manifest(d / "result.json", result)
    if metrics is not None:
        write_manifest(d / "metrics.json", metrics)
    man = read_json(d / "manifest.json") or {}
    man.update(status=status, finished_utc=_now(), error=error, attempts=attempts, excluded=excluded)
    write_manifest(d / "manifest.json", man)
    if index:
        append_index(d.parent / "index.jsonl", _index_record(man, metrics))
    return man


def _index_record(man: dict, metrics: dict | None) -> dict[str, Any]:
    keys = ("success", "ee_err_world_at_contact_mm", "error_code")
    return {"run_id": man.get("run_id"), "status": man.get("status"), "excluded": man.get("excluded", False),
            "config_hash": man.get("config_hash"), "manifest": f"{man.get('run_id')}/manifest.json",
            "metrics": {k: (metrics or {}).get(k) for k in keys}}  # fmt: skip


def reused_from(run_dir: str | Path) -> str | None:
    """``<source exp dir name>/<run_id>`` when the sweep copied this run from another experiment (manifest ``reused_from``,
    see ``sweep``), else ``None`` (also for a missing or unreadable manifest).

    Example:
        >>> import tempfile
        >>> d = Path(tempfile.mkdtemp())
        >>> _ = write_json_atomic(d / "manifest.json", {"reused_from": {"exp_dir": "runs/E1_m4r5", "run_id": "B__c__g0__dron"}})
        >>> reused_from(d), reused_from(d / "missing")
        ('E1_m4r5/B__c__g0__dron', None)
    """
    src = (read_json(Path(run_dir) / "manifest.json") or {}).get("reused_from")
    return f"{Path(str(src['exp_dir'])).name}/{src['run_id']}" if isinstance(src, dict) and "exp_dir" in src else None


def completed_ok(exp_dir: str | Path, run_id: str, config_hash: str) -> bool:
    """True when the run already finished with status ``ok`` and the same ``config_hash`` (resume skips it).

    Example:
        >>> completed_ok("/nonexistent", "r", "h")
        False
    """
    m = read_json(Path(exp_dir) / run_id / "manifest.json")
    return bool(m and m.get("status") == "ok" and m.get("config_hash") == config_hash)


def scan(exp_dir: str | Path) -> dict[str, dict]:
    """``run_id -> manifest`` for every run directory (``{}`` manifest when it is missing/unreadable).

    Example:
        >>> scan("/nonexistent")
        {}
    """
    p = Path(exp_dir)
    if not p.is_dir():
        return {}
    return {d.name: (read_json(d / "manifest.json") or {}) for d in sorted(p.iterdir()) if d.is_dir() and not d.name.startswith("_")}


def reset_partial(exp_dir: str | Path, run_ids: set[str] | None = None) -> list[str]:
    """Delete run dirs left ``running`` (killed) or without a manifest. Runs claimed by a live process are never touched.

    Example:
        >>> import tempfile; d = tempfile.mkdtemp(); _ = start_run(d, "killed", {}, "h"); reset_partial(d)
        ['killed']
    """
    removed = []
    busy = live_claims(exp_dir)
    for rid, man in scan(exp_dir).items():
        if run_ids is not None and rid not in run_ids:
            continue
        if rid in busy:
            continue
        if man.get("status") in (None, "running"):
            shutil.rmtree(Path(exp_dir) / rid, ignore_errors=True)
            removed.append(rid)
    return removed


def rebuild_index(exp_dir: str | Path) -> int:
    """Rewrite ``index.jsonl`` from the manifests (one line per finished run, sorted). Returns the line count.

    Example:
        >>> import tempfile; d = tempfile.mkdtemp(); r = start_run(d, "a", {}, "h"); _ = finish_run(r, "ok", metrics={})
        >>> _ = finish_run(r, "ok", metrics={}); rebuild_index(d), len((Path(d) / "index.jsonl").read_text().splitlines())
        (1, 1)
    """
    p = Path(exp_dir)
    lines = []
    for rid, man in scan(p).items():
        if man.get("status") in ("ok", "error"):
            lines.append(json.dumps(_index_record(man, read_json(p / rid / "metrics.json")), sort_keys=True))
    tmp = p / "index.jsonl.tmp"
    tmp.write_text("".join(x + "\n" for x in lines))
    os.replace(tmp, p / "index.jsonl")
    return len(lines)


def status_counts(exp_dir: str | Path, expected: list[str] | None = None) -> dict[str, int]:
    """Counts of manifest states (``ok``, ``error``, ``excluded``, ``running``, ``pending`` = expected but no dir).

    Example:
        >>> status_counts("/nonexistent", ["a", "b"])
        {'pending': 2}
    """
    man = scan(exp_dir)
    c: Counter = Counter()
    for m in man.values():
        st = m.get("status") or "running"
        c["excluded" if (st == "error" and m.get("excluded")) else st] += 1
    if expected is not None:
        c["pending"] = sum(1 for r in expected if r not in man)
    return {k: v for k, v in sorted(c.items()) if v or k == "pending"}


# ---------------------------------------------------------------------------------------------- restart safety (094)
def _proc_start(pid: int) -> str | None:
    """Start time (clock ticks since boot, ``/proc/<pid>/stat`` field 22) or ``None`` when unavailable."""
    try:
        txt = Path(f"/proc/{int(pid)}/stat").read_text()
        return txt.rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError, ValueError):
        return None


def proc_identity(pid: int | None = None) -> dict[str, Any]:
    """``{pid, host, start}`` of a process (default: this one); ``start`` guards against pid reuse.

    Example:
        >>> i = proc_identity(); i["pid"] == os.getpid(), i["host"] == socket.gethostname()
        (True, True)
    """
    pid = os.getpid() if pid is None else int(pid)
    return {"pid": pid, "host": socket.gethostname(), "start": _proc_start(pid)}


def identity_alive(ident: dict[str, Any] | None) -> bool:
    """True when the process of ``ident`` is still running. Another host cannot be checked -> treated as alive.

    Example:
        >>> identity_alive(proc_identity()), identity_alive({"pid": 2 ** 22 + 12345, "host": socket.gethostname()}), identity_alive(None)
        (True, False, False)
    """
    if not ident or not ident.get("pid"):
        return False
    if ident.get("host") not in (None, socket.gethostname()):
        return True
    pid = int(ident["pid"])
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    except OverflowError:
        return False
    st = _proc_start(pid)
    return not (ident.get("start") and st and st != ident["start"])


def claim_run(exp_dir: str | Path, run_id: str, owner: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Take the exclusive claim on ``run_id``; returns ``None`` on success, else the identity of the live holder.

    A claim held by a dead process (or by this process) is taken over.

    Example:
        >>> import tempfile; d = tempfile.mkdtemp()
        >>> claim_run(d, "r1") is None, claim_run(d, "r1") is None       # re-entrant for the same process
        (True, True)
        >>> release_claim(d, "r1"); sorted(live_claims(d))
        []
    """
    cdir = Path(exp_dir) / "_claims"
    cdir.mkdir(parents=True, exist_ok=True)
    path = cdir / f"{run_id}.json"
    me = {**proc_identity(), **(owner or {})}
    for _ in range(3):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            held = read_json(path)
            if held is None:  # being written right now, or garbage: give the writer a moment
                import time

                time.sleep(0.05)
                held = read_json(path)
            if held and held.get("pid") == me["pid"] and held.get("host") == me["host"]:
                return None
            if held and identity_alive(held):
                return held
            try:
                path.unlink()
            except FileNotFoundError:
                pass
            continue
        with os.fdopen(fd, "w") as f:
            json.dump(me, f, sort_keys=True)
        return None
    held = read_json(path)
    return held or {"pid": None, "host": None, "reason": "claim contention"}


def release_claim(exp_dir: str | Path, run_id: str) -> None:
    """Drop this process's claim on ``run_id`` (a claim held by another process is left alone).

    Example:
        >>> release_claim("/nonexistent_dir", "r")
    """
    path = Path(exp_dir) / "_claims" / f"{run_id}.json"
    held = read_json(path)
    if held and held.get("pid") == os.getpid() and held.get("host") == socket.gethostname():
        path.unlink(missing_ok=True)


def live_claims(exp_dir: str | Path) -> dict[str, dict[str, Any]]:
    """``run_id -> holder`` for every claim whose process is alive.

    Example:
        >>> live_claims("/nonexistent_dir")
        {}
    """
    cdir = Path(exp_dir) / "_claims"
    if not cdir.is_dir():
        return {}
    out = {}
    for f in sorted(cdir.glob("*.json")):
        held = read_json(f)
        if held and identity_alive(held):
            out[f.stem] = held
    return out


def register_worker(exp_dir: str | Path, job_id: str, kind: str = "worker", pid: int | None = None, **extra: Any) -> Path:
    """Record a live process of this sweep in ``<exp_dir>/_workers/<job_id>.<kind>.json`` (kind: worker | launcher).

    Example:
        >>> import tempfile; d = tempfile.mkdtemp(); _ = register_worker(d, "j0"); sorted(live_workers(d))
        ['j0.worker']
        >>> unregister_worker(d, "j0"); live_workers(d)
        {}
    """
    wdir = Path(exp_dir) / "_workers"
    wdir.mkdir(parents=True, exist_ok=True)
    return write_manifest(wdir / f"{job_id}.{kind}.json", {**proc_identity(pid), "job_id": job_id, "kind": kind, "since_utc": _now(), **extra})


def unregister_worker(exp_dir: str | Path, job_id: str, kind: str = "worker") -> None:
    """Remove a registration (no error when absent).

    Example:
        >>> unregister_worker("/nonexistent_dir", "j")
    """
    (Path(exp_dir) / "_workers" / f"{job_id}.{kind}.json").unlink(missing_ok=True)


def live_workers(exp_dir: str | Path, prune: bool = True) -> dict[str, dict[str, Any]]:
    """``"<job_id>.<kind>" -> identity`` of registered processes still alive; stale entries are deleted (``prune``).

    Example:
        >>> live_workers("/nonexistent_dir")
        {}
    """
    wdir = Path(exp_dir) / "_workers"
    if not wdir.is_dir():
        return {}
    out = {}
    for f in sorted(wdir.glob("*.json")):
        ident = read_json(f)
        if ident and identity_alive(ident):
            out[f.stem] = ident
        elif prune:
            f.unlink(missing_ok=True)
    return out
