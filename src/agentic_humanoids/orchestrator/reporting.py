"""Run-directory writer/loader (issue 080): every API-2/API-3 call persists a self-describing bundle that eval reads.

Layout (arrays only in ``.npz``, never inlined in JSON; JSON written atomically: temp file + rename):

| file | content |
|---|---|
| ``result.json`` | ``ExecutionResult`` (API-2) or ``TaskResult`` (API-3) |
| ``plan.json`` / ``approach.json`` | re-grounding plan report / approach iterations |
| ``motion_<k>.npz`` | CanonicalMotion executed (``reach``, ``approach0``...) |
| ``telemetry.npz`` | orchestrator step recorder (+ tracker ``q_ref``) |
| ``state_log.jsonl`` | state-machine transitions (API-3) |
| ``llm_transcript.jsonl`` | replayed agent exchange, redacted |
| ``manifest.json`` | git sha, submodule shas, config hash, seeds, run id — written **last** by :meth:`RunWriter.close` |

Example:
    >>> import tempfile
    >>> from agentic_humanoids.schemas import ExecutionResult
    >>> w = RunWriter(tempfile.mkdtemp())
    >>> _ = w.write_json("result.json", ExecutionResult(request_id="r", skill_id="press_button", status="TASK_FAILED"))
    >>> _ = w.close(seeds={"request": 0}, config={"a": 1})
    >>> b = load_run(w.dir); b.result.status.value, sorted(b.manifest)[:2]
    ('TASK_FAILED', ['config_hash', 'files'])
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from pydantic import BaseModel

from agentic_humanoids.common.errors import AHError, internal_error
from agentic_humanoids.schemas import CanonicalMotion, ExecutionResult, TaskResult, save_npz

__all__ = ["RunWriter", "RunBundle", "load_run", "redact", "RUN_FILES"]

RUN_FILES = ("result.json", "plan.json", "approach.json", "telemetry.npz", "state_log.jsonl", "llm_transcript.jsonl", "manifest.json")
_SECRET = re.compile(r"(?i)(sk-[A-Za-z0-9_\-]{8,}|bearer\s+[A-Za-z0-9._\-]+|(?:api[_-]?key|authorization|x-api-key)[\"']?\s*[:=]\s*[\"']?(?:bearer\s+)?[^\s\"',}]+)")


def redact(text: str) -> str:
    """Mask API keys / authorization headers in a transcript line.

    Example:
        >>> redact('{"api_key": "sk-abcdefghijkl", "x": 1}')
        '{"[REDACTED]", "x": 1}'
    """
    return _SECRET.sub("[REDACTED]", text)


def _atomic_write(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return path


class RunWriter:
    """Writes one run directory (see module docstring).

    Example:
        >>> import tempfile; RunWriter(tempfile.mkdtemp()).dir.is_dir()
        True
    """

    def __init__(self, run_dir: str | Path) -> None:
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.files: list[str] = []

    def write_json(self, name: str, obj: Any) -> Path:
        """Atomic JSON write (pydantic models via ``model_dump(mode='json')``).

        Example:
            >>> import tempfile; RunWriter(tempfile.mkdtemp()).write_json("x.json", {"a": 1}).name
            'x.json'
        """
        data = obj.model_dump(mode="json") if isinstance(obj, BaseModel) else obj
        self.files.append(name)
        return _atomic_write(self.dir / name, json.dumps(data, indent=1, default=_default).encode())

    def append_jsonl(self, name: str, record: Mapping[str, Any], *, redact_secrets: bool = False) -> Path:
        """Append one JSON line (redacted when asked).

        Example:
            >>> import tempfile; p = RunWriter(tempfile.mkdtemp()).append_jsonl("l.jsonl", {"a": 1}); p.read_text()
            '{"a": 1}\\n'
        """
        line = json.dumps(record, default=_default)
        if redact_secrets:
            line = redact(line)
        p = self.dir / name
        with open(p, "a") as f:
            f.write(line + "\n")
        if name not in self.files:
            self.files.append(name)
        return p

    def write_motion(self, name: str, motion: CanonicalMotion) -> Path:
        """CanonicalMotion ``.npz``.

        Example:
            >>> import tempfile; from agentic_humanoids.schemas import CanonicalMotion
            >>> RunWriter(tempfile.mkdtemp()).write_motion("motion_reach.npz", CanonicalMotion.standing(3)).suffix
            '.npz'
        """
        self.files.append(name)
        return Path(save_npz(motion, self.dir / name))

    def register(self, name: str) -> None:
        """Record a file another component wrote into the run dir (listed in the manifest).

        Example:
            >>> import tempfile; w = RunWriter(tempfile.mkdtemp()); w.register("telemetry.npz"); w.files
            ['telemetry.npz']
        """
        if name not in self.files:
            self.files.append(name)

    def write_arrays(self, name: str, arrays: Mapping[str, np.ndarray]) -> Path:
        """Compressed npz (no pickles).

        Example:
            >>> import tempfile; RunWriter(tempfile.mkdtemp()).write_arrays("t.npz", {"a": np.zeros(3)}).name
            't.npz'
        """
        p = self.dir / name
        np.savez_compressed(p, **{k: np.asarray(v) for k, v in arrays.items()})
        self.files.append(name)
        return p

    def close(self, *, seeds: Mapping[str, Any] | None = None, config: Any = None, extra: Mapping[str, Any] | None = None) -> Path:
        """Write ``manifest.json`` last (git sha, submodule shas, config hash, seeds, file list).

        Example:
            >>> import tempfile; RunWriter(tempfile.mkdtemp()).close().name
            'manifest.json'
        """
        from agentic_humanoids.common.config import config_hash
        from agentic_humanoids.common.runs import git_info, submodule_shas

        man: dict[str, Any] = dict(git_info())
        man["submodule_shas"] = submodule_shas()
        man["config_hash"] = config_hash(config) if config is not None else None
        man["seeds"] = dict(seeds or {})
        man["run_id"] = self.dir.name
        man["files"] = sorted(set(self.files))
        man |= dict(extra or {})
        return _atomic_write(self.dir / "manifest.json", json.dumps(man, indent=1, sort_keys=True, default=_default).encode())


def _default(o: Any) -> Any:
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if isinstance(o, BaseModel):
        return o.model_dump(mode="json")
    if isinstance(o, Path):
        return str(o)
    return str(o)


@dataclass
class RunBundle:
    """Typed view of a run directory (:func:`load_run`).

    Example:
        >>> RunBundle(Path("."), None, {}).manifest
        {}
    """

    dir: Path
    result: ExecutionResult | TaskResult | None
    manifest: dict[str, Any]
    plan: dict[str, Any] | None = None
    state_log: list[dict[str, Any]] = field(default_factory=list)

    def telemetry(self) -> dict[str, np.ndarray]:
        """Load ``telemetry.npz`` (empty dict if absent).

        Example:
            >>> RunBundle(Path("/nonexistent"), None, {}).telemetry()
            {}
        """
        p = self.dir / "telemetry.npz"
        if not p.exists():
            return {}
        with np.load(p, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}


def load_run(run_dir: str | Path) -> RunBundle:
    """Load and validate a run directory; raises ``AHError(INTERNAL)`` when ``manifest.json``/``result.json`` is
    missing or corrupt.

    Example:
        >>> import tempfile
        >>> try:
        ...     load_run(tempfile.mkdtemp())
        ... except AHError as e:
        ...     e.info.code.value
        'INTERNAL'
    """
    d = Path(run_dir)
    try:
        man = json.loads((d / "manifest.json").read_text())
        raw = json.loads((d / "result.json").read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise AHError(internal_error(f"run dir {d.name} incomplete or corrupt: {type(e).__name__}", stage="orchestrator")) from e
    try:
        res: ExecutionResult | TaskResult = TaskResult.model_validate(raw) if "instruction" in raw else ExecutionResult.model_validate(raw)
    except Exception as e:  # noqa: BLE001
        raise AHError(internal_error(f"result.json does not validate: {e}", stage="orchestrator")) from e
    plan = json.loads((d / "plan.json").read_text()) if (d / "plan.json").exists() else None
    log = [json.loads(x) for x in (d / "state_log.jsonl").read_text().splitlines() if x.strip()] if (d / "state_log.jsonl").exists() else []
    return RunBundle(d, res, man, plan, log)
