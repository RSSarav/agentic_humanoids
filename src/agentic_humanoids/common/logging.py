"""Structured JSON-lines logging with a ``request_id`` context (issue 125).

* :func:`get_logger` returns a stdlib logger under the ``ah`` namespace (no third-party deps).
* :func:`configure_logging` attaches (a) a JSONL file handler (all levels >= ``level``) and (b) a human-readable
  stderr handler limited to WARNING+ so terminals are never flooded.
* ``request_id`` / ``run_id`` / ``stage`` are carried in :mod:`contextvars` and stamped on every record
  (:func:`request_context`, :func:`set_run_id`).

JSONL line keys: ``ts`` (UTC ISO-8601), ``level``, ``logger``, ``msg``, ``run_id``, ``request_id``, ``stage`` and any
extra ``fields`` given through :func:`log_event`.

Example:
    >>> import tempfile, os, json
    >>> from agentic_humanoids.common.logging import configure_logging, get_logger, request_context, log_event
    >>> p = os.path.join(tempfile.mkdtemp(), "x.jsonl")
    >>> configure_logging(p)  # doctest: +ELLIPSIS
    <...>
    >>> with request_context("req123", stage="generation"):
    ...     log_event(get_logger("demo"), "info", "started", n=3)
    >>> rec = json.loads(open(p).read().splitlines()[-1])
    >>> rec["request_id"], rec["stage"], rec["fields"]["n"]
    ('req123', 'generation', 3)
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import logging
import os
import sys
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

__all__ = [
    "get_logger",
    "configure_logging",
    "request_context",
    "set_request_id",
    "set_run_id",
    "get_request_id",
    "log_event",
    "JsonFormatter",
    "ROOT_LOGGER_NAME",
]

ROOT_LOGGER_NAME = "ah"
_request_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "ah_request_id", default=None
)
_run_id: contextvars.ContextVar[str | None] = contextvars.ContextVar("ah_run_id", default=None)
_stage: contextvars.ContextVar[str | None] = contextvars.ContextVar("ah_stage", default=None)
_OWN = "_ah_handler"


def get_request_id() -> str | None:
    """Current request id (or None).

    Example:
        >>> with request_context("abc"):
        ...     get_request_id()
        'abc'
    """
    return _request_id.get()


def set_request_id(request_id: str | None) -> contextvars.Token:
    """Set the request id for the current context; returns a token for ``ContextVar.reset``."""
    return _request_id.set(request_id)


def set_run_id(run_id: str | None) -> contextvars.Token:
    """Set the run id stamped on subsequent records."""
    return _run_id.set(run_id)


@contextlib.contextmanager
def request_context(
    request_id: str, *, stage: str | None = None, run_id: str | None = None
) -> Iterator[None]:
    """Context manager stamping ``request_id`` (and optional ``stage`` / ``run_id``) on all log records.

    Example:
        >>> with request_context("r1", stage="sim"):
        ...     get_request_id()
        'r1'
        >>> get_request_id() is None
        True
    """
    toks = [_request_id.set(request_id), _stage.set(stage)]
    rt = _run_id.set(run_id) if run_id is not None else None
    try:
        yield
    finally:
        _request_id.reset(toks[0])
        _stage.reset(toks[1])
        if rt is not None:
            _run_id.reset(rt)


class _ContextFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = _request_id.get()
        record.run_id = _run_id.get()
        if not hasattr(record, "stage") or record.stage is None:
            record.stage = _stage.get()
        return True


class JsonFormatter(logging.Formatter):
    """Format records as one JSON object per line.

    Example:
        >>> import logging
        >>> r = logging.LogRecord("ah.x", logging.INFO, "f", 1, "hi", None, None)
        >>> sorted(json.loads(JsonFormatter().format(r)))[:3]
        ['level', 'logger', 'msg']
    """

    def format(self, record: logging.LogRecord) -> str:
        """Return the record as one JSON line (timestamp, level, logger, message, context ids, extra fields).

        Example:
            >>> import logging
            >>> r = logging.LogRecord("ah.x", logging.INFO, "f", 1, "hi", None, None)
            >>> json.loads(JsonFormatter().format(r))["msg"]
            'hi'
        """
        d: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(
                timespec="milliseconds"
            ),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
            "run_id": getattr(record, "run_id", None),
            "request_id": getattr(record, "request_id", None),
            "stage": getattr(record, "stage", None),
        }
        fields = getattr(record, "fields", None)
        if fields:
            d["fields"] = fields
        if record.exc_info:
            d["exc"] = self.formatException(record.exc_info)
        return json.dumps(d, default=str, ensure_ascii=False)


def get_logger(name: str = "") -> logging.Logger:
    """Logger in the ``ah`` namespace (``get_logger("tracking")`` -> ``ah.tracking``).

    Example:
        >>> get_logger("tracking").name
        'ah.tracking'
    """
    full = ROOT_LOGGER_NAME if not name else f"{ROOT_LOGGER_NAME}.{name}"
    return logging.getLogger(full)


def log_event(
    logger: logging.Logger, level: str, msg: str, *, stage: str | None = None, **fields: Any
) -> None:
    """Log ``msg`` with structured ``fields`` (appear under ``"fields"`` in the JSON line).

    Example:
        >>> log_event(get_logger("t"), "debug", "tick", step=1)
    """
    logger.log(logging.getLevelName(level.upper()), msg, extra={"fields": fields, "stage": stage})


def configure_logging(
    jsonl_path: str | os.PathLike | None = None,
    *,
    level: int | str = "INFO",
    stderr_level: int | str = "WARNING",
) -> logging.Logger:
    """(Re)configure the ``ah`` logger: JSONL file at ``level`` (if a path is given) and stderr at ``stderr_level``.

    Idempotent: handlers installed by an earlier call are replaced. Returns the ``ah`` root logger.

    Example:
        >>> import tempfile, os
        >>> lg = configure_logging(os.path.join(tempfile.mkdtemp(), "a.jsonl"))
        >>> lg.name
        'ah'
    """
    root = logging.getLogger(ROOT_LOGGER_NAME)
    for h in list(root.handlers):
        if getattr(h, _OWN, False):
            root.removeHandler(h)
            h.close()
    root.setLevel(logging.DEBUG)
    root.propagate = False
    flt = _ContextFilter()
    sh = logging.StreamHandler(sys.stderr)
    sh.setLevel(
        stderr_level
        if isinstance(stderr_level, int)
        else logging.getLevelName(stderr_level.upper())
    )
    sh.setFormatter(logging.Formatter("%(levelname)s %(name)s [%(request_id)s] %(message)s"))
    sh.addFilter(flt)
    setattr(sh, _OWN, True)
    root.addHandler(sh)
    if jsonl_path is not None:
        p = Path(jsonl_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(p, encoding="utf-8")
        fh.setLevel(level if isinstance(level, int) else logging.getLevelName(level.upper()))
        fh.setFormatter(JsonFormatter())
        fh.addFilter(flt)
        setattr(fh, _OWN, True)
        root.addHandler(fh)
    return root
