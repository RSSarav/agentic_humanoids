"""Per-run logging of the real-robot bring-up: why a step failed, down to the exact remote command and its output.

Two files in the run folder (``runs/real/<run>/``), both served by the UI (``GET /api/run/<run>/log/<file>``):

* ``bringup.log``: human-readable, every record at DEBUG and above, one line each:
  ``<ISO-8601 time with offset> <LEVEL> [run=<run> step=<step> cmd=<cmd id>] <logger>: <message>``;
* ``commands.jsonl``: one JSON object per remote / local command: ``id``, ``step``, ``target``, ``remote`` (the shell
  command run on the far side), ``argv`` (the local argv), ``start`` / ``end`` (ISO-8601), ``duration_s``, ``rc``
  (None when it was killed), ``timed_out``, ``cancelled``, ``stdout``, ``stderr`` (complete; a field over
  ``real.bringup.max_field_bytes`` keeps its head and tail around an explicit ``[... truncated N bytes ...]`` marker).

The run, step and command ids travel in :mod:`contextvars` (``RUN_ID``, ``STEP``, ``CMD_ID``): an asyncio task copies
the context it was created in, so concurrent checks each log under their own step without passing ids around.
:func:`step_scope` sets the step for a block.

Example:
    >>> import json, tempfile, logging
    >>> d = __import__("pathlib").Path(tempfile.mkdtemp())
    >>> with RunLogs(d, "ui_x") as logs:
    ...     with step_scope("controller"):
    ...         logging.getLogger(LOGGER_NAME).info("starting %s", "run_real.sh")
    ...         logs.commands.write({"id": next_cmd_id(), "step": STEP.get(), "stdout": "x" * 5, "rc": 0})
    >>> line = (d / "bringup.log").read_text().splitlines()[-1]
    >>> "INFO" in line and "[run=ui_x step=controller cmd=-]" in line and line.endswith("ah.bringup: starting run_real.sh")
    True
    >>> json.loads((d / "commands.jsonl").read_text())["step"]
    'controller'
    >>> cap_text("abcdefghij", 6)
    'abc\\n[... truncated 4 bytes ...]\\nhij'
"""

from __future__ import annotations

import contextlib
import contextvars
import itertools
import json
import logging
import threading
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from types import TracebackType
from typing import Any

__all__ = ["LOGGER_NAME", "RUN_ID", "STEP", "CMD_ID", "step_scope", "next_cmd_id", "cap_text", "iso", "CommandLog",
           "RunLogs", "log_url"]  # fmt: skip

#: every bring-up logger is a child of this one (``ah.bringup.link``, ``ah.bringup.init`` ...)
LOGGER_NAME = "ah.bringup"
RUN_ID: contextvars.ContextVar[str] = contextvars.ContextVar("ah_bringup_run", default="-")
STEP: contextvars.ContextVar[str] = contextvars.ContextVar("ah_bringup_step", default="-")
CMD_ID: contextvars.ContextVar[str] = contextvars.ContextVar("ah_bringup_cmd", default="-")

_counter = itertools.count(1)
_counter_lock = threading.Lock()


def next_cmd_id() -> str:
    """A new process-wide command id (``c0001``, ``c0002``, ...).

    Example:
        >>> a, b = next_cmd_id(), next_cmd_id(); a[0], int(b[1:]) - int(a[1:])
        ('c', 1)
    """
    with _counter_lock:
        return f"c{next(_counter):04d}"


@contextlib.contextmanager
def step_scope(step: str) -> Iterator[None]:
    """Records logged inside carry ``step`` (restored afterwards; task-local under asyncio).

    Example:
        >>> with step_scope("stand"):
        ...     STEP.get()
        'stand'
        >>> STEP.get()
        '-'
    """
    tok = STEP.set(step)
    try:
        yield
    finally:
        STEP.reset(tok)


def iso(t: float) -> str:
    """Epoch seconds as local ISO-8601 with milliseconds and UTC offset.

    Example:
        >>> s = iso(0.0); s[4], s[10], s[19], s[23] in "+-"
        ('-', 'T', '.', True)
    """
    return datetime.fromtimestamp(t).astimezone().isoformat(timespec="milliseconds")


def cap_text(s: str, limit_bytes: int) -> str:
    """``s`` if its UTF-8 size is at most ``limit_bytes``, else its head and tail around an explicit marker.

    Example: see the module docstring.
    """
    b = s.encode("utf-8", "replace")
    if len(b) <= limit_bytes:
        return s
    head, tail = limit_bytes // 2, limit_bytes - limit_bytes // 2
    cut = len(b) - head - tail
    return (b[:head].decode("utf-8", "ignore") + f"\n[... truncated {cut} bytes ...]\n" + b[len(b) - tail:].decode("utf-8", "ignore"))


class _ContextFilter(logging.Filter):
    """Stamps ``run_id`` / ``step`` / ``cmd_id`` from the contextvars (a record's own ``extra`` wins)."""

    def filter(self, record: logging.LogRecord) -> bool:
        for attr, var in (("run_id", RUN_ID), ("step", STEP), ("cmd_id", CMD_ID)):
            if not hasattr(record, attr):
                setattr(record, attr, var.get())
        return True


class _IsoFormatter(logging.Formatter):
    def formatTime(self, record: logging.LogRecord, datefmt: str | None = None) -> str:  # noqa: N802 - logging API
        return iso(record.created)


FORMAT = "%(asctime)s %(levelname)-5s [run=%(run_id)s step=%(step)s cmd=%(cmd_id)s] %(name)s: %(message)s"


class CommandLog:
    """Append-only ``commands.jsonl`` (thread-safe; one line per command, flushed at once).

    Example:
        >>> import tempfile
        >>> p = __import__("pathlib").Path(tempfile.mkdtemp()) / "commands.jsonl"
        >>> CommandLog(p).write({"id": "c1", "rc": 0}); p.read_text()
        '{"id": "c1", "rc": 0}\\n'
        >>> CommandLog(p, extra={"by": "ui_server"}).write({"id": "c1"}); p.read_text().splitlines()[-1]
        '{"id": "c1", "by": "ui_server"}'
    """

    def __init__(self, path: str | Path, extra: dict[str, Any] | None = None) -> None:
        self.path = Path(path)
        self.extra = dict(extra or {})  # added to every record (e.g. {"by": "ui_server"}: written by another process)
        self._lock = threading.Lock()

    def write(self, record: dict[str, Any]) -> None:
        """Append one record.

        Example: see the class docstring.
        """
        line = json.dumps(record | self.extra, default=str) + "\n"
        with self._lock, self.path.open("a", encoding="utf-8") as fh:
            fh.write(line)


class RunLogs:
    """Opens ``bringup.log`` (a DEBUG file handler on the ``ah.bringup`` logger) and ``commands.jsonl`` for one run and
    sets ``RUN_ID``; :meth:`close` (or leaving the ``with`` block) removes the handler. ``echo_level``: records at or
    above it also go to stderr (the run's ``job.log``).

    Example: see the module docstring.
    """

    def __init__(self, run_dir: str | Path, run_id: str, echo_level: int = logging.WARNING) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.bringup_log = self.run_dir / "bringup.log"
        self.commands = CommandLog(self.run_dir / "commands.jsonl")
        self.logger = logging.getLogger(LOGGER_NAME)
        self.logger.setLevel(logging.DEBUG)
        self.logger.propagate = False
        fmt = _IsoFormatter(FORMAT)
        self._handlers: list[logging.Handler] = []
        fh = logging.FileHandler(self.bringup_log, encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        sh = logging.StreamHandler()
        sh.setLevel(echo_level)
        for h in (fh, sh):
            h.setFormatter(fmt)
            h.addFilter(_ContextFilter())
            self.logger.addHandler(h)
            self._handlers.append(h)
        self._run_tok = RUN_ID.set(run_id)

    def close(self) -> None:
        """Flush and detach the handlers (idempotent).

        Example: see the module docstring.
        """
        for h in self._handlers:
            self.logger.removeHandler(h)
            h.close()
        self._handlers = []
        if self._run_tok is not None:
            with contextlib.suppress(ValueError):  # closed from another context: leave the var as it is
                RUN_ID.reset(self._run_tok)
            self._run_tok = None

    def __enter__(self) -> RunLogs:
        return self

    def __exit__(self, et: type[BaseException] | None, e: BaseException | None, tb: TracebackType | None) -> None:
        self.close()


def log_url(run_name: str, file: str) -> str:
    """The UI route that serves one log file of a run (``ui.server`` ``GET /api/run/<run>/log/<file>``).

    Example:
        >>> log_url("ui_20261210_120000", "bringup.log")
        '/api/run/ui_20261210_120000/log/bringup.log'
    """
    return f"/api/run/{run_name}/log/{file}"
