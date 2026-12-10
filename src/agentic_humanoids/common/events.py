"""Event sinks for the agent UI (ticket M7): the episode writes events, the UI process reads them. Nothing here
imports ``ui``.

* :class:`EventEmitter` is what code calls: ``em.emit("tool_call_start", call_id=..., skill=..., args=...)``. It stamps
  the envelope (``run_id``, a gap-free ``seq``, ``t_wall``, ``t_sim``, ``video_frame``, ``call_id`` of the open tool
  call), validates the event against :mod:`agentic_humanoids.schemas.ui_events` and hands it to its sink. An emit never
  raises: a bad event is counted in :attr:`EventEmitter.errors` and dropped (``strict=True`` raises instead, for tests).
* Sinks receive validated events: :class:`NullSink` (drops), :class:`MemorySink` (a list, tests),
  :class:`JsonlSink` (``<run_dir>/events.jsonl``, one line per event, flushed per line so a UI can tail it) and
  :class:`FanoutSink` (several sinks).
* :class:`StateSampler` writes robot / object state to ``<run_dir>/state.jsonl`` at ``events.state_hz`` (simulator
  time); the pick runtimes call it after every control step when one is set.
* :func:`emitter_of` finds the emitter of an API-2 runtime (``runtime.extra["events"]``); :func:`emit` is the no-op-safe
  call for code that may run without one. Without an emitter nothing is written.
* ``task_complete`` is terminal: hooks registered with :meth:`EventEmitter.on_task_complete` (e.g. stopping the run
  video, so its ``video`` stop event comes first) run just before it is written, and any event emitted after it is
  refused and counted in :attr:`EventEmitter.errors`. So ``task_complete`` is always the last line of a run.
* :func:`run_dir_for` is the run folder of a run id (``<repo>/<events.runs_subdir>/<run_id>``).

Numbers (state rate, rounding, file names) are in ``configs/ui.yaml`` ``events`` (:class:`EventsConfig`).

Example:
    >>> sink = MemorySink(); em = EventEmitter(sink, run_id="r1", clock=lambda: 100.0)
    >>> em.emit("user_message", text="sort the cubes").seq
    0
    >>> with em.call_scope("c1_0"):
    ...     ev = em.emit("skill_start", request_id="call0_place", skill="place", object_id="basket")
    >>> ev.call_id, ev.seq, [e.kind for e in sink.events]
    ('c1_0', 1, ['user_message', 'skill_start'])
    >>> em.emit("skill_start", skill="place") is None, len(em.errors)       # missing request_id: dropped, counted
    (True, 1)
    >>> _ = em.emit("task_complete", status="done", stop_reason="done"); em.emit("user_message", text="late") is None
    True
    >>> [e.kind for e in sink.events][-1], em.errors[-1]
    ('task_complete', 'user_message: refused, emitted after task_complete')
"""

from __future__ import annotations

import contextlib
import functools
import json
import math
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel

__all__ = ["EventsConfig", "load_events_config", "default_events_config", "EventSink", "NullSink", "MemorySink", "JsonlSink", "FanoutSink",
           "EventEmitter", "StateSampler", "emitter_of", "emit", "jsonable", "read_events", "check_invariants", "run_dir_for"]  # fmt: skip


class EventsConfig(BaseModel):
    """``events`` block of ``configs/ui.yaml``.

    Example:
        >>> c = load_events_config(); c.state_hz, c.events_file, c.state_file
        (10.0, 'events.jsonl', 'state.jsonl')
    """

    runs_subdir: str = "runs/ui"
    events_file: str = "events.jsonl"
    state_file: str = "state.jsonl"
    state_hz: float = 10.0
    state_decimals: int = 4
    max_text_chars: int = 4000
    max_prompt_chars: int = 6000
    max_errors_kept: int = 20
    stage_series_max: int = 120
    stage_candidates_max: int = 16
    stage_reasons_max: int = 3
    stage_numbers_max: int = 24


def load_events_config(overrides: list[str] | None = None) -> EventsConfig:
    """Validated ``events`` block of ``configs/ui.yaml`` (overrides like ``events.state_hz=5``).

    Example:
        >>> load_events_config(["events.state_hz=5"]).state_hz
        5.0
    """
    from agentic_humanoids.common.config import load_config_dict

    return EventsConfig(**(load_config_dict("ui", overrides).get("events") or {}))


@functools.lru_cache(maxsize=1)
def default_events_config() -> EventsConfig:
    """The ``events`` block of ``configs/ui.yaml`` without overrides, read once per process (stage caps, emit limits).

    Example:
        >>> default_events_config().stage_candidates_max, default_events_config() is default_events_config()
        (16, True)
    """
    return load_events_config()


def run_dir_for(run_id: str, cfg: EventsConfig | None = None) -> Path:
    """Run folder of ``run_id``: ``<repo root>/<events.runs_subdir>/<run_id>`` (not created here).

    Example:
        >>> from agentic_humanoids.common.runs import repo_root
        >>> run_dir_for("sort_001").relative_to(repo_root()).as_posix()
        'runs/ui/sort_001'
    """
    from agentic_humanoids.common.runs import repo_root

    c = cfg or load_events_config()
    if not run_id or "/" in run_id or run_id in (".", ".."):
        raise ValueError(f"run_id must be a plain folder name, got {run_id!r}")
    return repo_root() / c.runs_subdir / run_id


def jsonable(x: Any, decimals: int | None = None) -> Any:
    """Plain JSON value of ``x`` (numpy arrays / scalars, tuples, Paths, enums, pydantic models; non-finite -> None).

    Example:
        >>> import numpy as np
        >>> jsonable({"a": np.array([1.23456, 2.0]), "b": (np.float32(1.5), float("nan")), "c": Path("x/y")}, decimals=2)
        {'a': [1.23, 2.0], 'b': [1.5, None], 'c': 'x/y'}
    """
    if x is None or isinstance(x, (bool, str)):
        return x
    if isinstance(x, int):
        return int(x)
    if isinstance(x, float):
        if not math.isfinite(x):
            return None
        return round(x, decimals) if decimals is not None else x
    if isinstance(x, dict):
        return {str(k): jsonable(v, decimals) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [jsonable(v, decimals) for v in x]
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, BaseModel):
        return jsonable(x.model_dump(mode="json"), decimals)
    if hasattr(x, "value") and type(x).__module__ != "numpy" and isinstance(getattr(x, "value"), (str, int)):
        return x.value  # enums
    if hasattr(x, "tolist"):  # numpy arrays and scalars
        return jsonable(x.tolist(), decimals)
    return str(x)


@runtime_checkable
class EventSink(Protocol):
    """Receives validated events (``schemas.ui_events`` models).

    Example:
        >>> isinstance(NullSink(), EventSink), isinstance(MemorySink(), EventSink)
        (True, True)
    """

    def write(self, ev: Any) -> None:
        """Store or forward one event. Example: ``MemorySink().write(ev)``."""
        ...

    def close(self) -> None:
        """Flush and release resources. Example: ``JsonlSink(run_dir).close()``."""
        ...


class NullSink:
    """Drops every event (no file is touched).

    Example:
        >>> NullSink().write(None) is None
        True
    """

    def write(self, ev: Any) -> None:
        """Drop ``ev``. Example: see the class docstring."""

    def close(self) -> None:
        """Nothing to close. Example: ``NullSink().close()``."""


class MemorySink:
    """Keeps events in :attr:`events` (tests, in-process consumers).

    Example:
        >>> s = MemorySink(); s.write("e"); s.events
        ['e']
    """

    def __init__(self) -> None:
        self.events: list[Any] = []

    def write(self, ev: Any) -> None:
        """Append ``ev``. Example: see the class docstring."""
        self.events.append(ev)

    def close(self) -> None:
        """Nothing to close. Example: ``NullSink().close()``."""


class JsonlSink:
    """``<run_dir>/events.jsonl`` (file name from ``events.events_file``): one JSON line per event, flushed per line.

    The file is created on the first event, so a sink that never receives one leaves no file.

    Example:
        >>> import tempfile
        >>> d = Path(tempfile.mkdtemp()); s = JsonlSink(d)
        >>> em = EventEmitter(s, run_id="r1", clock=lambda: 1.0); _ = em.emit("user_message", text="hi"); s.close()
        >>> [json.loads(x)["text"] for x in (d / "events.jsonl").read_text().splitlines()]
        ['hi']
    """

    def __init__(self, run_dir: str | Path, filename: str | None = None) -> None:
        self.path = Path(run_dir) / (filename or load_events_config().events_file)
        self._fh: Any = None
        self._lock = threading.Lock()

    def write(self, ev: Any) -> None:
        """Append one event line and flush. Example: see the class docstring."""
        line = ev.model_dump_json(by_alias=True) if isinstance(ev, BaseModel) else json.dumps(ev)
        with self._lock:
            if self._fh is None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self._fh = open(self.path, "a", encoding="utf-8")  # noqa: SIM115 (closed in close())
            self._fh.write(line + "\n")
            self._fh.flush()

    def close(self) -> None:
        """Close the file (a later event reopens it in append mode). Example: see the class docstring."""
        with self._lock:
            if self._fh is not None:
                self._fh.close()
                self._fh = None


class FanoutSink:
    """Forwards each event to several sinks; a failing sink does not stop the others (its error is kept).

    Example:
        >>> a, b = MemorySink(), MemorySink(); f = FanoutSink(a, b); f.write("e"); a.events, b.events
        (['e'], ['e'])
    """

    def __init__(self, *sinks: Any) -> None:
        self.sinks = list(sinks)
        self.errors: list[str] = []

    def write(self, ev: Any) -> None:
        """Write ``ev`` to every sink. Example: see the class docstring."""
        for s in self.sinks:
            try:
                s.write(ev)
            except Exception as e:  # noqa: BLE001 - one broken consumer must not stop the run
                if len(self.errors) < 20:
                    self.errors.append(f"{type(s).__name__}: {type(e).__name__}: {e}")

    def close(self) -> None:
        """Close every sink. Example: ``FanoutSink(MemorySink()).close()``."""
        for s in self.sinks:
            with contextlib.suppress(Exception):
                s.close()


class EventEmitter:
    """Stamps, validates and forwards UI events (see module docstring).

    Args:
        sink: an :class:`EventSink` (e.g. ``FanoutSink(JsonlSink(run_dir))``).
        run_id: the run id stamped on every event.
        clock: wall clock (default ``time.time``).
        sim_time: ``() -> float | None`` simulator time; bound later with :meth:`bind`.
        video_frame: ``() -> int | None`` frames captured so far by the current run video; bound with :meth:`bind`.
        strict: raise on an invalid event instead of counting it in :attr:`errors`.
        cfg: :class:`EventsConfig` (default ``configs/ui.yaml``).

    Example:
        >>> em = EventEmitter(MemorySink(), run_id="r", clock=lambda: 5.0, sim_time=lambda: 1.25, video_frame=lambda: 31)
        >>> e = em.emit("agent_text", turn=1, text="x" * 5000); e.t_sim, e.video_frame, len(e.text)
        (1.25, 31, 4000)
    """

    def __init__(self, sink: Any, run_id: str, *, clock: Callable[[], float] = time.time,
                 sim_time: Callable[[], float | None] | None = None, video_frame: Callable[[], int | None] | None = None,
                 strict: bool = False, cfg: EventsConfig | None = None) -> None:  # fmt: skip
        self.sink = sink
        self.run_id = str(run_id)
        self.clock = clock
        self.sim_time = sim_time
        self.video_frame = video_frame
        self.strict = strict
        self.cfg = cfg or load_events_config()
        self.errors: list[str] = []
        self.seq = 0
        self.finished = False  # True once task_complete was written: later events are refused
        self._call_stack: list[str] = []
        self._terminal_hooks: list[Callable[[], Any]] = []
        self._lock = threading.RLock()

    @classmethod
    def for_run(cls, run_dir: str | Path, run_id: str | None = None, **kw: Any) -> EventEmitter:
        """Emitter writing ``<run_dir>/events.jsonl`` (``run_id`` defaults to the folder name).

        Example:
            >>> import tempfile
            >>> d = Path(tempfile.mkdtemp()) / "run7"; EventEmitter.for_run(d).run_id
            'run7'
        """
        return cls(FanoutSink(JsonlSink(run_dir)), run_id or Path(run_dir).name, **kw)

    def bind(self, *, sim_time: Callable[[], float | None] | None = None,
             video_frame: Callable[[], int | None] | None = None) -> None:  # fmt: skip
        """Set the simulator-time and video-frame providers (a runtime binds them; see ``orchestrator.events``).

        Example:
            >>> em = EventEmitter(NullSink(), "r"); em.bind(sim_time=lambda: 2.0); em.emit("user_message", text="a").t_sim
            2.0
        """
        if sim_time is not None:
            self.sim_time = sim_time
        if video_frame is not None:
            self.video_frame = video_frame

    def on_task_complete(self, fn: Callable[[], Any]) -> None:
        """Run ``fn()`` once, just before ``task_complete`` is written (events it emits come before it). A hook
        that raises is counted in :attr:`errors` and does not stop the ``task_complete`` event.

        Example:
            >>> em = EventEmitter(MemorySink(), "r", clock=lambda: 0.0)
            >>> em.on_task_complete(lambda: em.emit("video", action="stop", frames=3))
            >>> _ = em.emit("task_complete", status="done", stop_reason="done"); [e.kind for e in em.sink.events]
            ['video', 'task_complete']
        """
        self._terminal_hooks.append(fn)

    @contextlib.contextmanager
    def call_scope(self, call_id: str) -> Iterator[None]:
        """Events emitted inside belong to tool call ``call_id`` (unless they give their own ``call_id``).

        Example: see the module docstring.
        """
        self._call_stack.append(call_id)
        try:
            yield
        finally:
            self._call_stack.pop()

    @property
    def current_call(self) -> str | None:
        """``call_id`` of the innermost open :meth:`call_scope` (None outside).

        Example:
            >>> EventEmitter(NullSink(), "r").current_call is None
            True
        """
        return self._call_stack[-1] if self._call_stack else None

    def _probe(self, fn: Callable[[], Any] | None) -> Any:
        if fn is None:
            return None
        try:
            return fn()
        except Exception:  # noqa: BLE001 - a stale provider (closed runtime) must not stop the stream
            return None

    def _cut(self, fields: dict[str, Any]) -> dict[str, Any]:
        n = self.cfg.max_text_chars
        for k in ("text", "thinking", "summary", "message"):
            v = fields.get(k)
            if isinstance(v, str) and len(v) > n:
                fields[k] = v[: n - 3] + "..."
        return fields

    def emit(self, kind: str, **fields: Any) -> Any:
        """Validate and write one event; returns the event model, or None when it was invalid (non-strict).

        Example: see the class docstring.
        """
        from agentic_humanoids.schemas.ui_events import ui_event_adapter

        with self._lock:
            if self.finished:
                msg = f"{kind}: refused, emitted after task_complete"
                if self.strict:
                    raise RuntimeError(msg)
                if len(self.errors) < self.cfg.max_errors_kept:
                    self.errors.append(msg)
                return None
            if kind == "task_complete":
                hooks, self._terminal_hooks = self._terminal_hooks, []
                for fn in hooks:
                    try:
                        fn()
                    except Exception as e:  # noqa: BLE001 - a failing hook must not lose the terminal event
                        if len(self.errors) < self.cfg.max_errors_kept:
                            self.errors.append(f"task_complete hook: {type(e).__name__}: {e}")
            ts = self._probe(self.sim_time)
            vf = self._probe(self.video_frame)
            env = {"kind": kind, "run_id": self.run_id, "seq": self.seq, "t_wall": float(self.clock()),
                   "t_sim": None if ts is None else round(float(ts), 4), "video_frame": None if vf is None else int(vf),
                   "call_id": self.current_call}  # fmt: skip
            body = self._cut(jsonable(fields))
            try:
                ev = ui_event_adapter().validate_python({**env, **body})
            except Exception as e:  # noqa: BLE001
                if self.strict:
                    raise
                if len(self.errors) < self.cfg.max_errors_kept:
                    self.errors.append(f"{kind}: {type(e).__name__}: {str(e)[:300]}")
                return None
            self.seq += 1
            if kind == "task_complete":
                self.finished = True
            try:
                self.sink.write(ev)
            except Exception as e:  # noqa: BLE001
                if self.strict:
                    raise
                if len(self.errors) < self.cfg.max_errors_kept:
                    self.errors.append(f"sink: {type(e).__name__}: {e}")
            return ev

    def close(self) -> None:
        """Close the sink.

        Example:
            >>> EventEmitter(NullSink(), "r").close()
        """
        self.sink.close()


def emitter_of(obj: Any) -> EventEmitter | None:
    """The emitter carried by an API-2 runtime (``obj.extra["events"]``, also through ``extra["pick"]``), or by an
    object's ``ui_events`` / ``events`` attribute (only an :class:`EventEmitter` counts); None when there is none.

    Example:
        >>> from types import SimpleNamespace
        >>> em = EventEmitter(NullSink(), "r")
        >>> emitter_of(SimpleNamespace(extra={"events": em})) is em, emitter_of(object()) is None
        (True, True)
        >>> emitter_of(SimpleNamespace(extra={"pick": SimpleNamespace(extra={"events": em})})) is em
        True
    """
    if obj is None:
        return None
    if isinstance(obj, EventEmitter):
        return obj
    ex = getattr(obj, "extra", None)
    if isinstance(ex, dict):
        e = ex.get("events")
        if isinstance(e, EventEmitter):
            return e
        inner = ex.get("pick")
        if inner is not None and inner is not obj:
            e = emitter_of(inner)
            if e is not None:
                return e
    for attr in ("ui_events", "events"):  # a sim's ui_events; an agent ToolEnv's events (pick sims keep a list there)
        e = getattr(obj, attr, None)
        if isinstance(e, EventEmitter):
            return e
    return None


def emit(em: EventEmitter | None, kind: str, **fields: Any) -> Any:
    """``em.emit(kind, **fields)``, or nothing when ``em`` is None.

    Example:
        >>> emit(None, "user_message", text="hi") is None
        True
    """
    return None if em is None else em.emit(kind, **fields)


class StateSampler:
    """Writes ``<run_dir>/state.jsonl`` at ``events.state_hz`` in simulator time (one row per sample).

    A row: ``{t_sim, t_wall, video_frame, root_pos[3], root_quat_wxyz[4], q[29], objects: {id: [x, y, z, qw, qx, qy,
    qz]}, attached}`` rounded to ``events.state_decimals``. Call :meth:`due` first (cheap) and :meth:`sample` only
    when it is True; the pick runtimes do this after every control step when ``runtime.state_sampler`` is set.

    Example:
        >>> import tempfile
        >>> d = Path(tempfile.mkdtemp()); s = StateSampler(d, hz=10.0, clock=lambda: 0.0)
        >>> for k in range(1, 26):                       # 25 control steps of 0.02 s = 0.5 s
        ...     if s.due(0.02 * k):
        ...         s.sample(0.02 * k, root_pos=[0, 0, 0.78], root_quat=[1, 0, 0, 0], q=[0.0] * 29, objects={}, attached=None)
        >>> s.close(); rows = [json.loads(x) for x in (d / "state.jsonl").read_text().splitlines()]
        >>> len(rows), [r["t_sim"] for r in rows]
        (5, [0.02, 0.12, 0.22, 0.32, 0.42])
    """

    def __init__(self, run_dir: str | Path, hz: float | None = None, *, cfg: EventsConfig | None = None,
                 clock: Callable[[], float] = time.time, video_frame: Callable[[], int | None] | None = None) -> None:  # fmt: skip
        self.cfg = cfg or load_events_config()
        self.hz = float(hz if hz is not None else self.cfg.state_hz)
        if self.hz <= 0:
            raise ValueError(f"state_hz must be > 0, got {self.hz}")
        self.period = 1.0 / self.hz
        self.path = Path(run_dir) / self.cfg.state_file
        self.clock = clock
        self.video_frame = video_frame
        self.n = 0
        self._next: float | None = None
        self._last: float | None = None
        self._fh: Any = None

    def due(self, t_sim: float) -> bool:
        """True when a sample is due at ``t_sim`` (the first call is always due). Simulator time going back (a sim
        reset: a new layout or episode in the same process) restarts the schedule, so the first step after the reset
        is due.

        Example:
            >>> s = StateSampler(".", hz=10.0); s.due(0.0)
            True
            >>> s._last, s._next = 5.0, 5.1                  # as after a sample at t = 5.0 s
            >>> s.due(0.02), s.due(5.05)                     # sim reset to 0.02 s: due again; the schedule restarted
            (True, True)
        """
        if self._last is not None and t_sim < self._last - 1e-9:
            self._next = self._last = None
        return self._next is None or t_sim >= self._next - 1e-9

    def sample(self, t_sim: float, *, root_pos: Any, root_quat: Any, q: Any, objects: dict[str, Any] | None = None,
               attached: str | None = None, **extra: Any) -> None:  # fmt: skip
        """Write one row (``objects``: ``{id: Pose | (pos, quat) | [7]}``) and schedule the next one.

        Example: see the class docstring.
        """
        d = self.cfg.state_decimals
        objs: dict[str, Any] = {}
        for k, v in (objects or {}).items():
            if hasattr(v, "pos") and hasattr(v, "quat"):
                v = [*list(v.pos), *list(v.quat)]
            elif isinstance(v, (tuple, list)) and len(v) == 2:
                v = [*list(v[0]), *list(v[1])]
            objs[str(k)] = v
        vf = None
        if self.video_frame is not None:
            with contextlib.suppress(Exception):
                vf = self.video_frame()
        row = {"t_sim": round(float(t_sim), 4), "t_wall": float(self.clock()), "video_frame": vf,
               "root_pos": root_pos, "root_quat_wxyz": root_quat, "q": q, "objects": objs, "attached": attached, **extra}  # fmt: skip
        if self._fh is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = open(self.path, "a", encoding="utf-8")  # noqa: SIM115 (closed in close())
        self._fh.write(json.dumps(jsonable(row, d)) + "\n")
        self._fh.flush()
        self.n += 1
        if self._last is not None and t_sim < self._last - 1e-9:  # sample() without due() after a reset
            self._next = None
        self._last = float(t_sim)
        base = t_sim if self._next is None else self._next
        self._next = base + self.period
        while self._next <= t_sim + 1e-9:  # a long gap (reset, pause): skip the missed samples
            self._next += self.period

    def close(self) -> None:
        """Close the file.

        Example:
            >>> StateSampler(".", hz=10.0).close()
        """
        if self._fh is not None:
            self._fh.close()
            self._fh = None


def read_events(path: str | Path) -> list[Any]:
    """Parse and validate ``events.jsonl`` (a run folder or the file); a line cut off mid-write at the end is skipped.

    Example:
        >>> import tempfile
        >>> d = Path(tempfile.mkdtemp()); em = EventEmitter.for_run(d)
        >>> _ = em.emit("user_message", text="hi"); em.close(); [e.kind for e in read_events(d)]
        ['user_message']
    """
    from agentic_humanoids.schemas.ui_events import parse_event

    p = Path(path)
    if p.is_dir():
        p = p / load_events_config().events_file
    lines = p.read_text(encoding="utf-8").splitlines()
    out = []
    for i, ln in enumerate(lines):
        if not ln.strip():
            continue
        try:
            out.append(parse_event(ln))
        except Exception:
            if i == len(lines) - 1:  # partial last line of a live file
                break
            raise
    return out


def check_invariants(events: list[Any]) -> list[str]:
    """Stream invariants (empty list = all hold): ``seq`` is 0..n-1 with one ``run_id``; every ``tool_call_start``
    has a ``tool_call_result`` with its ``call_id`` (and every ``skill_start`` a ``skill_result`` with its
    ``request_id``) after it; ``task_complete`` occurs once and is the last event (no exemptions: the emitter refuses
    events after it, see :meth:`EventEmitter.on_task_complete`).

    Example:
        >>> em = EventEmitter(MemorySink(), "r", clock=lambda: 0.0)
        >>> _ = em.emit("tool_call_start", call_id="c1", turn=1, skill="perceive", tool_kind="perception")
        >>> check_invariants(em.sink.events)
        ['tool_call_start c1 has no tool_call_result', 'no task_complete event']
    """
    bad: list[str] = []
    if [e.seq for e in events] != list(range(len(events))):
        bad.append("seq is not 0..n-1")
    if len({e.run_id for e in events}) > 1:
        bad.append("more than one run_id")
    for start, end, key in (("tool_call_start", "tool_call_result", "call_id"), ("skill_start", "skill_result", "request_id")):
        for i, e in enumerate(events):
            if e.kind == start and not any(x.kind == end and getattr(x, key) == getattr(e, key) for x in events[i + 1 :]):
                bad.append(f"{start} {getattr(e, key)} has no {end}")
    n_tc = sum(e.kind == "task_complete" for e in events)
    if n_tc == 0:
        bad.append("no task_complete event")
    elif n_tc > 1:
        bad.append(f"{n_tc} task_complete events")
    elif events[-1].kind != "task_complete":
        bad.append("task_complete is not the last event")
    return bad
