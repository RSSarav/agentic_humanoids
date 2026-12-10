"""Read a run's ``events.jsonl`` incrementally, as written by ``common.events.JsonlSink`` (ticket M8).

:class:`EventTail` remembers a byte offset and returns only the complete new lines on each :meth:`EventTail.poll`, so
the same reader serves replay (one poll reads the whole file) and live mode (M9: poll while the episode writes). A
line cut off mid-write stays buffered until its newline arrives. Every line is validated against the UI event schema
(:func:`agentic_humanoids.schemas.ui_events.parse_event`); an invalid line is skipped and recorded in
:attr:`EventTail.errors` instead of stopping the stream. Events are returned as the plain dicts of the file (what the
browser receives), not as models.

Example:
    >>> import tempfile, json
    >>> d = Path(tempfile.mkdtemp()); f = d / "events.jsonl"
    >>> ev = {"kind": "user_message", "run_id": "r", "seq": 0, "t_wall": 1.0, "text": "sort"}
    >>> _ = f.write_text(json.dumps(ev) + "\\n" + '{"kind": "agent_te')       # second line still being written
    >>> t = EventTail(d); [e["text"] for e in t.poll()], t.poll()
    (['sort'], [])
    >>> with f.open("a") as fh:
    ...     _ = fh.write('xt", "run_id": "r", "seq": 1, "t_wall": 2.0, "turn": 1, "text": "ok"}\\n')
    >>> [e["seq"] for e in t.poll()], t.errors
    ([1], [])
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

__all__ = ["EventTail", "load_run_events", "events_path"]


def events_path(run: str | Path) -> Path:
    """``events.jsonl`` of a run folder (file name from ``configs/ui.yaml`` ``events.events_file``), or ``run`` itself
    when it is a file.

    Example:
        >>> events_path("runs/ui/sort_001").as_posix()
        'runs/ui/sort_001/events.jsonl'
    """
    from agentic_humanoids.common.events import load_events_config

    p = Path(run)
    return p if p.suffix == ".jsonl" else p / load_events_config().events_file


class EventTail:
    """Incremental, validating reader of one ``events.jsonl`` (see module docstring).

    Args:
        run: the run folder (or the ``events.jsonl`` path).
        validate: check each line against the UI event schema (default True).
        max_errors: how many skipped-line messages :attr:`errors` keeps.

    Example:
        >>> EventTail("does/not/exist").poll()                  # no file yet: nothing, no error
        []
    """

    def __init__(self, run: str | Path, *, validate: bool = True, max_errors: int = 20) -> None:
        self.path = events_path(run)
        self.validate = validate
        self.max_errors = max_errors
        self.offset = 0
        self.errors: list[str] = []
        self._buf = b""
        self._line_no = 0
        #: times the file was rewritten under the reader (shorter than ``offset`` or a new inode: a rerun into the same
        #: folder); each restart reads the new file from its first byte
        self.restarts = 0
        self._ino: int | None = None

    def poll(self, final: bool = False) -> list[dict[str, Any]]:
        """New complete, valid event lines since the last call (in file order). ``final=True`` also parses a last line
        without a newline (a finished file); a live reader leaves it buffered.

        Example: see the module docstring.
        """
        if not self.path.exists():
            return []
        st = self.path.stat()
        if (self._ino is not None and st.st_ino != self._ino) or st.st_size < self.offset:
            self.offset, self._buf, self._line_no, self.restarts = 0, b"", 0, self.restarts + 1
        self._ino = st.st_ino
        with self.path.open("rb") as fh:
            fh.seek(self.offset)
            chunk = fh.read()
        self.offset += len(chunk)
        data = self._buf + chunk
        *lines, self._buf = data.split(b"\n")
        if final and self._buf.strip():
            lines.append(self._buf)
            self._buf = b""
        out: list[dict[str, Any]] = []
        for raw in lines:
            self._line_no += 1
            if not raw.strip():
                continue
            try:
                ev = json.loads(raw)
                if self.validate:
                    from agentic_humanoids.schemas.ui_events import parse_event

                    parse_event(ev)
            except Exception as e:  # noqa: BLE001 - one bad line must not stop the UI
                if len(self.errors) < self.max_errors:
                    self.errors.append(f"line {self._line_no}: {type(e).__name__}: {str(e)[:200]}")
                continue
            out.append(ev)
        return out


def load_run_events(run: str | Path) -> tuple[list[dict[str, Any]], list[str]]:
    """All valid events of a finished run sorted by ``seq``, plus problems found (skipped lines, seq gaps, duplicates).

    Example:
        >>> import tempfile, json
        >>> d = Path(tempfile.mkdtemp())
        >>> rows = [{"kind": "user_message", "run_id": "r", "seq": s, "t_wall": 0.0, "text": "x"} for s in (1, 0, 3)]
        >>> _ = (d / "events.jsonl").write_text("".join(json.dumps(r) + "\\n" for r in rows) + "not json\\n")
        >>> evs, problems = load_run_events(d)
        >>> [e["seq"] for e in evs], [p.split(":")[0] for p in problems]
        ([0, 1, 3], ['line 4', 'seq gap'])
    """
    tail = EventTail(run)
    evs = tail.poll(final=True)
    problems = list(tail.errors)
    by_seq: dict[int, dict[str, Any]] = {}
    for e in evs:
        if e["seq"] in by_seq:
            problems.append(f"duplicate seq: {e['seq']} (first kept)")
            continue
        by_seq[e["seq"]] = e
    seqs = sorted(by_seq)
    if seqs and seqs != list(range(seqs[0], seqs[0] + len(seqs))):
        problems.append(f"seq gap: {len(seqs)} events, seq {seqs[0]}..{seqs[-1]}")
    return [by_seq[s] for s in seqs], problems
