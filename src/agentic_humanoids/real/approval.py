"""Approval mode for the live real-robot UI: the run blocks before each execution step until the user answers.

The gate lives in the run process (``scripts/real/ui_run.py``), not in the browser: :meth:`ApprovalGate.ask` writes an
``approval_request`` event (what is about to run: tool, arguments, plan text, target, DreamControl prompt, sim-gate
result) and waits for the answer file the UI server writes when the user presses Approve / Reject
(``POST /api/approval/<id>`` -> ``<run>/approval/<id>.json``). The run process then writes ``approval_result``, so
``events.jsonl`` keeps one writer. The mode can be switched while a run waits: the server writes
``<run>/approval/mode.json`` (``{"on": false}`` lets every pending and later step through, recorded as
``by: approval off``).

A step whose ``details["moves_robot"]`` is true (``--execute stream`` on a real run, the Stand quick action, the Init
bring-up steps of ``real.robot_init``) ALWAYS waits
for an explicit Approve: approval mode off does not skip its card and switching the mode off does not answer it. Mode off
only skips steps that do not move the robot (push / none / dry runs).

A rejection is returned to the caller (``(False, note)``); the run turns it into a structured "user rejected" tool
result and lets Claude re-plan with the note (``ui_run.py``).

Example (the answer is written by a thread standing in for the page):
    >>> import tempfile, threading
    >>> from agentic_humanoids.common.events import EventEmitter, MemorySink
    >>> run = Path(tempfile.mkdtemp()); sink = MemorySink()
    >>> g = ApprovalGate(EventEmitter(sink, "r"), run, default_on=True, poll_s=0.01)
    >>> t = threading.Timer(0.05, lambda: write_answer(run, "a0", "rejected", "wrong box")); t.start()
    >>> g.ask("press_button_stand", {"object_id": "box_1"}, "press box_1")
    (False, 'wrong box')
    >>> [e.kind for e in sink.events], sink.events[2].decision
    (['approval_request', 'session_state', 'approval_result', 'session_state'], 'rejected')
    >>> set_mode(run, False); g.ask("capture", {}, "capture")          # mode off: runs through, no card
    (True, None)
    >>> t = threading.Timer(0.05, lambda: write_answer(run, "a1", "approved")); t.start()
    >>> g.ask("execute_on_robot", {}, "stream", {"moves_robot": True}), sink.events[-2].by   # moves the robot: waits anyway
    ((True, None), 'user')
    >>> t = threading.Timer(0.05, lambda: write_answer(run, "a2", "approved")); t.start()
    >>> g.ask("start_sonic_controller", {}, "start", always=True), sink.events[-4].details["moves_robot"]  # same rule
    ((True, None), True)
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

__all__ = ["ApprovalGate", "write_answer", "set_mode", "read_mode", "APPROVAL_ID_RE", "approval_dir"]

#: what an approval id may look like (the server refuses anything else before touching the file system)
APPROVAL_ID_RE = re.compile(r"^a[0-9]{1,6}$")


def approval_dir(run_dir: str | Path) -> Path:
    """``<run>/approval``.

    Example:
        >>> approval_dir("runs/real/x").as_posix()
        'runs/real/x/approval'
    """
    return Path(run_dir) / "approval"


def write_answer(run_dir: str | Path, approval_id: str, decision: str, note: str | None = None) -> Path:
    """Write the user's answer (``approved`` / ``rejected``) for ``approval_id``; raises ``ValueError`` on a bad id or
    decision.

    Example:
        >>> import tempfile
        >>> write_answer(tempfile.mkdtemp(), "a3", "approved").name
        'a3.json'
        >>> write_answer(".", "../x", "approved")
        Traceback (most recent call last):
        ...
        ValueError: bad approval id '../x'
    """
    if not APPROVAL_ID_RE.match(approval_id):
        raise ValueError(f"bad approval id {approval_id!r}")
    if decision not in ("approved", "rejected"):
        raise ValueError(f"decision must be approved or rejected, not {decision!r}")
    d = approval_dir(run_dir)
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{approval_id}.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps({"decision": decision, "note": (note or None) and str(note)[:500], "t": time.time()}))
    tmp.replace(p)
    return p


def set_mode(run_dir: str | Path, on: bool) -> None:
    """Switch approval mode of a running run (``<run>/approval/mode.json``).

    Example:
        >>> import tempfile
        >>> d = tempfile.mkdtemp(); set_mode(d, False); read_mode(d, True)
        False
    """
    d = approval_dir(run_dir)
    d.mkdir(parents=True, exist_ok=True)
    (d / "mode.json").write_text(json.dumps({"on": bool(on)}))


def read_mode(run_dir: str | Path, default: bool) -> bool:
    """The run's approval mode (``default`` until the page switches it).

    Example:
        >>> read_mode("/nonexistent", True)
        True
    """
    p = approval_dir(run_dir) / "mode.json"
    try:
        return bool(json.loads(p.read_text())["on"])
    except (OSError, ValueError, KeyError):
        return default


class ApprovalGate:
    """Blocks before execution steps while approval mode is on (see module docstring).

    Args:
        em: the run's event emitter. run_dir: the run folder. default_on: mode at the start (``--approval``).
        poll_s: how often the answer file is checked. timeout_s: None = wait forever; else a rejection after it.

    Example: see the module docstring.
    """

    def __init__(self, em: Any, run_dir: str | Path, default_on: bool = True, poll_s: float = 0.2,
                 timeout_s: float | None = None) -> None:  # fmt: skip
        self.em, self.run_dir, self.default_on, self.poll_s, self.timeout_s = em, Path(run_dir), default_on, poll_s, timeout_s
        self.n = 0
        self.rejections: list[dict[str, Any]] = []

    @property
    def on(self) -> bool:
        """Approval mode now.

        Example: see the module docstring.
        """
        return read_mode(self.run_dir, self.default_on)

    def ask(self, tool: str, args: dict[str, Any], summary: str, details: dict[str, Any] | None = None,
            always: bool = False) -> tuple[bool, str | None]:
        """``(approved, note)``; returns at once (approved) when approval mode is off, unless the step moves the robot
        (``details["moves_robot"]`` true; ``always=True`` is the same rule and sets it): then the card is always shown
        and only the user's answer (or the timeout, a rejection) ends the wait. Init / Stand / executed motions all
        go through this one rule.

        Example: see the module docstring.
        """
        if always:
            details = {**(details or {}), "moves_robot": True}
        must = bool((details or {}).get("moves_robot"))
        if not self.on and not must:
            return True, None
        aid = f"a{self.n}"
        self.n += 1
        clean = {k: v for k, v in (details or {}).items() if v is not None}
        if must and not self.on:
            clean["approval"] = "required: this step moves the robot (approval mode off does not skip it)"
        self.em.emit("approval_request", approval_id=aid, tool=tool, args=args, summary=summary[:500], details=clean)
        self.em.emit("session_state", state="paused", detail=f"waiting for approval {aid}: {summary}"[:300])
        t0 = time.monotonic()
        p = approval_dir(self.run_dir) / f"{aid}.json"
        decision, note, by = "approved", None, "user"
        while True:
            if p.exists():
                try:
                    a = json.loads(p.read_text())
                    decision, note = a["decision"], a.get("note")
                    break
                except (OSError, ValueError, KeyError):
                    pass
            if not must and not self.on:
                decision, by = "approved", "approval off"
                break
            if self.timeout_s is not None and time.monotonic() - t0 > self.timeout_s:
                decision, by, note = "rejected", "timeout", f"no answer within {self.timeout_s:g} s"
                break
            time.sleep(self.poll_s)
        wait = time.monotonic() - t0
        self.em.emit("approval_result", approval_id=aid, decision=decision, by=by, note=note, wait_s=round(wait, 2))
        self.em.emit("session_state", state="running", detail=f"{decision} {tool}")
        if decision == "rejected":
            self.rejections.append({"approval_id": aid, "tool": tool, "args": args, "note": note})
            return False, note
        return True, note
