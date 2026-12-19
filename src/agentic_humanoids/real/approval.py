"""Approval mode for the live real-robot UI: the run blocks before each execution step until the user answers.

The gate lives in the run process (``scripts/real/ui_run.py``), not in the browser: :meth:`ApprovalGate.ask_async`
(or its synchronous wrapper :meth:`ApprovalGate.ask`) writes an ``approval_request`` event (what is about to run: tool,
arguments, plan text, target, DreamControl prompt, sim-gate result) and waits for the user's Approve / Reject. The UI
server records the answer (``POST /api/approval/<id>`` -> ``<run>/approval/<id>.json``) and wakes the waiting run at
once: the run long-polls ``GET /api/approval/<id>/wait`` (``AH_UI_URL``), which the server holds open on an in-memory
:class:`asyncio.Event` until the answer arrives or the poll times out. Without a reachable server (no ``AH_UI_URL``,
connection refused, an older server) the run falls back to watching the answer file. The run process then writes
``approval_result``, so ``events.jsonl`` keeps one writer. The mode can be switched while a run waits: the server writes
``<run>/approval/mode.json`` (``{"on": false}`` lets every pending and later step through, recorded as
``by: approval off``).

One approval rule: a step whose ``details["moves_robot"]`` is true (``--execute stream`` on a real run, the Stand quick
action, the Init bring-up steps of ``real.robot_init``, every task-loop motion) ALWAYS waits for an explicit Approve:
approval mode off does not skip its card and switching the mode off does not answer it (``always=True`` is the same
rule and sets ``moves_robot``). Mode off only skips steps that do not move the robot (push / none / dry runs).

A rejection is returned to the caller (``(False, note)``); the run turns it into a structured "user rejected" tool
result and lets Claude re-plan with the note (``ui_run.py``). The gate fails closed: only the exact decision
``approved`` approves; any other value in an answer file or a server reply (``null``, ``"Rejected"``, ``"pending"``)
is a rejection, logged with the bad value.

Example (the answer is written by a thread standing in for the page):
    >>> import tempfile, threading
    >>> from agentic_humanoids.common.events import EventEmitter, MemorySink
    >>> run = Path(tempfile.mkdtemp()); sink = MemorySink()
    >>> g = ApprovalGate(EventEmitter(sink, "r"), run, default_on=True, poll_s=0.01, ui_url="")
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

import asyncio
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

__all__ = ["ApprovalGate", "write_answer", "set_mode", "read_mode", "APPROVAL_ID_RE", "approval_dir", "DECISIONS"]

log = logging.getLogger("ah.bringup.approval")

#: what an approval id may look like (the server refuses anything else before touching the file system)
APPROVAL_ID_RE = re.compile(r"^a[0-9]{1,6}$")
#: the only answers there are; anything else read back is treated as a rejection (fail closed)
DECISIONS = ("approved", "rejected")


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
    if decision not in DECISIONS:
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


_LOOPBACK = ("127.0.0.1", "localhost", "::1")


def sim_auto_approve(hosts: dict[str, str], env: dict[str, str] | None = None) -> str | None:
    """The note of a run that approves its own cards (``None``: a person must answer). **Sim robot only**: every
    condition must hold, so no real-robot profile can ever pass: ``AH_SIM_AUTO_APPROVE=1`` in the environment (set by
    ``scripts/real/sim/sim_ui.sh``), ``AH_ROBOT_KIND=sim``, the robot login on this computer (``127.0.0.1`` /
    ``localhost``) with DDS on ``lo``, and every configured hand at a loopback ``tcp:`` address. The cards are still
    shown (request, then the result ``by: sim auto-approve``).

    Example:
        >>> sim = {"AH_ROBOT_KIND": "sim", "AH_ROBOT": "sim@127.0.0.1", "AH_ROBOT_IFACE": "lo",
        ...        "AH_HAND_LEFT": "tcp:127.0.0.1:46010", "AH_HAND_RIGHT": "tcp:127.0.0.1:46011"}
        >>> sim_auto_approve(sim, {"AH_SIM_AUTO_APPROVE": "1"})
        'sim robot (127.0.0.1, DDS on lo): auto-approved'
        >>> [sim_auto_approve({**sim, **bad}, {"AH_SIM_AUTO_APPROVE": "1"}) for bad in
        ...  ({"AH_ROBOT_KIND": ""}, {"AH_ROBOT": "unitree@192.168.123.164"}, {"AH_ROBOT_IFACE": "eth0"},
        ...   {"AH_HAND_RIGHT": "tcp:192.168.123.211"})]
        [None, None, None, None]
        >>> sim_auto_approve(sim, {}) is None
        True
    """
    env = os.environ if env is None else env
    host = (hosts.get("AH_ROBOT") or "").rsplit("@", 1)[-1]
    hands = [v for k, v in hosts.items() if k in ("AH_HAND_LEFT", "AH_HAND_RIGHT") and v]
    hand_hosts = [h.split(":", 2)[1] if h.startswith("tcp:") else h for h in hands]
    if (env.get("AH_SIM_AUTO_APPROVE") == "1" and hosts.get("AH_ROBOT_KIND") == "sim" and host in _LOOPBACK
            and hosts.get("AH_ROBOT_IFACE") == "lo" and all(h in _LOOPBACK for h in hand_hosts)):  # fmt: skip
        return f"sim robot ({host}, DDS on lo): auto-approved"
    return None


class ApprovalGate:
    """Blocks before execution steps while approval mode is on (see module docstring).

    Args:
        em: the run's event emitter. run_dir: the run folder. default_on: mode at the start (``--approval``).
        poll_s: file fallback: how often the answer file is checked. timeout_s: None = wait forever; else a rejection
        after it. ui_url: the UI server (default ``$AH_UI_URL``; ``""``: none, file protocol only). long_poll_s /
        connect_timeout_s: one long-poll request (``real.bringup.approval_long_poll_s`` / ``approval_connect_timeout_s``).
        auto_approve: :func:`sim_auto_approve`'s note: every MOTION card is approved by the run after ``auto_delay_s``
        (the card stays visible that long), ``by: sim auto-approve``. None (always, for a real robot): a person
        answers. A QUESTION card (``needs_answer=True``, or the ``ask_user`` tool) is never auto-approved: an
        approval is not an answer, so it waits for a person's typed answer like on a real robot.

    :meth:`ask_async` waits without polling: it long-polls ``GET <ui_url>/api/approval/<id>/wait`` (the server answers
    the moment ``POST /api/approval/<id>`` arrives, from an in-memory :class:`asyncio.Event`); without a server, or
    when it cannot be reached, it falls back to watching ``<run>/approval/<id>.json`` every ``poll_s``. :meth:`ask` is
    the same wait for synchronous callers (it runs :meth:`ask_async` in its own event loop).

    Example: see the module docstring.
    """

    def __init__(self, em: Any, run_dir: str | Path, default_on: bool = True, poll_s: float = 0.2,
                 timeout_s: float | None = None, ui_url: str | None = None, long_poll_s: float = 20.0,
                 connect_timeout_s: float = 2.0, auto_approve: str | None = None, auto_delay_s: float = 1.5) -> None:  # fmt: skip
        self.auto_approve, self.auto_delay_s = auto_approve, auto_delay_s
        self.em, self.run_dir, self.default_on, self.poll_s, self.timeout_s = em, Path(run_dir), default_on, poll_s, timeout_s
        self.ui_url = (os.environ.get("AH_UI_URL") if ui_url is None else ui_url) or None
        self.long_poll_s, self.connect_timeout_s = long_poll_s, connect_timeout_s
        self.n = 0
        self.rejections: list[dict[str, Any]] = []
        self.via: str | None = None  # how the last answer arrived: "server" (long poll) or "file"

    @property
    def on(self) -> bool:
        """Approval mode now.

        Example: see the module docstring.
        """
        return read_mode(self.run_dir, self.default_on)

    def ask(self, tool: str, args: dict[str, Any], summary: str, details: dict[str, Any] | None = None,
            always: bool = False, needs_answer: bool = False) -> tuple[bool, str | None]:
        """``(approved, note)``; returns at once (approved) when approval mode is off, unless the step moves the robot
        (``details["moves_robot"]`` true; ``always=True`` is the same rule and sets it): then the card is always shown
        and only the user's answer (or the timeout, a rejection) ends the wait. Init / Stand / executed motions all
        go through this one rule. Synchronous wrapper of :meth:`ask_async`; inside a
        running event loop, await :meth:`ask_async` instead (calling this there raises ``RuntimeError``).

        Example: see the module docstring.
        """
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.ask_async(tool, args, summary, details, always, needs_answer))
        raise RuntimeError("ApprovalGate.ask() called inside a running event loop: await ask_async() instead")

    async def ask_async(self, tool: str, args: dict[str, Any], summary: str, details: dict[str, Any] | None = None,
                        always: bool = False, needs_answer: bool = False) -> tuple[bool, str | None]:  # fmt: skip
        """See :meth:`ask`. Cancelling the awaiting task closes the card (``approval_result`` rejected, ``by: run
        stopped``) and re-raises. ``needs_answer`` (always true for the ``ask_user`` tool): a question card, whose
        answer is the typed note; sim auto-approve never answers it.

        Example:
            >>> import tempfile, threading
            >>> from agentic_humanoids.common.events import EventEmitter, MemorySink
            >>> run = Path(tempfile.mkdtemp()); g = ApprovalGate(EventEmitter(MemorySink(), "r"), run, poll_s=0.01, ui_url="")
            >>> t = threading.Timer(0.05, lambda: write_answer(run, "a0", "approved", "go")); t.start()
            >>> asyncio.run(g.ask_async("stand", {}, "stand", always=True)), g.via
            ((True, 'go'), 'file')

        A sim run (auto-approve) approves a motion card by itself but waits for a person on a question:
            >>> sim = ApprovalGate(EventEmitter(MemorySink(), "r"), run, poll_s=0.01, ui_url="", auto_approve="sim: auto-approved", auto_delay_s=0.0)
            >>> asyncio.run(sim.ask_async("walk", {}, "walk", always=True)), sim.via
            ((True, 'sim: auto-approved'), 'sim')
            >>> t = threading.Timer(0.05, lambda: write_answer(run, "a1", "approved", "the left one")); t.start()
            >>> asyncio.run(sim.ask_async("ask_user", {}, "Which box?", always=True)), sim.via
            ((True, 'the left one'), 'file')
        """
        needs_answer = needs_answer or tool == "ask_user"
        if always:
            details = {**(details or {}), "moves_robot": True}
        if needs_answer and self.auto_approve:
            details = {**(details or {}), "answer": "a person must type it: sim auto-approve never answers a question"}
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
        log.info("approval %s asked: %s (%s)", aid, summary[:200], tool)
        t0 = time.monotonic()
        try:
            decision, note, by = await self._answer(aid, must, t0, needs_answer)
        except asyncio.CancelledError:
            self.em.emit("approval_result", approval_id=aid, decision="rejected", by="run stopped", note="the run was stopped",
                         wait_s=round(time.monotonic() - t0, 2))  # fmt: skip
            raise
        wait = time.monotonic() - t0
        log.info("approval %s: %s by %s via %s after %.1f s%s", aid, decision, by, self.via, wait, f" ({note})" if note else "")
        self.em.emit("approval_result", approval_id=aid, decision=decision, by=by, note=note, wait_s=round(wait, 2))
        self.em.emit("session_state", state="running", detail=f"{decision} {tool}")
        if decision != "approved":  # fail closed: "rejected", or an unrecognised value (already turned into "rejected")
            self.rejections.append({"approval_id": aid, "tool": tool, "args": args, "note": note})
            return False, note
        return True, note

    @staticmethod
    def _checked(aid: str, decision: Any, note: Any, via: str) -> tuple[str, str | None]:
        """``(decision, note)`` with any decision but the exact strings of :data:`DECISIONS` turned into a rejection.

        Example:
            >>> ApprovalGate._checked("a0", None, None, "file")
            ('rejected', 'unrecognised decision None in the file answer: treated as rejected')
            >>> ApprovalGate._checked("a1", "approved", "ok", "server")
            ('approved', 'ok')
        """
        if isinstance(decision, str) and decision in DECISIONS:
            return decision, None if note is None else str(note)
        log.error("approval %s: unrecognised decision %r via %s: treated as rejected", aid, decision, via)
        return "rejected", f"unrecognised decision {decision!r} in the {via} answer: treated as rejected"

    def _read_file(self, aid: str) -> tuple[str, str | None] | None:
        p = approval_dir(self.run_dir) / f"{aid}.json"
        try:
            a = json.loads(p.read_text())
        except (OSError, ValueError):
            return None  # not there yet (or being replaced): keep waiting
        if not isinstance(a, dict):
            return self._checked(aid, a, None, "file")
        return self._checked(aid, a.get("decision"), a.get("note"), "file")

    async def _answer(self, aid: str, must: bool, t0: float, needs_answer: bool = False) -> tuple[str, str | None, str]:
        if self.auto_approve and not needs_answer:  # sim robot only (sim_auto_approve); a question is never auto-answered
            await asyncio.sleep(self.auto_delay_s)
            self.via = "sim"
            return "approved", self.auto_approve, "sim auto-approve"
        server = bool(self.ui_url)
        client = None
        try:
            while True:
                got = self._read_file(aid)
                if got is not None:
                    self.via = "file"
                    return got[0], got[1], "user"
                if not must and not self.on:
                    self.via = "mode"
                    return "approved", None, "approval off"
                left = None if self.timeout_s is None else self.timeout_s - (time.monotonic() - t0)
                if left is not None and left <= 0:
                    return "rejected", f"no answer within {self.timeout_s:g} s", "timeout"
                if server:
                    if client is None:
                        client = _http_client(self.connect_timeout_s, self.long_poll_s)
                    wait = self.long_poll_s if left is None else max(0.1, min(self.long_poll_s, left))
                    try:
                        r = await _long_poll(client, self.ui_url, aid, self.run_dir.name, wait)
                    except _Unreachable as e:
                        log.warning("approval %s: UI server %s not usable (%s): watching %s instead", aid, self.ui_url, e,
                                    approval_dir(self.run_dir) / f"{aid}.json")  # fmt: skip
                        server = False
                        continue
                    if r.get("state") == "answered":
                        self.via = "server"
                        decision, note = self._checked(aid, r.get("decision"), r.get("note"), "server")
                        return decision, note, "user"
                    continue  # pending: the long poll timed out (or the mode changed): look again
                await asyncio.sleep(self.poll_s if left is None else min(self.poll_s, left))
        finally:
            if client is not None:
                await client.aclose()


class _Unreachable(Exception):
    """The UI server cannot serve the long poll (connection refused, wrong run, no such route)."""


def _http_client(connect_s: float, long_poll_s: float) -> Any:
    try:
        import httpx
    except ImportError as e:  # pragma: no cover - httpx ships with the sonic env (FastAPI's TestClient needs it)
        raise _Unreachable("httpx not installed") from e
    return httpx.AsyncClient(timeout=httpx.Timeout(long_poll_s + 10.0, connect=connect_s), trust_env=False)


async def _long_poll(client: Any, url: str, aid: str, run: str, wait_s: float) -> dict[str, Any]:
    """One ``GET /api/approval/<id>/wait``: ``{"state": "answered", "decision", "note"}`` or ``{"state": "pending"}``."""
    import httpx

    try:
        r = await client.get(f"{url.rstrip('/')}/api/approval/{aid}/wait", params={"timeout": f"{wait_s:g}", "run": run},
                             headers={"X-AH-UI": "1"})  # fmt: skip
    except httpx.HTTPError as e:
        raise _Unreachable(f"{type(e).__name__}: {e}") from e
    if r.status_code != 200:
        raise _Unreachable(f"HTTP {r.status_code}: {r.text[:200]}")
    try:
        return dict(r.json())
    except ValueError as e:
        raise _Unreachable(f"bad answer: {r.text[:200]}") from e
