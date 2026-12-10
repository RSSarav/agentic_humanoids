"""UI server, replay mode (ticket M8): serves the page, a recorded run's events over a WebSocket, its state and videos.

The server is its own process (plan section 4): it only reads a run folder (``events.jsonl``, optional
``state.jsonl`` and ``video/*.mp4``) and never imports the episode code. One port carries everything:

========================  ===============================================================================================
``GET /``                 the page (``ui/static/index.html``; vanilla JS, no build step)
``GET /static/<file>``    ``app.js``, ``style.css``
``GET /api/run``          run summary: ``run_id``, ``mode``, ``n_events``, ``problems``, ``videos``, ``video_fps``,
                          ``has_state`` and the page settings (``replay``, ``canvas`` of ``configs/ui.yaml``)
``GET /api/events``       the events as a JSON list (``?resume_from=N``), for scripts and debugging
``GET /api/state``        ``state.jsonl`` rows without the joint vector (``t_wall``, ``t_sim``, ``root_pos``,
                          ``objects``, ``attached``) for the 2D canvas; ``{"rows": []}`` when the run has none
``GET /video/<name>``     one ``<run>/video/<name>`` mp4 (only names listed by ``/api/run``)
``WS /ws``                the event stream (below)
========================  ===============================================================================================

**WebSocket protocol.** Connect to ``/ws?resume_from=N&speed=S`` (both optional; ``resume_from`` = the next seq
wanted, i.e. last received + 1; ``speed`` default ``replay.speed``). The server sends ``{"type": "hello", "mode":
"replay", "run_id", "n_events", "resume_from", "speed"}``, then ``{"type": "event", "event": {...}}`` for every event
with ``seq >= N`` in seq order, paced by :func:`~agentic_humanoids.ui.replay.replay_delays`, then ``{"type": "end",
"last_seq", "n_events"}``, and keeps the socket open. The browser may send ``{"cmd": "pause" | "play"}`` or
``{"cmd": "speed", "value": 2}`` at any time; each gets ``{"type": "ack", "cmd", "result"}`` (text that is not JSON
gets ``result`` ``"bad json"``, JSON that is not an object ``"not a command object"``, a binary frame ``"not a text
frame"``, all with ``cmd`` null; the
stream goes on). A negative, non-numeric or non-finite (``nan``, ``inf``) ``resume_from`` / ``speed``, or a ``speed``
between 0 and ``replay.min_speed``, closes the socket with code 1008; a speed command with such a value is acknowledged ``"bad speed"`` and changes nothing.

Example (needs ``fastapi`` + ``httpx``, present in ``.envs/sonic``)::

    >>> from fastapi.testclient import TestClient
    >>> from agentic_humanoids.common.runs import repo_root
    >>> c = TestClient(create_app(repo_root() / "tests/fixtures/ui/sort3_out_of_reach", load_ui_config(["replay.speed=0"])))
    >>> c.get("/api/run").json()["run_id"]
    'sort3_out_of_reach'
    >>> with c.websocket_connect("/ws?resume_from=40") as ws:
    ...     hello = ws.receive_json(); first = ws.receive_json()
    >>> hello["resume_from"], first["type"], first["event"]["seq"]
    (40, 'event', 40)
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from pathlib import Path
from typing import Any

from agentic_humanoids.ui.config import UIConfig, load_ui_config
from agentic_humanoids.ui.frames import list_videos, video_file, video_fps
from agentic_humanoids.ui.replay import ReplayControl, events_from, finite_nonneg, replay_delays, valid_speed
from agentic_humanoids.ui.tail import load_run_events

__all__ = ["STATIC_DIR", "ReplayRun", "load_state_rows", "create_app"]

#: the page's files (index.html, app.js, style.css)
STATIC_DIR = Path(__file__).resolve().parent / "static"

_STATE_KEYS = ("t_wall", "t_sim", "video_frame", "root_pos", "root_quat_wxyz", "objects", "attached")


def load_state_rows(run_dir: str | Path) -> list[dict[str, Any]]:
    """``<run>/state.jsonl`` rows without the 29 joint angles (the canvas needs the pelvis and objects only); a line cut
    off mid-write is skipped; ``[]`` when the run has no state file.

    Example:
        >>> import tempfile
        >>> d = Path(tempfile.mkdtemp())
        >>> _ = (d / "state.jsonl").write_text(json.dumps({"t_wall": 1.0, "t_sim": 0.1, "root_pos": [0, 0, 0.78],
        ...                                                "q": [0.0] * 29, "objects": {}, "attached": None}) + "\\n{")
        >>> load_state_rows(d)
        [{'t_wall': 1.0, 't_sim': 0.1, 'root_pos': [0, 0, 0.78], 'objects': {}, 'attached': None}]
    """
    from agentic_humanoids.common.events import load_events_config

    p = Path(run_dir) / load_events_config().state_file
    if not p.exists():
        return []
    rows = []
    for ln in p.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(ln)
        except json.JSONDecodeError:
            continue
        rows.append({k: r[k] for k in _STATE_KEYS if k in r})
    return rows


class ReplayRun:
    """A finished run folder loaded for replay: its events (validated, seq order), problems, videos and state flag.

    Example:
        >>> from agentic_humanoids.common.runs import repo_root
        >>> r = ReplayRun(repo_root() / "tests/fixtures/ui/sort3_out_of_reach")
        >>> r.run_id, r.events[0]["kind"], r.problems, r.videos
        ('sort3_out_of_reach', 'session_state', [], [])
    """

    def __init__(self, run_dir: str | Path, cfg: UIConfig | None = None) -> None:
        self.run_dir = Path(run_dir)
        self.cfg = cfg or load_ui_config()
        if not self.run_dir.is_dir():
            raise FileNotFoundError(f"run folder not found: {self.run_dir}")
        self.events, self.problems = load_run_events(self.run_dir)
        self.run_id = self.events[0]["run_id"] if self.events else self.run_dir.name
        self.videos = list_videos(self.run_dir, self.cfg.server.video_order)
        self.has_state = bool(load_state_rows(self.run_dir)[:1])

    def summary(self) -> dict[str, Any]:
        """What ``GET /api/run`` returns (no host paths: the folder appears by name only).

        Example:
            >>> from agentic_humanoids.common.runs import repo_root
            >>> s = ReplayRun(repo_root() / "tests/fixtures/ui/sort3_out_of_reach").summary()
            >>> s["mode"], s["n_events"] > 30, s["has_state"], sorted(s["config"])
            ('replay', True, False, ['canvas', 'replay'])
        """
        return {"run_id": self.run_id, "run_dir": self.run_dir.name, "mode": "replay", "n_events": len(self.events),
                "last_seq": self.events[-1]["seq"] if self.events else None, "problems": self.problems,
                "videos": [{"name": n, "url": f"/video/{n}"} for n in self.videos], "video_fps": video_fps(self.events),
                "has_state": self.has_state,
                "config": {"replay": self.cfg.replay.model_dump(), "canvas": self.cfg.canvas.model_dump()}}  # fmt: skip


def _nonneg(v: str | None, default: float) -> float | None:
    return default if v is None else finite_nonneg(v)


def create_app(run_dir: str | Path, cfg: UIConfig | None = None) -> Any:
    """FastAPI app replaying ``run_dir`` (see module docstring for the routes and the WebSocket protocol).

    Example: see the module docstring.
    """
    from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
    from fastapi.responses import FileResponse, JSONResponse
    from fastapi.staticfiles import StaticFiles

    cfg = cfg or load_ui_config()
    run = ReplayRun(run_dir, cfg)
    app = FastAPI(title="agentic_humanoids UI", docs_url=None, redoc_url=None)
    app.state.run = run
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html")

    @app.get("/api/run")
    def api_run() -> JSONResponse:
        return JSONResponse(run.summary())

    @app.get("/api/events")
    def api_events(resume_from: int = 0) -> JSONResponse:
        if resume_from < 0:
            raise HTTPException(400, "resume_from must be >= 0")
        return JSONResponse(events_from(run.events, resume_from))

    @app.get("/api/state")
    def api_state() -> JSONResponse:
        return JSONResponse({"rows": load_state_rows(run.run_dir)})

    @app.get("/video/{name}")
    def video(name: str) -> FileResponse:
        p = video_file(run.run_dir, name)
        if p is None:
            raise HTTPException(404, f"no video {name!r} in this run")
        return FileResponse(p, media_type="video/mp4")

    async def ws(websocket: WebSocket) -> None:
        q = websocket.query_params
        start = _nonneg(q.get("resume_from"), 0.0)
        speed = cfg.replay.speed if q.get("speed") is None else valid_speed(q.get("speed"), cfg.replay.min_speed)
        if start is None or speed is None or start != int(start):
            await websocket.close(code=1008)
            return
        await websocket.accept()
        evs = events_from(run.events, int(start))
        gaps = replay_delays(evs, 1.0, cfg.replay.min_gap_s, cfg.replay.max_gap_s)  # speed applied by ReplayControl
        ctl = ReplayControl(speed, cfg.server.poll_s, cfg.replay.min_speed)
        lock = asyncio.Lock()

        async def send(msg: dict[str, Any]) -> None:
            async with lock:
                await websocket.send_json(msg)

        async def commands() -> None:
            while True:
                frame = await websocket.receive()  # not receive_text(): it raises KeyError('text') on a binary frame
                if frame["type"] == "websocket.disconnect":
                    raise WebSocketDisconnect(frame.get("code", 1000))
                text = frame.get("text")
                if text is None:  # a binary frame: answer, keep reading
                    msg, result = {}, "not a text frame"
                    await send({"type": "ack", "cmd": None, "result": result})
                    continue
                try:
                    msg = json.loads(text)
                except json.JSONDecodeError:
                    msg, result = {}, "bad json"
                else:
                    if isinstance(msg, dict):
                        result = ctl.apply(msg)
                    else:  # valid JSON but not an object (a list, a number, a string): answer, keep reading
                        msg, result = {}, "not a command object"
                await send({"type": "ack", "cmd": msg.get("cmd"), "result": result})

        reader = asyncio.create_task(commands())
        try:
            await send({"type": "hello", "mode": "replay", "run_id": run.run_id, "n_events": len(run.events),
                        "resume_from": int(start), "speed": speed})  # fmt: skip
            for ev, gap in zip(evs, gaps):
                await ctl.wait(gap)
                if reader.done():  # the browser went away
                    return
                await send({"type": "event", "event": ev})
            await send({"type": "end", "last_seq": run.events[-1]["seq"] if run.events else None,
                        "n_events": len(run.events)})  # fmt: skip
            with contextlib.suppress(WebSocketDisconnect, RuntimeError):
                await reader  # keep the socket open (commands still answered) until the browser closes it
        except (WebSocketDisconnect, RuntimeError):
            return
        finally:
            reader.cancel()

    ws.__annotations__["websocket"] = WebSocket  # this module uses string annotations; FastAPI needs the class
    app.add_api_websocket_route("/ws", ws)
    return app
