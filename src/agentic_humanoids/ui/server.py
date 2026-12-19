"""UI server: serves the page, a run's events over a WebSocket, its state and videos; replay (M8) and live (M9) modes.

The server is its own process (plan section 4): it only reads a run folder (``events.jsonl``, optional
``state.jsonl``, ``video/*.mp4`` and, while a run records, ``video/frames/``) and never imports the episode code.
**Replay** (``create_app(run)``) streams a finished run, paced by its recorded times. **Live**
(``create_app(run, live=True)``) watches a run that an episode is still writing: every new ``events.jsonl`` line goes
to the browser as soon as the server's poll (``live.poll_s``) sees it, new ``state.jsonl`` rows follow as ``state``
messages, and the cameras stream as MJPEG from the frames the run video writes. One port carries everything:

========================  ===============================================================================================
``GET /``                 the page (``ui/static/index.html``; vanilla JS, no build step)
``GET /static/<file>``    ``app.js``, ``style.css``
``GET /api/run``          run summary: ``run_id``, ``mode``, ``n_events``, ``problems``, ``videos``, ``video_fps``,
                          ``has_state`` and the page settings (``replay``, ``canvas`` of ``configs/ui.yaml``)
``GET /api/events``       the events as a JSON list (``?resume_from=N``), for scripts and debugging
``GET /api/state``        ``state.jsonl`` rows without the joint vector (``t_wall``, ``t_sim``, ``root_pos``,
                          ``objects``, ``attached``) for the 2D canvas; ``{"rows": []}`` when the run has none
``GET /video/<name>``     one ``<run>/video/<name>`` mp4 (only names listed by ``/api/run``)
``GET /api/frame/<cam>/<k>`` frame ``k`` of a run camera as JPEG (stage pictures: the live frame file, else an OpenCV
                          decode of the mp4); 404 when the server cannot produce it (the page then grabs it from the mp4)
``GET /api/file/<path>``  a picture inside the run folder (``skill_stage`` images; png / jpg / webp only)
``GET /api/sim3d``         3D view: ``sim3d`` config, robot (bodies, visual geoms, meshes, ``hand_model``: Inspire on the
                          real page, ``sim3d.hand_model``), scene prims, row count and size, ``standing`` (the standing G1 +
                          hand / pelvis anchors of the event scene: ``sim3d.standing_view``)
``GET /api/sim3d/mesh/<i>`` one robot mesh of the compiled model (``ui.sim3d.encode_mesh``; only the drawn meshes)
``GET /api/sim3d/frames?start=K&n=N`` 3D frames of state rows K.. (body poses by server FK, object poses, t_sim, frame)
``WS /ws``                the event stream (below)
``GET /live/mjpeg/<cam>`` live only: ``multipart/x-mixed-replace`` JPEG stream of camera ``<cam>`` (``world``,
                          ``closeup``, ``hand``); each part carries ``X-Frame`` (file name), ``X-Frame-Mtime`` and
                          ``X-Send-Time`` (server epoch s). Frames only move forward (:func:`~agentic_humanoids.ui.frames.is_newer_frame`).
                          Ends when the run has finished and no newer frame comes
``GET /live/frame/<cam>`` live only: the newest complete frame as one JPEG (204 when there is none yet)
``GET /api/time``         ``{"t": <server epoch s>}``: lets a client on another host estimate the clock offset
``POST /api/start``       harness only: ``{"instruction": "<typed task>", "layout": 0}`` starts a sort run (one GPU job,
                          :mod:`~agentic_humanoids.ui.launcher`); 200 ``{"ok", "job"}``, 400 bad input, 409 a run is
                          running, 503 no GPU accepted it (``tried``). The page then follows the new run live
``POST /api/stop``        harness only: kill the running job (its process group only); 200 ``{"ok", "job"}``, 409 none
``POST /api/action``      real: ``{"action": "raise_right_arm"}`` starts a quick-action run (``configs/real/quick_actions.yaml``)
``POST /api/approval_mode`` real: ``{"on": true|false}`` approval mode for the next runs and the running one
``POST /api/sim_gate_mode`` real: ``{"on": true|false}`` advisory MuJoCo sim check for the next runs (never blocks)
``POST /api/llm`` real: ``{"provider", "model"}`` the header's LLM selector (this server + next runs; 409 during a run)
``POST /api/llm/verify`` real: one tiny call through the selected LLM -> ``{ok, configured, answered_by, reply, error}``
``POST /api/approval/<id>`` real: ``{"decision": "approved"|"rejected", "note": "..."}`` answers a waiting run (and
                          wakes its long poll)
``GET /api/approval/<id>/wait?timeout=S&run=<run>`` real: long poll of the waiting run process: ``{"state":
                          "answered", "decision", "note"}`` the moment the answer arrives, else ``{"state": "pending"}``
``GET /api/run/<run>/log/<file>`` real: ``bringup.log``, ``commands.jsonl``, ``controller.log``, ``steps.log`` or
                          ``job.log`` of a run folder as text/plain (strict name check; the failure cards' Logs links)
``GET /api/run/<run>/plan`` the Plan panel of a typed-task run folder: :func:`~agentic_humanoids.ui.plan_view.reduce`
                          of its plan events and ``gate_verdicts.jsonl`` as JSON (steps, attempts, stages); the current
                          run from memory, another run folder (strict name check, inside the runs folder) from its files
                          (bounded by ``plan``); ``?until_seq=N``: as it stood at event N (replay); 400 bad name,
                          404 no such run folder. Any mode
``POST /api/bringup``     real: the Init button (checks, release built-in locomotion, SONIC controller, stand, hands open)
``POST /api/home``        real: the Home button: ONE approval card, then stand straight (``sonic_planner.py release &&
                          idle``) and open both Inspire hands (``real.robot_home``); 409 while a run is active
``POST /api/soft_stop``   real: Ctrl-C into the controller's tmux session (async ssh, bounded; works during a run)
``GET /real/camera.mjpg`` with a head camera (``--real``): the robot head camera as MJPEG at ``real.camera_fps``,
                          continuously, independent of the run (``real.head_camera``)
``GET /real/camera.jpg``  with a head camera: the newest frame as one JPEG (204 when the robot sends none)
``GET /real/scene.mjpg`` / ``/real/scene.jpg`` with a scene camera (``ui.scene_camera``: the sim hosts profile only): the
                          sim's third-person view (robot + box) at ``real.scene_camera_fps``, same behaviour as the head camera
``POST /api/mode``        real: ``{"dry_run": true|false}`` the header switch (no run may be active); to the robot it
                          starts the read-only init checklist (``real.init_on_switch``; ``real.init_check``)
``POST /api/init``        real: run the init checklist again ("Re-init")
``GET /api/perception/status``  with ``perception`` (``real.ask.PerceptionService``): models, device, load state
``GET /api/perception/frame``   newest head-camera frame as ``.npz`` (rgb, depth_m, K, meta) + its frame id (X-AH-UI)
``POST /api/perception/call``   ``{"frame_id", "tool", "arguments", "overrides"?}``: one perception primitive (detect, segment,
                          deproject, colour_of, locate) on that frame; masks as base64 PNG (X-AH-UI)
========================  ===============================================================================================

**Real robot** (``create_app(harness=Harness(cfg, RealLauncher(...)), head_camera=...)``, ``python -m
agentic_humanoids.ui --real [--dry-run]``): the harness page, each Start runs ``scripts/real/ui_run.py`` on this
machine; ``/api/run`` also carries ``head_camera`` (source, rate, last error) and the ``harness.real`` block.

**Harness** (``create_app(harness=Harness(...))``, ``python -m agentic_humanoids.ui --harness``): live mode for the run
the page started; before the first start ``/api/run`` has ``mode: idle``, and every ``/api/run`` carries a ``harness``
block (job, busy, layouts, example text). A WebSocket opened before a run exists waits for one.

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

**Live WebSocket.** Same URL and messages, with ``"mode": "live"`` in ``hello`` (``n_events`` = events seen so far,
``cameras`` = live camera folders). Events go out as they appear, in file order (= seq order: one emitter per run),
each message also carrying ``t_send`` (server epoch s, for latency measurements). ``state_from=K`` (default 0) asks
for the ``state.jsonl`` rows from row K on; they arrive as ``{"type": "state", "rows": [...], "next": K'}`` without
the joint vector. After ``task_complete`` the server sends ``end`` (with ``"finished": true``; state rows the episode
writes after it are not streamed, a replay reads them from the file); a run whose
``events.jsonl`` does not appear within ``live.wait_for_run_s`` gets ``end`` with ``"finished": false``. ``pause``
holds the stream (nothing is lost) and ``play`` releases it; ``speed`` is acknowledged ``"live: no speed"``.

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

Live (the run folder may still be empty; here a finished fixture is watched)::

    >>> live = TestClient(create_app(repo_root() / "tests/fixtures/ui/sort3_out_of_reach", live=True))
    >>> with live.websocket_connect("/ws?resume_from=61") as ws:
    ...     msgs = [ws.receive_json() for _ in range(4)]
    >>> [m["type"] for m in msgs], msgs[0]["mode"], msgs[3]["finished"]
    (['hello', 'event', 'event', 'end'], 'live', True)
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import re
import threading
import time
from pathlib import Path
from typing import Any

from agentic_humanoids.ui.approval_board import ApprovalBoard
from agentic_humanoids.ui.config import UIConfig, load_ui_config
from agentic_humanoids.ui.plan_view import PLAN_EVENT_KINDS, PLAN_KEEP_ALL, PLAN_VIEW_VERSION, read_jsonl_rows
from agentic_humanoids.ui.plan_view import reduce as reduce_plan
from agentic_humanoids.ui.frames import (MJPEG_BOUNDARY, LiveFrames, is_newer_frame, list_videos, live_cameras,
                                         mjpeg_part, valid_camera_name, video_file, video_fps, frame_jpeg, run_file, IMAGE_TYPES)  # fmt: skip
from agentic_humanoids.ui.replay import ReplayControl, events_from, finite_nonneg, replay_delays, valid_speed
from agentic_humanoids.ui.tail import EventTail, events_path, load_run_events

__all__ = ["STATIC_DIR", "ReplayRun", "LiveRun", "load_state_rows", "state_row", "idle_summary", "create_app", "serve",
           "request_shutdown", "run_log_path", "run_folder_path", "RUN_LOG_FILES", "PlanCache"]  # fmt: skip

#: the page's files (index.html, app.js, style.css)
STATIC_DIR = Path(__file__).resolve().parent / "static"

_STATE_KEYS = ("t_wall", "t_sim", "video_frame", "root_pos", "root_quat_wxyz", "objects", "attached")


def state_row(r: dict[str, Any]) -> dict[str, Any]:
    """One ``state.jsonl`` row without the joint vector (the keys the canvas reads).

    Example:
        >>> state_row({"t_wall": 1.0, "q": [0.0] * 29, "root_pos": [0, 0, 0.78], "window": True})
        {'t_wall': 1.0, 'root_pos': [0, 0, 0.78]}
    """
    return {k: r[k] for k in _STATE_KEYS if k in r}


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
        rows.append(state_row(r))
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
            ('replay', True, False, ['canvas', 'replay', 'skills'])
        """
        return {"run_id": self.run_id, "run_dir": self.run_dir.name, "mode": "replay", "n_events": len(self.events),
                "last_seq": self.events[-1]["seq"] if self.events else None, "problems": self.problems,
                "videos": [{"name": n, "url": f"/video/{n}"} for n in self.videos], "video_fps": video_fps(self.events),
                "has_state": self.has_state,
                "config": {"replay": self.cfg.replay.model_dump(), "canvas": self.cfg.canvas.model_dump(),
                           "skills": self.cfg.skills.model_dump()}}  # fmt: skip


class LiveRun:
    """A run folder an episode is still writing: events and state rows read incrementally (one reader per server,
    shared by every connection), live cameras and the mp4s once encoded.

    The folder may not exist yet when the server starts; it is read once it appears. :meth:`refresh` is cheap (it
    reads only the bytes appended since the last call) and thread-safe (routes run in FastAPI's thread pool).

    Example:
        >>> import tempfile
        >>> d = Path(tempfile.mkdtemp()) / "sort_live"; r = LiveRun(d)
        >>> r.refresh(); r.summary()["n_events"], r.finished
        (0, False)
        >>> d.mkdir(); ev = {"kind": "user_message", "run_id": "sort_live", "seq": 0, "t_wall": 1.0, "text": "sort"}
        >>> _ = (d / "events.jsonl").write_text(json.dumps(ev) + "\\n")
        >>> r.refresh(); [e["kind"] for e in r.events], r.summary()["mode"]
        (['user_message'], 'live')
    """

    def __init__(self, run_dir: str | Path, cfg: UIConfig | None = None) -> None:
        from agentic_humanoids.common.events import load_events_config

        self.run_dir = Path(run_dir)
        self.cfg = cfg or load_ui_config()
        self.events: list[dict[str, Any]] = []
        self.state_rows: list[dict[str, Any]] = []
        self.finished = False
        self.run_id = self.run_dir.name
        self._ev_tail = EventTail(self.run_dir)
        self._st_tail = EventTail(self.run_dir / load_events_config().state_file, validate=False)
        self._lock = threading.Lock()
        self.t_started = time.time()

    @property
    def problems(self) -> list[str]:
        """Event lines skipped so far (schema errors), as ``tail.EventTail.errors``.

        Example: ``LiveRun(d).problems`` -> ``[]``.
        """
        return list(self._ev_tail.errors)

    def refresh(self) -> None:
        """Read the event and state lines appended since the last call.

        Example: see the class docstring.
        """
        with self._lock:
            n_ev, n_st = self._ev_tail.restarts, self._st_tail.restarts
            evs, sts = self._ev_tail.poll(), self._st_tail.poll()
            if self._ev_tail.restarts != n_ev:   # the run was rerun into this folder: follow the new run from seq 0
                self.events, self.finished = [], False
            if self._st_tail.restarts != n_st:
                self.state_rows = []
            for ev in evs:
                if self.events and ev["seq"] <= self.events[-1]["seq"]:
                    self._ev_tail.errors.append(f"seq {ev['seq']} after {self.events[-1]['seq']}: skipped")
                    continue
                self.events.append(ev)
                if ev["kind"] == "task_complete":
                    self.finished = True
                self.run_id = ev.get("run_id") or self.run_id
            self.state_rows.extend(state_row(r) for r in sts if isinstance(r, dict))

    def has_events_file(self) -> bool:
        """True once the episode wrote its first event.

        Example: ``LiveRun("runs/ui/not_started").has_events_file()`` -> ``False``.
        """
        return events_path(self.run_dir).exists()

    def summary(self) -> dict[str, Any]:
        """What ``GET /api/run`` returns in live mode (the replay keys plus ``finished`` and ``cameras``).

        Example: see the class docstring.
        """
        self.refresh()
        videos = list_videos(self.run_dir, self.cfg.server.video_order)
        return {"run_id": self.run_id, "run_dir": self.run_dir.name, "mode": "live", "n_events": len(self.events),
                "last_seq": self.events[-1]["seq"] if self.events else None, "problems": self.problems,
                "videos": [{"name": n, "url": f"/video/{n}"} for n in videos], "video_fps": video_fps(self.events),
                "has_state": bool(self.state_rows), "finished": self.finished,
                "cameras": [{"name": c, "url": f"/live/mjpeg/{c}"} for c in live_cameras(self.run_dir, self.cfg.live.camera_order)],
                "config": {"replay": self.cfg.replay.model_dump(), "live": self.cfg.live.model_dump(),
                           "canvas": self.cfg.canvas.model_dump(), "skills": self.cfg.skills.model_dump()}}  # fmt: skip


def idle_summary(cfg: UIConfig) -> dict[str, Any]:
    """``GET /api/run`` of a harness page before its first run (mode ``idle``: nothing to show yet).

    Example:
        >>> s = idle_summary(load_ui_config()); s["mode"], s["run_id"], s["n_events"], sorted(s["config"])
        ('idle', None, 0, ['canvas', 'live', 'replay', 'skills'])
    """
    return {"run_id": None, "run_dir": None, "mode": "idle", "n_events": 0, "last_seq": None, "problems": [],
            "videos": [], "video_fps": None, "has_state": False, "finished": False, "cameras": [],
            "config": {"replay": cfg.replay.model_dump(), "live": cfg.live.model_dump(), "canvas": cfg.canvas.model_dump(),
                       "skills": cfg.skills.model_dump()}}  # fmt: skip


#: the files ``GET /api/run/<run>/log/<file>`` serves (nothing else of the run folder)
RUN_LOG_FILES = ("bringup.log", "commands.jsonl", "controller.log", "steps.log", "job.log")
_RUN_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,99}$")


def run_log_path(runs_dir: str | Path, name: str, file: str) -> Path | None:
    """``<runs_dir>/<name>/<file>`` when ``name`` is a plain run-folder name and ``file`` one of :data:`RUN_LOG_FILES`
    and the resolved path (symlinks followed) stays inside ``runs_dir``; else None.

    Example:
        >>> run_log_path("runs/real", "ui_20261210_120000", "bringup.log").as_posix().endswith("runs/real/ui_20261210_120000/bringup.log")
        True
        >>> [run_log_path("runs/real", n, f) for n, f in (("..", "job.log"), ("ui_1", "../x"), ("ui_1", "events.jsonl"), ("a/b", "job.log"))]
        [None, None, None, None]
    """
    if file not in RUN_LOG_FILES or not _RUN_NAME_RE.match(name) or ".." in name:
        return None
    root = Path(runs_dir).resolve()
    p = (root / name / file).resolve()
    try:
        p.relative_to(root)
    except ValueError:
        return None
    return p


def run_folder_path(runs_dir: str | Path, name: str) -> Path | None:
    """``<runs_dir>/<name>`` when ``name`` is a plain run-folder name and the resolved path (symlinks followed) stays
    inside ``runs_dir``; else None (the same name rule as :func:`run_log_path`).

    Example:
        >>> run_folder_path("runs/real", "ui_20261210_120000").name
        'ui_20261210_120000'
        >>> [run_folder_path("runs/real", n) for n in ("..", "a/b", ".hidden", "x/../..", "")]
        [None, None, None, None, None]
    """
    if not _RUN_NAME_RE.match(name) or ".." in name:
        return None
    root = Path(runs_dir).resolve()
    p = (root / name).resolve()
    try:
        p.relative_to(root)
    except ValueError:
        return None
    return p if p != root else None


class PlanCache:
    """Parsed plan inputs of run folders, re-read only when a file's size or mtime changed (at most ``n`` folders).
    Thread-safe; call it from a worker thread (it reads files).

    Example:
        >>> import tempfile
        >>> d = Path(tempfile.mkdtemp()); c = PlanCache(load_ui_config().plan)
        >>> _ = (d / "gate_verdicts.jsonl").write_text('{"gate_id": "C1_stance", "node_id": "n", "passed": true}\\n')
        >>> ev, g = c.inputs(d, "gate_verdicts.jsonl"); len(ev), len(g), c.gates(d, "gate_verdicts.jsonl") is g
        (0, 1, True)
    """

    def __init__(self, cfg: Any) -> None:
        self.cfg = cfg
        self._lock = threading.Lock()
        self._files: dict[Path, tuple[tuple[int, int], list[dict[str, Any]]]] = {}

    @staticmethod
    def _stat(p: Path) -> tuple[int, int]:
        try:
            st = p.stat()
            return st.st_size, st.st_mtime_ns
        except OSError:
            return -1, 0

    def _read(self, p: Path, read: Any) -> list[dict[str, Any]]:
        key = self._stat(p)
        with self._lock:
            hit = self._files.get(p)
            if hit is not None and hit[0] == key:
                return hit[1]
        rows = read(p) if key[0] >= 0 else []
        with self._lock:
            self._files[p] = (key, rows)
            while len(self._files) > 2 * self.cfg.cache_runs:  # two files per run folder
                self._files.pop(next(iter(self._files)))
        return rows

    def gates(self, run_dir: Path, gate_file: str) -> list[dict[str, Any]]:
        """The newest ``plan.max_gate_rows`` gate verdicts of a run folder.

        Example: see the class docstring.
        """
        return self._read(Path(run_dir) / gate_file, lambda p: read_jsonl_rows(p, self.cfg.max_gate_rows))

    def inputs(self, run_dir: Path, gate_file: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """(plan events from ``events.jsonl``, gate verdicts) of a run folder that is not the current run.

        Example: see the class docstring.
        """
        ef = events_path(run_dir)
        ev = self._read(ef, lambda p: read_jsonl_rows(p, self.cfg.max_events, PLAN_EVENT_KINDS, PLAN_KEEP_ALL))
        return ev, self.gates(run_dir, gate_file)


def request_shutdown(app: Any) -> None:
    """Tell the app's long-lived responses to end (MJPEG streams, live WebSockets, approval long polls). Safe from a
    signal handler or another thread.

    Example:
        >>> from types import SimpleNamespace as NS
        >>> app = NS(state=NS(shutdown=threading.Event(), approvals=ApprovalBoard())); request_shutdown(app); app.state.shutdown.is_set()
        True
    """
    app.state.shutdown.set()
    app.state.approvals.wake_all_threadsafe()


def serve(app: Any, host: str, port: int, cfg: UIConfig) -> None:
    """Run ``app`` under uvicorn until SIGINT / SIGTERM, and exit within ``server.shutdown_grace_s``.

    uvicorn's graceful shutdown waits for every open HTTP response to finish, and the page keeps responses open
    forever (``/real/camera.mjpg``, ``/live/mjpeg/<cam>``, the ``/ws`` stream): a plain ``uvicorn.run`` therefore
    ignored SIGTERM for as long as a browser tab was open. Here the signal first calls :func:`request_shutdown` (the
    streaming loops see ``app.state.shutdown`` and return, long polls answer ``pending``), then uvicorn's own
    handler; ``timeout_graceful_shutdown`` cancels whatever is still open after the grace period.

    Example: ``serve(create_app(cfg=cfg, harness=...), "127.0.0.1", 8200, cfg)`` (blocks).
    """
    import uvicorn

    class _Server(uvicorn.Server):
        def handle_exit(self, sig: int, frame: Any) -> None:
            request_shutdown(app)
            super().handle_exit(sig, frame)

    _Server(uvicorn.Config(app, host=host, port=port, log_level="warning",
                           timeout_graceful_shutdown=max(1, int(round(cfg.server.shutdown_grace_s))))).run()  # fmt: skip


def _nonneg(v: str | None, default: float) -> float | None:
    return default if v is None else finite_nonneg(v)


def create_app(run_dir: str | Path | None = None, cfg: UIConfig | None = None, *, live: bool = False,
               harness: Any = None, head_camera: Any = None, perception: Any = None, scene_camera: Any = None,
               robot_kind: str | None = None) -> Any:  # fmt: skip
    """FastAPI app replaying ``run_dir``, or watching it while an episode writes it (``live=True``), or the chat page
    that starts runs itself (``harness``: a :class:`~agentic_humanoids.ui.harness.Harness`; ``run_dir`` unused). See
    the module docstring for the routes and the WebSocket protocol. ``head_camera`` (``real.head_camera``: any object
    with ``latest_jpeg()`` / ``describe()``) adds the continuous robot camera routes ``/real/camera.*``;
    ``perception`` (``real.ask.PerceptionService``) the ``/api/perception/*`` routes the runs call;
    ``scene_camera`` (:class:`~agentic_humanoids.ui.scene_camera.SceneCamera`, the sim profile only) the third-person
    ``/real/scene.*`` routes; ``robot_kind`` (the hosts profile's ``AH_ROBOT_KIND``, ``sim`` for the sim robot) goes to
    ``/api/run`` so the page names the robot it drives.

    Example: see the module docstring.
    """
    from fastapi import Body, FastAPI, Header, HTTPException, Request, WebSocket, WebSocketDisconnect
    from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
    from fastapi.staticfiles import StaticFiles

    cfg = cfg or load_ui_config()
    if harness is None and run_dir is None:
        raise ValueError("create_app needs a run folder (replay / live) or a harness")
    fixed: Any = None if harness is not None else (LiveRun(run_dir, cfg) if live else ReplayRun(run_dir, cfg))
    live = live or harness is not None
    app = FastAPI(title="agentic_humanoids UI", docs_url=None, redoc_url=None)
    app.state.run = fixed
    app.state.harness = harness
    app.state.shutdown = threading.Event()  # set by serve()'s signal handler: streaming routes end, long polls return
    app.state.approvals = ApprovalBoard()
    stopping = app.state.shutdown.is_set
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    def cur() -> Any:
        """The run the routes serve: the fixed one, or the harness's current run (None before the first start)."""
        if harness is None:
            return fixed
        harness.check()
        return harness.run

    def need_run() -> Any:
        run = cur()
        if run is None:
            raise HTTPException(404, "no run yet: start one from the page")
        return run

    @app.get("/")
    def index() -> Response:
        html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        imap = {"imports": {"three": cfg.sim3d.three_url, "three/addons/": cfg.sim3d.addons_url}}
        tag = f'<script type="importmap">{json.dumps(imap)}</script>'
        if not cfg.sim3d.enabled:  # no 3D panel: the module is not loaded
            tag = "<style>#sim3d-panel{display:none}</style>"
            html = html[: html.index("<!--SIM3D-->")] + html[html.index("<!--/SIM3D-->") :]
        return Response(html.replace("<!--IMPORTMAP: the server puts the configured three.js URLs here (configs/ui.yaml sim3d)-->", tag),
                        media_type="text/html")  # fmt: skip

    @app.get("/api/run")
    def api_run() -> JSONResponse:
        run = cur()
        out = idle_summary(cfg) if run is None else run.summary()
        if harness is not None:
            out["harness"] = harness.status()
        if head_camera is not None:
            out["head_camera"] = head_camera.describe()
        if scene_camera is not None:
            out["scene_camera"] = scene_camera.describe()
        if robot_kind:
            out["robot_kind"] = robot_kind
        if harness is not None and getattr(cfg, "real", None) is not None and head_camera is not None:
            out["dashboard"] = cfg.real.dashboard
        return JSONResponse(out)

    @app.get("/api/events")
    def api_events(resume_from: int = 0) -> JSONResponse:
        if resume_from < 0:
            raise HTTPException(400, "resume_from must be >= 0")
        run = cur()
        if run is None:
            return JSONResponse([])
        if live:
            run.refresh()
        return JSONResponse(events_from(run.events, resume_from))

    @app.get("/api/state")
    def api_state() -> JSONResponse:
        run = cur()
        if run is None:
            return JSONResponse({"rows": []})
        if live:
            run.refresh()
            return JSONResponse({"rows": list(run.state_rows)})
        return JSONResponse({"rows": load_state_rows(run.run_dir)})

    @app.get("/api/time")
    def api_time() -> JSONResponse:
        return JSONResponse({"t": time.time()})

    plans = PlanCache(cfg.plan)
    gate_file: list[str] = []  # taskloop logging.gate_log, read once

    def runs_dir() -> Path | None:
        """The folder whose run folders ``/api/run/<run>/plan`` may read: the real runs folder, else the current run's parent."""
        if harness is not None and hasattr(harness.launcher, "cfg") and hasattr(harness.launcher.cfg, "runs_subdir"):
            return Path(harness.launcher.root) / harness.launcher.cfg.runs_subdir
        run = cur()
        return None if run is None else Path(run.run_dir).resolve().parent

    def plan_of(name: str, until_seq: int | None = None) -> tuple[int, dict[str, Any]]:
        if not gate_file:
            from agentic_humanoids.taskloop.config import load_taskloop_config

            gate_file.append(load_taskloop_config().logging.gate_log)
        run = cur()
        if run is not None and Path(run.run_dir).name == name:  # the run on screen: its events are already in memory
            if live:  # an HTTP-only caller (no WebSocket) must see the newest events too; the lock covers one poll
                run.refresh()
            evs = [e for e in list(run.events) if e.get("kind") in PLAN_EVENT_KINDS]
            keep = [e for e in evs if e.get("kind") in PLAN_KEEP_ALL]
            rest = [e for e in evs if e.get("kind") not in PLAN_KEEP_ALL][-cfg.plan.max_events :]
            # the newest max_events of each, like read_jsonl_rows for a run folder read from disk
            events = sorted(keep[-cfg.plan.max_events :] + rest, key=lambda e: e.get("seq", 0))
            gates = plans.gates(Path(run.run_dir), gate_file[0])
        else:
            root = runs_dir()
            d = None if root is None else run_folder_path(root, name)
            if d is None:
                return 400, {"error": "bad run name"}
            if not d.is_dir():
                return 404, {"error": f"no run folder {name}"}
            events, gates = plans.inputs(d, gate_file[0])
        if until_seq is not None:  # a replay shows the plan as it stood at the event on screen
            events = [e for e in events if isinstance(e.get("seq"), int) and e["seq"] <= until_seq]
            t_until = max((e["t_wall"] for e in events if isinstance(e.get("t_wall"), (int, float))), default=None)
            gates = [g for g in gates if t_until is not None and isinstance(g.get("stamp"), (int, float)) and g["stamp"] <= t_until]
        try:
            view = reduce_plan(events, gates)
        except Exception as e:  # noqa: BLE001 - reduce never raises by design; an odd row must not 500 the panel either
            view = {"version": PLAN_VIEW_VERSION, "steps": [], "versions": [], "status": "pending", "error": f"{type(e).__name__}: {e}"[:300]}
        view.update({"run": name, "refresh_ms": cfg.plan.refresh_ms, "until_seq": until_seq})
        return 200, view

    @app.get("/api/run/{name}/plan")
    async def api_run_plan(name: str, until_seq: int | None = None) -> JSONResponse:
        """The Plan panel of run folder ``name`` (see the module docstring); ``until_seq``: only the events up to that
        seq (and the gate verdicts up to its time), for a replay. File reads run in a worker thread."""
        if until_seq is not None and until_seq < 0:
            return JSONResponse({"error": "until_seq must be >= 0"}, status_code=400)
        code, out = await asyncio.to_thread(plan_of, name, until_seq)
        return JSONResponse(out, status_code=code, headers={"Cache-Control": "no-store"})

    @app.get("/api/frame/{camera}/{k}")
    def api_frame(camera: str, k: int) -> Response:
        run = need_run()
        if k < 0 or not valid_camera_name(camera):
            raise HTTPException(404, "bad camera or frame")
        if live:
            run.refresh()
        ev = next((e for e in run.events if e.get("kind") == "video" and e.get("every_n_steps")), None)
        data = frame_jpeg(run.run_dir, camera, k, None if ev is None else int(ev["every_n_steps"]), quality=cfg.server.frame_jpeg_quality)
        if data is None:
            raise HTTPException(404, f"frame {k} of {camera!r} is not available on the server")
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": f"max-age={cfg.server.frame_max_age_s}"})

    @app.get("/api/file/{rel:path}")
    def api_file(rel: str) -> FileResponse:
        p = run_file(need_run().run_dir, rel)
        if p is None:
            raise HTTPException(404, "no such picture in this run")
        return FileResponse(p, media_type=IMAGE_TYPES[p.suffix.lower()])

    # ------------------------------------------------------------------ 3D simulation view (ui/sim3d.py)
    from agentic_humanoids.ui.sim3d import RobotModel, StateRows, scene_for_run, standing_view

    real_page = harness is not None and hasattr(harness.launcher, "approval_on")  # the --real page (RealLauncher)
    robot = RobotModel(hand_model=cfg.sim3d.resolved_hand_model(real_page), mesh_cell_m=cfg.sim3d.mesh_cell_m,
                       simplify_min_faces=cfg.sim3d.mesh_simplify_min_faces)  # fmt: skip
    states: dict[str, StateRows] = {}

    def state_of(run: Any) -> StateRows:
        key = str(run.run_dir)
        if key not in states:
            states[key] = StateRows(run.run_dir)
        return states[key]

    def robot_or_none() -> Any:
        try:
            robot.summary()
            return robot
        except Exception:  # noqa: BLE001 - no mujoco / MJCF: the view draws the scene and says why
            return None

    @app.get("/api/sim3d")
    def api_sim3d() -> JSONResponse:
        run = need_run()
        st = state_of(run)
        try:
            rob: Any = robot.summary()
        except Exception as e:  # noqa: BLE001
            rob = {"error": f"{type(e).__name__}: {e}"}
        return JSONResponse({"config": cfg.sim3d.model_dump(), "robot": rob, "scene": scene_for_run(run.run_dir),
                             "n_rows": (st.refresh(), len(st.rows))[1], "row_bytes": st.row_bytes(),
                             "standing": standing_view(robot if "bodies" in rob else None, cfg.sim3d.scene_view)})  # fmt: skip

    @app.get("/api/sim3d/mesh/{mesh_id}")
    def api_sim3d_mesh(mesh_id: int) -> Response:
        try:
            data = robot.mesh_bytes(mesh_id)
        except Exception:  # noqa: BLE001
            data = None
        if data is None:
            raise HTTPException(404, "no such mesh")
        return Response(data, media_type="application/octet-stream", headers={"Cache-Control": f"max-age={cfg.sim3d.mesh_max_age_s}"})

    @app.get("/api/sim3d/frames")
    def api_sim3d_frames(start: int = 0, n: int | None = None) -> JSONResponse:
        if start < 0 or (n is not None and n < 1):
            raise HTTPException(400, "start must be >= 0 and n >= 1")
        st = state_of(need_run())
        fr = st.frames(robot_or_none(), start, min(n or cfg.sim3d.max_frames_per_fetch, cfg.sim3d.max_frames_per_fetch))
        return JSONResponse({"frames": fr, "next": start + len(fr), "n_rows": len(st.rows), "t_send": time.time()})

    @app.get("/video/{name}")
    def video(name: str) -> FileResponse:
        p = video_file(need_run().run_dir, name)
        if p is None:
            raise HTTPException(404, f"no video {name!r} in this run")
        return FileResponse(p, media_type="video/mp4")

    if harness is not None:
        from agentic_humanoids.ui.harness import HarnessError

        async def harness_call(fn: Any, *args: Any, **kw: Any) -> JSONResponse:
            """A harness start / stop off the event loop (they fork a process or wait for one to exit)."""
            try:
                return JSONResponse(await asyncio.to_thread(fn, *args, **kw))
            except HarnessError as e:
                return JSONResponse(e.detail, status_code=e.status)

        @app.post("/api/start")
        async def api_start(body: dict = Body(...)) -> JSONResponse:  # noqa: B008 - FastAPI's way to read a JSON body
            return await harness_call(harness.start, body.get("instruction"), body.get("layout"))

        @app.post("/api/stop")
        async def api_stop(x_ah_ui: str | None = Header(None)) -> JSONResponse:  # noqa: B008 - FastAPI's way to read a header
            # a custom header forces a CORS preflight (never approved), so another site open in the browser cannot stop
            # the run through the ssh tunnel; the page's own fetch sends it
            if x_ah_ui != "1":
                return JSONResponse({"error": "missing X-AH-UI header"}, status_code=403)
            return await harness_call(harness.stop)

        if hasattr(harness.launcher, "approval_on"):  # approval mode (real robot; real.approval)

            @app.post("/api/approval_mode")
            async def api_approval_mode(body: dict = Body(...), x_ah_ui: str | None = Header(None)) -> JSONResponse:  # noqa: B008
                from agentic_humanoids.real.approval import set_mode

                if x_ah_ui != "1":
                    return JSONResponse({"error": "missing X-AH-UI header"}, status_code=403)
                on = body.get("on")
                if not isinstance(on, bool):
                    return JSONResponse({"error": "on must be true or false"}, status_code=400)
                harness.launcher.approval_on = on  # the next runs start with it
                if harness.run is not None and harness.busy:  # ... and the running one switches now
                    set_mode(harness.run.run_dir, on)
                    app.state.approvals.wake_all()  # a waiting run re-reads the mode now
                return JSONResponse({"ok": True, "approval": on})

            @app.post("/api/sim_gate_mode")
            def api_sim_gate_mode(body: dict = Body(...), x_ah_ui: str | None = Header(None)) -> JSONResponse:  # noqa: B008
                """Opt the next runs in / out of the advisory MuJoCo sim check (it never blocks)."""
                if x_ah_ui != "1":
                    return JSONResponse({"error": "missing X-AH-UI header"}, status_code=403)
                on = body.get("on")
                if not isinstance(on, bool):
                    return JSONResponse({"error": "on must be true or false"}, status_code=400)
                harness.launcher.sim_gate_on = on
                return JSONResponse({"ok": True, "sim_gate": on})

            @app.post("/api/llm")
            def api_llm(body: dict = Body(...), x_ah_ui: str | None = Header(None)) -> JSONResponse:  # noqa: B008
                """The header's LLM selector: ``{"provider", "model"}`` for this server and the next runs (not during one)."""
                if x_ah_ui != "1":
                    return JSONResponse({"error": "missing X-AH-UI header"}, status_code=403)
                if harness.busy:
                    return JSONResponse({"error": "a run is going: change the model when it has finished"}, status_code=409)
                try:
                    c = harness.launcher.set_llm(body.get("provider"), body.get("model"))
                except ValueError as e:
                    return JSONResponse({"error": str(e)}, status_code=400)
                from agentic_humanoids.agent.llm.backends import describe

                return JSONResponse({"ok": True, "choice": c, "llm": describe()})

            @app.post("/api/llm/verify")
            async def api_llm_verify(x_ah_ui: str | None = Header(None)) -> JSONResponse:  # noqa: B008
                """One tiny call through the selected LLM: which model actually answered (a silent fallback shows)."""
                if x_ah_ui != "1":
                    return JSONResponse({"error": "missing X-AH-UI header"}, status_code=403)
                from agentic_humanoids.agent.llm.choice import verify

                return JSONResponse(await asyncio.to_thread(verify))

            @app.post("/api/action")
            async def api_action(body: dict = Body(...)) -> JSONResponse:  # noqa: B008
                """A quick-action button: starts a run with ``--action <name>`` (its label is the chat text)."""
                acts = {x["name"]: x for x in await asyncio.to_thread(harness.launcher.actions)}
                name = body.get("action")
                if name not in acts:
                    return JSONResponse({"error": f"unknown action {name!r}; known: {sorted(acts)}"}, status_code=400)
                return await harness_call(harness.start, acts[name]["label"], None, action=name)

            @app.post("/api/approval/{approval_id}")
            async def api_approval(approval_id: str, body: dict = Body(...), x_ah_ui: str | None = Header(None)) -> JSONResponse:  # noqa: B008
                """Record the answer (``<run>/approval/<id>.json``), then wake the run's long poll at once."""
                from agentic_humanoids.real.approval import write_answer

                if x_ah_ui != "1":
                    return JSONResponse({"error": "missing X-AH-UI header"}, status_code=403)
                if harness.run is None or not harness.busy:
                    return JSONResponse({"error": "no run is waiting"}, status_code=409)
                try:
                    write_answer(harness.run.run_dir, approval_id, body.get("decision"), body.get("note"))
                except ValueError as e:
                    return JSONResponse({"error": str(e)}, status_code=400)
                app.state.approvals.notify(harness.run.run_dir.name, approval_id)
                return JSONResponse({"ok": True, "approval_id": approval_id, "decision": body.get("decision")})

            @app.get("/api/approval/{approval_id}/wait")
            async def api_approval_wait(approval_id: str, timeout: float = 20.0, run: str | None = None,
                                        x_ah_ui: str | None = Header(None)) -> JSONResponse:  # noqa: B008
                """Long poll of the run process (``real.approval.ApprovalGate.ask_async``): answers ``{"state":
                "answered", "decision", "note"}`` as soon as the page's answer arrives, else ``{"state": "pending"}``
                after ``timeout`` s (at most ``real.bringup.approval_long_poll_s``), or at once when the approval
                mode changes or the server shuts down. ``run``: the waiting run's folder name (409 when it is not the
                current run)."""
                from agentic_humanoids.real.approval import APPROVAL_ID_RE, approval_dir

                if x_ah_ui != "1":
                    return JSONResponse({"error": "missing X-AH-UI header"}, status_code=403)
                if not APPROVAL_ID_RE.match(approval_id):
                    return JSONResponse({"error": f"bad approval id {approval_id!r}"}, status_code=400)
                if not (timeout == timeout and timeout >= 0):  # NaN / negative
                    return JSONResponse({"error": "timeout must be a number >= 0"}, status_code=400)
                cur_run = harness.run
                if cur_run is None or (run is not None and run != cur_run.run_dir.name):
                    return JSONResponse({"error": "not the current run"}, status_code=409)
                ans = approval_dir(cur_run.run_dir) / f"{approval_id}.json"

                def answered() -> dict[str, Any] | None:
                    try:
                        a = json.loads(ans.read_text())
                        return {"state": "answered", "approval_id": approval_id, "decision": a["decision"], "note": a.get("note")}
                    except (OSError, ValueError, KeyError):
                        return None

                got = answered()
                if got is None and not stopping():  # no await between the check and parking: no lost wake-up
                    await app.state.approvals.wait(cur_run.run_dir.name, approval_id, min(timeout, cfg.real.bringup.approval_long_poll_s))
                    got = answered()
                return JSONResponse(got or {"state": "pending", "approval_id": approval_id})

        if hasattr(harness.launcher, "set_dry_run"):  # header switch Dry run <-> Real robot + init checklist

            async def start_init() -> JSONResponse:
                return await harness_call(harness.start, "Init: read-only robot checks", None, action="init")

            @app.post("/api/mode")
            async def api_mode(body: dict = Body(...), x_ah_ui: str | None = Header(None)) -> JSONResponse:  # noqa: B008
                if x_ah_ui != "1":
                    return JSONResponse({"error": "missing X-AH-UI header"}, status_code=403)
                dry = body.get("dry_run")
                if not isinstance(dry, bool):
                    return JSONResponse({"error": "dry_run must be true or false"}, status_code=400)
                if harness.busy:
                    return JSONResponse({"error": "a run is active: stop it or wait before switching"}, status_code=409)
                await asyncio.to_thread(harness.launcher.set_dry_run, dry)  # switches the head camera source
                out: dict[str, Any] = {"ok": True, "dry_run": dry}
                if not dry and harness.launcher.cfg.init_on_switch:
                    r = await start_init()
                    out["init"] = json.loads(r.body)
                return JSONResponse(out)

            @app.post("/api/init")
            async def api_init(x_ah_ui: str | None = Header(None)) -> JSONResponse:  # noqa: B008
                if x_ah_ui != "1":
                    return JSONResponse({"error": "missing X-AH-UI header"}, status_code=403)
                return await start_init()

            @app.post("/api/bringup")
            async def api_bringup(x_ah_ui: str | None = Header(None)) -> JSONResponse:  # noqa: B008
                """The header's Init button: checklist, release built-in locomotion, start the SONIC controller, stand
                (``real.robot_init``; every motion step waits for Approve in the chat)."""
                if x_ah_ui != "1":
                    return JSONResponse({"error": "missing X-AH-UI header"}, status_code=403)
                return await harness_call(harness.start, "Init: bring the robot up (checks, release locomotion, controller, stand)",
                                          None, action="bringup")  # fmt: skip

            @app.post("/api/home")
            async def api_home(x_ah_ui: str | None = Header(None)) -> JSONResponse:  # noqa: B008
                """The header's Home button: the robot's default position (``real.robot_home``: controller check, ONE
                approval card in the chat, then stand straight at the planner's default height and open both hands).
                Refused (409) while a run is active; Init need not be re-run (the run checks the controller is up)."""
                if x_ah_ui != "1":
                    return JSONResponse({"error": "missing X-AH-UI header"}, status_code=403)
                if harness.busy:
                    return JSONResponse({"error": "a run is active: Home waits until it ends (stop it or wait)"}, status_code=409)
                return await harness_call(harness.start, "Home: stand straight + open both hands", None, action="home")

            @app.post("/api/soft_stop")
            async def api_soft_stop(x_ah_ui: str | None = Header(None)) -> JSONResponse:  # noqa: B008
                """The header's Soft stop: Ctrl-C into the controller's tmux session on the robot (hold, ramp to damping,
                exit). Works while a run is active (its own ssh, async: the event loop keeps serving the run); never
                stops a run itself. Bounded by ``real.bringup.soft_stop_timeout_s``. Logged like every robot command:
                its record (``by: ui_server``) goes to the active run's ``commands.jsonl``, else to
                ``<real.runs_subdir>/soft_stop.jsonl``, and the result is logged on ``ah.bringup.soft_stop``."""
                if x_ah_ui != "1":
                    return JSONResponse({"error": "missing X-AH-UI header"}, status_code=403)
                if harness.launcher.dry_run:
                    return JSONResponse({"ok": True, "sent": False, "message": "dry run: no robot, nothing sent"})
                import logging

                from agentic_humanoids.real.config import load_hosts
                from agentic_humanoids.real.robot_init import soft_stop
                from agentic_humanoids.real.run_log import CommandLog

                run = harness.run if harness.busy else None
                where = (Path(run.run_dir) / "commands.jsonl" if run is not None
                         else harness.launcher.root / harness.launcher.cfg.runs_subdir / "soft_stop.jsonl")  # fmt: skip
                await asyncio.to_thread(where.parent.mkdir, parents=True, exist_ok=True)
                sent, msg = await soft_stop(await asyncio.to_thread(load_hosts), cfg.real.bringup,
                                            commands=CommandLog(where, extra={"by": "ui_server"}))  # fmt: skip
                logging.getLogger("ah.bringup.soft_stop").log(logging.WARNING if sent else logging.ERROR, "Soft stop button: %s "
                                                              "(run %s; record in %s)", msg, run.run_dir.name if run is not None else "-",
                                                              where)  # fmt: skip
                return JSONResponse({"ok": sent, "sent": sent, "message": msg}, status_code=200 if sent else 502)

        if hasattr(harness.launcher, "cfg") and hasattr(harness.launcher.cfg, "runs_subdir"):  # real runs: their logs

            @app.get("/api/run/{name}/log/{file}")
            async def api_run_log(name: str, file: str) -> Response:
                """One log file of a real run (``bringup.log``, ``commands.jsonl``, ``controller.log``, ``steps.log``,
                ``job.log``) as text/plain: the failure cards' Logs links. The run name and file are validated
                strictly and the resolved path must stay inside the runs folder."""
                p = run_log_path(harness.launcher.root / harness.launcher.cfg.runs_subdir, name, file)
                if p is None:
                    return JSONResponse({"error": "bad run name or log file"}, status_code=400)
                if not p.is_file():
                    return JSONResponse({"error": f"{name}/{file} does not exist (yet)"}, status_code=404)
                return FileResponse(p, media_type="text/plain; charset=utf-8", headers={"Cache-Control": "no-store",
                                                                                       "X-Content-Type-Options": "nosniff"})  # fmt: skip

    if perception is not None:  # perception primitives for the runs (real.ask; models loaded once in this process)

        @app.get("/api/perception/status")
        def api_perception_status() -> JSONResponse:
            return JSONResponse(perception.describe())

        @app.get("/api/perception/frame")
        def api_perception_frame(x_ah_ui: str | None = Header(None)) -> Response:  # noqa: B008
            if x_ah_ui != "1":
                return JSONResponse({"error": "missing X-AH-UI header"}, status_code=403)
            import numpy as np

            fid, f = perception.snapshot()
            if f is None:
                d = head_camera.describe() if head_camera is not None and hasattr(head_camera, "describe") else {}
                age = d.get("age_s")
                why = "no frame received yet" if age is None else f"newest frame is {age:.1f} s old (stale)"
                return JSONResponse({"error": f"no live head-camera frame: {why}" + (f"; {d['error']}" if d.get("error") else ""),
                                     "camera": d}, status_code=503)  # fmt: skip
            buf = io.BytesIO()
            meta = json.dumps({"frame_id": fid, "stamp": str(f.get("stamp", "")), "source": str(f.get("source", "rs_stream"))})
            np.savez(buf, rgb=np.asarray(f["rgb"], np.uint8), depth_m=np.asarray(f["depth_m"], np.float32), K=np.asarray(f["K"], float),
                     meta=np.array(meta))  # fmt: skip
            return Response(buf.getvalue(), media_type="application/octet-stream", headers={"Cache-Control": "no-store"})

        @app.post("/api/perception/call")
        def api_perception_call(body: dict = Body(...), x_ah_ui: str | None = Header(None)) -> JSONResponse:  # noqa: B008
            from agentic_humanoids.real.ask import encode_mask

            if x_ah_ui != "1":
                return JSONResponse({"error": "missing X-AH-UI header"}, status_code=403)
            r = perception.call(str(body.get("frame_id")), str(body.get("tool")), dict(body.get("arguments") or {}),
                                dict(body.get("overrides") or {}) or None)  # Claude's bounded threshold overrides
            if "_masks" in r:
                r["_masks"] = {k: encode_mask(v) for k, v in r["_masks"].items()}
            return JSONResponse(json.loads(json.dumps(r, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))))

    async def wait_for_run() -> Any:
        """Harness: the current run, waiting (up to ``live.wait_for_run_s``) while there is none yet."""
        t0 = time.monotonic()
        while True:
            run = await asyncio.to_thread(cur)
            if run is not None or stopping() or time.monotonic() - t0 > cfg.live.wait_for_run_s:
                return run
            await asyncio.sleep(cfg.live.poll_s * 5)

    async def ws(websocket: WebSocket) -> None:
        q = websocket.query_params
        start = _nonneg(q.get("resume_from"), 0.0)
        speed = cfg.replay.speed if q.get("speed") is None else valid_speed(q.get("speed"), cfg.replay.min_speed)
        if start is None or speed is None or start != int(start):
            await websocket.close(code=1008)
            return
        await websocket.accept()
        run = fixed if harness is None else await wait_for_run()
        if run is None:  # harness: no run was started while this socket waited
            with contextlib.suppress(WebSocketDisconnect, RuntimeError):
                await websocket.send_json({"type": "end", "last_seq": None, "n_events": 0, "finished": False})
            return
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

        if live:
            ctl.apply = _live_apply(ctl)  # type: ignore[method-assign]
        reader = asyncio.create_task(commands())
        if live:
            try:
                await _live_stream(run, send, reader, ctl, int(start), q.get("state_from"))
            except (WebSocketDisconnect, RuntimeError):
                return
            finally:
                reader.cancel()
            return
        try:
            await send({"type": "hello", "mode": "replay", "run_id": run.run_id, "n_events": len(run.events),
                        "resume_from": int(start), "speed": speed})  # fmt: skip
            for ev, gap in zip(evs, gaps):
                await ctl.wait(gap)
                if reader.done() or stopping():  # the browser went away / shutdown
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

    async def _live_stream(run: Any, send: Any, reader: Any, ctl: ReplayControl, start: int,
                           state_from: str | None) -> None:  # fmt: skip
        sf = _nonneg(state_from, 0.0)
        k_state = 0 if sf is None else int(sf)
        lc = cfg.live
        run.refresh()
        await send({"type": "hello", "mode": "live", "run_id": run.run_id, "n_events": len(run.events),
                    "resume_from": start, "speed": None,
                    "cameras": live_cameras(run.run_dir, lc.camera_order)})  # fmt: skip
        i = next((k for k, e in enumerate(run.events) if e["seq"] >= start), len(run.events))
        t_wait = time.monotonic()
        while True:
            if reader.done() or stopping():  # the browser went away / the server is shutting down
                return
            if harness is not None:
                await asyncio.to_thread(harness.check)  # a job that died / was stopped gets its closing events
            run.refresh()
            if k_state < len(run.state_rows):
                rows = run.state_rows[k_state:]
                k_state += len(rows)
                await send({"type": "state", "rows": rows, "next": k_state})
            while i < len(run.events):
                await ctl.wait(0.0)  # holds while paused
                if reader.done():
                    return
                ev = run.events[i]
                i += 1
                if ev["seq"] < start:
                    continue
                await send({"type": "event", "event": ev, "t_send": time.time()})
            if run.finished:
                last = run.events[-1]["seq"] if run.events else None
                await send({"type": "end", "last_seq": last, "n_events": len(run.events), "finished": True})
                with contextlib.suppress(WebSocketDisconnect, RuntimeError):
                    await reader
                return
            if not run.events and time.monotonic() - t_wait > lc.wait_for_run_s:
                await send({"type": "end", "last_seq": None, "n_events": 0, "finished": False})
                with contextlib.suppress(WebSocketDisconnect, RuntimeError):
                    await reader
                return
            await asyncio.sleep(lc.poll_s)

    ws.__annotations__["websocket"] = WebSocket  # this module uses string annotations; FastAPI needs the class
    app.add_api_websocket_route("/ws", ws)

    if live:

        @app.get("/live/frame/{camera}")
        def live_frame(camera: str) -> Response:
            if not valid_camera_name(camera):
                raise HTTPException(404, "bad camera name")
            got = LiveFrames(need_run().run_dir, cfg.live.frame_recent, 0.0).latest(camera)
            if got is None:
                return Response(status_code=204)
            name, data, mtime = got
            return Response(data, media_type="image/jpeg", headers={"X-Frame": name, "X-Frame-Mtime": f"{mtime:.6f}",
                                                                    "Cache-Control": "no-store"})  # fmt: skip

        async def live_mjpeg(camera: str, request: Request) -> Any:
            if not valid_camera_name(camera):
                raise HTTPException(404, "bad camera name")
            lc = cfg.live
            run = need_run()
            frames = LiveFrames(run.run_dir, lc.frame_recent, lc.rescan_s)

            async def gen() -> Any:
                last, last_mtime, t_last_sent, t_last_new, t0 = None, 0.0, 0.0, time.monotonic(), time.monotonic()
                while True:
                    if stopping() or await request.is_disconnected():
                        return
                    got = await asyncio.to_thread(frames.latest, camera)
                    now = time.monotonic()
                    if got is not None and is_newer_frame(got[0], got[2], last, last_mtime) and now - t_last_sent >= 1.0 / lc.max_frame_hz:
                        name, data, mtime = got
                        last, last_mtime, t_last_sent, t_last_new = name, mtime, now, now
                        yield mjpeg_part(data, {"X-Frame": name, "X-Frame-Mtime": f"{mtime:.6f}",
                                                "X-Send-Time": f"{time.time():.6f}"})  # fmt: skip
                        continue
                    run.refresh()
                    idle = now - (t_last_new if last is not None else t0)
                    if (run.finished and idle > lc.end_idle_s) or (last is None and idle > lc.wait_for_run_s):
                        return
                    await asyncio.sleep(lc.frame_poll_s)

            return StreamingResponse(gen(), media_type=f"multipart/x-mixed-replace; boundary={MJPEG_BOUNDARY}",
                                     headers={"Cache-Control": "no-store"})  # fmt: skip

        live_mjpeg.__annotations__.update(request=Request, camera=str)
        app.add_api_route("/live/mjpeg/{camera}", live_mjpeg, methods=["GET"])

    def camera_routes(cam: Any, fps: float, name: str, what: str) -> None:
        """``/real/<name>.jpg`` (newest frame, 204 without one) and ``/real/<name>.mjpg`` (MJPEG at ``fps``) of ``cam``."""
        period = 1.0 / max(fps, 0.1)

        def jpg_route() -> Response:
            jpg = cam.latest_jpeg()
            if jpg is None:
                return Response(status_code=204, headers={"Cache-Control": "no-store"})
            return Response(jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

        async def mjpeg_route(request: Request) -> Any:
            from agentic_humanoids.real.head_camera import no_signal_jpeg

            async def gen() -> Any:
                # every period a part: the newest frame, or (stale / none) a NO LIVE FRAME picture saying why, so the
                # panel never freezes on an old frame and recovers by itself when frames return
                while not stopping() and not await request.is_disconnected():
                    jpg = await asyncio.to_thread(cam.latest_jpeg)
                    if jpg is None:
                        d = cam.describe() if hasattr(cam, "describe") else {}
                        age = d.get("age_s")
                        jpg = await asyncio.to_thread(no_signal_jpeg, [
                            "NO LIVE FRAME", str(d.get("source") or what),
                            "no frame yet" if age is None else f"last frame {age:.0f} s ago",
                            str(d.get("error") or "")])  # fmt: skip
                    yield mjpeg_part(jpg, {"X-Send-Time": f"{time.time():.6f}"})
                    await asyncio.sleep(period)

            return StreamingResponse(gen(), media_type=f"multipart/x-mixed-replace; boundary={MJPEG_BOUNDARY}",
                                     headers={"Cache-Control": "no-store"})  # fmt: skip

        mjpeg_route.__annotations__.update(request=Request)
        app.add_api_route(f"/real/{name}.jpg", jpg_route, methods=["GET"])
        app.add_api_route(f"/real/{name}.mjpg", mjpeg_route, methods=["GET"])

    if head_camera is not None:  # the robot head camera, shown all the time (not only per perception step)
        camera_routes(head_camera, cfg.real.camera_fps, "camera", "head camera")
    if scene_camera is not None:  # the sim's third-person camera (sim hosts profile only: ui.scene_camera)
        camera_routes(scene_camera, cfg.real.scene_camera_fps, "scene", "scene camera")
    return app


def _live_apply(ctl: ReplayControl) -> Any:
    """``ReplayControl.apply`` for a live connection: pause / play as in replay, no speed (events come as they happen).

    Example:
        >>> c = ReplayControl(1.0); f = _live_apply(c); f({"cmd": "speed", "value": 2}), f({"cmd": "pause"}), c.paused
        ('live: no speed', 'paused', True)
    """
    base = ctl.apply

    def apply(msg: dict[str, Any]) -> str:
        return "live: no speed" if msg.get("cmd") == "speed" else base(msg)

    return apply
