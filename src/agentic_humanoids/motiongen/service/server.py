"""Localhost HTTP job service for API-1 (issue 047.2), on the standard library's ``ThreadingHTTPServer``.

Endpoints (JSON unless noted; job states are the upper-case ``JobState`` names):

| method | path | success | errors |
|---|---|---|---|
| POST | ``/v1/motions:generate`` (body: ``MotionRequest``) | 202 ``{job_id, request_id, state}`` | 422 INVALID_REQUEST / UNKNOWN_SKILL / TARGET_UNREACHABLE, 413, 503 queue full |
| GET | ``/v1/jobs/{id}`` | 200 ``{job_id, request_id, status, state, stage, result?: MotionResult, ...}`` | 404 |
| GET | ``/v1/jobs/{id}/motion.npz`` | 200 bytes (CanonicalMotion npz) | 404, 409 not SUCCEEDED |
| DELETE | ``/v1/jobs/{id}`` | 200 ``{job_id, state}`` (cancel) | 404 |
| GET | ``/v1/skills`` | 200 ``{registry_version, skills: [...]}`` | |
| GET | ``/healthz`` | 200 ``{ready, models_loaded, gpu, queue_depth, running_job, running_stage, stopping, ...}`` | |

Error bodies are ``{"error": ErrorInfo, "result": MotionResult(FAILED)}``. Validation, skill lookup and the reachability
pre-flight run synchronously at POST, so a bad request never becomes a job. Handlers never raise: an unexpected exception
is a 500 with code INTERNAL (counted in ``/healthz`` ``http_500``; the fault-injection tests require 0).

Why not FastAPI (ADR-04 named it): ``fastapi``/``uvicorn`` are not installed in ``.envs/trajgen`` and the task rules avoid
installs; the stdlib server needs no new dependency, runs in both envs and keeps the same endpoints and JSON.

Example:
    >>> import tempfile
    >>> app = ServiceApp(load_service_config(["server.backend=fake", f"server.jobs_dir={tempfile.mkdtemp()}"]))
    >>> app.load_models(); status, _, body = app.handle("GET", "/healthz", b"")
    >>> status, json.loads(body)["ready"]
    (200, True)
    >>> app.handle("GET", "/v1/jobs/unknown", b"")[0]
    404
    >>> app.stop()
"""

from __future__ import annotations

import collections
import json
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from agentic_humanoids.common.errors import AHError, ErrorInfo, generation_failed, internal_error, invalid_request
from agentic_humanoids.common.logging import get_logger, log_event
from agentic_humanoids.schemas.api import JobState, MotionRequest, MotionResult

from .api import LoadedModels, generate_motion, load_models, preflight
from .config import ServiceConfig, check_local_host, load_service_config, repo_path
from .errors import CancelToken, failed_result, http_status_for, stage_error
from .jobs import JobManager
from .validation import check_request, parse_request, skill_variant

__all__ = ["ServiceApp", "make_http_server", "SERVICE_VERSION"]

SERVICE_VERSION = "api1/1"
_LOG = get_logger("motiongen.service.server")
_JOB_RE = re.compile(r"^/v1/jobs/([0-9a-f]{12})(/motion\.npz)?$")
Response = tuple[int, dict[str, str], bytes]


def _json(status: int, obj: Any) -> Response:
    return status, {"Content-Type": "application/json"}, json.dumps(obj).encode()


def _err(info: ErrorInfo, request_id: str = "unknown", status: int | None = None) -> Response:
    res = failed_result(request_id, info)
    return _json(status or http_status_for(info), {"error": info.model_dump(mode="json"),
                                                   "result": res.model_dump(mode="json")})  # fmt: skip


class ServiceApp:
    """The service: loaded models + :class:`JobManager` + request routing (transport-independent ``handle``).

    Example (fake backend; POST answers 202 at once, the job then runs on the worker thread):
        >>> import tempfile
        >>> app = ServiceApp(load_service_config(["server.backend=fake", f"server.jobs_dir={tempfile.mkdtemp()}"]))
        >>> app.load_models()
        >>> body = json.dumps({"skill_id": "press_button_stand", "num_candidates": 1, "target": {"position": [0.3, -0.2, 0.8],
        ...                    "frame": "robot_base", "frame_pose_world": {"pos": [0, 0, 0]}}}).encode()
        >>> status, _, data = app.handle("POST", "/v1/motions:generate", body); jid = json.loads(data)["job_id"]
        >>> status, app.jobs.wait(jid, 60).state.value
        (202, 'SUCCEEDED')
        >>> app.stop()

    Args:
        cfg: service config (``server.backend``: real | fake).
        backend_obj: inject a backend object (tests); otherwise built from ``cfg.server.backend``.
    """

    def __init__(self, cfg: ServiceConfig | None = None, backend_obj: Any = None):
        self.cfg = cfg or load_service_config()
        self.kind = getattr(backend_obj, "kind", None) or self.cfg.server.backend
        self._backend_obj = backend_obj
        self.models: LoadedModels | None = None
        self.load_error: ErrorInfo | None = None
        self.load_s: float | None = None
        self.started = time.time()
        self.http_counts: collections.Counter = collections.Counter()
        s = self.cfg.server
        self.jobs = JobManager(self._runner, repo_path(s.jobs_dir), max_queue=s.max_queue,
                               default_timeout_s=self.cfg.api.default_timeout_s, watchdog_s=s.watchdog_s,
                               keep=s.keep_finished_jobs)  # fmt: skip
        self.jobs.start(ready=False)

    # ------------------------------------------------------------------ models
    def load_models(self) -> None:
        """Load the backend (blocking); jobs start running afterwards. Errors are kept and reported per job.

        Example:
            >>> import tempfile
            >>> app = ServiceApp(load_service_config(["server.backend=fake", f"server.jobs_dir={tempfile.mkdtemp()}"]))
            >>> app.load_models(); app.models.kind, app.load_error is None
            ('fake', True)
            >>> app.stop()
        """
        t0 = time.time()
        try:
            self._warm_preflight()
            self.models = load_models(self.kind, warmup=self.cfg.server.warmup, backend_obj=self._backend_obj,
                                      deterministic=self.cfg.server.deterministic)  # fmt: skip
        except Exception as exc:  # noqa: BLE001 - reported by /healthz and every job
            self.load_error = stage_error(exc, "load")
            log_event(_LOG, "error", "model load failed", error=self.load_error.model_dump(mode="json"))
        self.load_s = time.time() - t0
        log_event(_LOG, "info", "models loaded", load_s=self.load_s, ok=self.models is not None, backend=self.kind,
                  timings=None if self.models is None else self.models.load_timings)  # fmt: skip
        self.jobs.set_ready()

    @staticmethod
    def _warm_preflight() -> None:
        """Load both arms' 037 maps now so the first POST pre-flight answers in milliseconds."""
        for y in (-0.15, 0.15):
            preflight(MotionRequest(request_id="warm", skill_id="press_button_stand",
                                    target={"position": [0.3, y, 1.0], "frame": "robot_base",
                                            "frame_pose_world": {"pos": [0.0, 0.0, 0.0]}}))  # fmt: skip

    def load_models_async(self) -> threading.Thread:
        """Start :meth:`load_models` in a background thread (``/healthz`` says ready=false until done).

        Example:
            >>> import tempfile
            >>> app = ServiceApp(load_service_config(["server.backend=fake", f"server.jobs_dir={tempfile.mkdtemp()}"]))
            >>> app.load_models_async().join(60); app.health()["ready"]
            True
            >>> app.stop()
        """
        t = threading.Thread(target=self.load_models, name="api1-load", daemon=True)
        t.start()
        return t

    def _runner(self, req: MotionRequest, token: CancelToken, out_dir: Path, job_id: str, queue_s: float) -> MotionResult:
        if self.models is None:
            info = self.load_error or generation_failed("models are not loaded", stage="generation")
            return failed_result(req.request_id, info, job_id=job_id)
        return generate_motion(req, models=self.models, cancel=token, cfg=self.cfg, out_dir=out_dir,
                               job_id=job_id, queue_s=queue_s, remote=True)  # fmt: skip

    def stop(self) -> None:
        """Stop the job threads (queued/running jobs end CANCELLED); later POSTs get 503 SERVICE_UNAVAILABLE.

        Example:
            >>> import tempfile
            >>> app = ServiceApp(load_service_config(["server.backend=fake", f"server.jobs_dir={tempfile.mkdtemp()}"]))
            >>> app.load_models(); app.stop()
            >>> app.jobs.submit(MotionRequest(skill_id="s", target={"position": [1, 0, 1]})).code.value
            'SERVICE_UNAVAILABLE'
        """
        self.jobs.stop()

    # ------------------------------------------------------------------ endpoints
    def health(self) -> dict[str, Any]:
        """``/healthz`` body.

        Example:
            >>> import tempfile
            >>> app = ServiceApp(load_service_config(["server.backend=fake", f"server.jobs_dir={tempfile.mkdtemp()}"]))
            >>> h = app.health(); h["ready"], h["backend"], h["queue_depth"], h["http_500"]
            (False, 'fake', 0, 0)
            >>> app.stop()
        """
        running = self.jobs.get(self.jobs.running_id) if self.jobs.running_id else None
        return {
            "ready": self.models is not None, "models_loaded": self.models is not None, "backend": self.kind,
            "load_error": None if self.load_error is None else self.load_error.model_dump(mode="json"),
            "load_s": self.load_s, "load_timings": None if self.models is None else self.models.load_timings,
            "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "queue_depth": self.jobs.queue_depth,
            "running_job": self.jobs.running_id, "stopping": bool(running and running.stopping),
            "running_stage": None if running is None else running.token.last_stage,
            "deterministic": self.cfg.server.deterministic,
            "jobs": dict(self.jobs.counts), "http_500": self.http_counts[500], "uptime_s": time.time() - self.started,
            "version": SERVICE_VERSION, "pid": os.getpid(),
        }  # fmt: skip

    def skills(self) -> dict[str, Any]:
        """``/v1/skills`` body: generatable skills of the registry.

        Example:
            >>> import tempfile
            >>> app = ServiceApp(load_service_config(["server.backend=fake", f"server.jobs_dir={tempfile.mkdtemp()}"]))
            >>> "press_button_stand" in [s["skill_id"] for s in app.skills()["skills"]]
            True
            >>> app.stop()
        """
        from agentic_humanoids.motiongen.registry import load_registry

        reg = load_registry()
        out = []
        for s in reg.list(include_experimental=True):
            try:
                variant = skill_variant(s)
            except AHError:
                continue
            out.append({"skill_id": s.skill_id, "variant": variant, "status": s.status, "aliases": list(s.aliases),
                        "required_inputs": list(s.required_inputs), "agent_enabled": s.agent_enabled,
                        "description": (s.agent or {}).get("description")})  # fmt: skip
        return {"registry_version": reg.version, "skills": out}

    def submit(self, body: bytes) -> Response:
        """``POST /v1/motions:generate``: validate + pre-flight synchronously, then queue.

        Example:
            >>> import tempfile
            >>> app = ServiceApp(load_service_config(["server.backend=fake", f"server.jobs_dir={tempfile.mkdtemp()}"]))
            >>> status, _, data = app.submit(b'{"skill_id": "fly", "target": {"position": [1, 0, 1]}}')
            >>> status, json.loads(data)["error"]["code"]
            (422, 'UNKNOWN_SKILL')
            >>> app.stop()
        """
        req = parse_request(body)
        if isinstance(req, ErrorInfo):
            return _err(req)
        bad = check_request(req, cfg=self.cfg, backend=self.kind, remote=True)
        if bad is None:
            bad = preflight(req)  # the library's frame resolution + 037 reachability gate (ms)
        if bad is not None:
            return _err(bad, req.request_id)
        job = self.jobs.submit(req)
        if isinstance(job, ErrorInfo):
            return _err(job, req.request_id)
        return _json(202, {"job_id": job.job_id, "request_id": req.request_id, "state": job.state.value,
                           "links": {"status": f"/v1/jobs/{job.job_id}",
                                     "motion": f"/v1/jobs/{job.job_id}/motion.npz"}})  # fmt: skip

    def _motion(self, job_id: str) -> Response:
        job = self.jobs.get(job_id)
        if job is None:
            return _err(invalid_request(f"unknown job {job_id}", stage="request"), status=404)
        if job.state is not JobState.SUCCEEDED or job.result is None or not job.result.motion_path:
            return _err(invalid_request(f"job {job_id} is {job.state.value}; no motion", stage="request",
                                        detail={"state": job.state.value}), job.request.request_id, status=409)  # fmt: skip
        data = repo_path(job.result.motion_path).read_bytes()
        return 200, {"Content-Type": "application/octet-stream",
                     "Content-Disposition": f'attachment; filename="{job_id}_motion.npz"'}, data  # fmt: skip

    def handle(self, method: str, path: str, body: bytes) -> Response:
        """Route one request -> ``(status, headers, body)``; never raises (unexpected exceptions -> 500 INTERNAL, counted).

        Example:
            >>> import tempfile
            >>> app = ServiceApp(load_service_config(["server.backend=fake", f"server.jobs_dir={tempfile.mkdtemp()}"]))
            >>> status, headers, body = app.handle("GET", "/nope", b"")
            >>> status, headers["Content-Type"], json.loads(body)["error"]["code"]
            (404, 'application/json', 'INVALID_REQUEST')
            >>> app.stop()
        """
        try:
            res = self._route(method, path.split("?", 1)[0], body)
        except Exception as exc:  # noqa: BLE001
            info = internal_error(f"{type(exc).__name__}: {str(exc)[:300]}", stage="request")
            log_event(_LOG, "error", "handler crashed", method=method, path=path, error=info.model_dump(mode="json"))
            res = _err(info, status=500)
        self.http_counts[res[0]] += 1
        return res

    def _route(self, method: str, path: str, body: bytes) -> Response:
        if path == "/healthz" and method == "GET":
            return _json(200, self.health())
        if path == "/v1/skills" and method == "GET":
            return _json(200, self.skills())
        if path == "/v1/motions:generate":
            return self.submit(body) if method == "POST" else _err(invalid_request("use POST"), status=405)
        m = _JOB_RE.match(path)
        if m is None:
            return _err(invalid_request(f"no route {method} {path}", stage="request"), status=404)
        jid, npz = m.group(1), m.group(2)
        if npz:
            return self._motion(jid) if method == "GET" else _err(invalid_request("use GET"), status=405)
        if method == "GET":
            job = self.jobs.get(jid)
        elif method == "DELETE":
            job = self.jobs.cancel(jid)
        else:
            return _err(invalid_request("use GET or DELETE"), status=405)
        if job is None:
            return _err(invalid_request(f"unknown job {jid}", stage="request"), status=404)
        return _json(200, job.to_json())


def make_http_server(app: ServiceApp, host: str | None = None, port: int | None = None) -> ThreadingHTTPServer:
    """Bind a ``ThreadingHTTPServer`` for ``app`` (port 0 = free port; read it from ``server.server_address``).

    Only loopback addresses are accepted (``ValueError`` otherwise), whether they come from ``host`` or the config.

    Example:
        >>> import tempfile
        >>> app = ServiceApp(load_service_config(["server.backend=fake", f"server.jobs_dir={tempfile.mkdtemp()}"]))
        >>> httpd = make_http_server(app, port=0); httpd.server_address[1] > 0
        True
        >>> httpd.server_close()
        >>> make_http_server(app, host="0.0.0.0", port=0)
        Traceback (most recent call last):
        ...
        ValueError: refusing to bind '0.0.0.0': localhost only (127.0.0.1, localhost, ::1); the service has no auth
        >>> app.stop()
    """
    bind_host = check_local_host(host or app.cfg.server.host)
    max_body = app.cfg.server.max_body_bytes

    class Handler(BaseHTTPRequestHandler):
        server_version = "api1-motiongen/1"

        def _do(self) -> None:
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                n = -1
            if n < 0 or n > max_body:
                status, headers, data = _err(invalid_request(f"body length {n} not in [0, {max_body}]",
                                                             stage="request"), status=413)  # fmt: skip
                self.close_connection = True
            else:
                body = self.rfile.read(n) if n else b""
                status, headers, data = app.handle(self.command, self.path, body)
            self.send_response(status)
            for k, v in headers.items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        do_GET = do_POST = do_DELETE = do_PUT = do_PATCH = _do  # noqa: N815

        def log_message(self, fmt: str, *args: Any) -> None:  # route access log to our JSONL logger
            _LOG.debug("http %s", fmt % args)

    httpd = ThreadingHTTPServer((bind_host, app.cfg.server.port if port is None else port), Handler)
    httpd.daemon_threads = True
    return httpd
