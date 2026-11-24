"""HTTP client for API-1 (issue 047.3): ``generate_motion(MotionRequest) -> MotionResult`` from any env (sonic: py3.11).

Same call shape as the in-process library (:func:`.api.generate_motion`), backed by the localhost job service. Imports
only ``httpx`` and the pure-python schemas (no torch / jax). Behaviour:

* ``submit`` -> job id; ``wait`` polls ``GET /v1/jobs/{id}`` with exponential back-off (initial 0.2 s, x1.5, capped at
  2 s), then downloads ``motion.npz`` into ``client.download_dir/<request_id>/`` and checks it with the 008 loader.
  ``motion_path`` of the returned result is repo-relative when the download folder is inside the repo (absolute
  otherwise); :func:`local_motion_path` resolves either.
* Server not reachable -> ``FAILED`` + ``SERVICE_UNAVAILABLE`` within ``connect_timeout_s`` (default 2 s).
* Client deadline (``timeout_s`` arg, else ``request.timeout_s`` + grace, else the config default) -> ``TIMED_OUT`` +
  ``TIMEOUT``; the client also sends ``DELETE`` so the server stops the job.
* Nothing is raised across the API boundary; every outcome is a ``MotionResult``.

Example:
    >>> c = MotionGenClient("http://127.0.0.1:9", connect_timeout_s=0.5)     # nothing listens on port 9
    >>> r = c.generate_motion({"skill_id": "press_button", "target": {"position": [1.5, 0, 1.1]}})
    >>> r.state.value, r.error.code.value, r.error.retryable
    ('FAILED', 'SERVICE_UNAVAILABLE', True)
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import httpx

from agentic_humanoids.common.errors import (
    ErrorInfo,
    generation_failed,
    internal_error,
    service_unavailable,
    timeout_error,
)
from agentic_humanoids.schemas import load_npz
from agentic_humanoids.schemas.api import JobState, MotionRequest, MotionResult

from .config import ClientCfg, load_service_config, repo_path, repo_relative
from .errors import failed_result
from .validation import parse_request

__all__ = ["MotionGenClient", "generate_motion", "local_motion_path"]


class MotionGenClient:
    """Blocking + async-style client of the API-1 job service.

    Example (``httpx.MockTransport`` stands in for the server; against a real one pass only ``base_url``):
        >>> import httpx
        >>> def server(request):   # POST -> 202 + job id; GET job -> already FAILED
        ...     if request.method == "POST":
        ...         return httpx.Response(202, json={"job_id": "0123456789ab", "request_id": "r1", "state": "QUEUED"})
        ...     return httpx.Response(200, json={"job_id": "0123456789ab", "state": "FAILED", "result": {
        ...         "request_id": "r1", "state": "FAILED", "error": {"code": "NO_FEASIBLE_CANDIDATE", "message": "m",
        ...                                                         "stage": "rank"}}})
        >>> with MotionGenClient("http://api1.test", transport=httpx.MockTransport(server)) as c:
        ...     r = c.generate_motion({"request_id": "r1", "skill_id": "press_button", "target": {"position": [1.5, 0, 1.1]}})
        >>> r.state.value, r.error.code.value, r.request_id
        ('FAILED', 'NO_FEASIBLE_CANDIDATE', 'r1')

    Args:
        base_url: service URL (default ``client.base_url`` = ``http://127.0.0.1:8765``).
        timeout_s: default client deadline per ``generate_motion``/``wait`` call.
        poll_s: initial poll interval (back-off x``poll_factor`` up to ``poll_max_s``).
        connect_timeout_s: TCP connect timeout (server down -> SERVICE_UNAVAILABLE within it).
        download_dir: where motions are written (repo-relative or absolute).
        transport: optional ``httpx`` transport (tests use ``httpx.MockTransport``).
    """

    def __init__(self, base_url: str | None = None, timeout_s: float | None = None, poll_s: float | None = None, *,
                 connect_timeout_s: float | None = None, download_dir: str | os.PathLike | None = None,
                 transport: httpx.BaseTransport | None = None, cfg: ClientCfg | None = None):  # fmt: skip
        self.cfg = cfg or load_service_config().client
        self.base_url = (base_url or os.environ.get("AH_MOTIONGEN_URL") or self.cfg.base_url).rstrip("/")
        self.timeout_s = timeout_s
        self.poll_s = poll_s or self.cfg.poll_initial_s
        self.connect_timeout_s = connect_timeout_s or self.cfg.connect_timeout_s
        self.download_dir = repo_path(download_dir or self.cfg.download_dir)
        to = httpx.Timeout(self.cfg.request_timeout_s, connect=self.connect_timeout_s)
        self._http = httpx.Client(base_url=self.base_url, timeout=to, transport=transport, trust_env=False)

    # ------------------------------------------------------------------ plumbing
    def close(self) -> None:
        """Close the HTTP connection pool.

        Example:
            >>> c = MotionGenClient("http://127.0.0.1:9"); c.close(); c._http.is_closed
            True
        """
        self._http.close()

    def __enter__(self) -> MotionGenClient:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _call(self, method: str, path: str, **kw: Any) -> httpx.Response | ErrorInfo:
        try:
            return self._http.request(method, path, **kw)
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            return service_unavailable(f"motiongen service not reachable at {self.base_url}: {type(exc).__name__}",
                                       stage="client", detail={"url": self.base_url, "reason": "connect"})  # fmt: skip
        except httpx.HTTPError as exc:
            return service_unavailable(f"HTTP error talking to {self.base_url}: {type(exc).__name__}: {exc}",
                                       stage="client", detail={"url": self.base_url, "reason": "transport"})  # fmt: skip

    @staticmethod
    def _body(resp: httpx.Response) -> dict[str, Any] | ErrorInfo:
        try:
            d = resp.json()
        except ValueError:
            return internal_error(f"non-JSON response (HTTP {resp.status_code})", stage="client",
                                  detail={"status": resp.status_code, "body": resp.text[:200]})  # fmt: skip
        return d if isinstance(d, dict) else internal_error("response is not a JSON object", stage="client")

    def _error_result(self, resp: httpx.Response, request_id: str) -> MotionResult:
        d = self._body(resp)
        if isinstance(d, ErrorInfo):
            return failed_result(request_id, d)
        try:
            if d.get("result") is not None:
                return MotionResult.model_validate(d["result"])
            return failed_result(request_id, ErrorInfo.model_validate(d["error"]))
        except Exception:  # noqa: BLE001
            return failed_result(request_id, internal_error(f"unexpected error body (HTTP {resp.status_code})",
                                                            stage="client", detail={"body": str(d)[:300]}))  # fmt: skip

    def _json_get(self, path: str) -> dict[str, Any] | ErrorInfo:
        resp = self._call("GET", path)
        if isinstance(resp, ErrorInfo):
            return resp
        d = self._body(resp)
        if not isinstance(d, ErrorInfo) and resp.status_code >= 400 and "error" in d:
            return ErrorInfo.model_validate(d["error"])
        return d

    # ------------------------------------------------------------------ endpoints
    def health(self) -> dict[str, Any] | ErrorInfo:
        """``GET /healthz`` (``{"ready": bool, "queue_depth": int, ...}``) or the transport error.

        Example:
            >>> MotionGenClient("http://127.0.0.1:9", connect_timeout_s=0.5).health().code.value   # nothing on port 9
            'SERVICE_UNAVAILABLE'
        """
        return self._json_get("/healthz")

    def skills(self) -> dict[str, Any] | ErrorInfo:
        """``GET /v1/skills`` (``{"registry_version", "skills": [{"skill_id", "variant", ...}]}``) or the error.

        Example:
            >>> import httpx
            >>> t = httpx.MockTransport(lambda r: httpx.Response(200, json={"registry_version": "1", "skills": []}))
            >>> MotionGenClient("http://api1.test", transport=t).skills()["skills"]
            []
        """
        return self._json_get("/v1/skills")

    def status(self, job_id: str) -> dict[str, Any] | ErrorInfo:
        """``GET /v1/jobs/{id}`` body (``state``/``status``, ``result``) or an error (unknown job -> INVALID_REQUEST).

        Example:
            >>> import httpx
            >>> t = httpx.MockTransport(lambda r: httpx.Response(404, json={"error": {
            ...     "code": "INVALID_REQUEST", "message": "unknown job 0123456789ab", "stage": "request"}}))
            >>> MotionGenClient("http://api1.test", transport=t).status("0123456789ab").code.value
            'INVALID_REQUEST'
        """
        return self._json_get(f"/v1/jobs/{job_id}")

    def cancel(self, job_id: str) -> dict[str, Any] | ErrorInfo:
        """``DELETE /v1/jobs/{id}``: cancel (no-op for finished jobs); returns the job body or the error.

        Example:
            >>> import httpx
            >>> t = httpx.MockTransport(lambda r: httpx.Response(200, json={"job_id": "0123456789ab", "state": "CANCELLED"}))
            >>> MotionGenClient("http://api1.test", transport=t).cancel("0123456789ab")["state"]
            'CANCELLED'
        """
        resp = self._call("DELETE", f"/v1/jobs/{job_id}")
        return resp if isinstance(resp, ErrorInfo) else self._body(resp)

    def submit(self, req: MotionRequest | dict[str, Any]) -> str | MotionResult:
        """``POST /v1/motions:generate``: returns the job id, or a FAILED ``MotionResult`` (bad request, unreachable
        target, unknown skill, server down). Invalid requests are refused locally, without a round trip.

        Example:
            >>> c = MotionGenClient("http://127.0.0.1:9", connect_timeout_s=0.5)
            >>> c.submit({"request_id": "r1", "skill_id": "press_button", "target": {"position": [1, 0]}}).error.code.value
            'INVALID_REQUEST'
            >>> c.submit({"request_id": "r2", "skill_id": "press_button", "target": {"position": [1, 0, 1]}}).error.code.value
            'SERVICE_UNAVAILABLE'
        """
        try:
            parsed = parse_request(req)
            if isinstance(parsed, ErrorInfo):
                rid = req.get("request_id", "unknown") if isinstance(req, dict) else "unknown"
                return failed_result(str(rid), parsed)
            resp = self._call("POST", "/v1/motions:generate", json=parsed.model_dump(mode="json"))
            if isinstance(resp, ErrorInfo):
                return failed_result(parsed.request_id, resp)
            if resp.status_code != 202:
                return self._error_result(resp, parsed.request_id)
            d = self._body(resp)
            return d["job_id"] if isinstance(d, dict) and "job_id" in d else failed_result(
                parsed.request_id, internal_error("202 without job_id", stage="client"))
        except Exception as exc:  # noqa: BLE001 - never raise across the API boundary
            return failed_result("unknown", internal_error(f"client error: {type(exc).__name__}: {exc}", stage="client"))

    def download(self, job_id: str, result: MotionResult) -> MotionResult:
        """Fetch ``motion.npz`` to ``download_dir/<request_id>/motion.npz`` and validate it (008 loader).

        The returned ``motion_path`` is repo-relative when ``download_dir`` is inside the repo; the server's own path is
        kept in ``provenance.extra.server_motion_path``.

        Example (a non-npz payload is a GENERATION_FAILED result, not an exception):
            >>> import httpx, tempfile
            >>> t = httpx.MockTransport(lambda r: httpx.Response(200, content=b"not an npz"))
            >>> c = MotionGenClient("http://api1.test", transport=t, download_dir=tempfile.mkdtemp())
            >>> ok = MotionResult(request_id="r1", state="SUCCEEDED", motion_path="runs/x/motion.npz")
            >>> e = c.download("0123456789ab", ok).error; e.code.value, e.detail["substage"]
            ('GENERATION_FAILED', 'download')
        """
        resp = self._call("GET", f"/v1/jobs/{job_id}/motion.npz")
        if isinstance(resp, ErrorInfo):
            return failed_result(result.request_id, resp, job_id=job_id)
        if resp.status_code != 200:
            return self._error_result(resp, result.request_id)
        out = self.download_dir / result.request_id
        out.mkdir(parents=True, exist_ok=True)
        path = out / "motion.npz"
        tmp = out / f".{job_id}.npz.part"
        tmp.write_bytes(resp.content)
        os.replace(tmp, path)
        try:
            load_npz(path)
        except Exception as exc:  # noqa: BLE001 - a corrupt/invalid motion is a failed generation, not a crash
            return failed_result(result.request_id, generation_failed(
                f"downloaded motion failed the CanonicalMotion loader: {exc}", stage="client",
                detail={"substage": "download", "job_id": job_id}), job_id=job_id)  # fmt: skip
        extra = {**result.provenance.extra, "server_motion_path": result.motion_path, "service_url": self.base_url}
        return result.model_copy(update={"motion_path": repo_relative(path),
                                         "provenance": result.provenance.model_copy(update={"extra": extra})})  # fmt: skip

    def _deadline(self, timeout_s: float | None, req_timeout_s: float | None) -> float:
        if timeout_s is not None:
            return float(timeout_s)
        if req_timeout_s is not None:
            return float(req_timeout_s) + self.cfg.deadline_grace_s
        return float(self.timeout_s or self.cfg.default_timeout_s)

    def wait(self, job_id: str, *, timeout_s: float | None = None, request_id: str = "unknown",
             download: bool = True) -> MotionResult:  # fmt: skip
        """Poll until the job is terminal (back-off capped at ``poll_max_s``) or the client deadline passes; on the
        deadline the job is DELETEd and a TIMED_OUT / TIMEOUT result is returned.

        Example:
            >>> import httpx
            >>> t = httpx.MockTransport(lambda r: httpx.Response(200, json={"job_id": "0123456789ab", "state": "RUNNING"}))
            >>> r = MotionGenClient("http://api1.test", transport=t).wait("0123456789ab", timeout_s=0.3, request_id="r1")
            >>> r.state.value, r.error.code.value, r.error.detail["server_state"], r.request_id
            ('TIMED_OUT', 'TIMEOUT', 'RUNNING', 'r1')
        """
        try:
            t0 = time.monotonic()
            end = t0 + self._deadline(timeout_s, None)
            delay = self.poll_s
            last_state = None
            while True:
                st = self.status(job_id)
                if isinstance(st, ErrorInfo):
                    if st.code.value != "SERVICE_UNAVAILABLE" or st.detail.get("reason") == "connect":
                        return failed_result(request_id, st, job_id=job_id)
                else:
                    last_state = st.get("state")
                    if last_state in {s.value for s in JobState if s.terminal}:
                        res = MotionResult.model_validate(st["result"])
                        if res.state is JobState.SUCCEEDED and download:
                            return self.download(job_id, res)
                        return res
                left = end - time.monotonic()
                if left <= 0:
                    self.cancel(job_id)
                    info = timeout_error(f"client deadline of {end - t0:.1f} s passed (job {last_state})", stage="client",
                                         detail={"job_id": job_id, "server_state": last_state,
                                                 "waited_s": round(time.monotonic() - t0, 3)})  # fmt: skip
                    return failed_result(request_id, info, state=JobState.TIMED_OUT, job_id=job_id)
                time.sleep(min(delay, left))
                delay = min(delay * self.cfg.poll_factor, self.cfg.poll_max_s)
        except Exception as exc:  # noqa: BLE001
            return failed_result(request_id, internal_error(f"client error: {type(exc).__name__}: {exc}",
                                                            stage="client"), job_id=job_id)  # fmt: skip

    def generate_motion(self, req: MotionRequest | dict[str, Any], *, timeout_s: float | None = None,
                        download: bool = True) -> MotionResult:  # fmt: skip
        """Submit + wait + download: the blocking API-1 call. Never raises.

        The request is parsed once, so a dict without ``request_id`` gets ONE generated id that the server job and every
        returned result (including a client-side TIMEOUT) share.

        Example:
            >>> import httpx
            >>> seen = []
            >>> def server(request):   # accepts the job, then it never finishes
            ...     if request.method == "POST":
            ...         seen.append(__import__("json").loads(request.content)["request_id"])
            ...         return httpx.Response(202, json={"job_id": "0123456789ab", "state": "QUEUED"})
            ...     return httpx.Response(200, json={"job_id": "0123456789ab", "state": "RUNNING"})
            >>> c = MotionGenClient("http://api1.test", transport=httpx.MockTransport(server))
            >>> r = c.generate_motion({"skill_id": "press_button", "target": {"position": [1.5, 0, 1.1]}}, timeout_s=0.3)
            >>> r.state.value, r.request_id == seen[0]
            ('TIMED_OUT', True)
        """
        parsed = parse_request(req)
        if isinstance(parsed, ErrorInfo):
            rid = req.get("request_id", "unknown") if isinstance(req, dict) else "unknown"
            return failed_result(str(rid)[:64] if rid else "unknown", parsed)
        job = self.submit(parsed)
        if isinstance(job, MotionResult):
            return job
        return self.wait(job, timeout_s=self._deadline(timeout_s, parsed.timeout_s), request_id=parsed.request_id,
                         download=download)  # fmt: skip


def generate_motion(req: MotionRequest | dict[str, Any], *, client: MotionGenClient | None = None,
                    base_url: str | None = None, timeout_s: float | None = None) -> MotionResult:  # fmt: skip
    """Module-level API-1 call over HTTP (same shape as the in-process ``generate_motion``).

    Example:
        >>> generate_motion({"skill_id": "press_button", "target": {"position": [1, 0, 1]}, "num_candidates": 99},
        ...                 base_url="http://127.0.0.1:9").error.detail["errors"][0]["loc"]
        'num_candidates'
    """
    if client is not None:
        return client.generate_motion(req, timeout_s=timeout_s)
    with MotionGenClient(base_url) as c:
        return c.generate_motion(req, timeout_s=timeout_s)


def local_motion_path(result: MotionResult) -> Path | None:
    """Absolute local path of a result's motion (``motion_path`` may be repo-relative or absolute).

    Example:
        >>> local_motion_path(MotionResult(request_id="r", state="SUCCEEDED", motion_path="runs/x/motion.npz")).name
        'motion.npz'
    """
    return None if result.motion_path is None else repo_path(result.motion_path)
