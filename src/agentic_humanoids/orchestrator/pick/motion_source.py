"""Where a pick's reach clip comes from (API-1 step-1 generation) and what text DreamControl got (wave6).

:class:`PickMotionSource` wraps the pick runtime's API-1 call (``dict -> MotionResult``; library or HTTP transport,
``configs/orchestrator_pick.yaml`` ``motion_source``). Every request of one pick goes through it:

* **Prompt.** :func:`pick_motion_prompt` reads the agent's ``SkillRequest.options["motion_prompt"]`` (the
  ``motion_prompt`` tool argument), validates it with API-1's own rules (:func:`agentic_humanoids.motiongen.prompt.
  request_prompt`: string, <= 200 characters, printable, a skill of ``configs/motiongen/prompt.yaml``) and, when the
  source generates live (``mode`` ``live`` / ``cache_first``), sends it as ``MotionRequest.options.prompt``: DreamControl
  then samples the reach from that text instead of the pick profile's own. With ``mode: bank_only`` it is recorded as
  NOT applied (the bank holds clips sampled with the profile's text) and the pick runs on the bank clip.
* **Fallback.** ``motion_source.fallback: bank_only`` re-requests ONCE from the pick bank (no prompt) when the live /
  cache_first request failed with a code in ``fallback_on`` (service down, timeout, generation failed); later requests
  of the same pick then go to the bank directly. ``fallback: none`` (default) keeps the failure. Either way
  :meth:`PickMotionSource.record` says which source served the clip; nothing falls back silently.
* **Latency + UI.** Each request is timed (client wall time and API-1's own ``timings.total_s``) and, with a UI event
  emitter on the runtime, announced by ``generation_status`` events (``stage`` ``requested`` -> ``done`` / ``failed``
  with the source, the text DreamControl got and the elapsed seconds), inside the agent's tool call.

Example (a stub API-1: the live request fails, the configured bank fallback serves the clip):
    >>> from agentic_humanoids.orchestrator.pick.config import SourceCfg
    >>> from agentic_humanoids.schemas.api import MotionResult, Provenance
    >>> def api1(req):
    ...     if req["options"]["mode"] == "live":
    ...         return MotionResult(request_id="r", state="FAILED", error={"code": "SERVICE_UNAVAILABLE", "message": "down"})
    ...     return MotionResult(request_id="r", state="SUCCEEDED", motion_path="m.npz",
    ...                         provenance=Provenance(prompt="a person stands in place, grabs the cup", extra={"source": "bank"}))
    >>> src = PickMotionSource(api1, SourceCfg(mode="live", transport="http", fallback="bank_only"), prompt="grab it gently")
    >>> res = src({"skill_id": "pick_side_table", "options": {"mode": "live", "variant": "stand"}})
    >>> rec = src.record(res); rec["source"], rec["requested_mode"], rec["fallback"]["error"], [c["mode"] for c in rec["calls"]]
    ('bank', 'live', 'SERVICE_UNAVAILABLE', ['live', 'bank_only'])
    >>> rec["text"], rec["prompt_sent"], rec["calls"][0]["prompt"]
    ('a person stands in place, grabs the cup', 'grab it gently', True)
"""

from __future__ import annotations

import time
from typing import Any, Callable

from agentic_humanoids.common.errors import AHError, make_error

__all__ = ["MOTION_PROMPT_OPTION", "pick_motion_prompt", "PickMotionSource", "motion_facts", "motion_record"]

#: ``SkillRequest.options`` key of the agent's text for DreamControl (the loop tool argument of the same name)
MOTION_PROMPT_OPTION = "motion_prompt"


def pick_motion_prompt(options: dict[str, Any] | None, skill_id: str, source_cfg: Any) -> tuple[str | None, dict[str, Any] | None]:
    """``(prompt to send, record)`` for a pick request's ``options["motion_prompt"]``.

    ``(None, None)`` without one. Raises ``AHError`` INVALID_REQUEST (``detail.field`` ``options.motion_prompt``, API-1's
    reason) for a prompt API-1 would refuse. With a bank-only source the prompt is not sent and the record says why.

    Example:
        >>> from agentic_humanoids.orchestrator.pick.config import SourceCfg
        >>> pick_motion_prompt({"motion_prompt": " a person  reaches out "}, "pick_side_table", SourceCfg(mode="live"))
        ('a person reaches out', {'prompt': 'a person reaches out', 'applied': True, 'reason': 'live generation (motion_source.mode live)'})
        >>> p, rec = pick_motion_prompt({"motion_prompt": "a person reaches out"}, "pick_side_table", SourceCfg())
        >>> p, rec["applied"], rec["reason"].split(":")[0]
        (None, False, 'motion_source.mode is bank_only')
        >>> try:
        ...     pick_motion_prompt({"motion_prompt": "x" * 300}, "pick_side_table", SourceCfg(mode="live"))
        ... except AHError as e:
        ...     e.info.detail["field"], e.info.detail["reason"]
        ('options.motion_prompt', 'too_long')
    """
    raw = (options or {}).get(MOTION_PROMPT_OPTION)
    if raw is None:
        return None, None
    from agentic_humanoids.motiongen.prompt import request_prompt

    try:
        text = request_prompt({"prompt": raw}, skill_id, "live")
    except AHError as e:
        raise AHError(make_error("INVALID_REQUEST", e.info.message.replace("options.prompt", MOTION_PROMPT_OPTION),
                                 stage="request", detail={**(e.info.detail or {}), "field": f"options.{MOTION_PROMPT_OPTION}"})) from e
    if not source_cfg.takes_prompt:
        return None, {"prompt": text, "applied": False,
                      "reason": "motion_source.mode is bank_only: the pick bank holds clips sampled with the profile's own text"}
    return text, {"prompt": text, "applied": True, "reason": f"live generation (motion_source.mode {source_cfg.mode})"}


class PickMotionSource:
    """API-1 calls of one pick: prompt, explicit bank fallback, timing, UI events (see module docstring).

    Args:
        api1: ``dict -> MotionResult`` (the pick runtime's API-1 call).
        source_cfg: ``PickConfig.motion_source``.
        prompt: the validated text to send as ``options.prompt`` (from :func:`pick_motion_prompt`), or None.
        emitter: optional UI :class:`~agentic_humanoids.common.events.EventEmitter`. skill / request_id: for the events.

    Example: see the module docstring.
    """

    def __init__(self, api1: Callable[[dict], Any], source_cfg: Any, prompt: str | None = None, *, emitter: Any = None,
                 skill: str = "pick", request_id: str | None = None) -> None:  # fmt: skip
        self.api1, self.sc, self.prompt = api1, source_cfg, prompt
        self.em, self.skill, self.request_id = emitter, skill, request_id
        self.calls: list[dict[str, Any]] = []
        self.fallback: dict[str, Any] | None = None

    def __call__(self, mreq: dict[str, Any]) -> Any:
        """One API-1 request of the pick (``mreq`` as the pick builds it); returns the ``MotionResult`` that serves.

        Example: see the module docstring.
        """
        if self.fallback is not None:  # this pick already fell back: the rest of its requests come from the bank too
            return self._call(self._bank(mreq), fallback=True)
        req = mreq
        if self.prompt and self.sc.takes_prompt:
            req = mreq | {"options": dict(mreq.get("options") or {}) | {"prompt": self.prompt}}
        res = self._call(req)
        err = getattr(res, "error", None)
        code = None if err is None else err.code.value
        if _ok(res) or self.sc.fallback != "bank_only" or self.sc.mode == "bank_only" or code not in set(self.sc.fallback_on):
            return res
        self.fallback = {"from_mode": self.sc.mode, "to_mode": "bank_only", "error": code,
                         "message": (err.message or "")[:200], "prompt_dropped": bool(self.prompt)}  # fmt: skip
        return self._call(self._bank(mreq), fallback=True)

    def record(self, final: Any) -> dict[str, Any]:
        """What served the pick (merged into ``provenance.extra.api1``): ``source`` (API-1's ``bank`` / ``cache`` /
        ``live``), ``requested_mode``, ``transport``, ``text`` (the text DreamControl sampled from; for a bank clip the
        profile text the bank was built with), ``prompt_source`` (``request`` = the agent's text, ``skill``),
        ``prompt_sent``, ``fallback`` (None or what failed), ``calls`` (per request: mode, state, source, error, client
        ``s``, API-1 ``server_total_s``) and ``generation_calls_s`` (their sum).

        Example: see the module docstring.
        """
        prov = getattr(final, "provenance", None)
        ex = (getattr(prov, "extra", None) or {}) if prov is not None else {}
        return {"source": ex.get("source"), "requested_mode": self.sc.mode, "transport": self.sc.transport,
                "text": getattr(prov, "prompt", None), "prompt_source": ex.get("prompt_source"),
                "prompt_sent": self.prompt if self.sc.takes_prompt else None, "fallback": self.fallback,
                "calls": list(self.calls), "generation_calls_s": round(sum(c["s"] for c in self.calls), 3)}  # fmt: skip

    # --- internals -------------------------------------------------------------------------------------------------
    @staticmethod
    def _bank(mreq: dict[str, Any]) -> dict[str, Any]:
        opts = {k: v for k, v in (mreq.get("options") or {}).items() if k != "prompt"}
        return mreq | {"options": opts | {"mode": "bank_only"}}

    def _call(self, req: dict[str, Any], fallback: bool = False) -> Any:
        mode = (req.get("options") or {}).get("mode")
        sent = (req.get("options") or {}).get("prompt")
        self._emit("requested", 0.0, mode=mode, text=sent, prompt_source="request" if sent else None, fallback=fallback)
        t0 = time.time()
        res = self.api1(req)
        dt = time.time() - t0
        prov = getattr(res, "provenance", None)
        ex = (getattr(prov, "extra", None) or {}) if prov is not None else {}
        err = getattr(res, "error", None)
        tim = getattr(res, "timings", None)
        state = getattr(getattr(res, "state", None), "value", None)
        self.calls.append({"mode": mode, "state": state, "source": ex.get("source"), "prompt": bool(sent),
                           "error": None if err is None else err.code.value, "fallback": fallback,
                           "job_id": getattr(res, "job_id", None), "s": round(dt, 3),
                           "server_total_s": None if tim is None or tim.total_s is None else round(float(tim.total_s), 3)})  # fmt: skip
        self._emit("done" if _ok(res) else "failed", dt, mode=mode, source=ex.get("source"),
                   text=getattr(prov, "prompt", None), prompt_source=ex.get("prompt_source"), state=state,
                   error_code=None if err is None else err.code.value, fallback=fallback)  # fmt: skip
        return res

    def _emit(self, stage: str, elapsed_s: float, **fields: Any) -> None:
        if self.em is None:
            return
        try:  # a UI event never breaks a pick
            self.em.emit("generation_status", skill=self.skill, stage=stage, elapsed_s=round(max(0.0, elapsed_s), 3),
                         request_id=self.request_id, **{k: v for k, v in fields.items() if v is not None})  # fmt: skip
        except Exception:  # noqa: BLE001
            pass


def motion_facts(extra: dict[str, Any]) -> dict[str, Any]:
    """What the model sees of a generated motion (wave6): the source that served (``live`` / ``cache`` / ``bank``), the
    text DreamControl sampled from, whether that text was the agent's ``motion_prompt``, and a bank fallback. Empty
    for skills without an API-1 motion.

    Example:
        >>> motion_facts({"api1": {"source": "live", "text": "a person grabs the cup", "prompt_source": "request"},
        ...                "motion_prompt": {"prompt": "a person grabs the cup", "applied": True, "reason": "live"}})
        {'source': 'live', 'text': 'a person grabs the cup', 'prompt_applied': True}
        >>> motion_facts({"api1": {"source": "bank", "fallback": {"error": "TIMEOUT"}}})["fallback_after"]
        'TIMEOUT'
        >>> motion_facts({"grasp_mode": "attach"})
        {}
    """
    a1 = extra.get("api1") if isinstance(extra.get("api1"), dict) else {}
    if not a1.get("source"):
        return {}
    out: dict[str, Any] = {"source": a1["source"], "text": a1.get("text")}
    rec = extra.get("motion_prompt")
    if isinstance(rec, dict):
        out["prompt_applied"] = bool(rec.get("applied"))
        if not rec.get("applied"):
            out["prompt_not_applied_reason"] = rec.get("reason")
    if a1.get("fallback"):
        out["fallback_after"] = (a1["fallback"] or {}).get("error")
    return {k: v for k, v in out.items() if v is not None}


def motion_record(extra: dict[str, Any]) -> dict[str, Any]:
    """``{"motion": ...}`` for ``SkillToolEnv.calls`` and the sort rows: :func:`motion_facts` plus the requested mode,
    the generation seconds and API-1's per-request latency; ``{}`` without an API-1 motion.

    Example:
        >>> motion_record({"api1": {"source": "live", "requested_mode": "live", "generation_s": 40.1,
        ...                          "calls": [{"mode": "live", "s": 40.0, "server_total_s": 38.2}]}})["motion"]["calls"]
        [{'mode': 'live', 's': 40.0, 'server_total_s': 38.2}]
    """
    facts = motion_facts(extra)
    if not facts:
        return {}
    a1 = extra["api1"]
    keep = ("mode", "state", "source", "error", "fallback", "s", "server_total_s")
    calls = [{k: c[k] for k in keep if k in c} for c in a1.get("calls") or []]
    return {"motion": facts | {"requested_mode": a1.get("requested_mode"), "generation_s": a1.get("generation_s"), "calls": calls}}


def _ok(res: Any) -> bool:
    return getattr(getattr(res, "state", None), "value", None) == "SUCCEEDED" and bool(getattr(res, "motion_path", None))
