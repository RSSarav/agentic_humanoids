"""CPU demo episodes for the UI (ticket M8): a colour sort on the pure-Python world, written as a real run folder.

The run goes through the real emit path: :class:`~agentic_humanoids.agent.loop.AgentLoop` with a strict
:class:`~agentic_humanoids.common.events.EventEmitter` writing ``<out>/events.jsonl``, on
:class:`DemoSortWorld`, which is ``agent.fake_sort.FakeSortExecutor`` (no physics, no motion) plus the skill-level
events API-2 emits in Isaac runs (``skill_start``, ``detector_status``, ``skill_result``), marked
``why.executor = "fake_sort"``. Tool results are exactly the parent's, so a recorded by-hash cassette still replays.

Scenarios (:data:`SCENARIOS`):

* ``out_of_reach`` - 3 cubes; the first place into ``bucket_green`` fails once with ``TARGET_UNREACHABLE`` /
  failure mode ``out_of_reach`` (an injected failure: the fake world has no reach model) and the cube stays in the
  hand; the policy re-perceives and retries, which succeeds. Provider: :class:`NarratedSortPolicy`, the deterministic
  ``SortPolicyProvider`` test double with one templated sentence per decision (not a model).
* ``claude_replay`` - the recorded live Claude run ``tests/fixtures/agent/loop_sort_claude_cli.jsonl`` (model
  ``claude-haiku-5-5``, place into ``bucket_green`` fails once with ``TRACKING_FAULT``; the model calls ``get_state``
  and retries), replayed by hash, so the "why?" text is the model's own.

Example:
    >>> import tempfile
    >>> out = Path(tempfile.mkdtemp()) / "demo"
    >>> s = run_demo_episode(out, "out_of_reach")
    >>> s["status"], s["n_sorted"], s["n_failures"], (out / "events.jsonl").exists()
    ('done', 3, 1, True)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from agentic_humanoids.agent.fake_sort import PICK, PLACE, FakeSortExecutor, InjectedFailure
from agentic_humanoids.agent.llm.base import LLMResponse
from agentic_humanoids.agent.llm.mock_loop import SortPolicyProvider
from agentic_humanoids.agent.loop import ToolResult

__all__ = ["SCENARIOS", "DemoSortWorld", "NarratedSortPolicy", "run_demo_episode"]

#: name -> instruction, injected failure (skill, object, error code, message), its failure mode, provider
SCENARIOS: dict[str, dict[str, Any]] = {
    "out_of_reach": {
        "instruction": "Sort the cubes into the buckets by colour.",
        "failure": ("place", "bucket_green", "TARGET_UNREACHABLE",
                    "out_of_reach: no arm pose puts the held cube over bucket_green's opening from this stance; "
                    "the cube is still in the hand"),
        "failure_mode": "out_of_reach",
        "provider": "narrated_mock_loop",
    },
    "claude_replay": {
        "instruction": "Sort the cubes into the buckets by colour.",
        "failure": ("place", "bucket_green", None, None),  # FakeSortExecutor's default TRACKING_FAULT, as recorded
        "failure_mode": "missed_opening",
        "provider": "replay",
        "cassette": "tests/fixtures/agent/loop_sort_claude_cli.jsonl",
    },
}  # fmt: skip


class DemoSortWorld(FakeSortExecutor):
    """``FakeSortExecutor`` that also emits API-2-style skill events through ``ui_events`` (an ``EventEmitter``).

    ``failure_modes`` maps an object id to the failure mode reported when a skill on it fails (else
    ``precondition`` for ``INVALID_REQUEST``, the error code otherwise).

    Example:
        >>> from agentic_humanoids.common.events import EventEmitter, MemorySink
        >>> w = DemoSortWorld(); w.ui_events = EventEmitter(MemorySink(), "r", strict=True)
        >>> w.run_skill("place", "bucket_red").error_code
        'INVALID_REQUEST'
        >>> [(e.kind, getattr(e, "failure_mode", None)) for e in w.ui_events.sink.events]
        [('skill_start', None), ('detector_status', None), ('skill_result', 'precondition')]
    """

    def __init__(self, *args: Any, failure_modes: dict[str, str] | None = None, **kw: Any) -> None:
        super().__init__(*args, **kw)
        self.failure_modes = dict(failure_modes or {})
        self.ui_events: Any = None
        self.grasp_mode = "attach (pure-Python world: no physics)"

    def run_skill(self, skill_id: str, object_id: str | None, arguments: dict[str, Any] | None = None) -> ToolResult:
        """The parent's result, unchanged, wrapped in ``skill_start`` / ``detector_status`` / ``skill_result`` events.

        Example: see the class docstring.
        """
        em = self.ui_events
        if em is None or skill_id not in (PICK, PLACE):
            return super().run_skill(skill_id, object_id, arguments)
        rid = f"{em.current_call or 'call'}_{skill_id}"
        held_before = self.holding
        em.emit("skill_start", request_id=rid, skill=skill_id, object_id=object_id)
        t0 = time.monotonic()
        res = super().run_skill(skill_id, object_id, arguments)
        dt = round(time.monotonic() - t0, 4)
        if skill_id == PICK:
            em.emit("detector_status", name="pick", subject=object_id, passed=res.ok, request_id=rid,
                    value={"holding": self.holding})  # fmt: skip
        else:
            cube = held_before
            em.emit("detector_status", name="container", subject=cube, passed=res.ok, request_id=rid,
                    value={"container": object_id, "inside": res.ok, "holding": self.holding})  # fmt: skip
        mode = None
        if not res.ok:
            mode = self.failure_modes.get(object_id or "") if res.error_code != "INVALID_REQUEST" else "precondition"
            mode = mode or (res.error_code or "failed").lower()
        em.emit("skill_result", request_id=rid, skill=skill_id, status="SUCCEEDED" if res.ok else "ERROR",
                error_code=res.error_code, message=res.message, failure_mode=mode, duration_s=dt,
                metrics={"success": res.ok, "holding_after": self.holding}, grasp_mode=self.grasp_mode,
                why={"executor": "fake_sort", "motion_source": "none (pure-Python world, no motion)",
                     "handler": "DemoSortWorld.run_skill -> FakeSortExecutor"})  # fmt: skip
        return res


def _tool_context(messages: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, dict[str, Any], dict[str, str]]:
    """(last tool message as {name, ok, error_code, message}, last reported state, object colours) of a transcript."""
    last: dict[str, Any] | None = None
    state: dict[str, Any] = {"holding": None, "placed": {}}
    colors: dict[str, str] = {}
    for m in messages:
        content = m.get("content") or ""
        if m["role"] == "user" and "<scene_graph>" in content:
            g = json.loads(content.split("<scene_graph>")[1].split("</scene_graph>")[0])
            colors.update({o["object_id"]: o.get("color") for o in g["objects"]})
        elif m["role"] == "tool":
            r = json.loads(content)
            last = {"name": m["name"], "ok": r.get("ok"), "error_code": r.get("error_code"), "message": r.get("message")}
            state = r.get("data", {}).get("state", state)
    return last, state, colors


class NarratedSortPolicy(SortPolicyProvider):
    """``SortPolicyProvider`` (deterministic test double) that also writes one templated sentence per decision, so a
    demo run has text behind the UI's "why?" toggle. Not a model; the run's meta says so.

    Example:
        >>> from agentic_humanoids.agent.loop import AgentLoop
        >>> from agentic_humanoids.common.events import EventEmitter, MemorySink
        >>> em = EventEmitter(MemorySink(), "r", strict=True)
        >>> _ = AgentLoop(NarratedSortPolicy(), events=em).run("sort", FakeSortExecutor())
        >>> [e.text for e in em.sink.events if e.kind == "agent_text"][0]
        'The hand is free and cube_red is still on the table, so I will pick it up next.'
    """

    name = "narrated_mock_loop"
    model = "narrated-mock-loop-v1"

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], *a: Any, **k: Any) -> LLMResponse:
        """The parent's tool call plus a sentence explaining it (see class docstring)."""
        resp = super().complete(messages, tools, *a, **k)
        call = resp.tool_calls[0]
        last, state, colors = _tool_context(messages)
        held, oid = state.get("holding"), call.arguments.get("object_id")
        if call.name == "perceive" and last and not last["ok"]:
            text = (f"{last['name']} failed with {last['error_code']}: {last['message']}. "
                    "I will look at the scene again before deciding what to do.")  # fmt: skip
        elif call.name == PLACE and last and last["name"] == "perceive":
            text = f"The new scene still shows {held} in my hand and {oid} where it was, so I will retry the place."
        elif call.name == PLACE:
            text = f"I am holding {held}; {oid} is the {colors.get(oid)} bucket, so it goes there."
        elif call.name == PICK:
            text = f"The hand is free and {oid} is still on the table, so I will pick it up next."
        elif call.name == "done":
            text = "Every cube is in the bucket of its colour, so the sort is complete."
        else:
            text = f"Next: {call.name}."
        return resp.model_copy(update={"text": text, "raw": {**(resp.raw or {}), "text": text}})


def run_demo_episode(out_dir: str | Path, scenario: str = "out_of_reach") -> dict[str, Any]:
    """Run one scenario of :data:`SCENARIOS` into ``out_dir`` (``events.jsonl`` + ``meta.json``, replacing any
    earlier ``events.jsonl``); returns the meta dict.

    Example: see the module docstring.
    """
    from agentic_humanoids.agent.llm.replay import ReplayProvider
    from agentic_humanoids.agent.loop import AgentLoop
    from agentic_humanoids.agent.loop_config import load_loop_config
    from agentic_humanoids.common.events import EventEmitter, check_invariants, read_events
    from agentic_humanoids.common.runs import repo_root

    sc = SCENARIOS[scenario]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "events.jsonl").unlink(missing_ok=True)
    cfg = load_loop_config()
    skill, obj, code, msg = sc["failure"]
    fail = InjectedFailure(skill, obj, **({"error_code": code} if code else {}), **({"message": msg} if msg else {}))
    env = DemoSortWorld(cfg.fake_sort, failures=[fail], failure_modes={obj: sc["failure_mode"]})
    if sc["provider"] == "replay":
        provider: Any = ReplayProvider(cassette=repo_root() / sc["cassette"], mode="by_hash", model=cfg.request_model)
    else:
        provider = NarratedSortPolicy()
    em = EventEmitter.for_run(out, run_id=out.name, strict=True)
    env.ui_events = em
    res = AgentLoop(provider, cfg=cfg, events=em).run(sc["instruction"], env)
    em.close()
    evs = read_events(out)
    v = env.verdict()
    meta = {"scenario": scenario, "generator": "agentic_humanoids.ui.demo_episode.run_demo_episode",
            "env": "DemoSortWorld = agent.fake_sort.FakeSortExecutor (pure Python, no physics, no motion) + skill events",
            "provider": sc["provider"], "cassette": sc.get("cassette"), "instruction": sc["instruction"],
            "injected_failure": {"skill": skill, "object_id": obj, "error_code": fail.error_code,
                                 "failure_mode": sc["failure_mode"]},
            "status": res.status, "n_tool_calls": res.n_tool_calls, "n_failures": res.n_failures,
            "n_sorted": v["n_sorted"], "n_events": len(evs), "invariants": check_invariants(evs) or "ok"}  # fmt: skip
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta
