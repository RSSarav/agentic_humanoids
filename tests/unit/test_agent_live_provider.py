"""Plug-and-play agent providers: the registry, the live Claude provider (stub client, no network) through API-3, and
the pipeline config that switches agent / perception / motion source."""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from agentic_humanoids.agent.llm.registry import make_provider
from agentic_humanoids.orchestrator.execute_instruction import execute_instruction
from agentic_humanoids.orchestrator.pipeline import (
    build_pipeline,
    load_pipeline_config,
    orchestrator_overrides,
)

DANCE = "dance_in_da_party_001__A464"


class StubClient:
    """Stands in for ``anthropic.Anthropic``: returns ``msg`` (or raises ``exc``) and records the request."""

    def __init__(self, msg=None, exc=None):
        self.msg, self.exc, self.requests = msg, exc, []
        self.beta = NS(messages=NS(create=self._create))
        self.messages = NS(create=self._create)

    def _create(self, **kw):
        self.requests.append(kw)
        if self.exc is not None:
            raise self.exc
        return self.msg


def _msg(blocks, stop_reason="tool_use", stop_details=None):
    return NS(content=blocks, stop_reason=stop_reason, stop_details=stop_details, model="claude-fable-5-2",
              usage=NS(input_tokens=1200, output_tokens=60), to_dict=lambda: {}, _request_id="req_test")  # fmt: skip


def _plan(*steps):
    return NS(type="tool_use", name="plan_sequence", input={"steps": list(steps), "assumptions": [], "rationale": ""})


def _run(instruction, client):
    p = build_pipeline(load_pipeline_config(["agent.provider=claude"]), fake=True)
    p.orch.sim.place_button([0.47, -0.17, 0.97], 0.0)
    cfg = p.agent_cfg().model_copy(update={"provider_kwargs": {"client": client}})
    return execute_instruction(instruction, None, p.runtime(), cfg)


def test_registry_rejects_unknown_and_non_clients(monkeypatch):
    from agentic_humanoids.agent.llm import registry

    with pytest.raises(ValueError, match="unknown agent provider"):
        make_provider("no_such_provider")
    monkeypatch.setitem(registry._PROVIDERS, "not_a_client", lambda **kw: object())
    with pytest.raises(TypeError, match="does not implement LLMClient"):
        make_provider("not_a_client")


def test_live_provider_drives_api3_end_to_end_on_the_fake():
    client = StubClient(_msg([_plan({"step_id": "s1", "skill_id": "play_motion", "object_id": None, "motion": DANCE,
                                     "slow_down_factor": 1.0, "depends_on": [], "rationale": ""})]))  # fmt: skip
    r = _run("Dance", client)
    assert r.status.value == "SUCCEEDED", r.errors
    assert [(d.skill_id, d.motion) for d in r.decisions] == [("play_motion", DANCE)]
    assert r.provenance.provider == "claude" and r.provenance.extra["agent_source"] == "claude (live)"
    assert r.provenance.extra["mode"] == "live"
    req = client.requests[0]
    assert req["model"] == "claude-fable-5-2" and req["tool_choice"] == {"type": "auto"} and "temperature" not in req
    assert req["system"] and [m["role"] for m in req["messages"]] == ["user"]
    assert {t["name"] for t in req["tools"]} >= {"plan_sequence"} and all("input_schema" in t for t in req["tools"])
    assert req["fallbacks"] == "default"


def test_refusal_is_an_invalid_agent_output_not_a_crash():
    r = _run("Dance", StubClient(_msg([], stop_reason="refusal", stop_details=NS(category="cyber"))))
    assert r.status.value == "ERROR" and r.errors[-1].code.value == "AGENT_INVALID_OUTPUT"


def test_api_failure_maps_to_service_unavailable():
    r = _run("Dance", StubClient(exc=RuntimeError("connection reset")))
    assert r.errors[-1].code.value == "SERVICE_UNAVAILABLE"


def test_pipeline_switches():
    pc = load_pipeline_config(["perception.backend=oracle", "motion.source=api1", "motion.num_candidates=4"])
    ov = orchestrator_overrides(pc)
    assert ov[0] == "regrounding.motion_source=api1" and "api1.num_candidates=4" in ov and "api1.mode=live" in ov
    with pytest.raises(ValueError, match="needs the Isaac camera"):
        build_pipeline(pc, fake=True)
    full = load_pipeline_config(path="configs/pipeline_full.yaml")
    assert (full.agent.provider, full.perception.backend, full.motion.source) == ("claude", "oracle", "api1")
