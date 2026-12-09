"""Closed agent tool loop on the pure-Python colour-sort world (ticket M0f).

Covers: the mock provider solves the 3-cube sort; an injected place failure is retried (once) or reported (persistent);
ids are never rewritten (an invented id is rejected, valid ids reach the executor verbatim); every budget limit stops a
runaway loop; record -> by-hash replay is exact; the recorded live ``claude -p`` cassette replays; ``derive_tools``;
the ``claude_cli`` provider with a stub runner. The live CLI test is marked ``llm`` and opt-in (``AH_LIVE_LLM=1``).
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

import pytest

from agentic_humanoids.agent.fake_sort import FakeSortExecutor, InjectedFailure
from agentic_humanoids.agent.llm.base import LLMResponse, ToolCall
from agentic_humanoids.agent.llm.claude_cli import ClaudeCliProvider
from agentic_humanoids.agent.llm.mock_loop import SortPolicyProvider
from agentic_humanoids.agent.llm.registry import make_provider
from agentic_humanoids.agent.llm.replay import RecordingProvider, ReplayProvider, write_cassette
from agentic_humanoids.agent.loop import AgentLoop, ToolEnv
from agentic_humanoids.agent.loop_config import LoopBudget, load_loop_config
from agentic_humanoids.agent.semantics import load_agent_registry
from agentic_humanoids.agent.tools import derive_tools, validate_tool_schemas
from agentic_humanoids.common.errors import AHError, ErrorCode, timeout_error
from agentic_humanoids.schemas import SceneGraph

ROOT = Path(__file__).resolve().parents[2]
CASSETTE = ROOT / "tests" / "fixtures" / "agent" / "loop_sort_claude_cli.jsonl"
INSTR = "Sort the cubes into the buckets by colour."


class Scripted:
    """Provider double that returns a fixed sequence of responses (the last one repeats)."""

    name, model = "scripted", "scripted-v1"

    def __init__(self, responses: list[LLMResponse]):
        self.responses, self.n = responses, 0

    def complete(self, messages, tools, images=None, temperature=0.0, seed=None, *, model=None, metadata=None):
        r = self.responses[min(self.n, len(self.responses) - 1)]
        self.n += 1
        return r


def call(name: str, **args: Any) -> LLMResponse:
    return LLMResponse(tool_calls=[ToolCall(name=name, arguments=args)])


def pairs(res) -> list[tuple[str, Any, bool]]:
    return [(s.name, s.arguments.get("object_id"), s.result.ok) for s in res.steps]


# --- the sort -----------------------------------------------------------------------------------------------------
def test_fake_executor_is_a_tool_env():
    assert isinstance(FakeSortExecutor(), ToolEnv)


def test_mock_provider_solves_three_cube_sort():
    env = FakeSortExecutor()
    res = AgentLoop(SortPolicyProvider()).run(INSTR, env)
    assert (res.status, res.stop_reason) == ("done", "done")
    assert env.verdict() == {"per_cube": {"cube_red": "correct", "cube_green": "correct", "cube_blue": "correct"},
                             "n_sorted": 3, "n_cubes": 3, "success": True}  # fmt: skip
    assert pairs(res) == [
        ("pick_side_table", "cube_red", True), ("place", "bucket_red", True),
        ("pick_side_table", "cube_green", True), ("place", "bucket_green", True),
        ("pick_side_table", "cube_blue", True), ("place", "bucket_blue", True), ("done", None, True),
    ]  # fmt: skip
    assert res.n_failures == 0 and res.n_tool_calls == 7
    pick_results = [s.result for s in res.steps if s.name == "pick_side_table"]
    assert all(r.data["grasp_mode"] == "attach" for r in pick_results)  # attachment grasp disclosed


def test_injected_place_failure_is_retried_after_reperceive():
    env = FakeSortExecutor(failures=[InjectedFailure("place", "bucket_green")])
    res = AgentLoop(SortPolicyProvider()).run(INSTR, env)
    assert res.status == "done" and env.verdict()["success"]
    p = pairs(res)
    i = p.index(("place", "bucket_green", False))
    assert p[i + 1] == ("perceive", None, True) and p[i + 2] == ("place", "bucket_green", True)
    assert res.n_failures == 1 and res.steps[i].result.error_code == "TRACKING_FAULT"


def test_persistent_place_failure_is_reported():
    env = FakeSortExecutor(failures=[InjectedFailure("place", "bucket_green", times=10)])
    res = AgentLoop(SortPolicyProvider()).run(INSTR, env)
    assert (res.status, res.stop_reason) == ("infeasible", "report_infeasible")
    assert "place(bucket_green) failed 2 times" in res.summary
    assert env.verdict()["per_cube"]["cube_green"] == "held" and env.verdict()["n_sorted"] == 1


# --- ids are never rewritten --------------------------------------------------------------------------------------
def test_invented_id_is_rejected_not_corrected():
    env = FakeSortExecutor()
    prov = Scripted([call("pick_side_table", object_id="red_cube"), call("pick_side_table", object_id="cube_red"),
                     call("done", summary="stop")])  # fmt: skip
    res = AgentLoop(prov).run(INSTR, env)
    first = res.steps[0].result
    assert (first.ok, first.error_code) == (False, "AGENT_INVALID_OUTPUT")
    assert "'red_cube' is not one of" in first.message
    assert env.received == [("pick_side_table", "cube_red")]  # the invented id never reached the executor


def test_valid_ids_reach_executor_verbatim():
    env = FakeSortExecutor()
    res = AgentLoop(SortPolicyProvider()).run(INSTR, env)
    asked = [(s.name, s.arguments["object_id"]) for s in res.steps if "object_id" in s.arguments]
    assert env.received == asked


def test_wrong_class_id_is_rejected_by_enum():
    env = FakeSortExecutor()
    res = AgentLoop(Scripted([call("place", object_id="cube_red"), call("done", summary="x")])).run(INSTR, env)
    assert res.steps[0].result.error_code == "AGENT_INVALID_OUTPUT" and env.received == []


# --- budget -------------------------------------------------------------------------------------------------------
def test_budget_max_tool_calls_stops_runaway():
    res = AgentLoop(Scripted([call("get_state")])).run(INSTR, FakeSortExecutor())
    assert (res.status, res.stop_reason, res.n_tool_calls) == ("budget_exhausted", "max_tool_calls", 30)


def test_budget_override_from_config():
    cfg = load_loop_config(["budget.max_tool_calls=5"])
    res = AgentLoop(Scripted([call("get_state")]), cfg=cfg).run(INSTR, FakeSortExecutor())
    assert res.n_tool_calls == 5 and res.stop_reason == "max_tool_calls"


def test_budget_consecutive_failures():
    env = FakeSortExecutor()
    res = AgentLoop(Scripted([call("place", object_id="bucket_red")])).run(INSTR, env)  # hand empty -> fails
    assert (res.status, res.stop_reason, res.n_tool_calls, res.n_failures) == (
        "budget_exhausted", "max_consecutive_failures", 3, 3)
    assert [s.result.error_code for s in res.steps] == ["INVALID_REQUEST"] * 3


def test_success_resets_consecutive_failures():
    seq = [call("place", object_id="bucket_red")] * 2 + [call("get_state")] + [call("place", object_id="bucket_red")] * 3
    res = AgentLoop(Scripted(seq)).run(INSTR, FakeSortExecutor())
    assert res.stop_reason == "max_consecutive_failures" and res.n_tool_calls == 6 and res.n_failures == 5


def test_budget_wall_clock():
    t = [0.0]

    def clock() -> float:
        t[0] += 100.0
        return t[0]

    res = AgentLoop(Scripted([call("get_state")]), clock=clock).run(INSTR, FakeSortExecutor(), LoopBudget(wall_s=450))
    assert res.stop_reason == "wall_s" and 0 < res.n_tool_calls < 5


def test_turn_without_tool_call_counts_as_failure():
    res = AgentLoop(Scripted([LLMResponse(text="I think we should sort.")])).run(INSTR, FakeSortExecutor())
    assert (res.stop_reason, res.n_tool_calls, res.turns) == ("max_consecutive_failures", 0, 3)
    assert res.messages[-1]["content"].startswith("Your reply had no tool call")


def test_one_tool_call_per_turn():
    two = LLMResponse(tool_calls=[ToolCall(name="pick_side_table", arguments={"object_id": "cube_red"}),
                                  ToolCall(name="place", arguments={"object_id": "bucket_red"})])  # fmt: skip
    env = FakeSortExecutor()
    res = AgentLoop(Scripted([two, call("done", summary="x")])).run(INSTR, env)
    assert env.received == [("pick_side_table", "cube_red")]
    assert res.steps[1].result.message.startswith("not executed")


def test_unknown_tool_and_provider_error():
    res = AgentLoop(Scripted([call("walk_to", object_id="cube_red"), call("done", summary="x")])).run(
        INSTR, FakeSortExecutor())
    assert res.steps[0].result.error_code == "UNKNOWN_SKILL" and res.status == "done"

    class Boom:
        name = "boom"

        def complete(self, *a, **k):
            raise AHError(timeout_error("slow", stage="agent.llm"))

    res = AgentLoop(Boom()).run(INSTR, FakeSortExecutor())
    assert res.status == "provider_error" and res.error.code == ErrorCode.TIMEOUT


# --- record / replay ----------------------------------------------------------------------------------------------
def test_record_then_replay_by_hash_is_exact(tmp_path):
    fails = lambda: [InjectedFailure("place", "bucket_green")]  # noqa: E731
    rec = RecordingProvider(SortPolicyProvider())
    live = AgentLoop(rec).run(INSTR, FakeSortExecutor(failures=fails()))
    path = tmp_path / "c.jsonl"
    write_cassette(path, rec.records)
    replay = ReplayProvider(cassette=path, mode="by_hash", model=load_loop_config().request_model)
    again = AgentLoop(replay).run(INSTR, FakeSortExecutor(failures=fails()))
    assert pairs(again) == pairs(live) and again.status == "done"
    assert again.messages == live.messages


@pytest.mark.skipif(not CASSETTE.exists(), reason="live claude -p cassette not recorded")
def test_recorded_claude_cli_cassette_replays():
    meta = json.loads(CASSETTE.with_suffix(".meta.json").read_text())
    fails = [InjectedFailure("place", meta["inject_place_failure"])] if meta["inject_place_failure"] else []
    env = FakeSortExecutor(failures=fails)
    cfg = load_loop_config(meta.get("overrides") or [])
    res = AgentLoop(ReplayProvider(cassette=CASSETTE, mode="by_hash", model=cfg.request_model), cfg=cfg).run(
        meta["instruction"], env)
    assert (res.status, res.n_tool_calls, res.n_failures) == (meta["status"], meta["n_tool_calls"], meta["n_failures"])
    assert env.verdict()["n_sorted"] == meta["n_sorted"]


# --- derive_tools -------------------------------------------------------------------------------------------------
def test_derive_tools_enums_follow_scene_and_semantics():
    reg = load_agent_registry("all_skills")
    tools = derive_tools(reg, FakeSortExecutor().perceive())
    validate_tool_schemas(tools)
    by = {t.name: t for t in tools}
    assert list(by) == ["perceive", "get_state", "pick_side_table", "place", "done", "report_infeasible"]
    assert by["pick_side_table"].parameters["properties"]["object_id"]["enum"] == ["cube_red", "cube_green", "cube_blue"]
    assert "attachment" in by["pick_side_table"].description and "holding($obj)" in by["pick_side_table"].description
    assert "coordinate" not in json.dumps([t.parameters for t in tools])


def test_derive_tools_drops_skill_without_objects_and_rejects_unknown_skill():
    reg = load_agent_registry("all_skills")
    g = FakeSortExecutor().perceive()
    cubes_only = SceneGraph(stamp_s=0.0, objects=[o for o in g.objects if o.class_name == "cube"])
    assert "place" not in [t.name for t in derive_tools(reg, cubes_only)]
    cfg = load_loop_config().tools.model_copy(update={"skills": ["no_such_skill"]})
    with pytest.raises(ValueError, match="no_such_skill"):
        derive_tools(reg, g, cfg)


# --- claude_cli provider (stub runner, no binary) -----------------------------------------------------------------
def _runner(replies: list[dict[str, Any]], seen: list[list[str]]):
    it = iter(replies)

    def run(cmd, **kw):
        seen.append(cmd)
        return NS(returncode=0, stdout=json.dumps(next(it)), stderr="")

    return run


def test_claude_cli_drives_the_loop_with_stub_runner():
    script = [("pick_side_table", "cube_red"), ("place", "bucket_red"), ("pick_side_table", "cube_green"),
              ("place", "bucket_green"), ("pick_side_table", "cube_blue"), ("place", "bucket_blue")]  # fmt: skip
    replies = [{"is_error": False, "structured_output": {"tool": t, "arguments": {"object_id": o}, "reasoning": "r"},
                "usage": {"input_tokens": 10, "output_tokens": 3}} for t, o in script]  # fmt: skip
    replies.append({"is_error": False, "result": 'Done: {"tool": "done", "arguments": {"summary": "sorted"}}'})
    seen: list[list[str]] = []
    env = FakeSortExecutor()
    res = AgentLoop(ClaudeCliProvider(runner=_runner(replies, seen))).run(INSTR, env)
    assert res.status == "done" and env.verdict()["success"] and res.usage.input_tokens == 60
    first = seen[0]
    assert "--json-schema" in first and first[first.index("--tools") + 1] == ""
    schema = json.loads(first[first.index("--json-schema") + 1])
    assert schema["properties"]["tool"]["enum"] == ["perceive", "get_state", "pick_side_table", "place", "done",
                                                    "report_infeasible"]  # fmt: skip
    assert "[tool result c1_0 pick_side_table]" in seen[1][seen[1].index("-p") + 1]


def test_claude_cli_usage_and_cost_recorded_per_turn():
    """M11: the CLI's usage (cache breakdown) and total_cost_usd reach LoopResult.turn_usage and the summed usage, and
    survive the loop.json dump (run_agent_sort writes LoopResult.model_dump)."""
    script = [("pick_side_table", "cube_red"), ("place", "bucket_red"), ("pick_side_table", "cube_green"),
              ("place", "bucket_green"), ("pick_side_table", "cube_blue"), ("place", "bucket_blue")]  # fmt: skip
    replies = [{"is_error": False, "structured_output": {"tool": t, "arguments": {"object_id": o}, "reasoning": "r"},
                "usage": {"input_tokens": 4, "cache_read_input_tokens": 100, "cache_creation_input_tokens": 6,
                          "output_tokens": 3}, "modelUsage": {"claude-x": {}}, "total_cost_usd": 0.01 * (i + 1)}
               for i, (t, o) in enumerate(script)]  # fmt: skip
    replies.append({"is_error": False, "structured_output": {"tool": "done", "arguments": {"summary": "s"}}})  # no cost printed
    res = AgentLoop(ClaudeCliProvider(runner=_runner(replies, []))).run(INSTR, FakeSortExecutor())
    assert res.status == "done" and len(res.turn_usage) == 7
    t1 = res.turn_usage[0]
    assert (t1.turn, t1.model, t1.n_tool_calls) == (1, "claude-x", 1)
    assert (t1.usage.input_tokens, t1.usage.cache_read_input_tokens, t1.usage.cost_usd) == (110, 100, 0.01)
    assert res.turn_usage[-1].usage.cost_usd is None
    assert res.usage.input_tokens == 660 and res.usage.cost_usd == pytest.approx(0.21)
    dumped = json.loads(json.dumps(res.model_dump(mode="json")))
    assert dumped["turn_usage"][1]["usage"]["cost_usd"] == pytest.approx(0.02)


RECORDED_REPLY = ROOT / "tests" / "fixtures" / "agent" / "claude_cli_reply_recorded.json"


def test_claude_cli_records_the_model_the_cli_ran_from_a_recorded_reply():
    """A real `claude -p --output-format json` reply (Claude Code 2.1.336, no --model = the CLI default; session ids and
    timing diagnostics removed): the model comes from its modelUsage, provider.model stays None (configured = default),
    and the per-turn record in loop.json carries the model."""
    meta = json.loads(RECORDED_REPLY.read_text())
    assert list(meta["modelUsage"]) == ["claude-haiku-5-5"] and "model" not in meta
    p = ClaudeCliProvider(runner=lambda cmd, **kw: NS(returncode=0, stdout=RECORDED_REPLY.read_text(), stderr=""))
    r = p.complete([{"role": "user", "content": "sort"}], [{"name": "perceive", "description": "d", "parameters": {}}])
    assert (r.model, p.model, r.tool_calls[0].name) == ("claude-haiku-5-5", None, "perceive")
    assert (r.usage.input_tokens, r.usage.output_tokens, r.usage.cost_usd) == (1429, 314, meta["total_cost_usd"])
    assert (p.calls[0]["model"], p.calls[0]["models"]) == ("claude-haiku-5-5", ["claude-haiku-5-5"])
    done = {**meta, "structured_output": {"tool": "done", "arguments": {"summary": "s"}}, "result": ""}
    res = AgentLoop(ClaudeCliProvider(runner=_runner([meta, done], []))).run(INSTR, FakeSortExecutor())
    dumped = json.loads(json.dumps(res.model_dump(mode="json")))
    assert [t["model"] for t in dumped["turn_usage"]] == ["claude-haiku-5-5", "claude-haiku-5-5"]


def test_claude_cli_model_with_a_helper_model_and_without_model_usage():
    """Two models in modelUsage (the recorded entry plus a cheaper helper listed first): the one with the larger reported
    cost answered. No modelUsage: the configured --model if any, else "" (never the provider name)."""
    meta = json.loads(RECORDED_REPLY.read_text())
    helper = {"inputTokens": 50, "outputTokens": 5, "costUSD": 0.00001}
    two = {**meta, "modelUsage": {"claude-helper-x": helper, **meta["modelUsage"]}}
    p = ClaudeCliProvider(runner=_runner([two], []))
    r = p.complete([{"role": "user", "content": "x"}], [{"name": "perceive", "description": "d", "parameters": {}}])
    assert r.model == "claude-haiku-5-5" and p.calls[0]["models"] == ["claude-haiku-5-5", "claude-helper-x"]
    bare = {k: v for k, v in meta.items() if k != "modelUsage"}
    assert ClaudeCliProvider(runner=_runner([bare], [])).complete([{"role": "user", "content": "x"}], []).model == ""
    assert ClaudeCliProvider(model="m-cfg", runner=_runner([bare], [])).complete([{"role": "user", "content": "x"}], []).model == "m-cfg"


def test_usage_without_cost_stays_none():
    """A provider that reports no cost (mock / replay / API without pricing) never gets an invented cost."""
    res = AgentLoop(SortPolicyProvider()).run(INSTR, FakeSortExecutor())
    assert res.usage.cost_usd is None and all(t.usage.cost_usd is None for t in res.turn_usage)
    assert len(res.turn_usage) == res.turns


def test_claude_cli_failures_are_typed():
    bad = ClaudeCliProvider(runner=lambda cmd, **kw: NS(returncode=1, stdout="", stderr="not logged in"))
    with pytest.raises(AHError) as e:
        bad.complete([{"role": "user", "content": "x"}], [])
    assert e.value.code == ErrorCode.SERVICE_UNAVAILABLE

    def slow(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, 1)

    with pytest.raises(AHError) as e:
        ClaudeCliProvider(runner=slow).complete([{"role": "user", "content": "x"}], [])
    assert e.value.code == ErrorCode.TIMEOUT
    with pytest.raises(AHError) as e:
        ClaudeCliProvider(command="no-such-claude-binary-xyz").complete([{"role": "user", "content": "x"}], [])
    assert e.value.code == ErrorCode.SERVICE_UNAVAILABLE
    prose = ClaudeCliProvider(runner=lambda cmd, **kw: NS(returncode=0, stdout=json.dumps(
        {"is_error": False, "result": "I would pick the red cube."}), stderr=""))
    r = prose.complete([{"role": "user", "content": "x"}], [])
    assert r.tool_calls == [] and r.text.startswith("[unparseable reply")


def test_claude_cli_without_json_schema_flag():
    seen: list[list[str]] = []
    p = ClaudeCliProvider(use_json_schema=False, model="some-model", runner=_runner(
        [{"is_error": False, "result": '{"tool": "get_state", "arguments": {}}'}], seen))
    assert p.complete([{"role": "user", "content": "x"}], [{"name": "get_state", "description": "d",
                                                           "parameters": {}}]).tool_calls[0].name == "get_state"
    assert "--json-schema" not in seen[0] and seen[0][seen[0].index("--model") + 1] == "some-model"


def test_registry_builds_loop_providers():
    assert make_provider("mock_loop").name == "mock_loop"
    p = make_provider("claude_cli", timeout_s=5)
    assert (p.name, p.timeout_s, p.command) == ("claude_cli", 5, "claude")


@pytest.mark.llm
@pytest.mark.skipif(os.environ.get("AH_LIVE_LLM") != "1", reason="live LLM test: set AH_LIVE_LLM=1 and select -m llm")
def test_live_claude_cli_sort():  # pragma: no cover - needs a logged-in Claude Code CLI (>= 2.x, --json-schema)
    env = FakeSortExecutor(failures=[InjectedFailure("place", "bucket_green")])
    res = AgentLoop(make_provider("claude_cli")).run(INSTR, env)
    assert res.status == "done" and env.verdict()["success"]
