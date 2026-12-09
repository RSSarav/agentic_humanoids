"""Sort MVP benchmark (plan M11) on synthetic run directories (CPU only, no simulation).

Covers: the protocol config matches ``tasks.t200_sort`` and renders one launch command per layout; merging per-layout
directories; dedup by run id (TIMEOUT row then the resumed row; a final TIMEOUT counts as a failed, unscored episode);
Wilson CIs; missing cells and rows outside the protocol are listed; protocol deviations from ``config_snapshot.json``;
agent metrics (tool calls, failed calls, recoveries, loop status) and the per-turn / per-episode usage and cost from
``loop.json`` (and "not recorded" when absent); the CLI writes the JSON and markdown next to the inputs.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from agentic_humanoids.eval.sort_benchmark import (
    benchmark,
    condition_summary,
    dedup_rows,
    expected_run_ids,
    launch_commands,
    load_sort_benchmark_config,
    recoveries,
    usage_summary,
)
from agentic_humanoids.eval.sort_benchmark_report import benchmark_markdown
from agentic_humanoids.orchestrator.metrics import wilson_ci

ROOT = Path(__file__).resolve().parents[2]
SORT = "runs/orchestrator/sort"


def _snap(**kw):
    return {"task": "t200_sort", "fake": False, "no_video": False, "agent": None, "set": [], "oset": [], "vset": [],
            "agent_set": [], **kw}  # fmt: skip


def _row(L: int, s: int, ok: bool, nc: int, failure: str | None = None, steps=None, agent=None, wall=300.0) -> dict:
    r = {"run_id": f"t200_sort_L{L}_s{s}", "layout": L, "seed": s, "success": ok, "n_correct": nc, "failure": failure,
         "wall_s": wall, "fell": False, "steps": steps or [], "skills": {}}  # fmt: skip
    for st in r["steps"]:
        d = r["skills"].setdefault(st["skill"], {"n": 0, "succeeded": 0})
        d["n"] += 1
        d["succeeded"] += int(st["success"])
    if agent is not None:
        r["agent"] = agent
    return r


def _write(root: Path, name: str, rows: list[dict], snap: dict | None, loops: dict | None = None) -> Path:
    d = root / SORT / name
    d.mkdir(parents=True)
    (d / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    if snap is not None:
        (d / "config_snapshot.json").write_text(json.dumps(snap))
    for rid, lp in (loops or {}).items():
        (d / rid).mkdir()
        (d / rid / "loop.json").write_text(json.dumps(lp))
    return d


def test_protocol_matches_the_sort_task_and_renders_launch_commands():
    from agentic_humanoids.orchestrator.pick.config import load_pick_config

    cfg = load_sort_benchmark_config()
    tc = load_pick_config().tasks[cfg.task]
    assert (cfg.layouts, cfg.seeds) == (list(tc.layouts), list(tc.seeds))
    assert len(expected_run_ids(cfg)) == 18 and cfg.perception == "gt" and cfg.video
    assert {k: c.status for k, c in cfg.conditions.items()} == {"scripted": "ready", "plan_replay": "blocked",
                                                                "plan_live": "blocked", "loop_live": "ready"}  # fmt: skip
    assert all("G1" in cfg.conditions[k].blocked_by for k in ("plan_replay", "plan_live"))
    cmds = launch_commands(cfg, "loop_live", gpu="3")
    assert len(cmds) == 6 and "--agent claude_cli" in cmds[0] and "--no-video" not in cmds[0]
    assert cmds[2].startswith("AH_ISOLATE=bwrap scripts/remote/clifford/run_job.sh 3 logs/sort_mvp_loop_live_L2.log")
    assert f"--out {SORT}/mvp_loop_live_L2 --layouts 2" in cmds[2] and "--run-timeout-s 900 --resume" in cmds[2]
    assert "--agent" not in launch_commands(cfg, "scripted")[0]


def test_dedup_keeps_the_resumed_row_and_counts_timeouts():
    rows = [{"run_id": "a", "status": "TIMEOUT", "_dir": "L0"}, {"run_id": "a", "success": True, "_dir": "L0"},
            {"run_id": "b", "status": "TIMEOUT", "_dir": "L0"}, {"run_id": "c", "_dir": "L0"}, {"run_id": "c", "_dir": "L0b"}]  # fmt: skip
    final, info = dedup_rows(rows)
    assert [r["run_id"] for r in final] == ["a", "b", "c"] and final[0]["success"] and final[2]["_dir"] == "L0b"
    assert (info["timeout_rows"], info["timeouts_superseded"], info["timeouts_final"], info["duplicates"]) == (2, 1, 1, 2)
    assert info["multi_dir_run_ids"] == ["c"]


def test_scripted_condition_merges_layout_dirs(tmp_path):
    cfg = load_sort_benchmark_config(["layouts=[0,1]", "seeds=[0,1,2]"])
    place_fail = [{"skill": "pick_side_table", "object_id": "cube_red", "success": True, "status": "SUCCEEDED"},
                  {"skill": "place", "object_id": "bucket_red", "success": False, "status": "TASK_FAILED",
                   "error": "TASK_FAILED", "failure_mode": "out_of_reach"}]  # fmt: skip
    _write(tmp_path, "mvp_scripted_L0", [
        {"run_id": "t200_sort_L0_s0", "layout": 0, "status": "TIMEOUT", "error": "TIMEOUT", "success": False, "wall_s": 901.0},
        _row(0, 0, True, 3), _row(0, 1, False, 2, "place:out_of_reach", place_fail),
        {"run_id": "t200_sort_L0_s2", "layout": 0, "status": "TIMEOUT", "error": "TIMEOUT", "failure_mode": "timeout",
         "success": False, "wall_s": 900.5}], _snap())  # fmt: skip
    _write(tmp_path, "mvp_scripted_L1", [_row(1, 0, True, 3), _row(9, 0, True, 3)], _snap(no_video=True))
    s = benchmark(cfg, tmp_path)["conditions"]["scripted"]
    assert s["state"] == "measured" and s["dirs"] == ["mvp_scripted_L0", "mvp_scripted_L1"]
    assert s["full_sort"] == {"succeeded": 2, "n": 4, "rate": 0.5, "wilson95": [round(x, 3) for x in wilson_ci(2, 4)]}
    assert s["full_sort_missing_as_failure"]["n"] == 6 and s["missing"] == ["t200_sort_L1_s1", "t200_sort_L1_s2"]
    assert s["outside_protocol"] == ["t200_sort_L9_s0"]
    assert s["mean_cubes_correct"] == pytest.approx(8 / 3, abs=1e-3)
    assert s["cubes_correct_hist"] == {"0": 0, "1": 0, "2": 1, "3": 2, "unscored": 1}
    assert s["failures"]["episode"] == {"place:out_of_reach": 1, "timeout": 1}
    assert s["failures"]["error_codes"] == {"TASK_FAILED": 1, "TIMEOUT": 1}
    assert s["per_skill"]["place"]["succeeded"] == 0 and s["per_skill"]["pick_side_table"]["n"] == 1
    assert s["per_layout"] == {"0": {"succeeded": 1, "n": 3, "expected": 3}, "1": {"succeeded": 1, "n": 1, "expected": 3}}
    assert s["dedup"]["timeouts_superseded"] == 1 and s["dedup"]["timeouts_final"] == 1
    assert s["deviations"] == {"mvp_scripted_L1": ["video off (--no-video)"]}
    assert "agent_metrics" not in s and s["wall_s"]["n"] == 4


def _agent(n_calls: int, n_fail: int, status: str = "done", stop: str = "done", calls=None) -> dict:
    return {"provider": "claude_cli", "model": "claude-x", "loop_status": status, "stop_reason": stop,
            "n_tool_calls": n_calls, "n_failures": n_fail, "tool_calls": calls or []}  # fmt: skip


def test_agent_condition_recoveries_and_usage(tmp_path):
    cfg = load_sort_benchmark_config(["layouts=[0]", "seeds=[0,1]"])
    st0 = [{"skill": "place", "object_id": "bucket_red", "success": False, "status": "TASK_FAILED", "error": "TASK_FAILED"},
           {"skill": "shift_stance", "object_id": "bucket_red", "success": True, "status": "SUCCEEDED"},
           {"skill": "place", "object_id": "bucket_red", "success": True, "status": "SUCCEEDED"}]  # fmt: skip
    calls0 = [{"name": "perceive", "ok": True}, {"name": "place", "ok": False, "error_code": "TASK_FAILED"},
              {"name": "place", "ok": False, "error_code": "AGENT_INVALID_OUTPUT"}, {"name": "place", "ok": True}]  # fmt: skip
    st1 = [{"skill": "pick_side_table", "object_id": "cube_blue", "success": False, "status": "TASK_FAILED", "error": "TRACKING_FAULT"}]
    lp0 = {"turns": 4, "usage": {"input_tokens": 4000, "output_tokens": 200, "cost_usd": 0.04},
           "turn_usage": [{"turn": t, "latency_s": 5.0, "usage": {"input_tokens": 1000, "output_tokens": 50, "cost_usd": 0.01}}
                          for t in range(1, 5)]}  # fmt: skip
    _write(tmp_path, "mvp_loop_live_L0", [
        _row(0, 0, True, 3, steps=st0, agent=_agent(4, 2, calls=calls0)),
        _row(0, 1, False, 2, "agent:max_consecutive_failures", st1, _agent(5, 4, "budget_exhausted", "max_consecutive_failures"))],
        _snap(agent="claude_cli"), loops={"t200_sort_L0_s0": lp0})  # fmt: skip
    s = benchmark(cfg, tmp_path)["conditions"]["loop_live"]
    a = s["agent_metrics"]
    assert a["tool_calls_per_episode"]["mean"] == 4.5 and a["failed_calls_per_episode"]["total"] == 6.0
    assert a["failed_call_error_codes"] == {"AGENT_INVALID_OUTPUT": 1, "TASK_FAILED": 1}
    assert (a["failed_skill_calls"], a["recovered"], a["episodes_with_recovery"], a["successful_episodes_with_recovery"]) == (2, 1, 1, 1)
    assert a["loop_status"] == {"budget_exhausted/max_consecutive_failures": 1, "done/done": 1}
    assert a["loop_json_missing"] == ["t200_sort_L0_s1"]
    u = a["usage"]
    assert (u["episodes"], u["cost_recorded"], u["turn_usage_recorded"]) == (1, 1, 1)
    assert u["per_episode"]["cost_usd"]["total"] == 0.04 and u["per_turn"]["cost_usd"]["mean"] == 0.01
    assert u["per_turn"]["input_tokens"]["n"] == 4 and s["deviations"] == {} and s["models"] == ["claude-x"]
    md = benchmark_markdown(benchmark(cfg, tmp_path))
    assert "per episode mean 0.0400" in md and "Recoveries (a failed skill call later succeeded on the same object): 1 of 2" in md


def test_usage_not_recorded_is_stated_not_estimated():
    u = usage_summary([{"turns": 3, "usage": {"input_tokens": 50, "output_tokens": 5}}])
    assert u["cost_recorded"] == 0 and u["per_episode"]["cost_usd"] is None and u["per_turn"]["input_tokens"] is None
    cfg = load_sort_benchmark_config(["layouts=[0]", "seeds=[0]"])
    s = condition_summary(cfg, "loop_live", [_row(0, 0, True, 3, agent=_agent(7, 0))],
                          loops={"t200_sort_L0_s0": {"turns": 7, "usage": {"input_tokens": 9, "output_tokens": 1}}})  # fmt: skip
    s["state"], s["patterns"] = "measured", "x"
    md = benchmark_markdown({"protocol": cfg.model_dump(mode="json"), "conditions": {"loop_live": s}})
    assert "| not recorded |" in md and "Cost (provider-reported, USD): not recorded" in md


def test_recoveries_need_same_skill_and_object():
    s = [{"skill": "pick_side_table", "object_id": "cube_red", "success": False},
         {"skill": "pick_side_table", "object_id": "cube_green", "success": True},
         {"skill": "shift_stance", "object_id": "cube_red", "success": True}]  # fmt: skip
    assert recoveries(s) == {"failed_calls": 1, "recovered": 0, "unrecovered": 1}


def test_blocked_and_not_run_conditions_are_stated(tmp_path):
    b = benchmark(load_sort_benchmark_config(), tmp_path)
    assert {k: v["state"] for k, v in b["conditions"].items()} == {"scripted": "not run", "plan_replay": "blocked",
                                                                   "plan_live": "blocked", "loop_live": "not run"}  # fmt: skip
    assert all(len(v["missing"]) == 18 for v in b["conditions"].values())
    md = benchmark_markdown(b)
    assert md.count("| blocked: G1") == 2 and "Missing cells: 18 of 18" in md


def test_cli_writes_json_and_markdown_next_to_the_inputs(tmp_path, capsys):
    spec = importlib.util.spec_from_file_location("sort_benchmark_cli", ROOT / "scripts/eval/sort_benchmark.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    _write(tmp_path, "base_v2_L0", [_row(0, 0, True, 3)], _snap(no_video=True))
    assert cli.main(["--root", str(tmp_path), "--glob", f"scripted={SORT}/base_v2_L*", "--set", "layouts=[0]", "seeds=[0]"]) == 0
    out = tmp_path / SORT
    b = json.loads((out / "sort_mvp_benchmark.json").read_text())
    assert b["conditions"]["scripted"]["full_sort"]["succeeded"] == 1
    assert b["conditions"]["scripted"]["deviations"] == {"base_v2_L0": ["video off (--no-video)"]}
    assert "**Protocol deviations:**" in (out / "sort_mvp_benchmark.md").read_text()
    assert "| scripted (no LLM) | measured | 1/1 |" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main(["--root", str(tmp_path), "--glob", "nope=x"])
