"""Sort MVP benchmark (plan M11) on synthetic run directories (CPU only, no simulation).

Covers: the protocol config matches ``tasks.t200_sort`` and renders one launch command per layout; merging per-layout
directories; dedup by run id (TIMEOUT row then the resumed row; a final TIMEOUT counts as a failed, unscored episode);
Wilson CIs; missing cells and rows outside the protocol are listed; protocol deviations from ``config_snapshot.json``
and from the rows themselves exclude episodes from the headline and are listed separately; a snapshot that may not
cover all episodes (rewritten on every launch) is flagged; agent metrics (tool calls, failed calls, recoveries, loop
status), the model from ``loop.json``'s per-turn record, and the per-turn / per-episode usage and cost from
``loop.json`` with ``mean (n/N)`` in the headline (and "not recorded" when absent); the CLI writes the JSON and markdown
next to the inputs, accepts absolute ``--glob`` patterns and rejects unknown ``--print-commands`` conditions.
"""

from __future__ import annotations

import importlib.util
import json
import os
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
    row_deviations,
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
    _write(tmp_path, "mvp_scripted_L1", [_row(1, 0, True, 3), _row(9, 0, True, 3)], _snap())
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
    assert s["deviations"] == {} and s["deviating"] == []
    assert "agent_metrics" not in s and s["wall_s"]["n"] == 4


def test_deviating_episodes_are_excluded_from_the_headline_and_listed(tmp_path):
    """Finding 1: a directory whose snapshot deviates (CPU fake) and a row without video (per-episode evidence) are not
    counted in the headline; they are listed with the deviation, and their cells count as failures in the
    missing-or-deviating column."""
    cfg = load_sort_benchmark_config(["layouts=[0,1]", "seeds=[0,1]"])
    vid = {"source": "rtx", "mp4": {"world": "v.mp4"}, "errors": []}
    _write(tmp_path, "mvp_scripted_L0", [{**_row(0, 0, True, 3), "video": vid}, {**_row(0, 1, True, 3), "video": None}], _snap())
    _write(tmp_path, "mvp_scripted_L1", [_row(1, 0, True, 3), _row(1, 1, False, 1, "place:out_of_reach")], _snap(fake=True))
    b = benchmark(cfg, tmp_path)
    s = b["conditions"]["scripted"]
    assert s["n_episodes"] == 1 and s["full_sort"]["n"] == 1 and s["full_sort_missing_as_failure"] == {
        "succeeded": 1, "n": 4, "rate": 0.25, "wilson95": [round(x, 3) for x in wilson_ci(1, 4)]}  # fmt: skip
    assert s["missing"] == [] and s["mean_cubes_correct"] == 3.0 and s["per_layout"]["1"]["n"] == 0
    assert {d["run_id"]: d["deviations"] for d in s["deviating"]} == {
        "t200_sort_L0_s1": ["no video in the row (--no-video, --fake or no camera)"],
        "t200_sort_L1_s0": ["CPU kinematic fake (--fake), no physics"],
        "t200_sort_L1_s1": ["CPU kinematic fake (--fake), no physics"]}  # fmt: skip
    assert s["deviating_summary"]["full_sort"]["succeeded"] == 2 and s["deviating_summary"]["n"] == 3
    md = benchmark_markdown(b)
    assert "| scripted (no LLM) | measured | 3 deviating excluded" in md and "| 1/1 = 1.000" in md
    assert "### Deviating episodes (excluded from the headline)" in md
    assert "| scripted (no LLM) | 3 | 2/3 = 0.667" in md and "CPU kinematic fake (--fake), no physics (2)" in md
    assert "`t200_sort_L1_s1` (`mvp_scripted_L1`, not sorted, 1 correct): CPU kinematic fake" in md


def test_row_deviations_agent_and_perception():
    cfg = load_sort_benchmark_config()
    assert row_deviations(cfg, "loop_live", {"run_id": "x", "agent": {"provider": "mock_loop"}}) == [
        "agent provider 'mock_loop' in the row, protocol 'claude_cli'"]
    assert row_deviations(cfg, "scripted", {"run_id": "x", "perception": "oracle (noisy)"}) == [
        "perception 'oracle (noisy)', protocol 'gt'"]
    assert row_deviations(cfg, "scripted", {"run_id": "x", "perception": "gt (simulator ground-truth object poses; privileged)"}) == []


def test_snapshot_that_may_not_cover_all_episodes_is_flagged(tmp_path):
    """Finding 4: sort_run.py rewrites config_snapshot.json on every launch (--resume included). An episode whose run
    directory predates the snapshot ran in an earlier launch; one without a run directory cannot be dated. Both are
    flagged (still counted: nothing in the row contradicts the protocol)."""
    cfg = load_sort_benchmark_config(["layouts=[0]", "seeds=[0,1,2]"])
    d = _write(tmp_path, "mvp_scripted_L0", [_row(0, 0, True, 3), _row(0, 1, True, 3), _row(0, 2, False, 2, "x")], _snap())
    (d / "t200_sort_L0_s0").mkdir()
    (d / "t200_sort_L0_s1").mkdir()
    t_snap = (d / "config_snapshot.json").stat().st_mtime
    os.utime(d / "t200_sort_L0_s0", (t_snap - 3600, t_snap - 3600))  # an hour before the last launch
    os.utime(d / "t200_sort_L0_s1", (t_snap + 60, t_snap + 60))      # during the last launch
    b = benchmark(cfg, tmp_path)
    s = b["conditions"]["scripted"]
    assert s["n_episodes"] == 3 and s["deviating"] == []
    assert s["snapshot_coverage"] == {"mvp_scripted_L0": {"earlier_launch": ["t200_sort_L0_s0"], "undated": ["t200_sort_L0_s2"]}}
    md = benchmark_markdown(b)
    assert "| measured | snapshot may not cover 2 of 3 |" in md
    assert ("**Snapshot may not cover all episodes** of `mvp_scripted_L0` (sort_run.py rewrites config_snapshot.json on "
            "every launch, `--resume` included): run before the snapshot was last written (an earlier launch): "
            "t200_sort_L0_s0; no run directory to date them by: t200_sort_L0_s2.") in md
    (d / "t200_sort_L0_s2").mkdir()
    os.utime(d / "t200_sort_L0_s0", (t_snap + 1, t_snap + 1))
    assert benchmark(cfg, tmp_path)["conditions"]["scripted"]["snapshot_coverage"] == {}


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
    assert u["per_turn"]["input_tokens"]["n"] == 4 and s["deviations"] == {}
    assert s["models"] == {"claude-x": {"episodes": 2, "turns": None}}  # no per-turn model in lp0: the row's agent.model
    md = benchmark_markdown(benchmark(cfg, tmp_path))
    assert "per episode mean 0.0400" in md and "Recoveries (a failed skill call later succeeded on the same object): 1 of 2" in md
    # finding 5: 2 episodes in the headline, 1 has a loop.json with tokens and cost: the cells say so
    assert "| 1/2 | 4000 / 200 (1/2) | 0.0400 (1/2) |" in md
    assert "(1 of 2 headline episodes recorded a cost)" in md and "Provider usage (1 of 2 headline episodes have a loop.json)" in md


def test_model_comes_from_the_per_turn_record_not_the_configured_model(tmp_path):
    """Finding 2: claude_cli is configured with model None (the CLI default); the row's agent.model is None, the
    per-turn model in loop.json (from the CLI's modelUsage) is what the report shows. An episode with neither is
    "not recorded", never 'None'."""
    cfg = load_sort_benchmark_config(["layouts=[0]", "seeds=[0,1]"])
    ag = {**_agent(2, 0), "model": None}
    lp = {"turns": 2, "usage": {"input_tokens": 3000, "output_tokens": 600, "cost_usd": 0.0011},
          "turn_usage": [{"turn": t, "model": "claude-haiku-5-5", "latency_s": 2.0,
                          "usage": {"input_tokens": 1500, "output_tokens": 300, "cost_usd": 0.00055}} for t in (1, 2)]}  # fmt: skip
    _write(tmp_path, "mvp_loop_live_L0", [_row(0, 0, True, 3, agent=ag), _row(0, 1, True, 3, agent=ag)],
           _snap(agent="claude_cli"), loops={"t200_sort_L0_s0": lp})  # fmt: skip
    b = benchmark(cfg, tmp_path)
    s = b["conditions"]["loop_live"]
    assert s["models"] == {"claude-haiku-5-5": {"episodes": 1, "turns": 2}} and s["models_not_recorded"] == ["t200_sort_L0_s1"]
    md = benchmark_markdown(b)
    assert ("* Model (as the provider reported it per turn, loop.json `turn_usage`): `claude-haiku-5-5` 1 episodes, "
            "2 turns; not recorded: t200_sort_L0_s1.") in md
    assert "None" not in md.split("### loop + live Claude")[1]


def test_usage_not_recorded_is_stated_not_estimated():
    u = usage_summary([{"turns": 3, "usage": {"input_tokens": 50, "output_tokens": 5}}])
    assert u["cost_recorded"] == 0 and u["per_episode"]["cost_usd"] is None and u["per_turn"]["input_tokens"] is None
    cfg = load_sort_benchmark_config(["layouts=[0]", "seeds=[0]"])
    s = condition_summary(cfg, "loop_live", [_row(0, 0, True, 3, agent=_agent(7, 0))],
                          loops={"t200_sort_L0_s0": {"turns": 7, "usage": {"input_tokens": 9, "output_tokens": 1}}})  # fmt: skip
    s["state"], s["patterns"] = "measured", "x"
    md = benchmark_markdown({"protocol": cfg.model_dump(mode="json"), "conditions": {"loop_live": s}})
    assert "| 9 / 1 (1/1) | not recorded (0/1) |" in md and "Cost (provider-reported, USD): not recorded" in md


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


def _cli():
    spec = importlib.util.spec_from_file_location("sort_benchmark_cli", ROOT / "scripts/eval/sort_benchmark.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    return cli


def test_cli_writes_json_and_markdown_next_to_the_inputs(tmp_path, capsys):
    cli = _cli()
    _write(tmp_path, "base_v2_L0", [_row(0, 0, True, 3)], _snap(no_video=True))
    assert cli.main(["--root", str(tmp_path), "--glob", f"scripted={SORT}/base_v2_L*", "--set", "layouts=[0]", "seeds=[0]"]) == 0
    out = tmp_path / SORT
    b = json.loads((out / "sort_mvp_benchmark.json").read_text())
    s = b["conditions"]["scripted"]
    assert s["full_sort"]["n"] == 0 and s["deviating"][0]["success"]  # the video-off run is listed, not in the headline
    assert s["deviations"] == {"base_v2_L0": ["video off (--no-video)"]}
    assert "**Protocol deviations (config_snapshot.json" in (out / "sort_mvp_benchmark.md").read_text()
    assert "| scripted (no LLM) | measured | 1 deviating excluded | 0/1 |" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main(["--root", str(tmp_path), "--glob", "nope=x"])


def test_cli_accepts_an_absolute_glob(tmp_path, capsys):
    """Finding 3: root.glob() raises NotImplementedError on an absolute pattern; the CLI now resolves --glob like
    condition_dirs (glob.glob of root / pattern), and writes next to the matched directories."""
    cli = _cli()
    d = _write(tmp_path, "base_v2_L0", [_row(0, 0, True, 3)], _snap())
    other_root = tmp_path / "elsewhere"
    other_root.mkdir()
    assert cli.main(["--root", str(other_root), "--glob", f"scripted={d.parent}/base_v2_L*", "--set", "layouts=[0]", "seeds=[0]"]) == 0
    b = json.loads((d.parent / "sort_mvp_benchmark.json").read_text())
    assert b["conditions"]["scripted"]["full_sort"]["succeeded"] == 1
    assert "| scripted (no LLM) | measured |" in capsys.readouterr().out


def test_cli_print_commands_is_a_shell_script_and_rejects_unknown_conditions(capsys):
    cli = _cli()
    assert cli.main(["--print-commands", "--gpu", "2"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len([x for x in lines if not x.startswith("#")]) == 12 and all("/run_job.sh 2 logs/" in x for x in lines if not x.startswith("#"))
    assert [x for x in lines if x.startswith("#")] == [f"# {c}: blocked (G1 (agent semantics merge): plan mode cannot express the sort yet)"
                                                      for c in ("plan_replay", "plan_live")]  # fmt: skip
    with pytest.raises(SystemExit, match="unknown condition"):
        cli.main(["--print-commands", "loop_lve"])
