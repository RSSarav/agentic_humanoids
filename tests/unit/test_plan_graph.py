"""real.plan_graph / plan_graph_html: graphs of what robot runs (agent plans) and touch-bench trials tried."""

import json
import os

from agentic_humanoids.real.plan_graph import collect, run_graph, trial_graph
from agentic_humanoids.real.plan_graph_html import render


def _summary(**kw):
    s = {"instruction": "touch the box", "status": "SUCCEEDED", "ready": True, "errors": [],
         "agent": {"provider": "claude_code", "raw": {"steps": [
             {"step_id": "a", "skill_id": "walk_to", "object_id": "box_1", "depends_on": []},
             {"step_id": "b", "skill_id": "press_button_stand", "object_id": "box_1", "depends_on": ["a"]}]}},
         "decisions": [{"skill_id": "walk_to", "object_id": "box_1"}, {"skill_id": "press_button_stand", "object_id": "box_1"}],
         "perception": {"objects": [{"object_id": "box_1", "distance_m": 0.56}]},
         "walk": [{"needed": True, "displacement_m": [0.25, 0.12]}],
         "plan": {"object_id": "box_1", "press_point": [0.3, -0.15, 0.9], "api1": {"state": "SUCCEEDED", "mode": "bank_only"},
                  "safety": {"passed": True, "failures": []}}}
    s.update(kw)
    return s


def test_agent_plan_steps_dependencies_and_stages():
    g = run_graph(_summary(), "runs/real/x", gate={"passed": False, "failures": ["arm tracking"], "touch": {"err_m": 0.02}})
    assert [s["id"] for s in g["steps"]] == ["agent", "a", "b"] and g["steps"][2]["depends_on"] == ["a"]
    assert g["steps"][1]["depends_on"] == ["agent"]
    labels = [t["label"] for t in g["steps"][2]["stages"]]
    assert labels == ["perceive + ground", "target", "motion (API-1)", "export checks", "sim gate"]  # gate failed: no robot stage
    assert g["steps"][2]["status"] == "fail" and g["status"] == "fail"
    assert [t["label"] for t in g["steps"][1]["stages"]] == ["perceive + ground", "walk plan"]
    uses = lambda st: {u["k"] for u in st["uses"]}
    by = {t["label"]: t for t in g["steps"][2]["stages"]}
    assert uses(by["perceive + ground"]) == {"perc"} and uses(by["motion (API-1)"]) == {"dc"}
    assert uses(by["sim gate"]) == {"sonic", "sim"} and "sonic" in uses(g["steps"][1]["stages"][1])  # walk: SONIC planner
    assert uses(g["steps"][0]) == {"agent"} and "Claude" in g["steps"][0]["uses"][0]["t"]
    assert {"perc", "dc", "sonic", "sim", "ours"} <= uses(g["steps"][2])  # a step shows all its stages' components


def test_failed_plan_and_unreachable_error_are_shown():
    s = _summary(status="TASK_FAILED", errors=["TARGET_UNREACHABLE: out of reach"],
                 plan={"error": "API-1: outside the workspace", "plan": {"object_id": "box_1", "press_point": [0.5, 0, 0.9],
                                                                         "api1": {"state": "FAILED"}}})
    g = run_graph(s, "runs/real/y")
    st = g["steps"][2]["stages"]
    assert any(t["label"] == "motion (API-1)" and t["status"] == "fail" for t in st) and g["status"] == "fail"
    assert not any(t["label"] == "on the robot" for t in st)


def test_bench_trial_with_walk_and_collision():
    r = {"trial": 3, "suite": "walk", "scene": {"press_point": [0.33, -0.1, 0.95]},
         "walk": {"commanded_m": [0.8, -0.1], "measured_m": [0.79, -0.08]}, "planned": True,
         "plan": {"press_point": [0.33, -0.1, 0.95], "hand_target": [0.26, -0.1, 0.95], "aim": [0.27, -0.1, 0.95],
                  "approach": {"ok": True, "standoff_m": 0.06, "max_tip_err_m": 0.0},
                  "touch_check": {"ok": True, "collisions": []}},
         "touched": True, "valid": False, "err_m": 0.012, "err_face_m": [0.01, -0.006], "press_depth_m": 0.03,
         "collisions": [{"what": "table", "set": "left_hand", "t_s": 2.0}]}
    g = trial_graph(r, "s1_walk", ["executor.approach.enabled=true"])
    assert [s["label"] for s in g["steps"]] == ["place box", "walk", "re-perceive", "plan press", "stream to sim", "score"]
    assert g["steps"][-1]["status"] == "fail" and "table:left_hand" in g["steps"][-1]["sub"]
    assert [t["label"] for t in g["steps"][3]["stages"]] == ["target", "motion (API-1)", "approach shaping", "reference collision check",
                                                             "export checks"]
    uses = lambda st: {u["k"] for u in st["uses"]}
    assert uses(g["steps"][0]) == {"perc_gt", "ours"} and uses(g["steps"][1]) == {"sonic", "sim"}
    assert uses(g["steps"][4]) == {"sonic", "sim"} and "dc" in uses(g["steps"][3])


def test_collect_and_render(tmp_path):
    run = tmp_path / "runs" / "r1"
    run.mkdir(parents=True)
    (run / "summary.json").write_text(json.dumps(_summary()))
    t = tmp_path / "bench" / "b1" / "trial_0"
    t.mkdir(parents=True)
    (t / "result.json").write_text(json.dumps({"trial": 0, "suite": "stand", "scene": {}, "planned": False,
                                               "plan_error": "reference meets [table] before the tool touches"}))
    os.utime(run / "summary.json", (1000.0, 1000.0))
    os.utime(t / "result.json", (2000.0, 2000.0))
    groups = collect(tmp_path / "runs", tmp_path / "bench")
    assert [g["group"] for g in groups] == ["Touch bench · b1", "Robot runs (agent plans)"]  # newest group first
    os.utime(run / "summary.json", (3000.0, 3000.0))
    assert collect(tmp_path / "runs", tmp_path / "bench")[0]["group"] == "Robot runs (agent plans)"
    st = groups[0]["graphs"][0]["steps"][1]["stages"]
    assert st[-1]["label"] == "reference collision check" and st[-1]["status"] == "fail"
    html = render(groups)
    assert html.count("<script") == 2 and "</script><script>" in html and "Touch bench \\u00b7 b1" in html


def test_generation_method_is_stated():
    """New diffusion vs a saved clip moved by IK vs cache vs nothing, from what API-1 recorded."""
    from agentic_humanoids.real.plan_graph import generation

    saved = generation({"state": "SUCCEEDED", "mode": "bank_only", "source": "bank", "bank_entry": "press_button_stand_1",
                        "bank_distance_m": 0.004, "ik": {"status": "corrected", "delta_m": 0.004, "residual_m": 1e-8}})
    assert saved["method"] == "saved" and "no diffusion ran" in saved["text"]
    assert ["IK moved the hand", "4.0 mm"] in saved["rows"] and ["clip", "press_button_stand_1"] in saved["rows"]
    old = generation({"state": "SUCCEEDED", "bank_entry": "press_button_stand_2"})  # runs before "source" was recorded
    assert old["method"] == "saved"
    new = generation({"state": "SUCCEEDED", "mode": "live", "source": "live", "valid_candidates": 3, "pre_ik_error_mm": 12.0},
                     approach={"ok": True})
    assert new["method"] == "new" and new["text"].startswith("NEW") and "straight line" in new["text"]
    assert generation({"state": "SUCCEEDED", "source": "cache"})["method"] == "cache"
    assert generation({"state": "FAILED"})["method"] == "none" and generation({})["method"] == "unknown"
    g = run_graph(_summary(plan={"object_id": "box_1", "press_point": [0.3, -0.15, 0.9], "safety": {"passed": True, "failures": []},
                                 "api1": {"state": "SUCCEEDED", "mode": "live", "source": "live"}}), "runs/real/z")
    assert g["gen"] == "new" and g["steps"][2]["gen_label"] == "new diffusion generation"
