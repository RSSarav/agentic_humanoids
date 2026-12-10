"""Real planner with live DreamControl generation (``executor.generation_mode: live``) and the agent's motion prompt."""

from __future__ import annotations

from agentic_humanoids.common.errors import service_unavailable
from agentic_humanoids.motiongen.service.errors import failed_result
from agentic_humanoids.real.capture import synthetic_capture
from agentic_humanoids.real.config import load_real_config
from agentic_humanoids.real.executor import RealPressExecutor
from agentic_humanoids.real.runtime import RealTabletopPerceiver, driver_factory
from agentic_humanoids.schemas import SkillRequest

OVER = {"agent": {"provider": "mock", "motion_prompt": True}, "walk": {"enabled": False},
        "executor": {"generation_mode": "live", "api1_url": "http://api1.test", "api1_num_candidates": 4}}  # fmt: skip


def _executor(tmp_path, monkeypatch, over=OVER):
    cfg = load_real_config(overrides=over)
    per = RealTabletopPerceiver(synthetic_capture((0.32, -0.15, 0.95), cfg=cfg), cfg)
    oid = per.perceive().objects[0].object_id
    seen: list[dict] = []

    class Client:
        def __init__(self, base_url=None, download_dir=None, **kw):
            seen.append({"base_url": base_url, "download_dir": str(download_dir)})

        def generate_motion(self, req, timeout_s=None):
            seen.append({"req": req, "timeout_s": timeout_s})
            return failed_result(req["request_id"], service_unavailable("motiongen service not reachable at http://api1.test"))

    monkeypatch.setattr("agentic_humanoids.motiongen.service.client.MotionGenClient", Client)
    return RealPressExecutor(per, cfg, tmp_path, None), oid, seen


def test_live_mode_sends_target_and_prompt_to_the_service(tmp_path, monkeypatch):
    ex, oid, seen = _executor(tmp_path, monkeypatch)
    res = ex(SkillRequest(skill_id="press_button_stand", object_id=oid, request_id="r1",
                          options={"motion_prompt": "a person stands in place, gently touches a small object"}), 0)  # fmt: skip
    assert seen[0]["base_url"] == "http://api1.test" and seen[0]["download_dir"].endswith("step0/api1")
    req = seen[1]["req"]
    assert req["options"] == {"mode": "live", "prompt": "a person stands in place, gently touches a small object"}
    assert req["num_candidates"] == 4 and req["target"]["frame"] == "robot_base" and seen[1]["timeout_s"] == 900.0
    assert res.status.value == "ERROR" and res.error.code.value == "SERVICE_UNAVAILABLE"  # reported, never raised
    assert res.provenance.extra["plan"]["api1"]["mode"] == "live" and res.provenance.extra["executed_on_robot"] is False


def test_live_mode_without_a_prompt_uses_the_skill_text(tmp_path, monkeypatch):
    ex, oid, seen = _executor(tmp_path, monkeypatch)
    ex(SkillRequest(skill_id="press_button_stand", object_id=oid, request_id="r2"), 0)
    assert seen[1]["req"]["options"] == {"mode": "live"}


def test_default_stays_bank_only_and_ignores_the_prompt():
    cfg = load_real_config()
    assert cfg.executor.generation_mode == "bank_only" and cfg.agent.motion_prompt is False


def test_agent_may_write_the_prompt_only_when_switched_on():
    from agentic_humanoids.agent.tools import build_tools
    from agentic_humanoids.real.motion_prompt import AGENT_PROMPT, with_motion_prompt

    cfg = load_real_config(overrides=OVER)
    df = with_motion_prompt(driver_factory(cfg), cfg)
    drv = df(None)
    assert drv.cfg.motion_prompt_skills == ["press_button_stand"] and df.provider is drv.provider
    scene = RealTabletopPerceiver(synthetic_capture((0.32, -0.15, 0.95), cfg=cfg), cfg).perceive()
    plan = next(t for t in build_tools(drv.registry, scene, cfg=drv.cfg) if t.name == "plan_sequence")
    assert "motion_prompt" in plan.parameters["properties"]["steps"]["items"]["properties"]
    assert "stands in place" in AGENT_PROMPT


def test_claude_code_provider_is_told_about_the_prompt():
    from agentic_humanoids.real.motion_prompt import with_motion_prompt

    cfg = load_real_config(overrides=OVER | {"agent": {"provider": "claude_code", "motion_prompt": True}})
    df = with_motion_prompt(driver_factory(cfg), cfg)
    assert len(df.provider.enabled_skills) == 1 and "motion_prompt" in df.provider.enabled_skills[0]


def test_aim_moves_by_the_measured_pelvis_offset_and_the_bias(tmp_path, monkeypatch):
    over = OVER | {"executor": OVER["executor"] | {"aim_from_measured_pelvis": True, "target_bias_m": [0.01, 0.0, 0.02]}}
    ex, oid, seen = _executor(tmp_path, monkeypatch, over)
    res = ex(SkillRequest(skill_id="press_button_stand", object_id=oid, request_id="r3"), 0)
    plan = res.provenance.extra["plan"]
    sent, hand, pel = seen[1]["req"]["target"]["position"], plan["hand_target"], plan["pelvis_xy_from_feet_m"]
    assert [round(a - h, 4) for a, h in zip(sent, hand)] == [round(0.01 - pel[0], 4), round(-pel[1], 4), 0.02]
    assert plan["aim"] == [round(v, 4) for v in sent] and plan["hand_target"] != plan["aim"]


def test_aim_is_the_hand_target_by_default(tmp_path, monkeypatch):
    ex, oid, seen = _executor(tmp_path, monkeypatch)
    res = ex(SkillRequest(skill_id="press_button_stand", object_id=oid, request_id="r4"), 0)
    assert res.provenance.extra["plan"]["aim_shift_m"] == [0.0, 0.0, 0.0]


def test_hand_target_moves_the_hand_so_the_side_contact_point_lands_on_the_face():
    from agentic_humanoids.real.executor import hand_target

    over = {"gripper": {"enabled": True, "press_contact_offset_m": 0.17, "press_contact_side_m": [0.03, -0.004]},
            "executor": {"press_depth_m": 0.0}}  # fmt: skip
    cfg = load_real_config(overrides=over)
    assert hand_target([0.40, -0.20, 0.90], cfg).round(3).tolist() == [0.23, -0.23, 0.904]  # right hand
    assert hand_target([0.40, 0.20, 0.90], cfg).round(3).tolist() == [0.23, 0.23, 0.904]    # left hand: mirrored
