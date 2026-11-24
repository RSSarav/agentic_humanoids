"""Unit tests for eval gates and config (R3 three-tier gating)."""

from pathlib import Path

import pytest
import yaml

from agentic_humanoids.eval.config import EeCfg, JitterCfg, StabilityCfg, StatsCfg, load_eval_config
from agentic_humanoids.eval.gates import check_op, evaluate_gates, tier_verdicts

REPO = Path(__file__).resolve().parents[2]


def test_config_defaults_match_yaml():
    raw = yaml.safe_load((REPO / "configs/eval_gates.yaml").read_text())
    cfg = load_eval_config()
    for name, model in (
        ("stability", StabilityCfg),
        ("jitter", JitterCfg),
        ("ee", EeCfg),
        ("stats", StatsCfg),
    ):
        assert model(**raw[name]) == model()  # pydantic defaults equal the yaml values
        assert getattr(cfg, name) == model()


def test_all_r3_gates_present_with_r3_numbers():
    g = {x.id: x for x in load_eval_config().gates}
    assert g["t2.mpjpe_l_mm"].gate == 30.0 and g["t2.mpjpe_l_mm"].goal == 25.0
    assert g["t2.mpjpe_l_relaxed_mm"].gate == 45.0
    assert (
        g["t2.mpjpe_l_vr_3points_mm"].gate == 25.0 and g["t2.hand_pelvis_rel_mean_mm"].gate == 25.0
    )
    assert g["t2.hand_pelvis_rel_p90_mm"].gate == 35.0 and g["t2.underreach_p95_mm"].gate == 8.0
    assert (
        g["t3.press_rate"].gate == 0.8
        and g["t3.press_wilson_lower"].gate == 0.7
        and g["t3.press_rate"].min_n == 50
    )
    assert g["t1.max_joint_speed_rad_s"].gate == 6.0 and g["t1.smoothness_1_per_s"].gate == 20.0
    assert (
        load_eval_config().stability.fall_z_m == 0.45
        and load_eval_config().stability.fall_hold_s == 0.2
    )


def test_override_changes_gate_value():
    cfg = load_eval_config(overrides=["stability.fall_z_m=0.40"])
    assert cfg.stability.fall_z_m == 0.40


def test_check_op():
    assert check_op(5, "in", [5, 6]) and not check_op(6.1, "in", [5, 6])
    assert check_op(1.0, "==", 1.0)
    with pytest.raises(ValueError):
        check_op(1, "<", 2)


def _rows():
    return [
        {
            "key": "F29__dc_Pick_10_n",
            "mpjpe_l_mm": 17.3,
            "fell_int": 0,
            "ee_err_pelvis_at_contact_mm": 14.4,
            "mpjpe_l_vr_3points_mm": 15.0,
        },
        {
            "key": "F29__dc_Button_Press_0_n",
            "mpjpe_l_mm": 31.0,
            "fell_int": 0,
            "ee_err_pelvis_at_contact_mm": 40.0,
            "mpjpe_l_vr_3points_mm": 20.0,
        },
        {
            "key": "F29__dc_Sit_0_n",
            "mpjpe_l_mm": 39.7,
            "fell_int": 0,
            "mpjpe_l_vr_3points_mm": 30.0,
        },
        {
            "key": "F29__dc_Ground_Pick_0_n",
            "mpjpe_l_mm": 31.4,
            "fell_int": 0,
            "ee_err_pelvis_at_contact_mm": 20.0,
        },
    ]


def test_per_run_gate_class_routing_and_worst_value():
    r = {x.id: x for x in evaluate_gates(_rows(), tiers=("T2",))}
    g = r["t2.mpjpe_l_mm"]  # excludes Sit and Ground_Pick
    assert (
        g.n == 2
        and g.status == "fail"
        and g.value == 31.0
        and g.failing == ["F29__dc_Button_Press_0_n"]
    )
    rel = r["t2.mpjpe_l_relaxed_mm"]
    assert rel.n == 2 and rel.status == "pass" and rel.value == 39.7 and rel.goal_met is None
    assert r["t2.falls"].status == "pass"


def test_aggregate_stats_and_missing_metric_skipped():
    r = {x.id: x for x in evaluate_gates(_rows(), tiers=("T2",))}
    h = r["t2.hand_pelvis_rel_mean_mm"]  # applies Button_Press|Pick: 3 runs have the metric
    assert (
        h.n == 3
        and h.value == pytest.approx((14.4 + 40 + 20) / 3)
        and h.status == "pass"
        and h.goal_met is False
    )
    assert r["t2.mpjpe_l_vr_3points_mm"].value == pytest.approx((15 + 20 + 30) / 3)


def test_requires_and_not_evaluated_reasons():
    rows = _rows()
    r = {x.id: x for x in evaluate_gates(rows, tiers=("T2",))}
    assert (
        r["t2.underreach_p95_mm"].status == "not_evaluated"
        and "precondition" in r["t2.underreach_p95_mm"].reason
    )
    for row in rows:
        row.update(commanded_penetration_mm=15.0, underreach_at_contact_mm=3.0)
    r2 = {x.id: x for x in evaluate_gates(rows, tiers=("T2",))}
    assert r2["t2.underreach_p95_mm"].status == "pass" and r2[
        "t2.underreach_p95_mm"
    ].value == pytest.approx(3.0)
    rows[0]["commanded_penetration_mm"] = (
        5.0  # a run below the precondition is not counted, not passed
    )
    assert {x.id: x for x in evaluate_gates(rows, tiers=("T2",))}["t2.underreach_p95_mm"].n == 3


def test_t3_needs_n50_and_wilson():
    ok = [
        {"key": f"r{i}", "pressed_int": int(i < 45), "fell_int": 0, "unintended_contacts": 0}
        for i in range(50)
    ]
    r = {x.id: x for x in evaluate_gates(ok, tiers=("T3",))}
    assert r["t3.press_rate"].status == "pass" and r["t3.press_rate"].value == pytest.approx(0.9)
    assert r["t3.press_wilson_lower"].status == "pass" and r[
        "t3.press_wilson_lower"
    ].value == pytest.approx(0.786, abs=1e-3)
    assert r["t3.press_rate"].goal_met is False  # 0.9 < 0.95 goal
    small = {x.id: x for x in evaluate_gates(ok[:30], tiers=("T3",))}
    assert (
        small["t3.press_rate"].status == "insufficient_n" and small["t3.press_rate"].passed is None
    )
    bad = [
        {"key": f"r{i}", "pressed_int": int(i < 38), "fell_int": 0, "unintended_contacts": 0}
        for i in range(50)
    ]
    rb = {x.id: x for x in evaluate_gates(bad, tiers=("T3",))}
    assert rb["t3.press_rate"].status == "fail" and rb["t3.press_wilson_lower"].status == "fail"


def test_tier_verdicts_and_provisional_never_decides():
    rows = [
        {
            "key": "x_press_button_stand_1",
            "drift_since_start_mm": 80.0,
            "fell_int": 0,
            "mpjpe_l_mm": 20.0,
        }
    ]
    res = evaluate_gates(rows, tiers=("T2",))
    d = {g.id: g for g in res}["t2.pelvis_drift_mm"]
    assert d.provisional and d.status == "fail"
    v = tier_verdicts(res)["T2"]
    assert v["verdict"] != "fail" or any(g.status == "fail" and not g.provisional for g in res)
    assert v["fail"] == 1  # counted, but the verdict is decided by non-provisional gates only
    assert v["verdict"] == "incomplete"  # others not evaluated


def test_in_gate_range():
    rows = [{"key": "a", "ref_penetration_mm": 12.0}, {"key": "b", "ref_penetration_mm": 25.0}]
    g = {x.id: x for x in evaluate_gates(rows, tiers=("T1",))}["t1.penetration_mm"]
    assert g.status == "fail" and g.value == 25.0 and g.failing == ["b"]
