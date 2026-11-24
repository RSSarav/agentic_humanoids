"""Unit tests for candidate ranking (issue 131): known-best cases, gates, tie-break, config-only weight flip,
skipped terms, latency, and the 033.2 selection rule helpers. CPU only."""
import time

import numpy as np
import pytest

from agentic_humanoids.motiongen.latency import pareto_front, select_config, total_guide_steps
from agentic_humanoids.motiongen.ranking import (SCORERS, RankCandidate, load_ranking_config, rank,
                                                 register_scorer)
from agentic_humanoids.schemas import CanonicalMotion


def _motion(speed_scale=0.0, yaw_deg=0.0, n=40):
    m = CanonicalMotion.standing(n)
    q = m.q.copy()
    q[:, 22] = speed_scale * np.sin(np.linspace(0, np.pi, n))      # right shoulder pitch
    yaw = np.radians(yaw_deg) * np.linspace(0, 1, n)
    quat = np.stack([np.cos(yaw / 2), 0 * yaw, 0 * yaw, np.sin(yaw / 2)], 1)
    return m.copy(q=q, root_quat=quat.astype(np.float32))


@pytest.mark.parametrize("cands,best", [
    # 1: contact error decides
    ([({"contact_error_m": 0.03}, None), ({"contact_error_m": 0.01}, None), ({"contact_error_m": 0.02}, None)], 1),
    # 2: equal contact, the slower motion wins
    ([({"contact_error_m": 0.01}, _motion(2.0)), ({"contact_error_m": 0.01}, _motion(0.3))], 1),
    # 3: heading deviation
    ([({"contact_error_m": 0.01}, _motion(0.3, 40.0)), ({"contact_error_m": 0.01}, _motion(0.3, 2.0))], 1),
    # 4: IK correction magnitude
    ([({"contact_error_m": 0.0, "ik_correction_m": 0.12}, None), ({"contact_error_m": 0.0, "ik_correction_m": 0.02}, None)], 1),
    # 5: the best raw score is gated (contact error above the 0.15 m gate)
    ([({"contact_error_m": 0.20}, None), ({"contact_error_m": 0.05}, None)], 1),
])
def test_known_best(cands, best):
    r = rank([RankCandidate(i, 0, m, [], dict(mt)) for i, (mt, m) in enumerate(cands)])
    assert r.selected_index == best
    ok = [t for t in r.table if not t["gated"]]
    assert r.row(best)["score"] == min(t["score"] for t in ok)


def test_all_rejected_and_reasons():
    r = rank([RankCandidate(0, 0, None, ["heading_too_large"]), RankCandidate(1, 0, None, ["ik:TARGET_UNREACHABLE"])])
    assert r.selected_index is None and r.error.code.value == "NO_FEASIBLE_CANDIDATE"
    assert r.error.detail["reasons"] == {"0": ["heading_too_large"], "1": ["ik:TARGET_UNREACHABLE"]}


def test_validation_errors_gate_unless_ignored():
    m = _motion(0.3).copy(validation={"passed": False, "errors": [{"code": "JOINT_LIMIT"}], "warnings": []})
    c = [RankCandidate(0, 0, m, [], {"contact_error_m": 0.0}), RankCandidate(1, 0, None, [], {"contact_error_m": 0.1})]
    assert rank(c).selected_index == 1
    cfg = load_ranking_config({"gates": {"ignore_validation_codes": ["JOINT_LIMIT"]}})
    assert rank(c, cfg).selected_index == 0


def test_deterministic_tie_break_by_seed_then_index():
    c = [RankCandidate(i, s, None, [], {"contact_error_m": 0.01}) for i, s in [(0, 2), (1, 1), (2, 1)]]
    assert rank(c).order == [1, 2, 0]


def test_yaml_weight_flip_changes_ranking_without_code():
    a = RankCandidate(0, 0, _motion(2.0), [], {"contact_error_m": 0.005})   # accurate but fast
    b = RankCandidate(1, 0, _motion(0.2), [], {"contact_error_m": 0.03})    # slow but less accurate
    assert rank([a, b]).selected_index == 0
    flip = load_ranking_config({"weights": {"contact_error": 0.05, "max_joint_speed": 1.0}})
    assert rank([a, b], flip).selected_index == 1


def test_skipped_terms_reported_not_zero():
    r = rank([RankCandidate(0, 0, None, [], {"contact_error_m": 0.01})])
    assert {"max_joint_speed", "max_joint_accel", "foot_skate", "heading_deviation", "correction_magnitude"} <= set(r.skipped_terms)
    assert set(r.row(0)["terms"]) == {"contact_error"}


def test_external_scorer_plugs_in_by_name():
    @register_scorer("trackability_test")
    def _t(c, ctx):
        return c.metrics.get("track")

    c = [RankCandidate(0, 0, None, [], {"contact_error_m": 0.01, "track": 0.9}),
         RankCandidate(1, 0, None, [], {"contact_error_m": 0.02, "track": 0.1})]
    cfg = load_ranking_config({"weights": {"trackability_test": 1.0}, "saturation": {"trackability_test": 1.0}})
    assert rank(c, cfg).selected_index == 1
    del SCORERS["trackability_test"]


def test_ranking_is_fast_for_k8():
    c = [RankCandidate(i, 0, _motion(0.1 * i, 3.0 * i, n=205), [], {"contact_error_m": 0.01 * i, "ik_correction_m": 0.01})
         for i in range(8)]
    rank(c)
    t = time.perf_counter()
    r = rank(c)
    assert (time.perf_counter() - t) * 1000 < 50 and r.elapsed_ms < 50


def test_latency_rule_and_pareto():
    rows = [{"config": "default/default", "latency_s": 240.0, "err_m": 0.06, "reject": 0.05},
            {"config": "ddim100/scaled", "latency_s": 30.0, "err_m": 0.07, "reject": 0.10},
            {"config": "ddim50/noburst", "latency_s": 10.0, "err_m": 0.12, "reject": 0.30}]
    s = select_config(rows, "default/default")
    assert s["go"] and s["choice"] == "ddim100/scaled" and s["speedup"] == 8.0
    rows[1]["err_m"] = 0.09                                          # +3 cm -> not eligible -> no-go
    assert select_config(rows, "default/default")["go"] is False
    assert [r["config"] for r in pareto_front(rows)] == ["ddim50/noburst", "ddim100/scaled", "default/default"]
    assert total_guide_steps("ddim50", "default") == 5400
