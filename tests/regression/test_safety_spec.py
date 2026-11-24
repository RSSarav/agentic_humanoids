"""Doc-vs-code drift test for internal/Docs/SAFETY_FEASIBILITY.md (issue 012).

Every row ``| S-NN | check | value | unit | where | on violation | consumer | validate_in |`` of the threshold table is
parsed; each numeric / flag / mode value is compared with the live value from the config file or config model that
implements it.  A threshold changed in code but not in the doc (or the reverse) fails here.  CPU only, no Isaac.

Run: .envs/sonic/bin/python -m pytest tests/regression/test_safety_spec.py -q
"""
import os
import re
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO = Path(os.environ.get("AH_ROOT") or Path(__file__).resolve().parents[2])
DOC = REPO / "internal/Docs/SAFETY_FEASIBILITY.md"
SONIC = REPO / "submodules/GR00T-WholeBodyControl"
ROW = re.compile(r"^\| (S-\d\d) \|(.*)\|\s*$")


def doc_rows() -> dict:
    """``{id: [check, value, unit, where, action, consumer, validate_in]}`` from the doc's threshold table."""
    out = {}
    for line in DOC.read_text().splitlines():
        m = ROW.match(line)
        if m:
            out[m.group(1)] = [c.strip() for c in m.group(2).split(" | ")]
    return out


def _yaml(rel: str) -> dict:
    return yaml.safe_load((REPO / rel).read_text())


def _find(d, key):
    """First value of ``key`` anywhere in a nested dict (depth-first)."""
    if isinstance(d, dict):
        if key in d:
            return d[key]
        for v in d.values():
            r = _find(v, key)
            if r is not None:
                return r
    return None


def live_values() -> dict:
    """Live implemented value for every S-row that has a scalar value."""
    from agentic_humanoids.adapter.config import load_adapter_config
    from agentic_humanoids.adapter.validate import velocity_limits
    from agentic_humanoids.eval.config import load_eval_config
    from agentic_humanoids.sim.config import DetectorConfig
    from agentic_humanoids.tracking import GuardConfig, TrackerConfig
    from agentic_humanoids.tracking import guards as guards_mod

    a = load_adapter_config()
    v, c = a.validation, a.contact
    t = TrackerConfig.load()
    g = t.guards
    st = load_eval_config().stability
    det = DetectorConfig()
    orch = _yaml("configs/orchestrator.yaml")
    retry = _yaml("configs/orchestrator_retry.yaml")["policies"]
    button = _yaml("configs/scenes/button.yaml")["detector"]
    tiers = _yaml("configs/sim/button_tiers.yaml")
    vel = velocity_limits()
    vals = {
        "S-01": v.limit_tol_rad, "S-02": v.limit_margin_warn_rad, "S-03": v.vel_warn_fraction,
        "S-04": float(vel.min()), "S-05": float(vel.max()), "S-06": v.jump_speed_factor, "S-07": v.acc_warn_rad_s2,
        "S-08": v.root_lin_speed_max_m_s, "S-09": v.root_ang_speed_max_rad_s, "S-10": v.duration_min_s,
        "S-11": v.duration_max_s, "S-12": v.repair_max_overshoot_rad, "S-15": a.strict.waist_tol_rad,
        "S-16": c.penetration_warn_m, "S-17": c.penetration_err_m, "S-18": c.skate_err_m, "S-19": c.stand_drift_err_m,
        "S-20": a.ground.offset_m, "S-21": t.height_check_tol_m, "S-22": a.timescale.max_factor,
        "S-23": g["fall_z_m"], "S-24": g["fall_tilt_deg"], "S-25": g["fall_hold_s"], "S-26": g["fall_ref_margin_m"],
        "S-27": g["fall_ref_tilt_deg"], "S-28": g["limit_margin_rad"], "S-29": g["limit_hold_s"],
        "S-30": g["check_nan"], "S-31": g["on_trip"], "S-32": guards_mod.STEP_DT, "S-33": t.sonic_terminations,
        "S-41": t.contact_force_threshold_n, "S-42": button["press_threshold_m"],
        "S-43": button["min_consecutive_steps"], "S-44": button["hand_attribution_max_m"],
        "S-45": orch["press"]["penetration_m"], "S-46": st.fall_z_m, "S-47": st.fall_tilt_deg, "S-48": st.fall_hold_s,
        "S-49": orch["regrounding"]["max_contact_error_m"], "S-50": orch["reach"]["workspace_check"],
        "S-51": orch["servo"]["max_offset_m"], "S-52": orch["execution"]["max_segment_s"],
        "S-53": orch["state_timeouts_s"]["EXECUTE_SKILL"], "S-54": retry["ROBOT_FELL"]["action"],
    }  # fmt: skip
    # consistency the doc relies on: model defaults == YAML, scene detector == model default == main tier
    assert GuardConfig(**g) == GuardConfig(), "configs/tracking.yaml guards differ from GuardConfig defaults"
    assert det.press_threshold_m == button["press_threshold_m"] == tiers["tiers"]["main"]["detector"]["press_threshold_m"]
    assert det.min_consecutive_steps == button["min_consecutive_steps"]
    assert det.hand_attribution_max_m == button["hand_attribution_max_m"]
    assert retry["TRACKING_FAULT"]["action"] == "abort"
    if (SONIC / "sonic_release/config.yaml").exists():
        ev = yaml.safe_load((SONIC / "gear_sonic/config/manager_env/terminations/tracking/eval.yaml").read_text())
        rel = yaml.safe_load((SONIC / "sonic_release/config.yaml").read_text())
        term = _find(rel, "terminations")
        g1 = (SONIC / "gear_sonic/envs/manager_env/robots/g1.py").read_text()
        vals.update({
            "S-34": ev["anchor_pos"]["params"]["threshold"], "S-35": ev["anchor_ori_full"]["params"]["threshold"],
            "S-36": ev["ee_body_pos"]["params"]["threshold"], "S-37": term["anchor_pos"]["params"]["threshold"],
            "S-38": term["foot_pos_xyz"]["params"]["threshold"], "S-39": _find(rel, "action_clip_value"),
            "S-40": float(re.search(r"soft_joint_pos_limit_factor=([0-9.]+)", g1).group(1)),
        })  # fmt: skip
        assert term["anchor_pos"]["params"]["threshold_adaptive"] is True
        assert term["anchor_pos"]["params"]["down_threshold"] == 0.75
        assert ev["anchor_pos"]["params"]["threshold_adaptive"] is False
    return vals


def _parse(cell: str):
    if cell in ("true", "false"):
        return cell == "true"
    try:
        return float(cell)
    except ValueError:
        return cell


def test_table_shape_and_acceptance():
    rows = doc_rows()
    assert len(rows) >= 10, "012 acceptance: at least 10 thresholds"
    assert list(rows) == [f"S-{i:02d}" for i in range(1, len(rows) + 1)], "ids must be S-01.. consecutive"
    for k, r in rows.items():
        assert len(r) == 7, f"{k}: expected 7 cells after the id, got {len(r)} (a stray '|' in a cell?)"
        check, value, unit, where, action, consumer, validate_in = r
        assert check and value and unit and where and action, f"{k}: empty cell"
        if "(not applied)" not in check:
            assert consumer not in ("", "-"), f"{k}: consumer issue missing"
            assert re.fullmatch(r"\d{3}(\.\d)?", validate_in), f"{k}: validate_in {validate_in!r}"


def test_doc_values_match_code():
    rows = doc_rows()
    live = live_values()
    unchecked = {k for k in rows if k not in live}
    # rows without a scalar value: behaviour checked in test_behaviour_rows
    assert unchecked <= {"S-13", "S-14", "S-34", "S-35", "S-36", "S-37", "S-38", "S-39", "S-40"}, unchecked
    bad = {}
    for k, val in live.items():
        doc = _parse(rows[k][1])
        same = (doc == pytest.approx(float(val), rel=1e-9, abs=1e-12)) if isinstance(doc, float) and not isinstance(val, (bool, str)) else doc == val
        if not same:
            bad[k] = (rows[k][1], val)
    assert not bad, f"doc value != implemented value (doc, code): {bad}"


def test_behaviour_rows():
    """S-13 / S-14 (no scalar threshold): a NaN and a root-quaternion sign flip are adapter validation errors."""
    from agentic_humanoids.adapter.validate import check_finite, check_quat_continuity

    q = np.zeros((5, 29))
    q[2, 3] = np.nan
    pos, quat = np.zeros((5, 3)), np.tile([1.0, 0, 0, 0], (5, 1))
    assert [(i.code, i.severity) for i in check_finite(q, pos, quat)] == [("NAN_INF", "error")]
    quat[3] = -quat[3]
    assert [(i.code, i.severity) for i in check_quat_continuity(quat)] == [("QUAT_FLIP", "error")]
