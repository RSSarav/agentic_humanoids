"""GPU/Isaac validation of the SONIC closed-loop runtime (markers ``sim`` + ``gpu``; ``slow`` for the long stages).

Isaac can be launched only once per process, so each stage of ``scripts/tracking/validate_tracking.py`` runs in its
own subprocess (1-20 min each); with ``AH_REUSE_VALIDATION=1`` an existing result JSON is asserted on instead of
re-running the stage.  Run on a pinned idle GPU through the wrapper, from the repo root:

    scripts/remote/clifford/run_job.sh 1 logs/tracking_pytest_sim.log .envs/sonic/bin/python -m pytest tests/sim/test_tracking_sim.py -m sim -q
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(os.environ.get("AH_ROOT") or Path(__file__).resolve().parents[2])
OUT = REPO / "runs/tracking/validation"

pytestmark = [pytest.mark.sim, pytest.mark.gpu]
#: 138 measured tolerance between num_envs=1 and num_envs=2 (env 0, 25 s chained episode; tracking.md): max body
#: coordinate difference 0.085 m (not bitwise: differs from step 1), per-segment mpjpe_l within 0.34 mm
NUM_ENVS_TOL_M = 0.10
NUM_ENVS_TOL_MPJPE_MM = 0.5


def _stage(name: str, tag: str = "") -> dict:
    key = name + (f"_{tag}" if tag else "")
    p = OUT / f"{key}.json"
    if not (os.environ.get("AH_REUSE_VALIDATION") == "1" and p.exists()):
        log = REPO / f"logs/tracking_validate_{key}.log"
        cmd = [sys.executable, str(REPO / "scripts/tracking/validate_tracking.py"), "--stage", name]
        if tag:
            cmd += ["--tag", tag]
        with open(log, "w") as f:
            r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=3600, cwd=str(REPO))
        assert r.returncode == 0 and p.exists(), f"stage {key} failed; see {log} (rc={r.returncode})"
    return json.loads(p.read_text())


@pytest.fixture(scope="module")
def main():
    return _stage("main")


@pytest.fixture(scope="module")
def g2d():
    return _stage("g2d", "A"), _stage("g2d", "B")


def test_stand_2s_does_not_fall(main):
    s = main["stand"]
    assert s["status"] == "running" and not s["terminated"]
    assert 0.74 < s["pelvis_z_min"] and s["pelvis_z_max"] < 0.79
    assert s["drift_xy_m"] < 0.05
    assert s["n_steps"] == 100 and s["time_monotonic"] and not s["any_nan"]  # 056: 2 s -> 100 rows, no NaN


def test_native_examples_match_guide(main):
    for name, r in main["native"].items():
        assert r["status"] == "running", name
        assert r["mpjpe_l"] < (40.0 if "squat" in name else 30.0)
        if r["guide_mpjpe_l"]:
            assert abs(r["mpjpe_l"] - r["guide_mpjpe_l"]) < 3.0, (name, r)


def test_chain_without_reset_no_fall_no_teleport(main):
    c = main["chain"]
    assert c["status"] == "running" and not c["terminated"]
    assert c["swap_pelvis_jump_m"] < 1e-6 and c["swap_joint_jump_rad"] < 1e-6  # nothing teleported at the swap
    assert c["pelvis_z_min_window"] > 0.4
    assert len(c["segments"]) == 3


def test_reset_restores_standing(main):
    assert abs(main["reset_after_run"]["pelvis_z"] - 0.764) < 0.01 and abs(main["reset_after_run"]["knee"] - 0.669) < 1e-3


def test_g2d_two_chained_references_in_scene(g2d):
    a, _ = g2d
    ep = a["episode1"]
    tel = np.load(REPO / a["telemetry"])
    for k in ("right_hand_pos", "left_hand_pos", "foot_contact", "hand_contact", "button_pose", "button_vel"):
        assert k in tel.files, k  # 056 channels: hands, contacts, prop (button) pose + joint state
    stand = tel["segment_id"] == 0
    assert tel["foot_contact"][stand][1:].all()  # both feet loaded while standing (row 0: sensor right after reset)
    press = tel["segment_id"] == 2
    assert tel["hand_contact"][press, 1].any() and tel["button_travel"][press].max() > 0.005  # right hand + cap moved
    assert ep["kick"]["status"] == "ok" and ep["press"]["status"] == "ok"
    names = [s[0] for s in ep["segments"]]
    assert names[:3] == ["stand", "kick", "press"]  # one episode, no reset between the two references
    assert ep["press"]["max_travel_mm"] >= 0.0      # scene present and recorded (button travel channel exists)
    assert "success" in ep["press"]["detector"]     # in-loop sim.ButtonDetector ran through add_step_callback
    assert ep["kick"]["mpjpe_l"] < 30.0 and ep["press"]["mpjpe_l"] < 30.0
    assert "button_travel" in tel.files and len(tel["time_s"]) == ep["n_steps"]
    meta = json.loads((REPO / a["telemetry"]).with_name("telemetry.meta.json").read_text())
    assert len(meta["config_hash"]) == 16 and meta["git"]["repo"]["sha"] and len(meta["joint_names"]) == 29
    assert [m["source"] for m in meta["motion_sources"] if m["name"] in ("kick", "press")] == [
        "runs/import_dc/Kick/11_n.npz", "runs/import_dc/Button_Press/12_n.npz"]  # motion paths recorded


def test_g2d_metrics_088_089_090_from_file_alone(g2d):
    """056 acceptance: eval's tracking / end-effector / fall metrics from the saved file only (CPU)."""
    import importlib.util

    a, _ = g2d
    spec = importlib.util.spec_from_file_location("mft", REPO / "scripts/tracking/metrics_from_telemetry.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    r = mod.metrics_from_file(str(REPO / a["telemetry"]), "press")
    assert r["telemetry_checks"]["valid"], r["telemetry_checks"]
    assert 0 < r["tracking_088"]["mpjpe_l_mm"] < 30 and r["stability_090"]["fell"] is False
    assert r["contact_row"] is not None and r["ee_089"]["ee_err_world_at_contact_mm"] < 200


def test_g2d_deterministic_across_fresh_processes(g2d):
    a, b = g2d
    ta, tb = np.load(REPO / a["telemetry"]), np.load(REPO / b["telemetry"])
    for k in ("robot_q", "robot_qd", "robot_root_pos", "robot_root_quat", "robot_body_pos", "actions", "button_travel"):
        assert np.array_equal(ta[k], tb[k]), k
    assert a["episode1"] == b["episode1"]


def test_g2d_same_seed_repeat_in_one_process_is_bitwise(g2d):
    a, _ = g2d
    assert a["in_process_repeat"]["bitwise_equal"], a["in_process_repeat"]  # reset_physics re-creates PhysX
    assert a["episode2"] == a["episode1"]


def test_guards_fire_on_raw_height_and_reject_sunk_motion():
    r = _stage("guards")
    assert r["sonic_terminations"] is True
    for k in ("dc_Button_Press_0_n", "dc_Kick_11_n"):
        assert r[k]["status"] == "fell" and r[k]["guard"]["code"] == "ROBOT_FELL" and r[k]["time_s"] <= 1.5, r[k]
        assert r[k]["abort_file"]["valid"] and r[k]["abort_file"]["last_guard_code"] != 0, r[k]  # 056: abort -> valid file
    assert r["sunk_rejected"] == "INVALID_REQUEST"
    assert r["sunk_execute"] == {"status": "invalid", "code": "INVALID_REQUEST"}


def test_guards_without_sonic_terminations_use_own_fall_guard():
    """136: SONIC terminations are a switch; with them off, the fall is caught by our fall guard (058)."""
    r = _stage("guards", "noterm")
    assert r["sonic_terminations"] is False
    for k in ("dc_Button_Press_0_n", "dc_Kick_11_n"):
        g = r[k]["guard"]
        assert r[k]["status"] == "fell" and g["guard"] == "fall" and g["code"] == "ROBOT_FELL", r[k]
        assert r[k]["time_s"] <= 3.0 and r[k]["min_pelvis_z"] < 0.45, r[k]
        assert r[k]["abort_file"]["valid"] and r[k]["abort_file"]["terminated_rows"] == 0, r[k]


def test_slowdown_plays_for_the_clock_duration():
    """053: 215-frame 20 Hz clip at slow-down 1.5 plays PlaybackClock.steps_for(215, 20) = 802 steps (16.04 s) +- 1."""
    r = _stage("slowdown")
    assert r["status"] == "running" and abs(r["diff_steps"]) <= 1, r
    assert abs(r["playback_s"] - 16.05) <= 0.04, r  # 214 frame intervals x 50 ms x 1.5


def test_reset_spawn_settle_props_history():
    """017: spawn pose + 1 s settle, props/button back within 1 mm, observation history cleared, same seed bitwise."""
    r = _stage("reset")
    st = r["settle"]
    # spawn error = pelvis sway during the 1 s settle (feet stay within 1 cm; measured 18.5 mm pelvis, 0.6 mm feet)
    assert st["pass"] and st["steps"] == 50 and st["spawn_xy_err_m"] < 0.025 and st["spawn_yaw_err_rad"] < 0.05, st
    assert r["props_pass"], r["after_reset"]  # box, button pose and cap within 1 mm right after reset()
    p = r["perturbed"]  # the props really were disturbed before the reset
    assert p["button_pos_err_mm"] > 100 and p["button_travel_written_mm"] > 5 and p["box_pose"][2] > 0.12, p
    assert r["history_cleared"], (r["perturbed"], r["after_reset"])
    assert r["same_seed_settled_bitwise"]


def test_action_parity_with_sonic_eval_loop():
    """136 step 3: our stepping vs SONIC's evaluate_policy loop; our motion-lib entry vs SONIC's PKL entry."""
    r = _stage("parity")
    assert r["control_max_abs_diff"] == 0.0  # same path twice in one process: bitwise
    assert r["loop_max_abs_diff"] < 1e-5, r
    assert r["native_entry_max_abs_diff"] < 1e-5, r


def test_num_envs_variation_determinism():
    """138: the same episode with num_envs 1 and 2 (env 0 recorded); measured tolerance asserted."""
    from agentic_humanoids.tracking.telemetry import compare_runs

    r1, r2 = _stage("numenvs", "1"), _stage("numenvs", "2")
    assert r1["episode"]["kick"]["status"] == r2["episode"]["kick"]["status"] == "ok"
    t1, t2 = np.load(REPO / r1["telemetry"]), np.load(REPO / r2["telemetry"])
    d = compare_runs(t1, t2)
    assert d["len_a"] == d["len_b"], d
    assert d["robot_body_pos"] <= NUM_ENVS_TOL_M, d
    for k in ("kick", "press"):
        assert abs(r1["episode"][k]["mpjpe_l"] - r2["episode"][k]["mpjpe_l"]) <= NUM_ENVS_TOL_MPJPE_MM, (r1, r2)


def test_physics_sanity():
    r = _stage("sanity")
    for k in ("joints", "limits", "pd_gains", "fingers_fixed", "stand_10s", "foot_contacts"):
        assert r[k]["pass"], (k, r[k])
    assert r["mass"]["pass"] and r["all_pass"]  # 34.394 kg measured = main.urdf total


@pytest.mark.slow
def test_dreamcontrol_14_survive_with_ground_fix_no_false_guards():
    r = _stage("dc14")
    assert r["guard_trips"] <= r["n"] - r["survived"]
    assert r["survived"] == r["n"] == 14 and r["guard_trips"] == 0  # 058: zero false positives on the 14 motions
    assert r["dc"]["dc_Button_Press_0_n"]["mpjpe_l"] <= 19.0  # 054 test (b), DR off: R2 16.0 mm + 3 mm
    assert r["mean_mpjpe_l_mm"] <= 24.6  # R2 F29 mean 21.6 mm + 3 mm (experiment.md C5); SONIC bar is 30 mm


@pytest.mark.slow
def test_three_segment_chains():
    r = _stage("chain3")
    assert r["all_ok"], r


@pytest.mark.slow
def test_300s_hold_is_stable():
    r = _stage("hold300")
    assert r["status"] == "running" and r["steps"] == 15000
    assert r["max_drift_xy_m"] < 0.05 and r["pelvis_z_min"] > 0.7
    assert r["n_hold_extensions"] >= 10


@pytest.mark.slow
def test_domain_randomization_launches_and_tracks():
    r = _stage("dr")
    assert all(v["status"] == "running" for v in r["native"].values())
    bp = r["dc_Button_Press_0_n"]
    assert bp["status"] == "running" and abs(bp["mpjpe_l"] - 16.0) <= 3.0  # 054 test (a): DR on, R2 16.0 +- 3.0 mm
    assert bp["dr_on_minus_off_mm"] is not None  # 054 test (b): (a)-(b) difference stored in the summary JSON


@pytest.fixture(scope="module")
def drseeds():
    return _stage("drseeds", "A"), _stage("drseeds", "B")


def test_dr_per_reset_same_seed_bitwise_different_seeds_differ(drseeds):
    """Eval request 1: DR on, seeds 0,1,2,0,1,2 in one process; the draw follows the reset seed."""
    a, _ = drseeds
    assert all(e["status"] == "ok" for e in a["episodes"]), [e["status"] for e in a["episodes"]]
    assert a["same_seed_same_draw"] and a["same_seed_all_bitwise"], a["same_seed_repeat"]
    assert a["different_seeds_all_differ"], a["different_seeds"]
    assert a["nominal_identical_every_reset"]  # PhysX re-created before every draw: nothing accumulates
    assert a["all_in_range"], [e["in_range"] for e in a["episodes"]]
    assert a["meta_has_draw"]  # the draw is recorded in the telemetry meta.json (key `dr`)
    assert set(a["episodes"][0]["terms"]) == {"physics_material", "add_joint_default_pos", "base_com",
                                               "randomize_rigid_body_mass"}


def test_dr_per_reset_draw_depends_only_on_the_seed_across_processes(drseeds):
    _, b = drseeds
    cross = b["cross_process_vs_A"]
    assert all(v["same_draw"] and v["bitwise_equal"] for v in cross.values()), cross
