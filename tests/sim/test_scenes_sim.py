"""Sim tests (Isaac Lab + SONIC robot, one GPU): task scenes, attachment grasp, detectors in sim, button tiers.

Marked ``sim`` and ``gpu``. Uses the outputs of scripts/sim/run_m3a_smoke.sh under runs/sim/scenes_m3a/ and runs the
missing ones first (each run = one headless Isaac launch, 2-3 min; set SONIC_GPU or launch through
scripts/remote/clifford/run_job.sh). Checks (spec acceptance):
  * 065 tabletop: builds with the robot; objects settle (|disp| < 5 mm, penetration < 2 mm in 2 s); GT round trip;
  * 141 + 086: scripted palm attaches / lifts / detaches; follow error < 5 mm; pick detector success (attach mode);
    no attach when the palm passes 0.1 m away;
  * 066 + 087: balls settle (< 1 cm/s within 1 s); ball released 0.3 m above the basket floor stays inside 3 s;
  * 067.1: untouched ball not kicked, pushed ball kicked (ground and floating ball);
  * 067.2: pelvis proxy on the seat -> seated, beside the chair -> not seated;
  * button tiers: probe presses activate both tiers at every swept stiffness, return < 0.5 s, no gravity activation.
Run: scripts/remote/clifford/run_job.sh 7 logs/sim_scenes_test.log .envs/sonic/bin/python -m pytest tests/sim/test_scenes_sim.py -m sim -q
"""
import json
import subprocess
from pathlib import Path

import pytest

from agentic_humanoids.sim.scene_analysis import analyze_env, analyze_probe_env

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/sim/scenes_m3a"


def _ensure(run: str, pattern: str = "env*"):
    if not list((OUT / run).glob(f"{pattern}/telemetry.npz")):
        subprocess.run([str(ROOT / "scripts/sim/run_m3a_smoke.sh"), run], check=True, cwd=ROOT)
    return sorted((OUT / run).glob(pattern), key=lambda p: p.name)


def _rows(run):
    return [analyze_env(d) for d in _ensure(run)]


@pytest.mark.sim
@pytest.mark.gpu
@pytest.mark.parametrize("run", ["tabletop", "ball_basket", "kick", "sit"])
def test_scene_envs_meet_expectations(run):
    rows = _rows(run)
    assert rows, run
    bad = [(r["env"], r["expect"], r.get("events")) for r in rows if r["verdict"] is False]
    assert bad == [], bad
    for r in rows:
        assert not r["terminated"], r["env"]
        if "gt_roundtrip_m" in r:
            assert r["gt_roundtrip_m"] < 1e-6


@pytest.mark.sim
@pytest.mark.gpu
def test_attachment_follow_error_under_5mm():
    for r in _rows("tabletop"):
        if r["expect"] == "pick_success":
            assert r["follow_err_m"] is not None and r["follow_err_m"] < 0.005, r


@pytest.mark.sim
@pytest.mark.gpu
@pytest.mark.parametrize("tier", ["main", "stress"])
def test_button_tier_probe_all_stiffness(tier):
    cfg = json.loads((OUT / f"button_{tier}.json").read_text()) if (OUT / f"button_{tier}.json").exists() else None
    envs = _ensure(f"button_{tier}", "stand_env*")
    cfg = cfg or json.loads((OUT / f"button_{tier}.json").read_text())
    for d in envs:
        r = analyze_probe_env(d, cfg["threshold_m"], cfg["probe"]["settle"])
        assert r["passed"], (d.name, r)


@pytest.mark.sim
@pytest.mark.gpu
@pytest.mark.parametrize("tier", ["main", "stress"])
def test_button_gt_prim_paths_are_the_spawned_links(tier):
    """Button GT written by probe runs maps to the cap link of the ButtonScene articulation (not a Prop_ prim)."""
    from agentic_humanoids.sim.ground_truth import SceneGroundTruth

    for d in _ensure(f"button_{tier}", "stand_env*"):
        gt = SceneGroundTruth.load_json(d / "gt_step0000.json")
        e = gt.env_id
        assert gt.get("button").prim_paths == [f"/World/envs/env_{e}/ButtonScene/button_cap"], d.name
        assert gt.extras["static_prim_paths"]["button_wall"] == f"/World/envs/env_{e}/ButtonScene/button_base"
        assert gt.object_for_prim(f"/World/envs/env_{e}/ButtonScene/button_cap/visuals") == "button"


@pytest.mark.sim
@pytest.mark.gpu
def test_kick_uses_the_scene_direction_horizontally():
    """The motion-placed ball's 3D kick direction points down; the kick must be measured horizontally (no fall)."""
    for r in _rows("kick"):
        assert r["kick"]["direction_xy"] is not None
        if r["expect"] == "not_kicked":
            assert r["kick"]["displacement_m"] < 0.01, r["kick"]
