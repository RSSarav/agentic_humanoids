"""DreamControl's shipped policies in MuJoCo through this repo's runner, and the operator launcher's dry run.

Slow (about 1 minute), CPU. Skips without torch, mujoco, or a DreamControl checkout in ``AH_DC_DIR``:
    AH_DC_DIR=<DreamControl checkout> python -m pytest tests/unit/test_dc_policy_sim.py -q -m slow
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.slow
pytest.importorskip("torch")
mujoco = pytest.importorskip("mujoco")
if not os.environ.get("AH_DC_DIR") or not (Path(os.environ["AH_DC_DIR"]).expanduser() / "Sim2Real/deploy/policies").is_dir():
    pytest.skip("AH_DC_DIR does not point at a DreamControl checkout", allow_module_level=True)

import numpy as np  # noqa: E402

from agentic_humanoids.real.dc_policy import dc_dir, load_dc_policies  # noqa: E402
from agentic_humanoids.real.dc_policy_sim import SimOptions, build_model, run_policy_sim  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
ROBOT = REPO / "scripts/real/robot"
sys.path.insert(0, str(ROBOT))
TARGET = (0.39, -0.15, 0.293)


@pytest.fixture(scope="module")
def cfg():
    return load_dc_policies()


def test_built_scene_equals_the_shipped_scene_file(cfg):
    ours = build_model(cfg, cfg.scenes["dc_pick_side_ub"]["shipped"], dc_dir(), fixed_base=True)
    theirs = mujoco.MjModel.from_xml_path(str(dc_dir() / cfg.dreamcontrol.robot_dir / "scene_fixed_base_pick.xml"))
    assert (ours.nq, ours.nu, ours.ngeom) == (theirs.nq, theirs.nu, theirs.ngeom)
    for name in ("body_mass", "body_inertia", "geom_size", "geom_friction", "dof_frictionloss", "dof_armature",
                 "dof_damping", "actuator_gear"):
        assert np.allclose(getattr(ours, name), getattr(theirs, name)), name
    assert ours.opt.timestep == theirs.opt.timestep and np.allclose(ours.opt.gravity, theirs.opt.gravity)


def test_pick_ub_lifts_and_holds_in_the_training_scene(cfg):
    s = run_policy_sim(cfg, "dc_pick_side_ub", dc_dir(), TARGET)["summary"]
    assert s["obj_on_platform_at_rest"] and s["held_at_end"]
    assert 0.03 < s["lift_end_m"] < 0.10                       # measured 0.064 m
    assert 4.7 <= s["t_grasp_cmd"] <= 4.85                      # PICK_TIME 4.75 s: the command is a function of time
    assert s["t_off_platform"] - s["t_grasp_cmd"] < 1.0         # the lift starts within a second of the command


def test_pick_ub_on_the_29_dof_model_with_the_waist_held(cfg):
    res = run_policy_sim(cfg, "dc_pick_side_ub", dc_dir(), TARGET, opts=SimOptions(robot_dof=29))
    assert res["meta"]["nu"] == 43 and res["summary"]["held_at_end"] and res["summary"]["lift_end_m"] > 0.03


def test_whole_body_pick_stays_up(cfg):
    s = run_policy_sim(cfg, "dc_pick_side", dc_dir(), (0.39, -0.15, 0.213))["summary"]
    assert s["stays_up"] and s["pelvis_z_min"] > 0.7 and s["pelvis_tilt_max_deg"] < 10.0


def test_adapter_on_the_fake_hand_fires_with_the_policy(cfg):
    import dc_hand_adapter as dha
    import inspire_hand_sim as fake

    port, stop = fake.serve_tcp(fake.FakeHand(block={1: 400, 2: 400, 3: 400, 4: 600}))
    hands = dha.InspireHandAdapter({"right": dha.ih.Hand(f"right=tcp:127.0.0.1:{port}")}, settings={"speed": 1000},
                                   debounce_ticks=cfg.hand_adapter.debounce_ticks)
    try:
        res = run_policy_sim(cfg, "dc_pick_side_ub", dc_dir(), TARGET, opts=SimOptions(realtime=True, duration_s=7.0),
                             hands=hands)
    finally:
        hands.close()
        stop()
    s = res["summary"]
    assert abs(s["t_adapter_grasp_request"] - s["t_grasp_cmd"]) <= 0.03
    assert 0.05 <= s["t_adapter_grasp_commit"] - s["t_adapter_grasp_request"] <= 0.2      # 5 ticks of debounce
    assert s["adapter_grasp_held"] is True
    assert hands.slowest_call_s < 0.01                           # never blocks the 20 ms control tick
    assert not any(e["event"] in ("aborted", "error") for e in res["hand_events"])


def test_launcher_dry_run_drives_dreamcontrols_controller_with_our_hand(cfg):
    pytest.importorskip("scipy")                                 # DreamControl's rotation helper
    import inspire_hand_sim as fake

    port, stop = fake.serve_tcp(fake.FakeHand())
    p = cfg.policies["dc_pick_side_ub"]
    cmd = [sys.executable, "-B", str(ROBOT / "dc_policy_launch.py"), "--script", p.real_script, "--controller",
           p.real_controller, "--checkpoint", p.checkpoint[:-3], "--config", p.real_config, "--target",
           *(str(v) for v in TARGET), "--policy-time", "6", "--closed-at-start", "left", "--open-at-start", "right",
           "--hand", f"right=tcp:127.0.0.1:{port}", "--speed", "1000", "--dry-run"]
    try:
        out = subprocess.run(cmd, cwd=dc_dir() / cfg.dreamcontrol.real_dir, capture_output=True, text=True, timeout=120,
                             env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    finally:
        stop()
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
    assert "DRY RUN: fake unitree_sdk2py" in out.stdout and "none sent" in out.stdout
    commit = re.search(r"^(\d+\.\d+) right grasp commit$", out.stdout, re.M)
    assert commit and 4.75 <= float(commit.group(1)) <= 5.3     # DreamControl's own rule fired our adapter
    assert re.search(r"right release done", out.stdout.split("policy ended")[1])   # move_back opened the hand
