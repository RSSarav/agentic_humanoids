"""DreamControl policy skills: config (``configs/real/dc_policies.yaml``), target frame, step record, and the runner's
print-only ``real`` command (``scripts/real/dc_policy_run.py``). No torch, no MuJoCo, no DreamControl checkout.

Run:
    python -m pytest tests/unit/test_dc_policy.py -q
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from agentic_humanoids.real.dc_policy import (
    DEFAULT_CONFIG,
    DcPoliciesCfg,
    PolicyStep,
    load_dc_policies,
    make_policy_step,
    motion_to_policy_target,
    object_to_motion_target,
    obs_layout,
    real_blockers,
    real_command,
)

REPO = Path(__file__).resolve().parents[2]


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def cfg():
    return load_dc_policies()


@pytest.fixture(scope="module")
def runner():
    return _load(REPO / "scripts/real/dc_policy_run.py")


def test_policies_and_sizes(cfg):
    assert set(cfg.policies) == {"dc_pick_side_ub", "dc_pick_top_ub", "dc_pick_side", "dc_bimanual_pick"}
    for sid, p in cfg.policies.items():
        assert len(p.joints) == (15 if p.body == "upper" else 27), sid
        assert p.num_actions == len(p.joints) + 2, sid                    # two hand outputs after the joints
        assert sum(n for _, n in obs_layout(p)) == p.num_obs, sid
        assert not set(cfg.waist_hold.joints) & set(p.joints), sid         # the 29-DoF joints no policy commands
        assert sid in cfg.scenes and "training" in cfg.scenes[sid]
        assert p.status.real == "not_run"
    assert [n for n, _ in obs_layout(cfg.policies["dc_pick_side"])][0] == "base_ang_vel"


def test_config_rejects_unknown_keys_and_bad_sizes(cfg):
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text())
    raw["policies"]["dc_pick_side_ub"]["gain"] = 1.0
    with pytest.raises(ValidationError):
        DcPoliciesCfg.model_validate(raw)
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text())
    raw["policies"]["dc_pick_side_ub"]["num_obs"] = 58
    with pytest.raises(ValidationError):
        DcPoliciesCfg.model_validate(raw)


def test_target_from_motion_frame(cfg):
    p = cfg.policies["dc_pick_side_ub"]
    # pelvis over the origin, heading +x: only the pelvis height is subtracted, then z becomes the trained constant
    assert motion_to_policy_target(p, (0.40, -0.15, 1.046), pelvis_height_m=0.753) == ([0.4, -0.15, 0.293], [])
    assert motion_to_policy_target(p, (0.40, -0.15, 1.10), pelvis_height_m=0.79) == ([0.4, -0.15, 0.293], [])
    # pelvis displaced and turned 90 deg left: world +y is the policy's +x
    tgt, problems = motion_to_policy_target(p, (1.15, 2.40, 1.046), pelvis_height_m=0.753, pelvis_xy_m=(1.0, 2.0),
                                            pelvis_yaw_rad=math.pi / 2)
    assert tgt == [0.4, -0.15, 0.293] and problems == []
    # out of the trained range, and an object at the wrong height
    _, problems = motion_to_policy_target(p, (0.50, 0.10, 0.90), pelvis_height_m=0.753)
    assert len(problems) == 3 and "x 0.500" in problems[0] and "y 0.100" in problems[1] and "0.147 m" in problems[2]
    b = cfg.policies["dc_bimanual_pick"]
    assert motion_to_policy_target(b, (0.33, 0.05, 0.6495), pelvis_height_m=0.78) == ([0.0, 0.0, 0.6495], [])


def test_target_from_object_and_support(cfg):
    p = cfg.policies["dc_pick_side_ub"]
    assert object_to_motion_target(p, (0.405, -0.135), 0.90) == (0.39, -0.15, 1.046)
    with pytest.raises(ValueError):
        object_to_motion_target(cfg.policies["dc_pick_side"], (0.4, -0.1), 0.8)


def test_step_record_round_trip(cfg):
    step = make_policy_step(cfg, "dc_pick_side_ub", (0.40, -0.15, 1.046), pelvis_height_m=0.753)
    data = json.loads(step.model_dump_json())
    assert data["kind"] == "dc_policy_step" and data["executed_on_robot"] is False and data["ok"] is True
    assert data["target_policy_m"] == [0.4, -0.15, 0.293] and data["target_frame"] == "pelvis_start"
    assert data["hands"] == {"policy": ["right"], "closed_at_start": ["left"], "open_at_start": ["right"]}
    assert PolicyStep.model_validate(data) == step
    with pytest.raises(ValidationError):
        PolicyStep.model_validate(dict(data, executed_on_robot=True))       # this record never claims a robot run
    bad = make_policy_step(cfg, "dc_pick_side_ub", (0.60, -0.15, 1.046), pelvis_height_m=0.753)
    assert not bad.ok and bad.problems


def test_only_the_policy_that_works_in_sim_gets_a_robot_command(cfg):
    ok = make_policy_step(cfg, "dc_pick_side_ub", (0.40, -0.15, 1.046), pelvis_height_m=0.753)
    assert real_blockers(ok) == []
    cmd = real_command(cfg, ok, iface="eth0", hands={"right": "tcp:10.0.0.2"}, tools_dir="tools")
    assert cmd.startswith('cd "$AH_DC_DIR/Sim2Real/deploy/deploy_real" && python3 tools/dc_policy_launch.py ')
    assert "--checkpoint Pick_UB" in cmd and "--target 0.4 -0.15 0.293" in cmd and "--hand right=tcp:10.0.0.2" in cmd
    assert "--dry-run" not in cmd and "--yes" not in cmd
    dry = real_command(cfg, ok, hands={"right": "tcp:10.0.0.2"}, dry_run=True)
    assert dry.endswith("--dry-run") and "--iface" not in dry
    assert real_blockers(make_policy_step(cfg, "dc_pick_side_ub", (0.60, -0.15, 1.046), pelvis_height_m=0.753))
    for sid in ("dc_pick_top_ub", "dc_pick_side", "dc_bimanual_pick"):
        z = 0.65 if sid == "dc_bimanual_pick" else 0.966
        assert real_blockers(make_policy_step(cfg, sid, (0.40, -0.15, z), pelvis_height_m=0.753)), sid


def test_runner_real_prints_and_starts_nothing(runner, capsys, tmp_path, monkeypatch):
    import subprocess

    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("the runner started a process"))
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("the runner started a process"))
    step = tmp_path / "step.json"
    assert runner.main(["step", "--skill", "dc_pick_side_ub", "--object-xy", "0.405", "-0.135", "--support-top", "0.90",
                        "--pelvis-height", "0.753", "--out", str(step)]) == 0
    assert json.loads(step.read_text())["target_policy_m"] == [0.39, -0.15, 0.293]
    capsys.readouterr()
    assert runner.main(["real", "--step", str(step), "--iface", "eth0", "--hand", "right=tcp:10.0.0.2"]) == 0
    out = capsys.readouterr().out
    assert "ONLY PRINTS" in out and "CHECKLIST" in out and out.count("dc_policy_launch.py --script") == 2
    assert "--dry-run" in out and "Not verified" in out
    assert runner.main(["real", "--skill", "dc_pick_side", "--target", "0.39", "-0.15", "0.213"]) == 1
    out = capsys.readouterr().out
    assert "NO ROBOT COMMAND" in out and "dc_policy_launch.py --script" not in out
    assert runner.main(["list"]) == 0 and "dc_bimanual_pick" in capsys.readouterr().out


def test_launcher_needs_an_operator(monkeypatch, capsys):
    sys.path.insert(0, str(REPO / "scripts/real/robot"))
    launch = _load(REPO / "scripts/real/robot/dc_policy_launch.py")
    base = ["--script", "deploy_real_Pick_UB.py", "--controller", "ControllerPick", "--checkpoint", "Pick_UB",
            "--config", "g1.yaml", "--target", "0.39", "-0.15", "0.293", "--policy-time", "11"]
    with pytest.raises(SystemExit):
        launch.parse(base)                                      # no --iface and no --dry-run
    a = launch.parse([*base, "--iface", "eth0"])
    with pytest.raises(SystemExit):
        launch.parse([*base, "--iface", "eth0", "--yes"])       # there is no option that skips the confirmation
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    assert launch.confirm(a) is False and "refusing" in capsys.readouterr().out
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt: "yes")
    assert launch.confirm(a) is False                           # the exact phrase is required
    monkeypatch.setattr("builtins.input", lambda prompt: "run Pick_UB")
    assert launch.confirm(a) is True
    monkeypatch.chdir(REPO)                                     # not DreamControl's deploy_real folder
    assert launch.main([*base, "--dry-run"]) == 2
