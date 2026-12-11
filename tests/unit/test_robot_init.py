"""Init button bring-up (real.robot_init) against a fake robot: step order, approvals, rejection stops, soft stop."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace as NS

from agentic_humanoids.common.events import EventEmitter
from agentic_humanoids.real.robot_init import BringupConfig, run_bringup_steps, soft_stop
from agentic_humanoids.ui.config import RealUIConfig
from agentic_humanoids.ui.launcher import RunRequest
from agentic_humanoids.ui.real_launcher import real_argv

HOSTS = {"AH_ROBOT": "u@robot", "AH_ROBOT_DIR": "/r", "AH_ROBOT_SIM_PY": "/r/py", "AH_ROBOT_CYCLONEDDS_HOME": "/r/dds",
         "AH_ROBOT_IFACE": "eth0"}  # fmt: skip
CFG = BringupConfig(prompt_timeout_s=2, init_done_timeout_s=2, poll_s=0.0)


class FakeRobot:
    """Answers the ssh commands of robot_init like the G1 would; records what was sent."""

    def __init__(self, loco: str = "ai", running: bool = False, reaches_init: bool = True) -> None:
        self.loco, self.running, self.reaches_init = loco, running, reaches_init
        self.sent: list[str] = []
        self.tmux = False
        self.yes = False

    def __call__(self, argv: list[str], timeout: float) -> tuple[int, str]:
        cmd = argv[-1]
        self.sent.append(cmd)
        if "AH_LOCO" in cmd:
            if " release " in cmd:
                self.loco = ""
            return 0, "AH_LOCO " + json.dumps({"code": 0, "mode": {"form": "0", "name": self.loco}})
        if cmd.startswith("pgrep"):
            return 0, "4242 g1_deploy_onnx_" if self.running else ""
        if "tmux new-session" in cmd:
            self.tmux = True
            return 0, ""
        if "capture-pane" in cmd:
            pane = "REAL ROBOT on eth0\nType 'yes' to start: "
            if self.yes and self.reaches_init:
                pane += "yes\nInit Done"
            return 0, pane
        if "send-keys" in cmd and "yes" in cmd:
            self.yes = True
            self.running = self.reaches_init
            return 0, ""
        return 0, ""


def ctx(tmp_path: Path, dry: bool = False) -> NS:
    return NS(a=NS(dry_run=dry), em=EventEmitter.for_run(str(tmp_path), "init"), hosts=dict(HOSTS), run_dir=tmp_path)


def asker(answers: dict[str, bool]):
    asked: list[tuple[str, bool]] = []

    def ask(tool, args, summary, details=None, always=False):
        asked.append((tool, bool((details or {}).get("moves_robot"))))  # the one moves-the-robot rule
        return answers.get(tool, True), None if answers.get(tool, True) else "no"

    return ask, asked


def test_full_bringup_releases_starts_and_stands(tmp_path: Path) -> None:
    robot, (ask, asked) = FakeRobot(), asker({})
    stood = []
    r = run_bringup_steps(ctx(tmp_path), ask, stand=lambda: (stood.append(1), (0, "ok"))[1], cfg=CFG, run=robot, sleep=lambda s: None)
    assert [(s["step"], s["status"]) for s in r["steps"]] == [("locomotion", "ok"), ("controller", "ok"), ("stand", "ok")], r
    assert r["ok"] and stood == [1]
    assert asked == [("release_builtin_locomotion", True), ("start_sonic_controller", True), ("stand", True)]
    # the 'yes' prompt is answered only after the tmux session exists
    i_tmux = next(i for i, c in enumerate(robot.sent) if "tmux new-session" in c)
    i_yes = next(i for i, c in enumerate(robot.sent) if "send-keys" in c and "yes" in c)
    assert i_tmux < i_yes


def test_released_and_running_controller_only_asks_to_stand(tmp_path: Path) -> None:
    robot, (ask, asked) = FakeRobot(loco="", running=True), asker({})
    r = run_bringup_steps(ctx(tmp_path), ask, stand=lambda: (0, ""), cfg=CFG, run=robot, sleep=lambda s: None)
    assert r["ok"] and [t for t, _ in asked] == ["stand"]
    assert not any("tmux new-session" in c for c in robot.sent)


def test_rejecting_the_release_stops_before_the_controller(tmp_path: Path) -> None:
    robot, (ask, _) = FakeRobot(), asker({"release_builtin_locomotion": False})
    r = run_bringup_steps(ctx(tmp_path), ask, stand=lambda: (0, ""), cfg=CFG, run=robot, sleep=lambda s: None)
    assert not r["ok"] and [(s["step"], s["status"]) for s in r["steps"]] == [("locomotion", "rejected")]
    assert not any("tmux" in c for c in robot.sent) and not any(" release " in c for c in robot.sent)


def test_rejecting_the_controller_never_types_yes(tmp_path: Path) -> None:
    robot, (ask, _) = FakeRobot(loco=""), asker({"start_sonic_controller": False})
    r = run_bringup_steps(ctx(tmp_path), ask, stand=lambda: (0, ""), cfg=CFG, run=robot, sleep=lambda s: None)
    assert [(s["step"], s["status"]) for s in r["steps"]] == [("locomotion", "ok"), ("controller", "rejected")]
    assert not any("send-keys" in c for c in robot.sent)


def test_controller_that_never_reaches_init_done_fails_and_does_not_stand(tmp_path: Path) -> None:
    robot, (ask, _) = FakeRobot(loco="", reaches_init=False), asker({})
    stood = []
    r = run_bringup_steps(ctx(tmp_path), ask, stand=lambda: (stood.append(1), (0, ""))[1], cfg=CFG, run=robot, sleep=lambda s: None)
    assert r["steps"][-1]["step"] == "controller" and r["steps"][-1]["status"] == "failed" and not stood


def test_dry_run_sends_nothing(tmp_path: Path) -> None:
    robot, (ask, asked) = FakeRobot(), asker({})
    r = run_bringup_steps(ctx(tmp_path, dry=True), ask, stand=lambda: (0, ""), cfg=CFG, run=robot)
    assert {s["status"] for s in r["steps"]} == {"skipped"} and robot.sent == [] and asked == []


def test_soft_stop_sends_ctrl_c_to_the_controller_session() -> None:
    sent = []
    ok, _ = soft_stop(HOSTS, CFG, run=lambda argv, t: (sent.append(argv), (0, ""))[1])
    assert ok and sent[0][-2:] == ["u@robot", "tmux send-keys -t ah_sonic C-c"]


def test_init_button_launches_bringup(tmp_path: Path) -> None:
    argv = real_argv(RealUIConfig(), tmp_path, RunRequest(instruction="Init", action="bringup"), tmp_path / "r", dry_run=False)
    assert "--bringup" in argv and "--init" not in argv and "--action" not in argv
