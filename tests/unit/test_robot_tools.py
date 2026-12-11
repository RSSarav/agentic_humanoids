"""Init's robot-tools check (real.robot_tools): stale robot scripts are caught before anything moves, and the approved
install copies this checkout's version (backup kept). Commands run for real in a local bash on a temporary ah_tools."""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from agentic_humanoids.real import robot_tools as rt
from agentic_humanoids.real.bringup_config import BringupConfig
from agentic_humanoids.real.robot_link import CommandResult

pytestmark = pytest.mark.skipif(shutil.which("sha256sum") is None or shutil.which("bash") is None, reason="needs bash + sha256sum")

STALE_PLANNER = ("import argparse\nap = argparse.ArgumentParser()\n"
                 "ap.add_argument('cmd', choices=['start', 'walk', 'idle', 'stop'])\nap.add_argument('--port')\nap.parse_args()\n")  # fmt: skip


class LocalLink:
    """RobotLink stand-in: runs each command in a local bash."""

    target = "local"

    def __init__(self) -> None:
        self.sent: list[str] = []

    async def run(self, cmd: str, *, step: str | None = None, timeout: float | None = None) -> CommandResult:
        self.sent.append(cmd)
        t = time.time()
        env = {**os.environ, "PATH": os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")}  # python3 = this one (numpy)
        p = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=timeout or 60, env=env)
        return CommandResult(f"l{len(self.sent):03d}", step or "-", self.target, cmd, ("bash",), p.returncode, p.stdout, p.stderr,
                             t, time.time())  # fmt: skip


REQ = {"sonic_planner.py": BringupConfig().tool_requirements["sonic_planner.py"]}


def test_stale_planner_fails_then_install_fixes_it_and_keeps_a_backup(tmp_path: Path) -> None:
    tools = tmp_path / "ah_tools"
    tools.mkdir()
    (tools / "sonic_planner.py").write_text(STALE_PLANNER)
    shutil.copy(rt.REPO / rt.TOOL_SOURCES["stream_motion.py"], tools / "stream_motion.py")  # this planner imports it (as on the robot)
    link = LocalLink()
    rep = asyncio.run(rt.check(link, str(tools), REQ))
    assert not rep.ok and rep.bad["sonic_planner.py"].startswith("lacks release, hold"), rep.bad
    assert "soft-stop SONIC" in rep.summary(str(tools))
    lines = asyncio.run(rt.install(link, str(tools), ["sonic_planner.py"], stamp="t0", chunk=5000))
    assert (tools / "sonic_planner.py").read_bytes() == (rt.REPO / rt.TOOL_SOURCES["sonic_planner.py"]).read_bytes()
    assert (tools / "sonic_planner.py.bak-t0").read_text() == STALE_PLANNER and "bak-t0" in lines[0]
    assert not list(tools.glob("*.b64")) and not list(tools.glob("*.new"))
    rep = asyncio.run(rt.check(link, str(tools), REQ))
    assert rep.ok and rep.differ == [], rep


def test_compatible_copy_from_another_branch_passes_and_is_reported(tmp_path: Path) -> None:
    tools = tmp_path / "ah_tools"
    tools.mkdir()
    src = (rt.REPO / rt.TOOL_SOURCES["sonic_planner.py"]).read_text()
    (tools / "sonic_planner.py").write_text(src + "\n# another branch's extra feature\n")
    shutil.copy(rt.REPO / rt.TOOL_SOURCES["stream_motion.py"], tools / "stream_motion.py")
    rep = asyncio.run(rt.check(LocalLink(), str(tools), REQ))
    assert rep.ok and rep.differ == ["sonic_planner.py"]
    assert "still compatible: sonic_planner.py" in rep.summary(str(tools))


def test_missing_tool_and_broken_help_fail(tmp_path: Path) -> None:
    tools = tmp_path / "ah_tools"
    tools.mkdir()
    (tools / "gripper.py").write_text("raise SystemExit(5)\n")
    rep = asyncio.run(rt.check(LocalLink(), str(tools), {"sonic_planner.py": ["start"], "gripper.py": ["open"]}))
    assert rep.bad["sonic_planner.py"].startswith("is missing") and rep.bad["gripper.py"].startswith("fails --help (exit 5")


def test_unknown_tool_in_the_requirements_is_a_config_error() -> None:
    with pytest.raises(ValueError, match="no source in this checkout"):
        BringupConfig(tool_requirements={"nope.py": ["x"]})


def test_this_checkouts_own_tools_meet_the_default_requirements(tmp_path: Path) -> None:
    """Keeps tool_requirements honest: every word it asks for is in this checkout's own --help (so Init never asks to
    install a copy that would fail the same check)."""
    tools = tmp_path / "ah_tools"
    tools.mkdir()
    for name, rel in rt.TOOL_SOURCES.items():
        shutil.copy(rt.REPO / rel, tools / name)
    rep = asyncio.run(rt.check(LocalLink(), str(tools), BringupConfig().tool_requirements))
    assert rep.ok and rep.differ == [], rep.bad
