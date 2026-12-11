"""real.robot_link.RobotLink against a stand-in ``ssh`` on PATH that runs the remote command locally (no robot).

Covers: run (exit code, stdout / stderr apart), timeout and cancellation kill the process (no orphan), the master is
started once for concurrent commands and ended by close(), streams (partial prompt line, fail pattern, timeout, stream
end, the remote reader dies when the block is left), commands.jsonl keeps full output (and marks truncation), the
control socket path fits the unix limit.
"""

from __future__ import annotations

import asyncio
import json
import os
import stat
import time
from pathlib import Path

import pytest

from agentic_humanoids.real.bringup_config import BringupConfig
from agentic_humanoids.real.robot_link import (FAKE_SSH_SCRIPT, FailPatternSeen, LineTimeout, RobotLink, StreamClosed, control_dir,
                                               run_local)  # fmt: skip
from agentic_humanoids.real.run_log import RunLogs

CFG = BringupConfig(connect_timeout_s=2, stream_close_grace_s=1.0)


@pytest.fixture()
def fake_ssh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """``ssh`` on PATH = FAKE_SSH_SCRIPT, plus a log of every invocation's arguments (one line each)."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    calls = tmp_path / "ssh_calls.log"
    p = bindir / "ssh"
    p.write_text(FAKE_SSH_SCRIPT.replace("master=0\n", f'master=0\necho "$*" >> {calls}\n', 1))
    p.chmod(p.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    return calls


def _gone(pid: int, within_s: float = 3.0) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < within_s:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


def test_run_returns_rc_and_separate_streams_and_logs_every_command(fake_ssh: Path, tmp_path: Path) -> None:
    async def go():
        with RunLogs(tmp_path / "run", "ui_t") as logs:
            async with RobotLink("u@robot", CFG, commands=logs.commands) as link:
                ok = await link.run("echo out; echo err >&2", step="s1")
                bad = await link.run("echo nope >&2; exit 4", step="s2")
            return ok, bad

    ok, bad = asyncio.run(go())
    assert (ok.rc, ok.stdout, ok.stderr) == (0, "out\n", "err\n")
    assert bad.rc == 4 and not bad.ok and bad.cause() == "nope" and bad.step == "s2"
    recs = [json.loads(x) for x in (tmp_path / "run/commands.jsonl").read_text().splitlines()]
    by_remote = {r["remote"]: r for r in recs}
    assert by_remote["echo out; echo err >&2"]["stdout"] == "out\n" and by_remote["echo nope >&2; exit 4"]["rc"] == 4
    assert {"id", "step", "argv", "start", "end", "duration_s", "rc", "stdout", "stderr"} <= set(recs[0])
    log_txt = (tmp_path / "run/bringup.log").read_text()
    assert f"cmd={bad.cmd_id}]" in log_txt and "[run=ui_t step=s2" in log_txt
    calls = fake_ssh.read_text().splitlines()
    assert sum("ControlMaster=yes" in c for c in calls) == 1 and calls[-1].endswith("-O exit u@robot")  # one master, ended


def test_concurrent_commands_share_one_master(fake_ssh: Path) -> None:
    async def go():
        async with RobotLink("u@robot", CFG) as link:
            return await asyncio.gather(*(link.run(f"echo {i}") for i in range(6)))

    rs = asyncio.run(go())
    assert [r.stdout for r in rs] == [f"{i}\n" for i in range(6)]
    assert sum("ControlMaster=yes" in c for c in fake_ssh.read_text().splitlines()) == 1


def test_timeout_kills_the_remote_command(fake_ssh: Path, tmp_path: Path) -> None:
    """The remote command runs in its own process group (remote_wrapper's ``set -m``), so killing the local ssh's group
    does not reach it: only the stdin watchdog does (as on a real sshd, which leaves a non-tty command running)."""
    pidf = tmp_path / "pid"

    async def go():
        async with RobotLink("u@robot", CFG) as link:
            return await link.run(f"sh -c 'echo $$ > {pidf}; exec sleep 30'", timeout=0.5)

    t0 = time.monotonic()
    r = asyncio.run(go())
    assert r.timed_out and r.rc is None and "timed out" in r.cause() and time.monotonic() - t0 < 5
    assert _gone(int(pidf.read_text()))


def test_cancellation_kills_the_remote_command_and_propagates(fake_ssh: Path, tmp_path: Path) -> None:
    pidf = tmp_path / "pid"

    async def go():
        async with RobotLink("u@robot", CFG) as link:
            t = asyncio.create_task(link.run(f"sh -c 'echo $$ > {pidf}; exec sleep 30'", timeout=60))
            while not pidf.exists():
                await asyncio.sleep(0.02)
            t.cancel()
            with pytest.raises(asyncio.CancelledError):
                await t
            assert not link._live  # nothing left running
        return [x for x in asyncio.all_tasks() if x is not asyncio.current_task()]

    assert asyncio.run(go()) == []
    assert _gone(int(pidf.read_text()))


def test_stream_sees_an_unterminated_prompt_and_kills_the_reader_on_exit(fake_ssh: Path, tmp_path: Path) -> None:
    pidf = tmp_path / "pid"

    async def go():
        async with RobotLink("u@robot", CFG) as link:
            async with link.stream_lines(f"sh -c 'echo $$ > {pidf}; printf \"checks ok\\nType yes to start: \"; exec sleep 30'") as s:
                line = await s.wait_for(["Type yes"], ["Error"], timeout=5)
                first = list(s.tail)
            return line, first

    line, first = asyncio.run(go())
    assert line == "Type yes to start: " and first == ["checks ok"]
    assert _gone(int(pidf.read_text()))  # the remote reader died when the block was left


def test_stream_fail_pattern_timeout_and_end(fake_ssh: Path) -> None:
    async def go():
        async with RobotLink("u@robot", CFG) as link:
            with pytest.raises(FailPatternSeen) as fe:
                await link.wait_for_line("echo starting; echo 'Error: no lowstate'; sleep 30", ["Init Done"], ["Error"], timeout=5)
            with pytest.raises(LineTimeout) as te:
                await link.wait_for_line("echo starting; sleep 30", ["Init Done"], ["Error"], timeout=0.3)
            with pytest.raises(StreamClosed):
                await link.wait_for_line("echo a; echo b", ["Init Done"], [], timeout=5)
            return fe.value, te.value

    fe, te = asyncio.run(go())
    assert fe.matched == "Error: no lowstate" and fe.lines == ["starting", "Error: no lowstate"] and fe.cmd_id.startswith("c")
    assert "within 0.3 s" in str(te) and te.lines == ["starting"]


def test_commands_jsonl_keeps_full_output_and_marks_truncation(fake_ssh: Path, tmp_path: Path) -> None:
    cfg = BringupConfig(max_field_bytes=1_000_000)

    async def go():
        with RunLogs(tmp_path, "ui_t") as logs:
            async with RobotLink("u@robot", cfg, commands=logs.commands) as link:
                await link.run("head -c 300000 /dev/zero | tr '\\0' 'a'")
                await link.run("head -c 1500000 /dev/zero | tr '\\0' 'b'")

    asyncio.run(go())
    recs = {r["remote"][:20]: r for r in map(json.loads, (tmp_path / "commands.jsonl").read_text().splitlines())}
    full = recs["head -c 300000 /dev/"]["stdout"]
    assert full == "a" * 300000
    cut = recs["head -c 1500000 /dev"]["stdout"]
    assert "[... truncated 500000 bytes ...]" in cut and cut.startswith("b" * 1000) and cut.endswith("b" * 1000)


def test_control_socket_path_fits_and_close_removes_it(fake_ssh: Path, tmp_path: Path) -> None:
    deep = tmp_path / ("x" * 90)
    deep.mkdir()

    async def go():
        link = RobotLink("u@robot", CFG, control_base=deep)
        await link.run("true")
        d = link._ctl_dir
        assert d is not None and len(str(d)) + 41 <= 100 and d.is_dir()
        await link.close()
        return d

    assert not asyncio.run(go()).exists()
    assert len(str(control_dir())) < 60


def test_run_local_logs_to_steps_log(tmp_path: Path) -> None:
    async def go():
        return await run_local(["sh", "-c", "echo local-out"], step="lowstate", timeout=5, log_file=tmp_path / "steps.log")

    r = asyncio.run(go())
    assert r.ok and r.target == "local" and "local-out" in (tmp_path / "steps.log").read_text()


def test_run_keeps_the_watchdog_pipe_open_while_the_command_runs(fake_ssh: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression (Python 3.12+): ``Process.communicate()`` closes stdin even without input, and remote_wrapper's
    watchdog then killed every command at once (rc 143, no output). Emulate that communicate() on any interpreter: the
    link must not depend on it."""
    orig = asyncio.subprocess.Process.communicate

    async def closing_communicate(self, input=None):  # what CPython 3.12+ does
        if self.stdin is not None:
            self.stdin.close()
        return await orig(self, input)

    monkeypatch.setattr(asyncio.subprocess.Process, "communicate", closing_communicate)

    async def go():
        async with RobotLink("u@robot", CFG) as link:
            return await link.run("sleep 0.5; echo ok", step="t")

    r = asyncio.run(go())
    assert (r.rc, r.stdout, r.timed_out) == (0, "ok\n", False), r
    assert r.duration_s >= 0.5


def test_stream_drains_stderr_so_a_noisy_reader_cannot_stall_stdout(fake_ssh: Path, tmp_path: Path) -> None:
    """A reader that writes far more than a pipe buffer (64 KB) to stderr before its stdout line: without a stderr
    drain the writer blocks and the wait ends in a spurious LineTimeout."""
    noisy = "head -c 400000 /dev/zero | tr '\\0' 'w' >&2; echo READY; sleep 5"

    async def go():
        with RunLogs(tmp_path / "run", "ui_t") as logs:
            async with RobotLink("u@robot", BringupConfig(connect_timeout_s=2, stream_close_grace_s=1.0, max_field_bytes=4096),
                                 commands=logs.commands) as link:  # fmt: skip
                return await link.wait_for_line(noisy, ["READY"], timeout=5)

    assert asyncio.run(go()) == "READY"
    rec = next(json.loads(x) for x in (tmp_path / "run/commands.jsonl").read_text().splitlines() if '"stream": true' in x)
    assert len(rec["stderr"]) <= 4096 + 100 and rec["stderr"].startswith("w")  # kept: the last max_field_bytes


def test_ignore_patterns_are_never_failures(fake_ssh: Path) -> None:
    async def go():
        async with RobotLink("u@robot", CFG) as link:
            return await link.wait_for_line("echo 'WARNING: binary lacks the history-pad patch'; echo 'Init Done'; sleep 5",
                                            ["Init Done"], ["lacks"], timeout=3, ignore_patterns=["WARNING:"])  # fmt: skip

    assert asyncio.run(go()) == "Init Done"
