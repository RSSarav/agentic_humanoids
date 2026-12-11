"""Init button bring-up (real.robot_init, real.init_check, ui_run.amain) against a fake robot link: step order, approvals,
rejection stops everything after it, fail patterns fail fast with the cause in the card (WARNING lines do not), Init
Done timeout, a failed or cancelled controller start is soft-stopped, a controller started during the approval is not
touched, cancellation (in-process SIGTERM) cleans up within its budget, read-only checks run concurrently, the Stand
quick action always asks, soft stop over a stand-in ssh."""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import json
import os
import signal
import stat
import time
from argparse import Namespace
from pathlib import Path
from typing import Any

import pytest

from agentic_humanoids.common.events import EventEmitter
from agentic_humanoids.real.bringup_config import BringupConfig
from agentic_humanoids.real.init_check import CHECKS, CheckSources, run_init
from agentic_humanoids.real.robot_init import START_REFUSED_MSG, BringupContext, run_bringup_steps, soft_stop, stand
from agentic_humanoids.real.robot_link import CommandResult, LineStream
from agentic_humanoids.ui.config import RealUIConfig
from agentic_humanoids.ui.launcher import RunRequest
from agentic_humanoids.ui.real_launcher import real_argv

REPO = Path(__file__).resolve().parents[2]
HOSTS = {"AH_ROBOT": "u@127.0.0.1", "AH_ROBOT_DIR": "/r", "AH_ROBOT_SIM_PY": "/r/py", "AH_ROBOT_CYCLONEDDS_HOME": "/r/dds",
         "AH_ROBOT_IFACE": "eth0"}  # fmt: skip
CFG = BringupConfig(prompt_timeout_s=2, init_done_timeout_s=2)


class _Proc:
    """The part of an asyncio subprocess LineStream uses, fed by the fake robot."""

    def __init__(self) -> None:
        self.stdout = asyncio.StreamReader()
        self.returncode: int | None = None
        self._done = asyncio.Event()

    async def wait(self) -> int:
        await self._done.wait()
        return self.returncode or 0

    def end(self, rc: int = 0) -> None:
        if self.returncode is None:
            self.stdout.feed_eof()
            self.returncode = rc
            self._done.set()


class FakeRobotLink:
    """Answers robot_init's commands like the G1 would; ``controller``: what run_real.sh prints after the start:
    ``ok`` (prompt, then Init Done after yes), ``warn`` (its non-fatal WARNING lines, then as ``ok``), ``fail`` (an
    Error line and the controller's exit after yes), ``refuse`` (refuses before the prompt), ``hang`` (never reaches
    Init Done). ``hold``: command substrings that block forever, ignoring any timeout (cancellation, a dead link).
    The start command is refused (exit 3) while a controller runs, as on the robot."""

    target = "u@robot"

    def __init__(self, loco: str = "ai", running: bool = False, walk: bool = True, controller: str = "ok", hold: str | None = None,
                 gate: Any = None) -> None:  # fmt: skip
        self.loco, self.running, self.walk, self.controller, self.gate = loco, running, walk, controller, gate
        self.hold = (hold,) if isinstance(hold, str) else tuple(hold or ())
        self.sent: list[str] = []
        self.closed = False
        self.streams_open = 0
        self._proc: _Proc | None = None

    def _feed(self, text: str) -> None:
        if self._proc is not None and self._proc.returncode is None:
            self._proc.stdout.feed_data(text.encode())

    async def run(self, cmd: str, *, step: str | None = None, timeout: float | None = None) -> CommandResult:
        assert not self.closed, "command after close"
        self.sent.append(cmd)
        t = time.time()
        if any(h in cmd for h in self.hold):
            await asyncio.sleep(3600)
        if self.gate is not None and ("pgrep -a" in cmd or "AH_LOCO" in cmd):
            await self.gate(cmd)
        rc, out = 0, ""
        if "AH_LOCO" in cmd:
            if " release " in cmd:
                self.loco = ""
            out = "AH_LOCO " + json.dumps({"code": 0, "mode": {"form": "0", "name": self.loco}})
        elif cmd.startswith("pgrep -a"):
            out = "4242 g1_deploy_onnx_\n" if self.running else ""
        elif cmd.startswith("pgrep -x"):
            rc = 0 if self.running else 1
        elif cmd.startswith("ps -C"):
            out = "g1_deploy_onnx_ref --input-type zmq_manager\n" if self.walk else "g1_deploy_onnx_ref --input-type keyboard\n"
        elif "tmux new-session" in cmd:
            if self.running:  # the start command's own check on the robot
                rc, out = 3, START_REFUSED_MSG + "\n"
        elif "send-keys" in cmd and " yes " in cmd:
            loop = asyncio.get_running_loop()
            if self.controller in ("ok", "warn"):
                self._feed("yes\n")
                self.running = True
                loop.call_later(0.05, self._feed, "[Init] ramp to default pose\nInit Done\n")
            elif self.controller == "fail":
                self._feed("yes\n")
                loop.call_later(0.05, self._feed, "Error: IMU topic rt/lowstate has no data\nController exited with code 1. Logs: /r/logs/x\n"
                                "AH_CONTROLLER_EXITED\n")
            else:
                self._feed("yes\n")
        elif "@@AH_TOOL" in cmd:  # Init's robot_tools check: every tool answers --help with all the required words
            out = "".join(f"@@AH_TOOL {n} 0\nusage: {n} {' '.join(w)}\n@@AH_SHA {n} 0f\n" for n, w in CFG.tool_requirements.items())
        elif "sonic_planner.py start" in cmd:
            out = "planner start sent\n"
        elif cmd.startswith("tail -n "):
            out = "controller log tail\n"
        return CommandResult(f"f{len(self.sent):03d}", step or "-", self.target, cmd, ("ssh",), rc, out, "", t, time.time())

    @contextlib.asynccontextmanager
    async def stream_lines(self, cmd: str, *, step: str | None = None):
        assert not self.closed
        self.sent.append("(stream) " + cmd)
        self._proc = p = _Proc()
        self.streams_open += 1
        if self.controller == "refuse":
            self._feed("run_real.sh: refusing to start: built-in locomotion still active\n")
        elif self.controller == "warn":  # run_real.sh's non-fatal warning (binary without the history-pad patch)
            self._feed("WARNING: binary lacks the history-pad patch: the policy sees zero-padded history for 0.2 s after ']' and the legs\n"
                       "         jolt (sim: up to 18 rad/s). Patch: python3 /r/ah_tools/apply_history_pad_patch.py \\\n"
                       "REAL ROBOT on eth0\nType 'yes' to start: ")
        else:
            self._feed("REAL ROBOT on eth0\nType 'yes' to start: ")
        try:
            yield LineStream(p, "fstream", cmd, 12)  # type: ignore[arg-type]
        finally:
            p.end()
            self.streams_open -= 1

    async def close(self) -> None:
        self.closed = True


def ctx(tmp_path: Path, dry: bool = False, cfg: BringupConfig = CFG) -> BringupContext:
    return BringupContext(EventEmitter.for_run(str(tmp_path), "init"), dict(HOSTS), tmp_path, dry, cfg)


def asker(answers: dict[str, bool], link: FakeRobotLink | None = None):
    asked: list[tuple[str, bool, int]] = []

    async def ask(tool, args, summary, details=None, always=False):
        # the one moves-the-robot rule: always=True and details["moves_robot"] both force the card
        asked.append((tool, bool(always or (details or {}).get("moves_robot")), len(link.sent) if link else 0))
        await asyncio.sleep(0)
        ok = answers.get(tool, True)
        return ok, None if ok else "no"

    return ask, asked


def events(run: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in (run / "events.jsonl").read_text().splitlines()]


def statuses(r: dict[str, Any]) -> list[tuple[str, str]]:
    return [(s["step"], s["status"]) for s in r["steps"]]


# --------------------------------------------------------------------------------------------- bring-up steps
def test_full_bringup_order_releases_starts_and_stands(tmp_path: Path) -> None:
    link = FakeRobotLink()
    ask, asked = asker({}, link)
    r = asyncio.run(run_bringup_steps(ctx(tmp_path), link, ask))  # type: ignore[arg-type]
    assert statuses(r) == [("locomotion", "ok"), ("controller", "ok"), ("stand", "ok"), ("hands", "skipped")] and r["ok"], r
    assert [(t, a) for t, a, _ in asked] == [("release_builtin_locomotion", True), ("start_sonic_controller", True), ("stand", True)]
    order = []
    for c in link.sent:
        order.append(next((n for n, k in (("loco release", " release " in c), ("loco", "AH_LOCO" in c), ("tmux", "tmux new-session" in c),
                                         ("stream", c.startswith("(stream) tail -n +1 -F")), ("yes", "send-keys" in c),
                                         ("pgrep -a", c.startswith("pgrep -a")), ("copy log", c.startswith("tail -n 400")),
                                         ("pgrep -x", c.startswith("pgrep -x")), ("walk mode", c.startswith("ps -C")),
                                         ("planner", "sonic_planner.py start --port 5556" in c)) if k), c))  # fmt: skip
    assert order == ["loco", "loco release", "pgrep -a", "tmux", "stream", "yes", "pgrep -a", "copy log", "pgrep -x", "walk mode",
                     "planner"], order  # fmt: skip
    tmux = next(c for c in link.sent if "tmux new-session" in c)
    assert "pipe-pane -o -t ah_sonic" in tmux and "logs/ah_sonic/controller_" in tmux and "wait-for -S ah_sonic_ready" in tmux
    assert (tmp_path / "controller.log").read_text().endswith("controller log tail\n")
    evs = events(tmp_path)
    assert all(e["tool_kind"] in ("skill", "perception") for e in evs if e["kind"] == "tool_call_start")
    assert [e["summary"].split(":")[0] for e in evs if e["kind"] == "tool_call_result"] == ["PASS", "PASS", "PASS", "SKIPPED"]


def test_already_released_and_running_only_asks_to_stand(tmp_path: Path) -> None:
    link = FakeRobotLink(loco="", running=True)
    ask, asked = asker({}, link)
    r = asyncio.run(run_bringup_steps(ctx(tmp_path), link, ask))  # type: ignore[arg-type]
    assert r["ok"] and [t for t, _, _ in asked] == ["stand"]
    assert not any("tmux new-session" in c for c in link.sent)


@pytest.mark.parametrize("tool,stopped_at", [("release_builtin_locomotion", "locomotion"), ("start_sonic_controller", "controller"),
                                             ("stand", "stand")])  # fmt: skip
def test_rejection_at_each_approval_stops_and_sends_nothing_further(tmp_path: Path, tool: str, stopped_at: str) -> None:
    link = FakeRobotLink()
    ask, asked = asker({tool: False}, link)
    r = asyncio.run(run_bringup_steps(ctx(tmp_path), link, ask))  # type: ignore[arg-type]
    assert not r["ok"] and r["steps"][-1] == {"step": stopped_at, "status": "rejected", "summary": r["steps"][-1]["summary"]}
    n_at_ask = next(n for t, _, n in asked if t == tool)
    assert len(link.sent) == n_at_ask, link.sent[n_at_ask:]  # not one command after the rejected card
    assert asked[-1][0] == tool  # no later approval asked
    card = [e for e in events(tmp_path) if e["kind"] == "tool_call_result"][-1]
    assert card["error_code"] == "USER_REJECTED" and card["data"]["logs"]["bringup.log"].endswith("/log/bringup.log")


def test_fail_pattern_in_controller_output_fails_fast_with_the_cause(tmp_path: Path) -> None:
    link = FakeRobotLink(loco="", controller="fail")
    ask, asked = asker({}, link)
    t0 = time.monotonic()
    r = asyncio.run(run_bringup_steps(ctx(tmp_path, cfg=BringupConfig(init_done_timeout_s=60)), link, ask))  # type: ignore[arg-type]
    assert time.monotonic() - t0 < 2.0  # the 60 s Init Done timeout was not waited for
    assert statuses(r) == [("locomotion", "ok"), ("controller", "failed")] and "stand" not in [t for t, _, _ in asked]
    card = [e for e in events(tmp_path) if e["kind"] == "tool_call_result"][-1]
    assert "Controller exited with code 1" in card["summary"] and "command fstream `tail -n +1 -F" in card["summary"]
    assert card["data"]["cause"].startswith("controller: Controller exited with code 1. Logs: /r/logs/x; soft stop sent (")
    tail = card["data"]["output_tail"]
    assert tail.index("Error: IMU topic rt/lowstate has no data") < tail.index("Controller exited with code 1. Logs: /r/logs/x")
    assert link.sent.count("tmux send-keys -t ah_sonic C-c") == 1  # run_real.sh was past 'yes': soft-stopped
    assert set(card["data"]["logs"]) >= {"bringup.log", "commands.jsonl", "controller.log"}
    assert (tmp_path / "controller.log").exists() and link.streams_open == 0


def test_controller_refusing_before_the_prompt_never_types_yes(tmp_path: Path) -> None:
    link = FakeRobotLink(loco="", controller="refuse")
    ask, _ = asker({}, link)
    r = asyncio.run(run_bringup_steps(ctx(tmp_path), link, ask))  # type: ignore[arg-type]
    assert r["steps"][-1]["status"] == "failed" and "refusing to start" in r["steps"][-1]["cause"]
    assert not any("send-keys" in c and " yes " in c for c in link.sent)


def test_init_done_timeout_fails_and_does_not_stand(tmp_path: Path) -> None:
    link = FakeRobotLink(loco="", controller="hang")
    ask, asked = asker({}, link)
    r = asyncio.run(run_bringup_steps(ctx(tmp_path, cfg=BringupConfig(init_done_timeout_s=0.3)), link, ask))  # type: ignore[arg-type]
    last = r["steps"][-1]
    assert (last["step"], last["status"]) == ("controller", "failed") and "no 'Init Done' within 0.3 s" in last["cause"]
    assert "stand" not in [t for t, _, _ in asked] and not any("sonic_planner" in c for c in link.sent)
    # 'yes' was typed: run_real.sh would ramp the robot up unwatched; it is soft-stopped and the card says so
    yes = next(i for i, c in enumerate(link.sent) if "send-keys" in c and " yes " in c)
    assert link.sent[yes + 1:].count("tmux send-keys -t ah_sonic C-c") == 1 and "soft stop sent (" in last["cause"]


def test_cancel_mid_wait_closes_the_stream_and_the_card(tmp_path: Path) -> None:
    link = FakeRobotLink(loco="", controller="hang")
    ask, _ = asker({}, link)

    async def go():
        t = asyncio.create_task(run_bringup_steps(ctx(tmp_path, cfg=BringupConfig(init_done_timeout_s=60)), link, ask))  # type: ignore[arg-type]
        while not any("send-keys" in c for c in link.sent):
            await asyncio.sleep(0.01)
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t
        return [x for x in asyncio.all_tasks() if x is not asyncio.current_task()]

    assert asyncio.run(go()) == [] and link.streams_open == 0
    card = [e for e in events(tmp_path) if e["kind"] == "tool_call_result"][-1]
    assert card["skill"] == "init_controller" and "cancelled" in card["summary"] and "soft stop sent (" in card["summary"]
    assert "tmux send-keys -t ah_sonic C-c" in link.sent  # cancelled after 'yes': soft-stopped
    assert (tmp_path / "controller.log").exists()  # copied on the way out too


def test_a_warning_line_before_the_prompt_is_not_a_failure(tmp_path: Path) -> None:
    """run_real.sh warns (binary without the history-pad patch) and goes on: the old bare "lacks" pattern failed here."""
    link = FakeRobotLink(loco="", controller="warn")
    ask, _ = asker({}, link)
    r = asyncio.run(run_bringup_steps(ctx(tmp_path), link, ask))  # type: ignore[arg-type]
    assert statuses(r) == [("locomotion", "ok"), ("controller", "ok"), ("stand", "ok"), ("hands", "skipped")], r
    assert "tmux send-keys -t ah_sonic C-c" not in link.sent


def test_a_controller_started_during_the_approval_is_not_touched(tmp_path: Path) -> None:
    """TOCTOU: no controller at the check, one started (by hand, another Init) while the card waited: the start command
    refuses on the robot before its kill-session, the step fails, and no soft stop goes to someone else's controller."""
    link = FakeRobotLink(loco="", running=False)

    async def ask(tool, args, summary, details=None, always=False):
        if tool == "start_sonic_controller":
            link.running = True
        return True, None

    r = asyncio.run(run_bringup_steps(ctx(tmp_path), link, ask))  # type: ignore[arg-type]
    last = r["steps"][-1]
    assert (last["step"], last["status"]) == ("controller", "failed") and "started on the robot while the approval card waited" in last["cause"]
    tmux = next(c for c in link.sent if "tmux new-session" in c)
    assert tmux.index("pgrep -x g1_deploy_onnx_") < tmux.index("tmux kill-session")  # checked before anything is killed
    assert not any("send-keys" in c for c in link.sent) and not any(c.startswith("(stream)") for c in link.sent)


def test_stand_checks_controller_and_walk_mode_first(tmp_path: Path) -> None:
    async def go(link):
        try:
            return await stand(link, HOSTS, CFG)  # type: ignore[arg-type]
        except Exception as e:  # noqa: BLE001
            return e

    none = FakeRobotLink(running=False)
    assert "no controller running" in str(asyncio.run(go(none))) and not any("sonic_planner" in c for c in none.sent)
    kb = FakeRobotLink(running=True, walk=False)
    assert "not in walk mode" in str(asyncio.run(go(kb))) and not any("sonic_planner" in c for c in kb.sent)
    ok = FakeRobotLink(running=True)
    assert asyncio.run(go(ok)).startswith("standing under the policy") and ok.sent[-1] == "python3 /r/ah_tools/sonic_planner.py start --port 5556"


def test_dry_run_sends_nothing(tmp_path: Path) -> None:
    async def never(*a, **k):
        raise AssertionError("asked in a dry run")

    r = asyncio.run(run_bringup_steps(ctx(tmp_path, dry=True), None, never))
    assert {s["status"] for s in r["steps"]} == {"skipped"}


# --------------------------------------------------------------------------------------------- concurrent checks
def test_read_only_checks_run_concurrently_and_report_in_fixed_order(tmp_path: Path) -> None:
    """lowstate, controller and locomotion each wait at one 3-party barrier: sequential checks would deadlock until
    their 2 s timeout and fail."""

    async def go():
        barrier = asyncio.Barrier(3)
        finished: list[str] = []

        async def gate(cmd: str) -> None:
            await barrier.wait()

        async def lowstate_cards():
            await barrier.wait()
            await asyncio.sleep(0.2)  # finishes last: the summary order must not follow completion order
            finished.append("lowstate")
            return [{"tool": "read_imu", "sensor": "imu", "modality": "imu", "status": "ok", "summary": "IMU ok"}]

        link = FakeRobotLink(loco="ai", running=True, gate=gate)
        c = ctx(tmp_path, cfg=BringupConfig(check_timeouts={"lowstate": 2.0, "controller": 2.0, "locomotion": 2.0, "network": 5.0}))
        c.hosts = {"AH_ROBOT": "u@127.0.0.1", **{k: v for k, v in HOSTS.items() if k != "AH_ROBOT"}}
        t0 = time.monotonic()
        r = await run_init(c, link, CheckSources(lowstate_cards=lowstate_cards), close=True)  # type: ignore[arg-type]
        return r, time.monotonic() - t0

    r, dt = asyncio.run(go())
    st = dict(statuses(r))
    assert [s["step"] for s in r["steps"]] == [n for n, _ in CHECKS]
    assert st["controller"] == "ok" and st["locomotion"] == "ok" and st["lowstate"] in ("ok", "failed"), r
    assert "no answer within" not in " ".join(s["summary"] for s in r["steps"] if s["step"] in ("controller", "locomotion"))
    assert dt < 2.0
    evs = events(tmp_path)
    starts = [i for i, e in enumerate(evs) if e["kind"] == "tool_call_start"]
    results = [i for i, e in enumerate(evs) if e["kind"] == "tool_call_result"]
    assert len(starts) == len(CHECKS) and max(starts) < min(results)  # all cards open at once, results as they finish
    loco = next(e for e in evs if e["kind"] == "tool_call_result" and e["skill"] == "init_locomotion")
    assert "ACTIVE (mode 'ai')" in loco["summary"]


def test_a_check_over_its_timeout_fails_alone(tmp_path: Path) -> None:
    async def slow_cards():
        await asyncio.sleep(30)
        return []

    async def go():
        c = ctx(tmp_path, dry=True, cfg=BringupConfig(check_timeouts={"lowstate": 0.2}))
        return await run_init(c, None, CheckSources(lowstate_cards=slow_cards), close=False)

    r = asyncio.run(go())
    st = dict(statuses(r))
    assert st["lowstate"] == "failed" and "no answer within 0.2 s" in r["steps"][2]["summary"]
    assert all(v == "skipped" for k, v in st.items() if k != "lowstate")


# --------------------------------------------------------------------------------------------- ui_run.amain (SIGTERM)
def _ui_run():
    spec = importlib.util.spec_from_file_location("ui_run_under_test", REPO / "scripts/real/ui_run.py")
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def test_sigterm_mid_command_cancels_closes_the_link_and_reports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from agentic_humanoids.real import robot_link
    from agentic_humanoids.real.approval import ApprovalGate, write_answer
    from agentic_humanoids.real.config import load_real_config
    from agentic_humanoids.real.live_events import RealRunEvents

    ui_run = _ui_run()
    made: list[FakeRobotLink] = []

    def fake_link(target, cfg=None, **kw):
        made.append(FakeRobotLink(running=True, hold="sonic_planner.py start"))
        return made[-1]

    monkeypatch.setattr(robot_link, "RobotLink", fake_link)
    run = tmp_path / "ui_stand"
    run.mkdir()
    em = EventEmitter.for_run(run, run.name)
    a = Namespace(action="stand", dry_run=False, instruction="Stand")
    gate = ApprovalGate(em, run, default_on=True, poll_s=0.01, ui_url="")
    cfg = load_real_config()
    c = ui_run.Ctx(a, em, RealRunEvents(em, run, cfg, approval=gate), gate, cfg, dict(HOSTS), dict(os.environ), run / "steps.log", run)

    async def go():
        main = asyncio.create_task(ui_run.amain(c, "stand"))
        while not (run / "events.jsonl").exists() or "approval_request" not in (run / "events.jsonl").read_text():
            await asyncio.sleep(0.01)
        write_answer(run, "a0", "approved")
        while not made or not any("sonic_planner" in x for x in made[0].sent):
            await asyncio.sleep(0.01)
        os.kill(os.getpid(), signal.SIGTERM)  # the page's Stop: SIGTERM to the run process
        rc = await asyncio.wait_for(main, 5)
        return rc, [x for x in asyncio.all_tasks() if x is not asyncio.current_task()]

    rc, left = asyncio.run(go())
    assert rc == 128 + signal.SIGTERM and left == [] and made[0].closed
    evs = events(run)
    assert evs[-2]["kind"] == "session_state" and evs[-2]["state"] == "stopped"
    assert evs[-1]["kind"] == "task_complete" and evs[-1]["status"] == "cancelled" and evs[-1]["success"] is False
    assert "SIGTERM" in (run / "bringup.log").read_text()


def _ui_ctx(ui_run, run: Path, action: str, default_on: bool, bcfg: BringupConfig | None = None):
    from agentic_humanoids.real.approval import ApprovalGate
    from agentic_humanoids.real.config import load_real_config
    from agentic_humanoids.real.live_events import RealRunEvents

    run.mkdir()
    em = EventEmitter.for_run(run, run.name)
    a = Namespace(action=action, dry_run=False, instruction=action)
    gate = ApprovalGate(em, run, default_on=default_on, poll_s=0.01, ui_url="")
    cfg = load_real_config()
    return ui_run.Ctx(a, em, RealRunEvents(em, run, cfg, approval=gate), gate, cfg, dict(HOSTS), dict(os.environ), run / "steps.log",
                      run, bringup=bcfg)  # fmt: skip


def test_stand_quick_action_asks_even_with_approval_mode_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The Stand button moves the robot (sonic_planner.py start) and no 'yes' is piped any more: its card is the only
    confirmation, so approval mode off must not skip it; a rejection sends nothing."""
    from agentic_humanoids.real import robot_link
    from agentic_humanoids.real.approval import set_mode, write_answer

    ui_run = _ui_run()
    made: list[FakeRobotLink] = []
    monkeypatch.setattr(robot_link, "RobotLink", lambda target, cfg=None, **kw: made.append(FakeRobotLink(running=True)) or made[-1])
    run = tmp_path / "ui_stand_off"
    c = _ui_ctx(ui_run, run, "stand", default_on=False)
    set_mode(run, False)

    async def go():
        main = asyncio.create_task(ui_run.amain(c, "stand"))
        while not (run / "events.jsonl").exists() or "approval_request" not in (run / "events.jsonl").read_text():
            if main.done():
                return await main
            await asyncio.sleep(0.01)
        write_answer(run, "a0", "rejected", "not now")
        return await asyncio.wait_for(main, 5)

    assert asyncio.run(go()) == 1
    assert made and made[0].sent == []  # rejected: not one robot command
    kinds = [e["kind"] for e in events(run)]
    assert "approval_request" in kinds and [e for e in events(run) if e["kind"] == "approval_result"][-1]["decision"] == "rejected"


def test_stop_during_a_hanging_cleanup_still_exits_within_the_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Stop while waiting for Init Done over a link that has died: the soft stop and the log copy hang (the fake
    ignores their timeouts), yet the run writes its stopped / cancelled events and returns within cancel_cleanup_s plus
    the link's close, well before Stop's SIGKILL (real.stop_grace_s)."""
    from agentic_humanoids.real import robot_link
    from agentic_humanoids.real.approval import write_answer
    from agentic_humanoids.ui.config import load_ui_config

    ui_run = _ui_run()
    made: list[FakeRobotLink] = []

    def fake_link(target, cfg=None, **kw):
        made.append(FakeRobotLink(loco="", controller="hang", hold=("C-c", "tail -n 400")))
        return made[-1]

    async def no_checklist(c, link=None, logs=None, close=True):  # the read-only checklist is tested above
        c.init_steps = []
        return 0

    monkeypatch.setattr(robot_link, "RobotLink", fake_link)
    monkeypatch.setattr(ui_run, "run_init_checks", no_checklist)
    bcfg = BringupConfig(init_done_timeout_s=60, cancel_cleanup_s=1.0, stream_close_grace_s=0.2)
    run = tmp_path / "ui_bringup"
    c = _ui_ctx(ui_run, run, "bringup", default_on=True, bcfg=bcfg)

    async def go():
        main = asyncio.create_task(ui_run.amain(c, "bringup"))
        answered = 0
        while not made or not any("send-keys" in x and " yes " in x for x in made[0].sent):
            txt = (run / "events.jsonl").read_text() if (run / "events.jsonl").exists() else ""
            n = txt.count('"approval_request"')
            if n > answered:
                write_answer(run, f"a{answered}", "approved")
                answered += 1
            if main.done():
                raise AssertionError(f"ended early: {main.result()}")
            await asyncio.sleep(0.01)
        t0 = time.monotonic()
        os.kill(os.getpid(), signal.SIGTERM)
        rc = await asyncio.wait_for(main, 10)
        dt = time.monotonic() - t0
        for t in [x for x in asyncio.all_tasks() if x is not asyncio.current_task()]:
            t.cancel()
        return rc, dt

    rc, dt = asyncio.run(go())
    stop_grace = load_ui_config().real.stop_grace_s
    assert rc == 128 + signal.SIGTERM and dt < bcfg.cancel_cleanup_s + 1.0 < stop_grace, dt
    assert "tmux send-keys -t ah_sonic C-c" in made[0].sent and made[0].closed  # soft stop tried first, link closed
    evs = events(run)
    assert [e["kind"] for e in evs[-2:]] == ["session_state", "task_complete"] and evs[-1]["status"] == "cancelled"
    assert "clean-up still running after 1 s: abandoned" in (run / "bringup.log").read_text()


def test_cleanup_budget_must_fit_in_stop_grace() -> None:
    from agentic_humanoids.ui.config import RealUIConfig

    with pytest.raises(ValueError, match="cancel_cleanup_s"):
        RealUIConfig(stop_grace_s=5.0, bringup=BringupConfig(cancel_cleanup_s=5.0))
    assert RealUIConfig().bringup.cancel_cleanup_s < RealUIConfig().stop_grace_s


# --------------------------------------------------------------------------------------------- soft stop, launcher
def test_soft_stop_sends_ctrl_c_over_one_shot_ssh(tmp_path: Path) -> None:
    calls = tmp_path / "calls"
    ssh = tmp_path / "ssh"
    ssh.write_text(f'#!/usr/bin/env bash\necho "$*" >> {calls}\n')
    ssh.chmod(ssh.stat().st_mode | stat.S_IXUSR)
    ok, msg = asyncio.run(soft_stop(HOSTS, CFG, ssh=str(ssh)))
    sent = calls.read_text().splitlines()
    assert ok and len(sent) == 1 and "ControlMaster" not in sent[0]  # one-shot: no master
    assert "u@127.0.0.1 bash -c " in sent[0] and "(tmux send-keys -t ah_sonic C-c) </dev/null" in sent[0]  # inside the watchdog


def test_soft_stop_times_out_instead_of_hanging(tmp_path: Path) -> None:
    ssh = tmp_path / "ssh"
    ssh.write_text("#!/usr/bin/env bash\nexec sleep 30\n")
    ssh.chmod(ssh.stat().st_mode | stat.S_IXUSR)
    t0 = time.monotonic()
    ok, msg = asyncio.run(soft_stop(HOSTS, BringupConfig(soft_stop_timeout_s=0.3), ssh=str(ssh)))
    assert not ok and "timed out" in msg and time.monotonic() - t0 < 3


def test_init_button_launches_bringup(tmp_path: Path) -> None:
    argv = real_argv(RealUIConfig(), tmp_path, RunRequest(instruction="Init", action="bringup"), tmp_path / "r", dry_run=False)
    assert "--bringup" in argv and "--init" not in argv and "--action" not in argv
