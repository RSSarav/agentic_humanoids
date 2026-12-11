"""Home button (real.robot_home, ui_run --home, POST /api/home) and Init's last step (both hands open), against the fake
robot link of test_robot_init and fake Modbus hands: the command sequence is release -> idle -> hands open, one approval
card that is always asked, a rejection or a stopped controller sends nothing, the endpoint refuses during a run."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from test_bringup_server import H, _app, _P
from test_robot_init import HOSTS, FakeRobotLink, _ui_ctx, _ui_run, asker, ctx, events, statuses

from agentic_humanoids.real.bringup_config import BringupConfig
from agentic_humanoids.real.gripper import DEFAULTS, FakeModbus
from agentic_humanoids.real.hand_open import hand_sides, hands_summary, open_hands
from agentic_humanoids.real.robot_home import HOME_TITLE, home_stand_command, run_home_steps
from agentic_humanoids.real.robot_init import run_bringup_steps

STAND = "python3 /r/ah_tools/sonic_planner.py release --port 5556 && python3 /r/ah_tools/sonic_planner.py idle --port 5556"


def _opener(order: list[str], link: FakeRobotLink | None = None, ok: bool = True):
    async def open_() -> dict[str, dict[str, Any]]:
        order.append(f"hands open (after {len(link.sent) if link else 0} robot commands)")
        a = [1000] * 6 if ok else [1000, 1000, 300, 1000, 1000, 1000]
        return {"left": {"ok": True, "angles": [1000] * 6}, "right": {"ok": ok, "angles": a}}

    return open_


def _home_ctx(tmp_path: Path, link: FakeRobotLink, order: list[str], ok: bool = True):
    c = ctx(tmp_path)
    c.open_hands = _opener(order, link, ok)
    return c


async def _height() -> tuple[float | None, str]:
    return 0.781, "rt/lowstate FK"


# --------------------------------------------------------------------------------------------- Home steps
def test_home_sequence_is_release_then_idle_then_hands_open_after_one_card(tmp_path: Path) -> None:
    link, order = FakeRobotLink(running=True), []
    ask, asked = asker({}, link)
    r = asyncio.run(run_home_steps(_home_ctx(tmp_path, link, order), link, ask, _height))  # type: ignore[arg-type]
    assert r["ok"] and statuses(r) == [("controller", "ok"), ("stand", "ok"), ("hands", "ok")], r
    assert link.sent == ["pgrep -x g1_deploy_onnx_", "ps -C g1_deploy_onnx_ -o args=", STAND]  # read-only checks, then release && idle
    assert [(t, always) for t, always, _ in asked] == [("home", True)]  # ONE card, asked whatever the approval mode
    assert asked[0][2] == 2  # asked after the read-only checks, before any motion command
    assert order == ["hands open (after 3 robot commands)"]  # hands only after the stand command
    stand, hands = r["steps"][1]["summary"], r["steps"][2]["summary"]
    assert "default height 0.789 m" in stand and "measured pelvis height 0.781 m" in stand
    assert "left [1000, 1000, 1000, 1000, 1000, 1000] open" in hands and "right [1000" in hands
    cards = [e for e in events(tmp_path) if e["kind"] == "tool_call_result"]
    assert [c["skill"] for c in cards] == ["home_controller", "home_stand", "home_hands"] and cards[1]["data"]["pelvis_height_m"] == 0.781


def test_home_rejected_sends_nothing(tmp_path: Path) -> None:
    link, order = FakeRobotLink(running=True), []
    ask, asked = asker({"home": False}, link)
    r = asyncio.run(run_home_steps(_home_ctx(tmp_path, link, order), link, ask, _height))  # type: ignore[arg-type]
    assert not r["ok"] and statuses(r) == [("controller", "ok"), ("stand", "rejected")]
    assert len(link.sent) == asked[0][2] == 2 and not any("sonic_planner" in c for c in link.sent) and order == []


def test_home_without_a_controller_says_so_and_asks_nothing(tmp_path: Path) -> None:
    link, order = FakeRobotLink(running=False), []
    ask, asked = asker({}, link)
    r = asyncio.run(run_home_steps(_home_ctx(tmp_path, link, order), link, ask, _height))  # type: ignore[arg-type]
    assert statuses(r) == [("controller", "failed")] and asked == [] and order == []
    assert "not running on the robot: press Init first" in r["steps"][0]["summary"]
    assert not any("sonic_planner" in c for c in link.sent)


def test_home_reports_a_hand_that_did_not_open(tmp_path: Path) -> None:
    link, order = FakeRobotLink(running=True), []
    ask, _ = asker({}, link)
    r = asyncio.run(run_home_steps(_home_ctx(tmp_path, link, order, ok=False), link, ask, _height))  # type: ignore[arg-type]
    assert statuses(r)[-1] == ("hands", "failed") and "right [1000, 1000, 300, 1000, 1000, 1000] NOT open" in r["steps"][-1]["summary"]


def test_home_stand_command_uses_hosts() -> None:
    assert home_stand_command(HOSTS) == STAND
    assert home_stand_command({**HOSTS, "AH_ROBOT_ZMQ_PORT": "6001"}).count("--port 6001") == 2


# --------------------------------------------------------------------------------------------- Init's hands step
def test_init_ends_with_an_approved_hands_open_step(tmp_path: Path) -> None:
    link, order = FakeRobotLink(loco="", running=True), []
    c = ctx(tmp_path)
    c.open_hands = _opener(order, link)
    ask, asked = asker({}, link)
    r = asyncio.run(run_bringup_steps(c, link, ask))  # type: ignore[arg-type]
    assert r["ok"] and statuses(r)[-2:] == [("stand", "ok"), ("hands", "ok")]
    assert [t for t, _, _ in asked] == ["stand", "open_hands"] and all(a for _, a, _ in asked)
    assert order and "sonic_planner.py start" in link.sent[-1]  # hands after the stand command, no robot command after


def test_init_hands_rejected_opens_nothing(tmp_path: Path) -> None:
    link, order = FakeRobotLink(loco="", running=True), []
    c = ctx(tmp_path)
    c.open_hands = _opener(order, link)
    ask, _ = asker({"open_hands": False}, link)
    r = asyncio.run(run_bringup_steps(c, link, ask))  # type: ignore[arg-type]
    assert not r["ok"] and statuses(r)[-1] == ("hands", "rejected") and order == []


# --------------------------------------------------------------------------------------------- hand opener
def test_open_hands_one_silent_hand_fails_only_its_side() -> None:
    class Dead:
        def write(self, *a):
            raise ConnectionError("no route to host")

        read = write

    good = FakeModbus()
    good.regs[1546:1552] = [0] * 6
    cfg = BringupConfig(hand_open_timeout_s=0.5, hand_connect_timeout_s=0.1)
    r = asyncio.run(open_hands(DEFAULTS, cfg, ["left", "right"], transport_factory=lambda s, a: good if s == "left" else Dead()))
    assert r["left"]["ok"] and r["left"]["angles"] == [1000] * 6 and good.writes[-1] == (1486, [1000] * 6)
    assert not r["right"]["ok"] and "no route to host" in r["right"]["error"] and r["right"]["ip"] == "192.168.123.211:6000"
    ok, line = hands_summary(r)
    assert not ok and "right (192.168.123.211:6000) did not answer" in line
    assert hand_sides({"AH_HAND_LEFT": "", "AH_HAND_RIGHT": "tcp:192.168.123.211"}) == ["right"]


# --------------------------------------------------------------------------------------------- ui_run --home + server
def test_ui_run_home_asks_even_with_approval_mode_off_and_rejection_sends_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from agentic_humanoids.real import robot_link
    from agentic_humanoids.real.approval import set_mode, write_answer

    ui_run = _ui_run()
    made: list[FakeRobotLink] = []
    monkeypatch.setattr(robot_link, "RobotLink", lambda target, cfg=None, **kw: made.append(FakeRobotLink(running=True)) or made[-1])
    opened: list[str] = []

    async def no_hands(self):
        opened.append("x")
        return {}

    monkeypatch.setattr(ui_run.Ctx, "open_hands", no_hands)
    run = tmp_path / "ui_home"
    c = _ui_ctx(ui_run, run, "home", default_on=False)
    set_mode(run, False)

    async def go():
        main = asyncio.create_task(ui_run.amain(c, "home"))
        while not (run / "events.jsonl").exists() or "approval_request" not in (run / "events.jsonl").read_text():
            if main.done():
                return await main
            await asyncio.sleep(0.01)
        write_answer(run, "a0", "rejected", "not now")
        return await asyncio.wait_for(main, 5)

    assert asyncio.run(go()) == 1
    assert made and not any("sonic_planner" in x for x in made[0].sent) and opened == []
    evs = events(run)
    req = next(e for e in evs if e["kind"] == "approval_request")
    assert HOME_TITLE in str(req) and evs[-1]["kind"] == "task_complete" and evs[-1]["status"] == "home_failed"


def test_home_endpoint_needs_the_header_launches_home_and_refuses_during_a_run(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    app, _ = _app(tmp_path)
    with TestClient(app) as c:
        assert c.post("/api/home").status_code == 403
        r = c.post("/api/home", headers=H)
        assert r.status_code == 200, r.text
        assert "--home" in _P.argv and "--bringup" not in _P.argv and "--action" not in _P.argv
        _P.argv = None
        busy = c.post("/api/home", headers=H)  # the first run is still active (the stub process never exits)
        assert busy.status_code == 409 and "run is active" in busy.json()["error"] and _P.argv is None
