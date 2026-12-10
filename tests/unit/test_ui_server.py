"""M8 UI server, replay mode: fixtures, page, WebSocket order and resume, pacing, tail, videos, state (CPU only).

Run: .envs/sonic/bin/python -m pytest -q tests/unit/test_ui_server.py   (needs fastapi + httpx, present in .envs/sonic)
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from agentic_humanoids.common.events import check_invariants, read_events
from agentic_humanoids.ui import EventTail, load_run_events, load_ui_config, replay_delays
from agentic_humanoids.ui.__main__ import parse_args
from agentic_humanoids.ui.demo_episode import SCENARIOS, run_demo_episode
from agentic_humanoids.ui.replay import ReplayControl, events_from

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402
from starlette.websockets import WebSocketDisconnect  # noqa: E402

from agentic_humanoids.ui.server import create_app  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FIX = ROOT / "tests" / "fixtures" / "ui"
OOR = FIX / "sort3_out_of_reach"
CLAUDE = FIX / "sort3_claude_replay"
INSTANT = ["replay.speed=0"]
N_OOR = len((OOR / "events.jsonl").read_text().splitlines())  # events in the out_of_reach fixture


def _lines(run: Path) -> list[dict]:
    return [json.loads(x) for x in (run / "events.jsonl").read_text().splitlines()]


def _client(run: Path = OOR, sets: list[str] = INSTANT) -> TestClient:
    return TestClient(create_app(run, load_ui_config(sets)))


def _receive_events(ws, n: int | None = None) -> tuple[list[dict], dict | None]:
    """Events until ``end`` (or ``n`` events); returns (events, end message or None)."""
    evs = []
    while n is None or len(evs) < n:
        m = ws.receive_json()
        if m["type"] == "event":
            evs.append(m["event"])
        elif m["type"] == "end":
            return evs, m
    return evs, None


# ------------------------------------------------------------------------------------------------------- fixtures
@pytest.mark.parametrize("run", [OOR, CLAUDE], ids=["out_of_reach", "claude_replay"])
def test_fixture_is_schema_valid_with_invariants(run):
    import jsonschema

    gold = json.loads((ROOT / "schemas" / "json" / "ui_events.json").read_text())
    v = jsonschema.Draft202012Validator(gold)
    rows = _lines(run)
    for r in rows:
        errs = list(v.iter_errors(r))
        assert not errs, (r["seq"], errs[0].message)
    assert check_invariants(read_events(run)) == []
    meta = json.loads((run / "meta.json").read_text())
    assert meta["status"] == "done" and meta["n_sorted"] == 3 and meta["n_events"] == len(rows) and meta["invariants"] == "ok"


def test_out_of_reach_fixture_shows_failure_and_recovery():
    rows = _lines(OOR)
    places = [e for e in rows if e["kind"] == "tool_call_start" and e["skill"] == "place"]
    assert [p["args"]["object_id"] for p in places] == ["bucket_red", "bucket_green", "bucket_green", "bucket_blue"]
    failed, retry = places[1], places[2]
    res = {e["call_id"]: e for e in rows if e["kind"] == "tool_call_result"}
    sr = {e["call_id"]: e for e in rows if e["kind"] == "skill_result"}
    assert res[failed["call_id"]]["status"] == "failed" and res[failed["call_id"]]["error_code"] == "TARGET_UNREACHABLE"
    assert res[failed["call_id"]]["data"]["state"]["holding"] == "cube_green"           # still holding
    assert sr[failed["call_id"]]["failure_mode"] == "out_of_reach"
    assert retry["attempt"] == 2 and retry["retry_of"] == failed["call_id"] and res[retry["call_id"]]["status"] == "ok"
    between = [e["skill"] for e in rows if e["kind"] == "tool_call_start" and failed["seq"] < e["seq"] < retry["seq"]]
    assert between == ["perceive"]                                                       # recovery: look again, retry
    turns = {e["turn"]: e["text"] for e in rows if e["kind"] == "agent_text"}
    assert "TARGET_UNREACHABLE" in turns[failed["turn"] + 1]                             # the "why?" text of the turn
    det = [e for e in rows if e["kind"] == "detector_status" and e["call_id"] == failed["call_id"]]
    assert [(d["name"], d["subject"], d["passed"]) for d in det] == [("container", "cube_green", False)]
    last = rows[-1]
    assert last["kind"] == "task_complete" and last["success"] is True and set(last["per_object"].values()) == {"correct"}


def test_claude_fixture_carries_the_recorded_model_text():
    rows = _lines(CLAUDE)
    texts = [e["text"] for e in rows if e["kind"] == "agent_text"]
    cassette = [json.loads(x)["response"]["text"] for x in (ROOT / SCENARIOS["claude_replay"]["cassette"]).read_text().splitlines()]
    assert texts == [t for t in cassette if t]
    assert [e["skill"] for e in rows if e["kind"] == "tool_call_start"].count("get_state") == 1
    meta = json.loads((ROOT / "tests" / "fixtures" / "agent" / "loop_sort_claude_cli.meta.json").read_text())
    assert {e.get("model") for e in rows if e["kind"] == "tool_call_start"} == set(meta["models"]) == {"claude-haiku-5-5"}
    assert {e.get("model") for e in _lines(OOR) if e["kind"] == "tool_call_start"} == {None}   # a mock is not a model


@pytest.mark.parametrize("scenario,run", [("out_of_reach", OOR), ("claude_replay", CLAUDE)])
def test_fixture_regenerates_from_the_emit_path(tmp_path, scenario, run):
    """The committed fixture is what run_demo_episode writes today (wall-clock fields aside)."""

    def strip(rows):
        for r in rows:
            r.pop("t_wall")
            r.pop("duration_s", None)
            if r["kind"] == "task_complete":
                r["metrics"].pop("wall_s")
        return rows

    out = tmp_path / run.name
    run_demo_episode(out, scenario)
    assert strip(_lines(out)) == strip(_lines(run))


# ----------------------------------------------------------------------------------------------------- page + API
def test_page_and_static_files_are_served():
    c = _client()
    r = c.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"] and "Agent decisions" in r.text
    for f, needle in (("app.js", "callSignature"), ("style.css", ".card")):
        r = c.get(f"/static/{f}")
        assert r.status_code == 200 and needle in r.text
    s = c.get("/api/run").json()
    assert s["run_id"] == "sort3_out_of_reach" and s["mode"] == "replay" and s["n_events"] == len(_lines(OOR))
    assert s["problems"] == [] and s["videos"] == [] and s["has_state"] is False and s["video_fps"] is None
    assert s["config"]["replay"]["speed"] == 0.0 and "footprint_m" in s["config"]["canvas"]
    assert "/" not in s["run_dir"]                                                       # no host path leaks
    assert [e["seq"] for e in c.get(f"/api/events?resume_from={N_OOR - 4}").json()] == list(range(N_OOR - 4, N_OOR))
    assert c.get("/api/events?resume_from=-1").status_code == 400
    assert c.get("/api/state").json() == {"rows": []}


def test_missing_run_folder_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        create_app(tmp_path / "nope")


# ------------------------------------------------------------------------------------------------------ WebSocket
def test_websocket_streams_every_event_in_seq_order():
    with _client().websocket_connect("/ws") as ws:
        hello = ws.receive_json()
        evs, end = _receive_events(ws)
    assert hello == {"type": "hello", "mode": "replay", "run_id": "sort3_out_of_reach", "n_events": N_OOR, "resume_from": 0,
                     "speed": 0.0}  # fmt: skip
    assert [e["seq"] for e in evs] == list(range(N_OOR)) and evs == _lines(OOR)
    assert end == {"type": "end", "last_seq": N_OOR - 1, "n_events": N_OOR}


def test_out_of_order_file_is_replayed_in_seq_order(tmp_path):
    rows = _lines(OOR)
    (tmp_path / "events.jsonl").write_text("".join(json.dumps(r) + "\n" for r in reversed(rows)))
    with _client(tmp_path).websocket_connect("/ws") as ws:
        ws.receive_json()
        evs, _ = _receive_events(ws)
    assert [e["seq"] for e in evs] == list(range(len(rows)))


@pytest.mark.parametrize("k", [1, 20, 53])
def test_reconnect_with_resume_from_continues_without_gap_or_repeat(k):
    c = _client()
    with c.websocket_connect("/ws") as ws:
        ws.receive_json()
        first, _ = _receive_events(ws, n=k)
    # the browser lost the socket after seq k-1; it reconnects asking for the next one
    with c.websocket_connect(f"/ws?resume_from={first[-1]['seq'] + 1}") as ws:
        hello = ws.receive_json()
        rest, end = _receive_events(ws)
    assert hello["resume_from"] == k and rest[0]["seq"] == k
    assert first + rest == _lines(OOR) and end["last_seq"] == N_OOR - 1


def test_resume_past_the_end_and_bad_parameters():
    c = _client()
    with c.websocket_connect(f"/ws?resume_from={N_OOR}") as ws:
        assert ws.receive_json()["type"] == "hello"
        assert ws.receive_json() == {"type": "end", "last_seq": N_OOR - 1, "n_events": N_OOR}
    for q in ("resume_from=-1", "resume_from=abc", "speed=-2", "resume_from=1.5",
              "speed=nan", "speed=inf", "speed=-inf", "resume_from=nan", "resume_from=inf", "speed=1e-300", "speed=0.01"):
        with pytest.raises(WebSocketDisconnect) as e:
            with c.websocket_connect(f"/ws?{q}") as ws:
                ws.receive_json()
        assert e.value.code == 1008, q


def test_commands_are_acknowledged_and_speed_applies_mid_stream():
    c = _client(sets=["replay.speed=1", "replay.min_gap_s=0.05", "replay.max_gap_s=0.05"])
    with c.websocket_connect("/ws") as ws:
        assert ws.receive_json()["type"] == "hello"
        ws.send_json({"cmd": "bogus"})
        ws.send_json({"cmd": "speed", "value": 0})              # the rest goes out at once (N_OOR x 0.05 s otherwise)
        got, acks = [], []
        while len(acks) < 2 or not got or got[-1]["type"] != "end":   # acks may come before or after the end
            m = ws.receive_json()
            (acks if m["type"] == "ack" else got).append(m)
    assert acks == [{"type": "ack", "cmd": "bogus", "result": "unknown command"},
                    {"type": "ack", "cmd": "speed", "result": "speed=0.0"}]
    assert [m["event"]["seq"] for m in got if m["type"] == "event"] == list(range(N_OOR))


def test_non_object_json_command_gets_an_error_ack_and_the_reader_keeps_going():
    """Before the fix the reader died on ``msg.get`` and the client waited forever: a watchdog thread bounds that."""
    import threading

    c = _client(sets=["replay.speed=1", "replay.min_gap_s=0.05", "replay.max_gap_s=0.05"])
    got, acks = [], []

    def talk():
        with c.websocket_connect("/ws") as ws:
            assert ws.receive_json()["type"] == "hello"
            for text in ("[1, 2]", "42", '"pause"', "null", "{not json"):
                ws.send_text(text)
            ws.send_bytes(b'{"cmd": "pause"}')                  # a binary frame: KeyError('text') in receive_text()
            ws.send_json({"cmd": "speed", "value": 0})          # still read after the bad ones
            while len(acks) < 7 or not got or got[-1]["type"] != "end":
                m = ws.receive_json()
                (acks if m["type"] == "ack" else got).append(m)

    t = threading.Thread(target=talk, daemon=True)
    t.start()
    t.join(30)
    assert not t.is_alive(), f"stream stalled after {len(got)} messages, acks {acks}"
    assert acks[:4] == [{"type": "ack", "cmd": None, "result": "not a command object"}] * 4
    assert acks[4:] == [{"type": "ack", "cmd": None, "result": "bad json"},
                        {"type": "ack", "cmd": None, "result": "not a text frame"},
                        {"type": "ack", "cmd": "speed", "result": "speed=0.0"}]
    assert [m["event"]["seq"] for m in got if m["type"] == "event"] == list(range(N_OOR))


# ------------------------------------------------------------------------------------------------- pacing + tail
def test_replay_delays_clamp_and_scale():
    evs = [{"seq": i, "t_wall": t} for i, t in enumerate([0.0, 0.0001, 1.0, 100.0])]
    assert replay_delays(evs, 1.0, 0.3, 2.5) == [0.0, 0.3, 0.9999, 2.5]
    assert replay_delays(evs, 2.0, 0.3, 2.5) == [0.0, 0.15, 0.49995, 1.25]
    assert replay_delays(evs, 0.0, 0.3, 2.5) == [0.0] * 4 and replay_delays([], 1.0, 0.3, 2.5) == []
    with pytest.raises(ValueError):
        events_from(evs, -1)


def test_replay_control_pause_blocks_until_play():
    import asyncio

    async def go():
        c = ReplayControl(speed=1.0, poll_s=0.01)
        c.apply({"cmd": "pause"})
        t = asyncio.create_task(c.wait(0.02))
        await asyncio.sleep(0.1)
        held = not t.done()
        c.apply({"cmd": "play"})
        await asyncio.wait_for(t, 1.0)
        return held

    assert asyncio.run(go()) is True
    assert ReplayControl(1.0).apply({"cmd": "speed", "value": "x"}) == "bad speed"


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", float("nan"), float("inf"), "x", None, -1, True, 1e-300, 0.01])
def test_speed_command_rejects_non_finite_and_keeps_the_old_speed(value):
    import asyncio

    c = ReplayControl(speed=2.0, poll_s=0.01)
    assert c.apply({"cmd": "speed", "value": value}) == "bad speed" and c.speed == 2.0
    asyncio.run(asyncio.wait_for(c.wait(0.02), 1.0))                # a NaN speed used to stall this forever


def test_config_speed_must_be_finite():
    from pydantic import ValidationError

    for v in ("inf", "nan", "1e-300", "0.01"):
        with pytest.raises(ValidationError):
            load_ui_config([f"replay.speed={v}"])
    for menu in ("[0.5,0.001]", "[0.5,nan]", "[-1]", "[inf]"):
        with pytest.raises(ValidationError):
            load_ui_config([f"replay.speeds={menu}"])
    assert load_ui_config(["replay.speed=0"]).replay.speed == 0.0


def test_tail_reads_growing_file_and_skips_bad_lines(tmp_path):
    rows = _lines(OOR)
    f = tmp_path / "events.jsonl"
    t = EventTail(tmp_path)
    assert t.poll() == []
    text = "".join(json.dumps(r) + "\n" for r in rows[:5])
    f.write_text(text + json.dumps(rows[5])[:30])                                        # a line cut mid-write
    assert [e["seq"] for e in t.poll()] == [0, 1, 2, 3, 4]
    with f.open("a") as fh:
        fh.write(json.dumps(rows[5])[30:] + "\n" + '{"kind": "nope", "seq": 6}\n' + json.dumps(rows[6]) + "\n")
    assert [e["seq"] for e in t.poll()] == [5, 6] and len(t.errors) == 1 and t.errors[0].startswith("line 7")
    evs, problems = load_run_events(tmp_path)
    assert [e["seq"] for e in evs] == list(range(7)) and len(problems) == 1


# ------------------------------------------------------------------------------------------------- video + state
def test_videos_are_listed_served_with_ranges_and_names_are_checked(tmp_path):
    shutil.copy(OOR / "events.jsonl", tmp_path / "events.jsonl")
    (tmp_path / "video").mkdir()
    payload = bytes(range(256)) * 40
    for n in ("world_camera.mp4", "composite.mp4"):
        (tmp_path / "video" / n).write_bytes(payload)
    (tmp_path / "secret.mp4").write_bytes(b"no")
    c = _client(tmp_path)
    s = c.get("/api/run").json()
    assert [v["name"] for v in s["videos"]] == ["composite.mp4", "world_camera.mp4"]   # server.video_order
    r = c.get("/video/composite.mp4")
    assert r.status_code == 200 and r.content == payload and r.headers["content-type"] == "video/mp4"
    r = c.get("/video/composite.mp4", headers={"Range": "bytes=100-199"})
    assert r.status_code == 206 and r.content == payload[100:200]                         # seeking in the player
    for bad in ("secret.mp4", "..%2Fsecret.mp4", "notes.txt"):
        assert c.get(f"/video/{bad}").status_code == 404, bad


def test_state_rows_are_served_without_joint_angles(tmp_path):
    shutil.copy(OOR / "events.jsonl", tmp_path / "events.jsonl")
    row = {"t_sim": 0.1, "t_wall": 5.0, "video_frame": 3, "root_pos": [0.1, 0.0, 0.78], "root_quat_wxyz": [1, 0, 0, 0],
           "q": [0.0] * 29, "objects": {"cube_red": [0.45, 0.23, 0.8, 1, 0, 0, 0]}, "attached": None}
    (tmp_path / "state.jsonl").write_text(json.dumps(row) + "\n")
    c = _client(tmp_path)
    assert c.get("/api/run").json()["has_state"] is True
    rows = c.get("/api/state").json()["rows"]
    assert len(rows) == 1 and "q" not in rows[0] and rows[0]["root_pos"] == [0.1, 0.0, 0.78]


# ------------------------------------------------------------------------------------------------- CLI + frontend
def test_cli_arguments():
    a = parse_args(["--replay", "runs/ui/x", "--port", "8301", "--speed", "0"])
    assert (a.replay, a.port, a.speed, a.host) == ("runs/ui/x", 8301, 0.0, None)


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_frontend_helpers_in_node():
    js = ROOT / "src" / "agentic_humanoids" / "ui" / "static" / "app.js"
    code = (f"const H = require({json.dumps(str(js))});"
            "console.log(JSON.stringify([H.callSignature('place', {object_id: 'bucket_red', release_point: 'center'}),"
            "H.errorDetails({status: 'failed', data: {state: {holding: 'cube_green'}}}, {metrics: {err_xy_mm: 92.1}}),"
            "H.verdictOf('cube_red', {placed: {cube_red: 'bucket_red'}}, null).text]));")  # fmt: skip
    out = json.loads(subprocess.run(["node", "-e", code], capture_output=True, text=True, check=True).stdout)
    assert out == ["place(bucket_red, release_point=center)", ["err_xy_mm=92.1", "still holding cube_green"], "in bucket_red"]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_frontend_names_the_deciding_model():
    js = ROOT / "src" / "agentic_humanoids" / "ui" / "static" / "app.js"
    code = (f"const H = require({json.dumps(str(js))});"
            "console.log(JSON.stringify([H.deciderLabel('replay', 'claude-haiku-5-5', false),"
            "H.deciderLabel('replay', 'claude-haiku-5-5', true), H.deciderLabel('narrated_mock_loop', null, true),"
            "H.deciderLabel(null, undefined, false)]));")  # fmt: skip
    out = json.loads(subprocess.run(["node", "-e", code], capture_output=True, text=True, check=True).stdout)
    assert out == ["claude-haiku-5-5", "claude-haiku-5-5 (replayed)", "narrated_mock_loop", "the agent"]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_frontend_moves_perceived_objects_into_world_or_skips_them():
    """The canvas draws in one frame: with state.jsonl that is world, so a perceived (robot_base) centroid goes through
    the robot_base pose at perception time, and an object whose world pose is unknown is not drawn."""
    js = ROOT / "src" / "agentic_humanoids" / "ui" / "static" / "app.js"
    row = {"root_pos": [1.0, 2.0, 0.78], "root_quat_wxyz": [0.7071067811865476, 0, 0, 0.7071067811865476]}  # yaw +90 deg
    code = (f"const H = require({json.dumps(str(js))}); const row = {json.dumps(row)};"
            "const r = H.perceivedToWorld([0.5, 0.0, 0.8], 'robot_base', row).map(v => Math.round(v * 1e6) / 1e6);"
            "console.log(JSON.stringify([r, H.perceivedToWorld([0.5, 0.1, 0.8], 'world', null),"
            "H.perceivedToWorld([0.5, 0.0, 0.8], 'robot_base', null), H.perceivedToWorld([0.5, 0.0, 0.8], 'camera', row),"
            "H.perceivedToWorld([0.5, 0.0, 0.8], 'robot_base', {root_pos: [1, 2, 0.78]})]));")  # fmt: skip
    out = json.loads(subprocess.run(["node", "-e", code], capture_output=True, text=True, check=True).stdout)
    assert out == [[1.0, 2.5], [0.5, 0.1], None, None, None]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_frontend_stage_order_is_the_schema_list_and_running_stages_close_on_result():
    """app.js STAGE_ORDER is schemas.ui_events.STAGES (one list); a stage still running when skill_result arrives
    turns failed (the chip would spin forever otherwise), finished stages stay as they are."""
    from agentic_humanoids.schemas.ui_events import STAGES, SkillStage

    js = ROOT / "src" / "agentic_humanoids" / "ui" / "static" / "app.js"
    stages = {"plan": {"stage": "plan", "status": "ok"}, "generate": {"stage": "generate", "status": "running", "title": "API-1"}}
    code = (f"const H = require({json.dumps(str(js))}); const st = {json.dumps(stages)};"
            "console.log(JSON.stringify([H.STAGE_ORDER, H.closeRunningStages(st, {status: 'ERROR'}),"
            "H.closeRunningStages({}, null)]));")  # fmt: skip
    order, closed, none = json.loads(subprocess.run(["node", "-e", code], capture_output=True, text=True, check=True).stdout)
    assert tuple(order) == STAGES
    assert none == [] and len(closed) == 1
    assert closed[0]["stage"] == "generate" and closed[0]["status"] == "failed" and closed[0]["title"] == "API-1"
    assert "ERROR" in closed[0]["summary"]
    assert list(SkillStage.model_json_schema()["properties"]["stage"]["enum"]) == list(STAGES)
