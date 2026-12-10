"""UI live mode (ticket M9): a run folder that grows while the server streams it (events, state rows, camera frames)."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from agentic_humanoids.common.runs import repo_root  # noqa: E402
from agentic_humanoids.ui.config import load_ui_config  # noqa: E402
from agentic_humanoids.ui.frames import LiveFrames, is_complete_jpeg, live_cameras  # noqa: E402
from agentic_humanoids.ui.server import LiveRun, create_app  # noqa: E402

FIXTURE = repo_root() / "tests/fixtures/ui/sort3_out_of_reach"
JPG = b"\xff\xd8" + b"x" * 100 + b"\xff\xd9"


def _fixture_lines() -> list[str]:
    return (FIXTURE / "events.jsonl").read_text().splitlines()


def _cfg(*extra: str):
    return load_ui_config(["live.poll_s=0.005", "live.frame_poll_s=0.005", "live.end_idle_s=0.2", *extra])


def _writer(run: Path, lines: list[str], dt: float, state_every: int = 0) -> threading.Thread:
    """Append event lines (and a state row every ``state_every`` events) one by one, as an episode would."""

    def go() -> None:
        run.mkdir(parents=True, exist_ok=True)
        with (run / "events.jsonl").open("a") as fh, (run / "state.jsonl").open("a") as sf:
            for k, ln in enumerate(lines):
                time.sleep(dt)
                fh.write(ln + "\n")
                fh.flush()
                if state_every and k % state_every == 0:
                    sf.write(json.dumps({"t_wall": time.time(), "t_sim": 0.1 * k, "root_pos": [0, 0, 0.78], "q": [0.0] * 29,
                                         "objects": {}, "attached": None}) + "\n")  # fmt: skip
                    sf.flush()

    t = threading.Thread(target=go, daemon=True)
    t.start()
    return t


def _collect(ws) -> tuple[dict, list[dict], list[dict], dict]:
    hello = ws.receive_json()
    evs, states = [], []
    while True:
        m = ws.receive_json()
        if m["type"] == "event":
            evs.append(m)
        elif m["type"] == "state":
            states.append(m)
        elif m["type"] == "end":
            return hello, evs, states, m


def test_live_streams_a_growing_run_in_seq_order_with_state(tmp_path):
    run = tmp_path / "live_run"  # does not exist yet when the server starts
    lines = _fixture_lines()
    c = TestClient(create_app(run, _cfg(), live=True))
    with c.websocket_connect("/ws") as ws:
        w = _writer(run, lines, 0.003, state_every=5)
        hello, evs, states, end = _collect(ws)
        w.join()
    assert hello["mode"] == "live" and hello["n_events"] == 0
    assert [m["event"]["seq"] for m in evs] == list(range(len(lines)))
    assert [m["event"] for m in evs] == [json.loads(x) for x in lines]  # exactly the file's lines
    assert all(isinstance(m["t_send"], float) for m in evs)
    assert end["finished"] is True and end["last_seq"] == len(lines) - 1
    rows = [r for m in states for r in m["rows"]]
    assert len(rows) == len(range(0, len(lines), 5)) and "q" not in rows[0]
    assert states[-1]["next"] == len(rows)



def test_live_run_follows_a_rerun_into_the_same_folder(tmp_path):
    """run_episode.py --isaac deletes events.jsonl and starts again from seq 0 in the same folder (review finding 5)."""
    run = tmp_path / "live_run"
    run.mkdir()
    lines = _fixture_lines()
    ev = run / "events.jsonl"
    ev.write_text("\n".join(lines) + "\n")                    # run 1, finished
    lr = LiveRun(run, _cfg())
    lr.refresh()
    assert len(lr.events) == len(lines) and lr.finished
    ev.unlink()                                                   # run 2: a fresh, shorter file (new inode)
    ev.write_text("\n".join(lines[:3]) + "\n")
    lr.refresh()
    assert [e["seq"] for e in lr.events] == [0, 1, 2] and lr.finished is False
    ev.write_text("\n".join(lines[:2]) + "\n")                  # rewritten in place, shorter than the read offset
    lr.refresh()
    assert [e["seq"] for e in lr.events] == [0, 1] and lr._ev_tail.restarts == 2

def test_live_resume_and_state_from(tmp_path):
    run = tmp_path / "r"
    _writer(run, _fixture_lines(), 0.0, state_every=10).join()
    c = TestClient(create_app(run, _cfg(), live=True))
    n = len(_fixture_lines())
    with c.websocket_connect(f"/ws?resume_from={n - 4}&state_from=3") as ws:
        hello, evs, states, end = _collect(ws)
    assert [m["event"]["seq"] for m in evs] == list(range(n - 4, n))
    assert sum(len(m["rows"]) for m in states) == len(range(0, n, 10)) - 3
    assert hello["resume_from"] == n - 4 and end["finished"]


def test_live_pause_holds_and_play_releases(tmp_path):
    run = tmp_path / "r"
    lines = _fixture_lines()
    run.mkdir()
    (run / "events.jsonl").write_text("\n".join(lines[:3]) + "\n")
    c = TestClient(create_app(run, _cfg(), live=True))
    with c.websocket_connect("/ws") as ws:
        ws.receive_json()  # hello
        assert [ws.receive_json()["event"]["seq"] for _ in range(3)] == [0, 1, 2]
        ws.send_json({"cmd": "pause"})
        assert ws.receive_json() == {"type": "ack", "cmd": "pause", "result": "paused"}
        ws.send_json({"cmd": "speed", "value": 2})
        assert ws.receive_json()["result"] == "live: no speed"
        with (run / "events.jsonl").open("a") as fh:
            fh.write("\n".join(lines[3:]) + "\n")
        time.sleep(0.1)  # held: nothing but the ack comes while paused
        ws.send_json({"cmd": "play"})
        got = []
        while True:
            m = ws.receive_json()
            if m["type"] == "event":
                got.append(m["event"]["seq"])
            elif m["type"] == "end":
                break
        assert got == list(range(3, len(lines)))


def test_live_without_events_ends_after_wait(tmp_path):
    c = TestClient(create_app(tmp_path / "never", _cfg("live.wait_for_run_s=0.05"), live=True))
    with c.websocket_connect("/ws") as ws:
        hello, evs, _, end = _collect(ws)
    assert evs == [] and end["finished"] is False and hello["n_events"] == 0


def test_live_summary_cameras_and_videos(tmp_path):
    run = tmp_path / "r"
    (run / "video" / "frames" / "closeup").mkdir(parents=True)
    (run / "video" / "frames" / "world").mkdir(parents=True)
    c = TestClient(create_app(run, _cfg(), live=True))
    s = c.get("/api/run").json()
    assert s["mode"] == "live" and s["finished"] is False and s["n_events"] == 0
    assert [x["name"] for x in s["cameras"]] == ["world", "closeup"] and s["cameras"][0]["url"] == "/live/mjpeg/world"
    assert sorted(s["config"]) == ["canvas", "live", "replay", "skills"]
    (run / "video" / "world_camera.mp4").write_bytes(b"mp4")
    assert [v["name"] for v in c.get("/api/run").json()["videos"]] == ["world_camera.mp4"]
    assert abs(c.get("/api/time").json()["t"] - time.time()) < 5


def test_latest_frame_skips_a_frame_still_being_written(tmp_path):
    f = tmp_path / "video" / "frames" / "world"
    f.mkdir(parents=True)
    (f / "f000002.jpg").write_bytes(JPG)
    (f / "f000004.jpg").write_bytes(JPG[:50])
    (tmp_path / "video" / "index.jsonl").write_text("".join(json.dumps({"step": s, "file": f"f{s:06d}.jpg"}) + "\n" for s in (2, 4)))
    lf = LiveFrames(tmp_path, rescan_s=0.0)
    assert lf.latest("world")[0] == "f000002.jpg"
    assert lf.latest("../world") is None and lf.latest("hand") is None
    (f / "f000004.jpg").write_bytes(JPG)
    assert lf.latest("world")[0] == "f000004.jpg"
    assert is_complete_jpeg(JPG) and not is_complete_jpeg(JPG[:-1]) and live_cameras(tmp_path) == ["world"]


def test_latest_frame_follows_the_folder_not_the_buffered_index(tmp_path):
    f = tmp_path / "video" / "frames" / "world"
    f.mkdir(parents=True)
    (tmp_path / "video" / "index.jsonl").write_text(json.dumps({"step": 2, "file": "f000002.jpg"}) + "\n")  # lags
    lf = LiveFrames(tmp_path, rescan_s=0.0)
    for s in (2, 4, 6):
        (f / f"f{s:06d}.jpg").write_bytes(JPG)
        assert lf.latest("world")[0] == f"f{s:06d}.jpg"


def test_frame_routes_and_mjpeg_stream(tmp_path):
    run = tmp_path / "r"
    f = run / "video" / "frames" / "world"
    f.mkdir(parents=True)
    c = TestClient(create_app(run, _cfg(), live=True))
    assert c.get("/live/frame/world").status_code == 204
    assert c.get("/live/frame/bad.name").status_code == 404
    idx = run / "video" / "index.jsonl"
    for s in (2, 4, 6):
        (f / f"f{s:06d}.jpg").write_bytes(JPG)
        with idx.open("a") as fh:
            fh.write(json.dumps({"step": s, "file": f"f{s:06d}.jpg"}) + "\n")
    r = c.get("/live/frame/world")
    assert r.status_code == 200 and r.content == JPG and r.headers["x-frame"] == "f000006.jpg"
    (run / "events.jsonl").write_text(_fixture_lines()[-1] + "\n")  # task_complete: the stream ends after end_idle_s
    with c.stream("GET", "/live/mjpeg/world") as resp:
        assert resp.headers["content-type"].startswith("multipart/x-mixed-replace; boundary=ahframe")
        body = b"".join(resp.iter_bytes())
    assert body.startswith(b"--ahframe\r\nContent-Type: image/jpeg\r\nContent-Length: 104\r\nX-Frame: f000006.jpg")
    assert body.count(b"--ahframe") == 1 and JPG in body


def test_live_run_skips_out_of_order_seq(tmp_path):
    run = tmp_path / "r"
    run.mkdir()
    lines = _fixture_lines()
    (run / "events.jsonl").write_text("\n".join([lines[0], lines[2], lines[1]]) + "\n")
    r = LiveRun(run)
    r.refresh()
    assert [e["seq"] for e in r.events] == [0, 2] and "seq 1 after 2" in r.problems[0]


def test_replay_of_a_live_run_equals_what_live_sent(tmp_path):
    run = tmp_path / "r"
    lines = _fixture_lines()
    c = TestClient(create_app(run, _cfg(), live=True))
    with c.websocket_connect("/ws") as ws:
        w = _writer(run, lines, 0.001)
        _, evs, _, _ = _collect(ws)
        w.join()
    rc = TestClient(create_app(run, load_ui_config(["replay.speed=0"])))
    with rc.websocket_connect("/ws") as ws:
        ws.receive_json()
        replayed = [ws.receive_json()["event"] for _ in lines]
    assert replayed == [m["event"] for m in evs]


def test_main_parses_live():
    from agentic_humanoids.ui.__main__ import parse_args

    assert parse_args(["--live", "runs/ui/x"]).live == "runs/ui/x"
    with pytest.raises(SystemExit):
        parse_args(["--live", "a", "--replay", "b"])


def test_mjpeg_never_goes_back_while_frames_are_deleted(tmp_path):
    import os

    run = tmp_path / "r"
    f = run / "video" / "frames" / "world"
    f.mkdir(parents=True)
    for k, s in enumerate((2, 4, 6)):
        (f / f"f{s:06d}.jpg").write_bytes(JPG)
        os.utime(f / f"f{s:06d}.jpg", (100.0 + k, 100.0 + k))
    (run / "events.jsonl").write_text(_fixture_lines()[-1] + "\n")  # finished run

    def delete_newest_first() -> None:  # as the recorder's cleanup after the encode
        time.sleep(0.05)
        for s in (6, 4):
            (f / f"f{s:06d}.jpg").unlink()
            time.sleep(0.05)

    c = TestClient(create_app(run, _cfg(), live=True))
    threading.Thread(target=delete_newest_first, daemon=True).start()
    with c.stream("GET", "/live/mjpeg/world") as resp:
        body = b"".join(resp.iter_bytes())
    sent = [ln.split(b": ")[1] for ln in body.split(b"\r\n") if ln.startswith(b"X-Frame: ")]
    assert sent == [b"f000006.jpg"]


def test_latest_frame_rescans_when_the_folder_mtime_did_not_move(tmp_path):
    import os

    f = tmp_path / "video" / "frames" / "world"
    f.mkdir(parents=True)
    (f / "f000002.jpg").write_bytes(JPG)
    lf = LiveFrames(tmp_path, rescan_s=0.05)
    assert lf.latest("world")[0] == "f000002.jpg"
    st = f.stat()
    (f / "f000004.jpg").write_bytes(JPG)
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns))  # a coarse file system: same folder mtime after the new file
    assert lf.latest("world")[0] == "f000002.jpg"  # cached listing
    time.sleep(0.06)
    assert lf.latest("world")[0] == "f000004.jpg"  # found by the periodic rescan
