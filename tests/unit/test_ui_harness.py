"""Harness (chat page that starts a sort run): agent_prompt events, start / stop endpoints with a fake launcher, the
closing events of a stopped or dead job, the run_job.sh launcher (GPU fallback, argv, process-group stop). CPU only.

Run: .envs/sonic/bin/python -m pytest -q tests/unit/test_ui_harness.py   (needs fastapi + httpx, present in .envs/sonic)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from agentic_humanoids.agent.fake_sort import FakeSortExecutor
from agentic_humanoids.agent.llm.mock_loop import SortPolicyProvider
from agentic_humanoids.agent.loop import AgentLoop, prompt_event_fields
from agentic_humanoids.common.events import EventEmitter, MemorySink, check_invariants, load_events_config
from agentic_humanoids.ui.config import SkillKind, SkillsConfig, ToolLabel, load_ui_config
from agentic_humanoids.ui.harness import Harness, append_closing_events, read_jsonl
from agentic_humanoids.ui.launcher import Job, JobLauncher, LaunchError, RunRequest, episode_argv

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from agentic_humanoids.ui.server import create_app  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
TASK = "sort the cubes into the buckets by colour"


# ------------------------------------------------------------------------------------------------- agent_prompt
#: the header the page sends with /api/stop (server.py api_stop)
UI_HDR = {"X-AH-UI": "1"}

def _loop_events(text: str = TASK, sets: list[str] | None = None):
    em = EventEmitter(MemorySink(), "r1", cfg=load_events_config(sets)) if sets else EventEmitter(MemorySink(), "r1")
    res = AgentLoop(SortPolicyProvider(), events=em).run(text, FakeSortExecutor())
    return res, em.sink.events


def test_one_agent_prompt_per_turn_before_the_turns_answer():
    res, evs = _loop_events()
    prompts = [e for e in evs if e.kind == "agent_prompt"]
    assert [p.turn for p in prompts] == list(range(1, res.turns + 1))
    for p in prompts:  # the prompt comes before everything the model answered in that turn
        first_answer = next(e for e in evs if getattr(e, "turn", None) == p.turn and e.kind in ("agent_text", "tool_call_start", "error"))
        assert p.seq < first_answer.seq
    assert check_invariants(evs) == []


def test_turn_one_carries_the_typed_instruction_and_the_tool_list():
    typed = "put every cube in the bucket of the same colour, red first"
    _, evs = _loop_events(typed)
    p1, p2 = [e for e in evs if e.kind == "agent_prompt"][:2]
    assert [m.role for m in p1.messages] == ["system", "user"] and p1.n_messages == 2
    assert f"<instruction>\n{typed}\n</instruction>" in p1.messages[1].content            # exactly what the model got
    assert p1.tools is not None and [t["name"] for t in p1.tools] == p1.tool_names and "done" in p1.tool_names
    assert all({"name", "description", "parameters"} <= set(t) for t in p1.tools)
    assert p1.provider == "mock_loop" and p1.chars > len(p1.messages[0].content)
    # turn 2: only what is new (the model's own reply echoed back + the tool result); the tool list is unchanged
    assert [m.role for m in p2.messages] == ["assistant", "tool"] and p2.n_messages == 4
    assert p2.messages[0].tool_calls[0]["name"] == p2.messages[1].name and p2.tools is None


def test_prompt_messages_are_cut_to_max_prompt_chars():
    _, evs = _loop_events(sets=["events.max_prompt_chars=50"])
    p1 = next(e for e in evs if e.kind == "agent_prompt")
    sysm = p1.messages[0]
    assert len(sysm.content) == 50 and sysm.content.endswith("...") and sysm.truncated and sysm.chars > 50
    assert all(len(t["description"]) <= 50 for t in p1.tools)


def test_agent_prompt_matches_the_json_golden():
    import jsonschema

    gold = json.loads((ROOT / "schemas" / "json" / "ui_events.json").read_text())
    _, evs = _loop_events()
    v = jsonschema.Draft202012Validator(gold)
    for e in evs:
        if e.kind == "agent_prompt":
            assert not list(v.iter_errors(e.model_dump(mode="json", by_alias=True)))


def test_prompt_event_fields_resends_tools_only_when_they_change():
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    t1 = [{"name": "perceive", "description": "d", "parameters": {}}]
    t2 = t1 + [{"name": "place", "description": "d", "parameters": {}}]
    assert prompt_event_fields(msgs, 0, t1, None, 100)["tools"] is not None
    assert prompt_event_fields(msgs, 2, t1, ["perceive"], 100)["tools"] is None
    assert [t["name"] for t in prompt_event_fields(msgs, 2, t2, ["perceive"], 100)["tools"]] == ["perceive", "place"]


# ------------------------------------------------------------------------------------------------- skill labels
def test_every_sort_tool_has_a_label_in_the_project_wording():
    from agentic_humanoids.agent.loop import BUILTIN_TOOLS
    from agentic_humanoids.orchestrator.pick.sort import AGENT_SORT_SKILLS

    sk = load_ui_config().skills
    for tool in [*AGENT_SORT_SKILLS, *BUILTIN_TOOLS]:
        assert sk.label_of(tool), tool
    assert sk.label_of("perceive") == "perception skill"
    assert sk.label_of("pick_side_table") == "DC-SONIC motion + IK motion"
    assert sk.label_of("place") == "IK motion" and sk.label_of("shift_stance") == "DC-SONIC motion"
    assert sk.kinds["dc_sonic"].how == "DreamControl generates, SONIC tracks" and sk.kinds["ik"].how == "IK computes, SONIC tracks"


def test_a_label_with_an_undefined_kind_is_rejected():
    with pytest.raises(ValueError, match="nope"):
        SkillsConfig(kinds={"ik": SkillKind(label="IK motion")}, tools={"place": ToolLabel(kinds=["nope"])})


# --------------------------------------------------------------------------------------------- harness endpoints
class FakeLauncher:
    """In-process stand-in for JobLauncher: makes the run folder; the test writes the episode's events itself."""

    def __init__(self, root: Path, fail: LaunchError | None = None) -> None:
        self.root, self.fail, self.started, self.stopped, self.dead = root, fail, [], [], False

    def start(self, req: RunRequest) -> Job:
        if self.fail is not None:
            raise self.fail
        name = f"run{len(self.started)}_L{req.layout}"
        d = self.root / name
        d.mkdir(parents=True)
        job = Job(name=name, run_dir=d, gpu=9, pid=None, log=d / "job.log", instruction=req.instruction, layout=req.layout,
                  t_start=time.time())  # fmt: skip
        self.started.append(job)
        return job

    def poll(self, job: Job) -> Job:
        if self.dead and job.state == "running":
            job.state, job.exit_code = "exited", 1
        return job

    def stop(self, job: Job) -> Job:
        self.stopped.append(job.name)
        job.state = "stopped"
        return job


def _harness_client(tmp_path: Path, **kw):
    cfg = load_ui_config(["live.poll_s=0.01", "harness.job_poll_s=0.01"])
    fl = FakeLauncher(tmp_path, **kw)
    return TestClient(create_app(cfg=cfg, harness=Harness(cfg, fl))), fl


def _episode(run_dir: Path, text: str) -> list[str]:
    """What run_episode.py writes for a mock run, as event lines (the real loop + emitter, no physics)."""
    em = EventEmitter(MemorySink(), run_dir.name)
    AgentLoop(SortPolicyProvider(), events=em).run(text, FakeSortExecutor())
    return [json.dumps(e.model_dump(mode="json", by_alias=True)) for e in em.sink.events]


def test_idle_page_then_start_runs_the_typed_instruction_live(tmp_path):
    c, fl = _harness_client(tmp_path)
    s = c.get("/api/run").json()
    assert s["mode"] == "idle" and s["run_id"] is None and s["harness"]["busy"] is False
    assert s["harness"]["layouts"] == [0, 1, 2, 3, 4, 5] and s["harness"]["gpus"] == [8, 9]
    assert c.get("/").status_code == 200 and "composer" in c.get("/").text
    r = c.post("/api/start", json={"instruction": f"  {TASK}  ", "layout": 2})
    assert r.status_code == 200 and r.json()["job"]["instruction"] == TASK and r.json()["job"]["layout"] == 2
    job = fl.started[0]
    assert job.instruction == TASK                                                       # stripped, otherwise unchanged
    lines = _episode(job.run_dir, job.instruction)

    def write():
        with (job.run_dir / "events.jsonl").open("a") as fh:
            for ln in lines:
                fh.write(ln + "\n")
                fh.flush()
                time.sleep(0.002)

    with c.websocket_connect("/ws") as ws:
        threading.Thread(target=write, daemon=True).start()
        hello = ws.receive_json()
        evs, end = [], None
        while end is None:
            m = ws.receive_json()
            if m["type"] == "event":
                evs.append(m["event"])
            elif m["type"] == "end":
                end = m
    assert hello["mode"] == "live" and end["finished"] is True
    assert [json.dumps(e) for e in evs] == lines
    um = next(e for e in evs if e["kind"] == "user_message")
    p1 = next(e for e in evs if e["kind"] == "agent_prompt")
    assert um["text"] == TASK and f"<instruction>\n{TASK}\n</instruction>" in p1["messages"][1]["content"]
    s = c.get("/api/run").json()
    assert s["mode"] == "live" and s["run_dir"] == job.name and s["finished"] and s["config"]["skills"]["tools"]["place"]


def test_start_refuses_bad_input_and_a_second_run(tmp_path):
    c, fl = _harness_client(tmp_path)
    assert c.post("/api/start", json={"instruction": "   "}).status_code == 400
    assert c.post("/api/start", json={"instruction": 5}).status_code == 400
    assert c.post("/api/start", json={"instruction": "x" * 501}).status_code == 400
    assert c.post("/api/start", json={"instruction": TASK, "layout": 9}).status_code == 400
    assert c.post("/api/start", json={"instruction": TASK, "layout": True}).status_code == 400
    assert c.post("/api/start", json={"instruction": "sort\x00 the cubes"}).status_code == 400   # control character
    assert c.post("/api/stop", headers=UI_HDR).status_code == 409                                         # nothing runs
    assert c.post("/api/start", json={"instruction": TASK}).json()["job"]["layout"] == 0   # default layout
    r = c.post("/api/start", json={"instruction": TASK})
    assert r.status_code == 409 and r.json()["job"]["state"] == "running" and len(fl.started) == 1


def test_no_gpu_accepted_is_a_503_with_what_was_tried(tmp_path):
    tried = [{"gpu": 8, "exit_code": 3, "message": "busy"}, {"gpu": 9, "exit_code": 3, "message": "busy"}]
    c, _ = _harness_client(tmp_path, fail=LaunchError("no run started", tried))
    r = c.post("/api/start", json={"instruction": TASK})
    assert r.status_code == 503 and r.json()["tried"] == tried
    assert c.get("/api/run").json()["mode"] == "idle"


def test_stop_needs_the_page_header(tmp_path):
    """A cross-site form POST cannot add X-AH-UI (it would need a CORS preflight the server never approves)."""
    c, fl = _harness_client(tmp_path)
    c.post("/api/start", json={"instruction": TASK})
    assert c.post("/api/stop").status_code == 403 and fl.stopped == []
    assert c.post("/api/stop", headers=UI_HDR).status_code == 200


def test_stop_kills_the_job_and_closes_the_run(tmp_path):
    c, fl = _harness_client(tmp_path)
    c.post("/api/start", json={"instruction": TASK})
    job = fl.started[0]
    lines = _episode(job.run_dir, TASK)[:9]                       # the episode got this far, then a half-written line
    (job.run_dir / "events.jsonl").write_text("\n".join(lines) + '\n{"kind": "tool_call_')
    r = c.post("/api/stop", headers=UI_HDR)
    assert r.status_code == 200 and r.json()["job"]["state"] == "stopped" and fl.stopped == [job.name]
    rows = read_jsonl(job.run_dir / "events.jsonl")
    assert [e["kind"] for e in rows[-2:]] == ["session_state", "task_complete"]
    assert rows[-2]["state"] == "stopped" and rows[-1]["status"] == "stopped" and rows[-1]["success"] is None
    assert [e["seq"] for e in rows] == list(range(len(rows)))                            # seq continues, no gap
    with c.websocket_connect("/ws") as ws:
        ws.receive_json()
        msgs = [ws.receive_json() for _ in range(len(rows) + 1)]
    assert msgs[-1]["type"] == "end" and msgs[-1]["finished"] is True
    assert c.post("/api/stop", headers=UI_HDR).status_code == 409
    assert c.get("/api/run").json()["harness"]["busy"] is False
    assert c.post("/api/start", json={"instruction": TASK}).status_code == 200          # a new run may start


def test_a_job_that_dies_gets_closing_events(tmp_path):
    c, fl = _harness_client(tmp_path)
    c.post("/api/start", json={"instruction": TASK})
    job = fl.started[0]
    (job.run_dir / "events.jsonl").write_text("\n".join(_episode(job.run_dir, TASK)[:5]) + "\n")
    fl.dead = True
    time.sleep(0.02)
    s = c.get("/api/run").json()
    assert s["harness"]["job"]["state"] == "exited" and s["finished"] is True
    rows = read_jsonl(job.run_dir / "events.jsonl")
    assert [e["kind"] for e in rows[-3:]] == ["error", "session_state", "task_complete"]
    assert rows[-1]["status"] == "job_exited" and "exit code 1" in rows[-3]["message"]


def test_closing_events_are_not_added_twice_or_after_task_complete(tmp_path):
    d = tmp_path / "r"
    d.mkdir()
    (d / "events.jsonl").write_text("\n".join(_episode(d, TASK)) + "\n")
    assert append_closing_events(d, "stopped", "x") == []
    empty = tmp_path / "e"                                         # the job died before its first event
    evs = append_closing_events(empty, "job_exited", "died", {"code": "INTERNAL", "message": "exit 1"})
    assert [(e["seq"], e["run_id"]) for e in evs] == [(0, "e"), (1, "e"), (2, "e")]


def test_live_routes_follow_the_current_run(tmp_path):
    c, fl = _harness_client(tmp_path)
    assert c.get("/live/frame/world").status_code == 404                                  # no run yet
    assert c.get("/api/events").json() == [] and c.get("/api/state").json() == {"rows": []}
    c.post("/api/start", json={"instruction": TASK})
    assert c.get("/live/frame/world").status_code == 204                                  # run, no frame yet
    assert c.get("/video/composite.mp4").status_code == 404


# ------------------------------------------------------------------------------------------------- JobLauncher
def _stub_runner(busy: set[int], fail_code: int | None = None, calls: list | None = None):
    def run(argv, **kw):
        if calls is not None:
            calls.append((argv, kw))
        gpu = int(argv[1])
        if fail_code is not None:
            return NS(returncode=fail_code, stdout="", stderr="cannot prepare the job environment")
        if gpu in busy:
            return NS(returncode=3, stdout="", stderr=f"REFUSING: GPU {gpu} has running compute processes")
        Path(argv[2]).parent.mkdir(parents=True, exist_ok=True)
        Path(argv[2] + ".pid").write_text("777")
        return NS(returncode=0, stdout="", stderr="started")

    return run


def test_launcher_tries_the_configured_gpus_in_order(tmp_path):
    calls: list = []
    L = JobLauncher(load_ui_config().harness, root=tmp_path, runner=_stub_runner({8}, calls=calls), clock=time.time)
    job = L.start(RunRequest(instruction=TASK, layout=0))
    assert [int(a[1]) for a, _ in calls] == [8, 9] and job.gpu == 9 and job.pid == 777
    assert job.refused == [{"gpu": 8, "exit_code": 3, "message": "REFUSING: GPU 8 has running compute processes"}]
    argv, kw = calls[-1]
    assert argv[0] == str(tmp_path / "scripts/remote/clifford/run_job.sh") and argv[2] == str(job.log)
    assert job.run_dir.parent == tmp_path / "runs/ui/harness" and job.log.name == "job.log"
    assert kw["env"]["AH_ISOLATE"] == "bwrap" and kw["env"]["AH_ROOT"] == str(tmp_path) and kw["cwd"] == str(tmp_path)
    assert f"--instruction={TASK}" in argv and "--isaac" in argv and argv[argv.index("--agent") + 1] == "claude_cli"
    assert argv[argv.index("--run-name") + 1] == job.name


def test_launcher_gives_up_when_all_gpus_are_busy_or_the_runner_fails(tmp_path):
    L = JobLauncher(load_ui_config().harness, root=tmp_path, runner=_stub_runner({8, 9}))
    with pytest.raises(LaunchError) as e:
        L.start(RunRequest(instruction=TASK))
    assert [t["gpu"] for t in e.value.tried] == [8, 9]
    calls: list = []
    L = JobLauncher(load_ui_config().harness, root=tmp_path, runner=_stub_runner(set(), fail_code=2, calls=calls))
    with pytest.raises(LaunchError) as e:
        L.start(RunRequest(instruction=TASK))
    assert len(calls) == 1 and e.value.tried[0]["exit_code"] == 2                       # not "busy": no second GPU


def test_episode_command_is_accepted_by_run_episode():
    out = subprocess.run([sys.executable, str(ROOT / "scripts/ui/run_episode.py"), "--help"], capture_output=True,
                         text=True, check=True, env={**os.environ, "PYTHONPATH": str(ROOT / "src")}).stdout  # fmt: skip
    argv = episode_argv(load_ui_config().harness, ROOT, RunRequest(instruction=TASK), "n")
    flags = [a.split("=", 1)[0] for a in argv[5:] if a.startswith("--")]  # --instruction=<text> is one element
    assert flags and all(f in out for f in flags), [f for f in flags if f not in out]


def test_stop_kills_only_the_jobs_process_group(tmp_path):
    job_proc = subprocess.Popen(["bash", "-c", "sleep 60 & sleep 60; wait"], start_new_session=True)
    other = subprocess.Popen(["sleep", "60"], start_new_session=True)
    try:
        time.sleep(0.2)
        job = Job(name="r", run_dir=tmp_path, gpu=9, pid=job_proc.pid, log=tmp_path / "job.log", instruction=TASK,
                  layout=0, t_start=0.0)  # fmt: skip
        L = JobLauncher(load_ui_config(["harness.stop_grace_s=1.0"]).harness, root=tmp_path)
        assert L.poll(job).state == "running"
        L.stop(job)
        job_proc.wait(5)
        assert job.state == "stopped" and job_proc.returncode is not None
        assert other.poll() is None                                                       # not ours to kill
    finally:
        other.kill()
        other.wait()
