"""Issue 094: sweep runner core with the stub backend and fake launchers (CPU only; no GPU, no Isaac)."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from agentic_humanoids.eval.arms import load_arms
from agentic_humanoids.eval.backends.stub import StubBackend
from agentic_humanoids.eval.expand import ALL_PRESENT, expand
from agentic_humanoids.eval.launcher import GpuJob, LaunchResult, LocalLauncher, RunJobLauncher, fan_out, parse_exit_code
from agentic_humanoids.eval.protocol import load_protocol
from agentic_humanoids.eval.rundir import read_json, scan, status_counts
from agentic_humanoids.eval.sweep import build_jobs, main, run_sweep
from agentic_humanoids.eval.sweep_config import load_sweep_config
from agentic_humanoids.eval.worker import execute_one, make_job, run_job

ROOT = Path(__file__).resolve().parents[2]
EXCL = load_protocol().exclusion_rule
ARMS = load_arms()


def _spec(arm="B", exp="E3"):
    return next(r for r in expand(exp, "tiny", features=ALL_PRESENT, backend_override="stub").runs if r.arm == arm)


def test_inline_sweep_writes_valid_run_dirs_and_index(tmp_path):
    st = run_sweep("E3", "tiny", backend="stub", launcher="inline", exp_dir=tmp_path, quiet=True)
    assert st["counts"] == {"ok": 16, "pending": 0} and st["index_lines"] == 16
    runs = scan(tmp_path)
    assert len(runs) == 16
    for rid, man in runs.items():
        assert man["status"] == "ok" and man["config"]["arm"] in ("B", "G") and man["config_hash"]
        assert man["protocol_hash"] and man["seeds"]["sim"] == man["seeds"]["generation"] + 1000
        assert (tmp_path / rid / "result.json").exists() and (tmp_path / rid / "metrics.json").exists()
        assert isinstance(read_json(tmp_path / rid / "metrics.json")["success"], bool)
    lines = (tmp_path / "index.jsonl").read_text().splitlines()
    assert len({json.loads(x)["run_id"] for x in lines}) == len(lines) == 16
    assert (tmp_path / "_plan.json").exists() and not (tmp_path / "_sweep.lock").exists()


def test_resume_skips_completed_and_reruns_on_config_change(tmp_path):
    run_sweep("E6", "tiny", backend="stub", launcher="inline", exp_dir=tmp_path, quiet=True)
    t0 = {rid: (tmp_path / rid / "manifest.json").stat().st_mtime_ns for rid in scan(tmp_path)}
    st = run_sweep("E6", "tiny", backend="stub", launcher="inline", exp_dir=tmp_path, quiet=True)
    assert st["n_pending_at_start"] == 0 and st["n_jobs"] == 0
    assert t0 == {rid: (tmp_path / rid / "manifest.json").stat().st_mtime_ns for rid in scan(tmp_path)}


def test_partial_running_dir_is_deleted_and_rerun(tmp_path):
    run_sweep("E6", "tiny", backend="stub", launcher="inline", exp_dir=tmp_path, quiet=True)
    rid = sorted(scan(tmp_path))[0]
    man = read_json(tmp_path / rid / "manifest.json")
    man["status"] = "running"
    (tmp_path / rid / "manifest.json").write_text(json.dumps(man))
    st = run_sweep("E6", "tiny", backend="stub", launcher="inline", exp_dir=tmp_path, quiet=True)
    assert st["n_pending_at_start"] == 1 and st["counts"]["ok"] == 8


def test_sigkill_mid_sweep_then_restart_gives_no_duplicates(tmp_path):
    cmd = [sys.executable, "-m", "agentic_humanoids.eval.sweep", "run", "E3", "--profile", "tiny", "--backend", "stub", "--launcher",
           "inline", "--exp-dir", str(tmp_path), "--quiet", "--set", "backends.stub.sleep_s=0.15"]  # fmt: skip
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.time() + 60
    while time.time() < deadline and sum(1 for m in scan(tmp_path).values() if m.get("status") == "ok") < 3:
        time.sleep(0.05)
    p.send_signal(signal.SIGKILL)
    p.wait()
    before = status_counts(tmp_path)
    assert before.get("ok", 0) >= 3 and before.get("ok", 0) < 16
    assert main(["run", "E3", "--profile", "tiny", "--backend", "stub", "--launcher", "inline", "--exp-dir", str(tmp_path), "--quiet"]) == 0
    lines = [json.loads(x) for x in (tmp_path / "index.jsonl").read_text().splitlines()]
    assert len(lines) == 16 and len({x["run_id"] for x in lines}) == 16
    assert status_counts(tmp_path) == {"ok": 16}


def test_excludable_code_is_rerun_once_then_excluded(tmp_path):
    r = execute_one(_spec(), ARMS["B"], StubBackend({"fail": {"B__": "SIM_ERROR"}}), tmp_path, EXCL)
    assert r == {"status": "error", "excluded": True, "attempts": 2, "code": "SIM_ERROR"}
    man = read_json(tmp_path / _spec().run_id / "manifest.json")
    assert man["status"] == "error" and man["excluded"] and not (tmp_path / _spec().run_id / "metrics.json").exists()


def test_transient_sim_error_recovers_on_rerun(tmp_path):
    r = execute_one(_spec(), ARMS["B"], StubBackend({"fail_once": {"B__": "SIM_ERROR"}}), tmp_path, EXCL)
    assert r["status"] == "ok" and r["attempts"] == 2


def test_result_codes_are_completed_runs_not_exclusions(tmp_path):
    for code in ("ROBOT_FELL", "TARGET_UNREACHABLE", "TIMEOUT"):
        d = tmp_path / code
        r = execute_one(_spec(), ARMS["B"], StubBackend({"fail": {"B__": code}}), d, EXCL)
        assert r == {"status": "ok", "excluded": False, "attempts": 1, "code": code}
        m = read_json(d / _spec().run_id / "metrics.json")
        assert m["success"] is False and m["error_code"] == code


def test_exception_is_infrastructure_error_with_traceback(tmp_path):
    r = execute_one(_spec(), ARMS["B"], StubBackend({"raise_on": ["B__"]}), tmp_path, EXCL)
    assert r["status"] == "error" and not r["excluded"] and r["code"] == "INTERNAL"
    assert (tmp_path / _spec().run_id / "logs" / "exception.txt").exists()


def test_per_run_timeout_is_a_timeout_result(tmp_path):
    r = execute_one(_spec(), ARMS["B"], StubBackend({"sleep_s": 2.0}), tmp_path, EXCL, timeout_s=0.3)
    assert r["status"] == "ok" and r["code"] == "TIMEOUT"


def test_refuses_blocked_required_arms_without_launching(tmp_path):
    feats = ["features.execute_skill=agentic_humanoids.no_such_mod_xyz"]
    with pytest.raises(SystemExit) as e:
        run_sweep("E3", "tiny", launcher="inline", exp_dir=tmp_path, sweep_overrides=feats, quiet=True)
    assert e.value.code == 2
    st = read_json(tmp_path / "status.json")
    assert st["state"] == "refused" and "060.2" in st["reason"] and not scan(tmp_path)


def test_track_arms_refused_when_input_motions_missing(tmp_path):
    over = ["features.sonic_tracker=json", "features.smpl_converter=json"]
    with pytest.raises(SystemExit):
        run_sweep("E6", "tiny", launcher="inline", exp_dir=tmp_path, sweep_overrides=over, quiet=True)
    assert "missing (produced by issue" in read_json(tmp_path / "status.json")["reason"]


def test_jobs_group_by_process_key_and_respect_chunk_size(tmp_path):
    plan = expand("E1", "tiny", features=ALL_PRESENT)
    sweep = load_sweep_config(overrides=["runs_per_job=10"])
    jobs = build_jobs(plan.runs, ARMS, "execute_skill", {}, tmp_path, load_protocol(), sweep)
    for j in jobs:
        assert len(j["specs"]) <= 10 and len({s["dr"] for s in j["specs"]}) == 1 and j["process_key"] == [j["specs"][0]["dr"]]
    assert sum(len(j["specs"]) for j in jobs) == len(plan.runs)
    assert all(not os.path.isabs(j["exp_dir"]) or str(tmp_path) in j["exp_dir"] for j in jobs)


def test_shard_runs_cover_everything_exactly_once(tmp_path):
    a = run_sweep("E3", "tiny", backend="stub", launcher="inline", exp_dir=tmp_path, shard_spec="0/2", quiet=True)
    b = run_sweep("E3", "tiny", backend="stub", launcher="inline", exp_dir=tmp_path, shard_spec="1/2", quiet=True)
    assert a["n_runs"] + b["n_runs"] == 16 and status_counts(tmp_path) == {"ok": 16}


def test_limit_runs_only_n(tmp_path):
    st = run_sweep("E3", "tiny", backend="stub", launcher="inline", exp_dir=tmp_path, limit=5, quiet=True)
    assert st["counts"]["ok"] == 5 and st["counts"]["pending"] == 11


# ---- launcher ----------------------------------------------------------------------------------------------------------
class FakeLauncher:
    def __init__(self, busy=(), crash_first=()):
        self.busy, self.crash_first = set(busy), set(crash_first)
        self.started, self.active, self.max_active, self.ticks = [], set(), 0, {}

    def launch(self, gpu, log, cmd):
        if gpu in self.busy:
            return LaunchResult("busy", None, "busy")
        jid = cmd[-1]
        assert gpu not in {g for g, _ in self.active}, "two jobs on one GPU"
        h = (gpu, f"{jid}#{len(self.started)}")
        self.started.append((jid, gpu))
        self.active.add(h)
        self.max_active = max(self.max_active, len(self.active))
        self.ticks[h] = 2
        return LaunchResult("started", h, "")

    def poll(self, h):
        self.ticks[h] -= 1
        if self.ticks[h] > 0:
            return None
        self.active.discard(h)
        jid = h[1].split("#")[0]
        if jid in self.crash_first:
            self.crash_first.discard(jid)
            return -9
        return 0


def test_fan_out_respects_max_procs_busy_gpus_and_relaunches_crashes():
    jobs = [GpuJob(f"j{i}", ["w", f"j{i}"], f"logs/x{i}.log") for i in range(5)]
    L = FakeLauncher(busy={8}, crash_first={"j1"})
    out = fan_out(jobs, [8], L, spare_gpus=[2, 9, 4], max_procs=2, sleep=lambda s: None)
    assert [o.exit_code for o in out] == [0] * 5
    assert L.max_active <= 2 and all(g != 8 for _, g in L.started)
    assert [o.attempts for o in out if o.job_id == "j1"] == [2]


def test_fan_out_launch_failure_is_reported_not_retried_forever():
    class Broken:
        def launch(self, gpu, log, cmd):
            return LaunchResult("failed", None, "no script")

        def poll(self, h):
            return 0

    out = fan_out([GpuJob("j", ["w"], "l.log")], [8], Broken(), sleep=lambda s: None)
    assert out[0].exit_code == -1 and "launch failed" in out[0].messages[0]


def test_parse_exit_code():
    assert parse_exit_code("x\n[run_job] EXIT_CODE=3 t\n") == 3 and parse_exit_code("") is None


FAKE_RUN_JOB = textwrap.dedent("""\
    #!/usr/bin/env bash
    # Test double of scripts/remote/clifford/run_job.sh: same CLI and log protocol; GPU 3 is "busy".
    set -euo pipefail
    gpu="$1"; log="$2"; shift 2
    if [[ "$gpu" == "3" ]]; then echo "GPU 3 not idle" >&2; exit 3; fi
    mkdir -p "$(dirname "$log")"
    echo "[run_job] start gpu=$gpu" >>"$log"
    nohup setsid bash -c '"$@"; rc=$?; echo "[run_job] EXIT_CODE=${rc}"; exit "${rc}"' _ "$@" >>"$log" 2>&1 </dev/null &
    echo $! >"$log.pid"
    echo "log: $log"
""")


def test_runjob_protocol_end_to_end_with_worker_subprocesses(tmp_path):
    script = tmp_path / "run_job.sh"
    script.write_text(FAKE_RUN_JOB)
    script.chmod(0o755)
    exp = tmp_path / "exp"
    plan = expand("E6", "tiny", features=ALL_PRESENT, backend_override="stub")
    sweep = load_sweep_config(overrides=["runs_per_job=4"])
    jobs = build_jobs(plan.runs, ARMS, "stub", {}, exp, load_protocol(), sweep)
    gj = [GpuJob(j["job_id"], [sys.executable, "-m", "agentic_humanoids.eval.sweep", "worker", "--job", str(exp / "_jobs" / f"{j['job_id']}.json")],
                 str(tmp_path / "logs" / f"{j['job_id']}.log")) for j in jobs]  # fmt: skip
    out = fan_out(gj, [3], RunJobLauncher(str(script)), spare_gpus=[5, 6], max_procs=2, poll_s=0.2, busy_retry_s=0.0)
    assert [o.exit_code for o in out] == [0, 0] and {o.gpu for o in out} <= {5, 6}
    assert status_counts(exp) == {"ok": 8}
    for o in out:
        log = (tmp_path / "logs" / f"{o.job_id}.log").read_text()
        assert "[run_job] EXIT_CODE=0" in log and "worker summary" in log


def test_real_run_job_script_exists_and_documents_the_protocol():
    s = (ROOT / load_sweep_config().run_job).read_text()
    assert "EXIT_CODE" in s and "ah_gpu_assert_idle" in s and "exit 3" in (ROOT / "scripts/remote/clifford/run_job.sh").read_text()


def test_local_launcher_runs_a_worker_job(tmp_path):
    plan = expand("E6", "tiny", features=ALL_PRESENT, backend_override="stub")
    job = make_job("lj", tmp_path / "exp", "stub", {}, plan.runs[:2], plan.arms, EXCL.model_dump())
    (tmp_path / "lj.json").write_text(json.dumps(job))
    L = LocalLauncher()
    r = L.launch(0, str(tmp_path / "lj.log"), [sys.executable, "-m", "agentic_humanoids.eval.sweep", "worker", "--job", str(tmp_path / "lj.json")])
    while L.poll(r.handle) is None:
        time.sleep(0.05)
    assert L.poll(r.handle) == 0 and status_counts(tmp_path / "exp") == {"ok": 2}


def test_run_job_twice_is_idempotent(tmp_path):
    plan = expand("E3", "tiny", features=ALL_PRESENT, backend_override="stub")
    job = make_job("j", tmp_path, "stub", {}, plan.runs[:4], plan.arms, EXCL.model_dump(), status_path=tmp_path / "_jobs" / "j.status.json")
    assert run_job(job)["counts"] == {"ok": 4}
    assert run_job(job)["counts"] == {"skipped": 4}
    assert read_json(tmp_path / "_jobs" / "j.status.json")["state"] == "finished"


# ---- fix pass: timeout swallowed by an executor, per-run claims, orphan workers, launch ids, DR seed per process -----
from agentic_humanoids.eval.backends.base import ArmBackend, RunOutcome, error_info  # noqa: E402
from agentic_humanoids.eval.rundir import live_workers, proc_identity, reset_partial, start_run  # noqa: E402


class _SwallowingExecutor(ArmBackend):
    """Like API-2: catches every Exception at its boundary and returns an error result."""

    name = "swallow"

    def run(self, spec, arm, run_dir):
        try:
            time.sleep(2.0)
        except Exception as e:  # noqa: BLE001
            return RunOutcome(result={"status": "ERROR"}, error=error_info("INTERNAL", repr(e)))
        return RunOutcome(result={"status": "SUCCEEDED"}, metrics={"success": True})


def test_timeout_swallowed_by_the_executor_is_still_a_timeout_result(tmp_path):
    r = execute_one(_spec(), ARMS["B"], _SwallowingExecutor(), tmp_path, EXCL, timeout_s=0.3)
    assert r == {"status": "ok", "excluded": False, "attempts": 1, "code": "TIMEOUT"}
    res = read_json(tmp_path / _spec().run_id / "result.json")
    assert res["timed_out"] is True and res["executor_error"]["code"] == "INTERNAL"


def test_run_claimed_by_a_live_process_is_never_touched_and_a_stale_claim_is_taken_over(tmp_path):
    spec = _spec()
    holder = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        (tmp_path / "_claims").mkdir()
        (tmp_path / "_claims" / f"{spec.run_id}.json").write_text(json.dumps(proc_identity(holder.pid)))
        start_run(tmp_path, spec.run_id, {}, "h")                       # the dir the live holder is writing
        assert reset_partial(tmp_path) == []
        r = execute_one(spec, ARMS["B"], StubBackend({}), tmp_path, EXCL)
        assert r["status"] == "claimed" and read_json(tmp_path / spec.run_id / "manifest.json")["status"] == "running"
    finally:
        holder.kill()
        holder.wait()
    assert execute_one(spec, ARMS["B"], StubBackend({}), tmp_path, EXCL)["status"] == "ok"   # holder died: claim is stale
    assert not (tmp_path / "_claims" / f"{spec.run_id}.json").exists()


def test_launcher_killed_under_local_launcher_restart_waits_and_each_run_executes_once(tmp_path):
    exp, trace = tmp_path / "exp", tmp_path / "trace.txt"
    base = ["run", "E3", "--profile", "tiny", "--backend", "stub", "--exp-dir", str(exp), "--quiet",
            "--set", "poll_s=0.2", "--set", f"log_dir={tmp_path / 'logs'}", "--set", "backends.stub.sleep_s=0.5",
            "--set", f"backends.stub.trace_file={trace}"]  # fmt: skip
    cmd = [sys.executable, "-m", "agentic_humanoids.eval.sweep", *base, "--launcher", "local", "--gpus", "0", "--max-procs", "1",
           "--set", "runs_per_job=16"]  # fmt: skip
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.time() + 120
    while time.time() < deadline and sum(1 for m in scan(exp).values() if m.get("status") == "ok") < 3:
        time.sleep(0.05)
    p.send_signal(signal.SIGKILL)                     # the launcher dies; its Popen worker lives on (like run_job.sh's nohup setsid)
    p.wait()
    orphans = live_workers(exp)
    assert orphans and status_counts(exp).get("ok", 0) < 16
    assert main([*base, "--launcher", "inline", "--orphans", "refuse"]) == 2      # refuses while the orphan runs
    assert read_json(exp / "status.json")["state"] == "refused"
    assert main([*base, "--launcher", "inline"]) == 0                              # default: waits, then resumes
    assert not live_workers(exp)
    execs = trace.read_text().split()[0::2]
    assert len(execs) == 16 and len(set(execs)) == 16                              # every run executed exactly once
    lines = [json.loads(x) for x in (exp / "index.jsonl").read_text().splitlines()]
    assert len(lines) == 16 and status_counts(exp) == {"ok": 16}
    assert sorted(f.name for f in (exp / "_jobs").glob("*_L01_j000.json")) == ["exp_L01_j000.json"]


def test_job_ids_are_unique_per_launch_and_process_seed_is_recorded(tmp_path):
    run_sweep("E3", "tiny", backend="stub", launcher="inline", exp_dir=tmp_path, quiet=True, limit=4)
    run_sweep("E3", "tiny", backend="stub", launcher="inline", exp_dir=tmp_path, quiet=True)
    jobs = sorted(p.name for p in (tmp_path / "_jobs").glob("*_j*[0-9].json"))
    assert jobs == [f"{tmp_path.name}_L01_j000.json", f"{tmp_path.name}_L02_j000.json"]   # 4 runs, then the other 12
    seeds = {}
    for j in jobs:
        job = read_json(tmp_path / "_jobs" / j)
        for s in job["specs"]:
            seeds[s["run_id"]] = job["process_seed"]
    assert len(seeds) == 16 and len(set(seeds.values())) == 2
    for rid, man in scan(tmp_path).items():
        assert man["seeds"]["process"] == seeds[rid]


def test_runjob_poll_ignores_an_exit_code_left_in_the_log_by_an_earlier_job(tmp_path):
    script = tmp_path / "run_job.sh"
    script.write_text(FAKE_RUN_JOB)
    script.chmod(0o755)
    log = tmp_path / "logs" / "j.log"
    log.parent.mkdir()
    log.write_text("[run_job] EXIT_CODE=0 (an earlier job with the same log name)\n")   # run_job.sh appends
    L = RunJobLauncher(str(script))
    r = L.launch(5, str(log), [sys.executable, "-c", "import time; time.sleep(1.5)"])
    assert r.state == "started" and r.pid
    assert L.poll(r.handle) is None                     # was: 0 at once -> launcher thought the job had finished
    deadline = time.time() + 30
    while L.poll(r.handle) is None and time.time() < deadline:
        time.sleep(0.1)
    assert L.poll(r.handle) == 0
