"""Tests for the opt-in GPU sharing of ``scripts/remote/clifford/run_job.sh`` (``AH_GPU_SHARE``).

No GPU is touched: a stub ``nvidia-smi`` (first on ``PATH``) serves GPUs and compute processes from two CSV files,
and ``AH_TEST_PROC_ROOT`` points ``lib.sh`` at a fake ``/proc`` tree whose entries carry ``stat``, ``cwd`` and
``environ``. The jobs that ``run_job.sh`` really starts are ``true`` / ``sleep`` in a scratch repo root.

What is pinned here:
  * unset ``AH_GPU_SHARE`` = the old idle-only behaviour (our own process on the GPU -> exit 3);
  * share mode accepts a GPU only if EVERY compute process is ours (cwd under the repo root, or under the target of
    one of the root's top-level links, AND ``AH_ROOT`` in its environment), so a same-uid ``other_job`` job (other
    cwd, no ``AH_ROOT``) still refuses the GPU;
  * a code snapshot (data dirs linked back to the repo): its own jobs booting under the linked ``runs/`` or
    ``submodules/`` are ours with ``AH_ROOT=<snapshot>``; a repo job in the same place is foreign to it and vice versa;
  * the job cap, the free-memory floor, unexplained memory, jobs still starting (registry), the per-GPU lock.

Run (CPU only, about 10 s):
    .envs/sonic/bin/python -m pytest -q tests/unit/test_run_job_share.py
Expected output (last line):
    NN passed in X.XXs
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts" / "remote" / "clifford"
RUN_JOB = SCRIPTS / "run_job.sh"
LIB = SCRIPTS / "lib.sh"

pytestmark = pytest.mark.skipif(
    not RUN_JOB.exists() or sys.platform != "linux", reason="needs the GPU-host bash bundle (scripts/remote/clifford) on Linux"
)

STUB_NVIDIA_SMI = r'''#!{python}
"""Stub nvidia-smi: serves $FAKE_NVSMI_DIR/gpus.csv (index,uuid,memory.used,memory.free,utilization.gpu,pci.bus_id)
and apps.csv (gpu_uuid,pid,used_memory,process_name). A file 'fail_apps' makes the process query fail.

Example: nvidia-smi -i 4 --query-gpu=memory.free --format=csv,noheader,nounits  ->  20725
"""
import os, sys
d = os.environ["FAKE_NVSMI_DIR"]
idx = qgpu = qapps = None
fmt = ""
args = sys.argv[1:]
i = 0
while i < len(args):
    a = args[i]
    if a == "-i":
        idx = args[i + 1]; i += 2; continue
    if a.startswith("--query-gpu="): qgpu = a.split("=", 1)[1]
    elif a.startswith("--query-compute-apps="): qapps = a.split("=", 1)[1]
    elif a.startswith("--format="): fmt = a.split("=", 1)[1]
    i += 1
units = "nounits" not in fmt
UNIT = {{"memory.used": " MiB", "memory.free": " MiB", "utilization.gpu": " %", "used_memory": " MiB"}}
def rows(name, cols):
    p = os.path.join(d, name)
    if not os.path.exists(p):
        return []
    return [dict(zip(cols, ln.rstrip("\n").split(",", len(cols) - 1))) for ln in open(p) if ln.strip()]
def val(k, v):
    return v + UNIT[k] if units and k in UNIT and v.isdigit() else v
if qapps is not None:
    if os.path.exists(os.path.join(d, "fail_apps")):
        sys.exit(9)
    for r in rows("apps.csv", ["gpu_uuid", "pid", "used_memory", "process_name"]):
        print(", ".join(val(k, r[k]) for k in qapps.split(",")))
elif qgpu is not None:
    for r in rows("gpus.csv", ["index", "uuid", "memory.used", "memory.free", "utilization.gpu", "pci.bus_id"]):
        if idx is None or r["index"] == idx:
            print(", ".join(val(k, r[k]) for k in qgpu.split(",")))
'''


class FakeHost:
    """A scratch repo root, a fake /proc and a stub nvidia-smi; runs lib.sh functions and run_job.sh against them.

    Example:
        >>> h = FakeHost(tmp_path)                       # doctest: +SKIP
        >>> h.add_gpu(4, used=3410, free=20725)          # doctest: +SKIP
        >>> h.add_proc(101, cwd=h.root, env={"AH_ROOT": str(h.root)}, sid=100); h.add_app(4, 101, 3398)  # doctest: +SKIP
        >>> h.check(4, 2)[0]                             # doctest: +SKIP
        0
    """

    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
        self.root = tmp / "repo"
        self.proc = tmp / "proc"
        self.nv = tmp / "nv"
        self.bin = tmp / "bin"
        for p in (self.root, self.proc, self.nv, self.bin, tmp / "other_job", tmp / "repo2", self.root / "scripts"):
            p.mkdir(parents=True, exist_ok=True)
        stub = self.bin / "nvidia-smi"
        stub.write_text(STUB_NVIDIA_SMI.format(python=sys.executable))
        stub.chmod(0o755)
        self.gpus: list[str] = []
        self.apps: list[str] = []
        self._flush()

    def _flush(self) -> None:
        (self.nv / "gpus.csv").write_text("".join(g + "\n" for g in self.gpus))
        (self.nv / "apps.csv").write_text("".join(a + "\n" for a in self.apps))

    @staticmethod
    def uuid(idx: int) -> str:
        """Fake GPU uuid. Example: FakeHost.uuid(4) -> 'GPU-fake-0004'."""
        return f"GPU-fake-{idx:04d}"

    def add_gpu(self, idx: int, used: int = 3, free: int = 24133, util: int = 0) -> None:
        """Adds GPU rows 0..idx (missing lower indices are idle) so nvidia-smi reports idx+1 GPUs."""
        while len(self.gpus) <= idx:
            k = len(self.gpus)
            self.gpus.append(f"{k},{self.uuid(k)},3,24133,0,00000000:{k + 1:02x}:00.0")
        self.gpus[idx] = f"{idx},{self.uuid(idx)},{used},{free},{util},00000000:{idx + 1:02x}:00.0"
        self._flush()

    def add_app(self, idx: int, pid: int | str, mem: int, name: str = "python") -> None:
        """Lists a compute process on GPU idx."""
        self.apps.append(f"{self.uuid(idx)},{pid},{mem},{name}")
        self._flush()

    def add_proc(self, pid: int, cwd: Path, env: dict[str, str], sid: int, start: int = 5000,
                 comm: str = "python") -> None:  # fmt: skip
        """Creates <proc>/<pid>/{stat,cwd,environ}; stat field 6 = sid, field 22 = start."""
        d = self.proc / str(pid)
        d.mkdir(parents=True, exist_ok=True)
        fields = [str(pid), f"({comm})", "S", "1", str(sid), str(sid)] + ["0"] * 15 + [str(start)] + ["0"] * 30
        (d / "stat").write_text(" ".join(fields) + "\n")
        if (d / "cwd").is_symlink():
            (d / "cwd").unlink()
        (d / "cwd").symlink_to(cwd)
        (d / "environ").write_bytes(b"".join(f"{k}={v}".encode() + b"\0" for k, v in env.items()))

    def ours(self, pid: int, sid: int, start: int = 5000, cwd: Path | None = None) -> None:
        """A process started by run_job.sh in this repo (cwd = repo root, AH_ROOT exported)."""
        self.add_proc(pid, cwd or self.root, {"PATH": "/usr/bin", "AH_ROOT": str(self.root)}, sid, start)

    def foreign(self, pid: int, sid: int) -> None:
        """A same-user process of another project (other_job): other cwd, no AH_ROOT."""
        self.add_proc(pid, self.tmp / "other_job", {"PATH": "/usr/bin", "HOME": "/home/u"}, sid)

    def snapshot(self, name: str = "m4_" + "0" * 12) -> Path:
        """A code snapshot of the repo laid out like scripts/eval/snapshot_code.sh: its data dirs are links back.

        Example: FakeHost(tmp).snapshot() -> <tmp>/repo/.snapshots/m4_000000000000 (runs -> ../../runs, ...).
        """
        snap = self.root / ".snapshots" / name
        (snap / "scripts").mkdir(parents=True, exist_ok=True)
        for d in ("assets", "submodules", ".envs", "runs", "logs", ".tmp", "internal", "docs", "services"):
            (self.root / d).mkdir(exist_ok=True)
            if not (snap / d).is_symlink():
                (snap / d).symlink_to(f"../../{d}", target_is_directory=True)
        return snap

    def register(self, gpu: int, pid: int, start: int) -> Path:
        """Writes a run_job.sh registry entry as ah_job_register would."""
        d = self.root / ".tmp" / "run_job" / f"gpu{gpu}"
        d.mkdir(parents=True, exist_ok=True)
        (d / str(pid)).write_text(f"{start} logs/x.log\n")
        return d / str(pid)

    def env(self, fake_proc: bool = True, **extra: str) -> dict[str, str]:
        """Subprocess environment: stub first on PATH, no inherited sharing/isolation settings."""
        e = {k: v for k, v in os.environ.items()
             if k not in {"AH_GPU_SHARE", "AH_GPU_MIN_FREE_MIB", "AH_ISOLATE", "AH_TEST_PROC_ROOT"}}  # fmt: skip
        e.update(PATH=f"{self.bin}:{os.environ.get('PATH', '/usr/bin:/bin')}", AH_ROOT=str(self.root),
                 FAKE_NVSMI_DIR=str(self.nv))  # fmt: skip
        if fake_proc:
            e["AH_TEST_PROC_ROOT"] = str(self.proc)
        e.update(extra)
        return e

    def bash(self, script: str, *args: str, fake_proc: bool = True, **extra: str) -> subprocess.CompletedProcess:
        """Runs `script` in bash with lib.sh sourced under set -euo pipefail (as run_job.sh does)."""
        code = f'set -euo pipefail; source "{LIB}"; {script}'
        return subprocess.run(["bash", "-c", code, "_", *args], env=self.env(fake_proc, **extra),
                              capture_output=True, text=True, timeout=60)  # fmt: skip

    def check(self, idx: int, max_jobs: int | str, **extra: str) -> tuple[int, str]:
        """ah_gpu_check_share in run_job.sh's calling context; returns (0 ok | 1 refused, stderr)."""
        r = self.bash('if ah_gpu_check_share "$1" "$2"; then exit 0; else exit 1; fi', str(idx), str(max_jobs),
                      **extra)  # fmt: skip
        return r.returncode, r.stderr

    def is_ours(self, pid: str, **extra: str) -> tuple[int, str]:
        """ah_pid_is_ours (seen from AH_ROOT=repo root, or e.g. AH_ROOT=<snapshot> via extra); returns (0 | 1, reason)."""
        r = self.bash('if ah_pid_is_ours "$1"; then echo OURS; else echo "NOT:${AH_PID_REASON}"; fi', pid, **extra)
        assert r.returncode == 0, r.stderr
        out = r.stdout.strip()
        return (0, "") if out == "OURS" else (1, out[4:])

    def run_job(self, gpu: int, log: str, *cmd: str, fake_proc: bool = True,
                **extra: str) -> subprocess.CompletedProcess:  # fmt: skip
        """Runs the real run_job.sh against the fakes."""
        return subprocess.run(["bash", str(RUN_JOB), str(gpu), log, *cmd], env=self.env(fake_proc, **extra),
                              capture_output=True, text=True, timeout=120)  # fmt: skip


def wait_exit_line(log: Path, timeout: float = 20.0) -> str:
    """Waits for the '[run_job] EXIT_CODE=' line and returns the log text."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if log.exists() and "[run_job] EXIT_CODE=" in log.read_text():
            return log.read_text()
        time.sleep(0.1)
    raise AssertionError(f"no EXIT_CODE line in {log}")


@pytest.fixture
def host(tmp_path: Path) -> FakeHost:
    return FakeHost(tmp_path)


# ---------------------------------------------------------------- default mode (AH_GPU_SHARE unset) is unchanged


def test_default_mode_idle_gpu_starts_and_log_unchanged(host: FakeHost) -> None:
    host.add_gpu(4)
    r = host.run_job(4, "logs/idle.log", "true")
    assert r.returncode == 0, r.stderr
    assert "pid:" in r.stdout and "log:" in r.stdout and "follow:" in r.stdout
    text = wait_exit_line(host.root / "logs" / "idle.log")
    assert "[run_job] EXIT_CODE=0" in text
    assert "share=" not in text  # no new log line in default mode
    assert (host.root / "logs" / "idle.log.pid").read_text().strip().isdigit()


def test_default_mode_still_refuses_our_own_process(host: FakeHost) -> None:
    host.add_gpu(4, used=3410, free=20725)
    host.ours(101, sid=100)
    host.add_app(4, 101, 3398)
    r = host.run_job(4, "logs/x.log", "true")
    assert r.returncode == 3
    assert "has running compute processes" in r.stderr


def test_empty_share_value_means_default_mode(host: FakeHost) -> None:
    host.add_gpu(4, used=3410, free=20725)
    host.ours(101, sid=100)
    host.add_app(4, 101, 3398)
    assert host.run_job(4, "logs/x.log", "true", AH_GPU_SHARE="").returncode == 3


def test_usage_mentions_sharing(host: FakeHost) -> None:
    r = subprocess.run(["bash", str(RUN_JOB)], env=host.env(), capture_output=True, text=True, timeout=30)
    assert r.returncode == 2
    assert "AH_GPU_SHARE" in r.stderr and "Exit codes" in r.stderr and "3 GPU refused" in r.stderr  # whole header printed


# ---------------------------------------------------------------- share mode end to end


def test_share_mode_joins_gpu_running_only_our_job(host: FakeHost) -> None:
    host.add_gpu(4, used=3410, free=20725, util=25)
    host.ours(101, sid=100)
    host.add_app(4, 101, 3398, ".envs/sonic/bin/python")
    r = host.run_job(4, "logs/b.log", "true", AH_GPU_SHARE="2")
    assert r.returncode == 0, r.stderr
    assert "GPU 4 shareable: 1 of our jobs" in r.stderr
    text = wait_exit_line(host.root / "logs" / "b.log")
    assert "[run_job] share=2 min_free_mib=6000" in text and "[run_job] EXIT_CODE=0" in text


def test_share_mode_refuses_same_user_foreign_job(host: FakeHost) -> None:
    """other_job runs under the same unix user: other cwd, no AH_ROOT -> refused, nothing started."""
    host.add_gpu(8, used=17316, free=6820, util=87)
    host.foreign(1044025, sid=1044024)
    host.add_app(8, 1044025, 17306)
    r = host.run_job(8, "logs/no.log", "true", AH_GPU_SHARE="4", AH_GPU_MIN_FREE_MIB="0")
    assert r.returncode == 3
    assert "not ours: pid 1044025" in r.stderr and "outside" in r.stderr
    assert not (host.root / "logs" / "no.log").exists()


def test_share_mode_refuses_gpu_mixing_ours_and_foreign(host: FakeHost) -> None:
    host.add_gpu(4, used=6820, free=17000)
    host.ours(101, sid=100)
    host.foreign(202, sid=200)
    host.add_app(4, 101, 3398)
    host.add_app(4, 202, 3398)
    assert host.check(4, 5)[0] == 1


@pytest.mark.parametrize("value", ["abc", "0", "-1", "1.5"])
def test_share_mode_rejects_bad_share_value(host: FakeHost, value: str) -> None:
    host.add_gpu(4)
    r = host.run_job(4, "logs/x.log", "true", AH_GPU_SHARE=value)
    assert r.returncode == 2 and "AH_GPU_SHARE" in r.stderr


def test_share_mode_rejects_bad_min_free(host: FakeHost) -> None:
    host.add_gpu(4)
    r = host.run_job(4, "logs/x.log", "true", AH_GPU_SHARE="2", AH_GPU_MIN_FREE_MIB="lots")
    assert r.returncode == 2 and "AH_GPU_MIN_FREE_MIB" in r.stderr


# ---------------------------------------------------------------- ownership test (ah_pid_is_ours)


def test_ours_when_cwd_under_root_and_env_matches(host: FakeHost) -> None:
    host.ours(101, sid=100)
    host.ours(102, sid=100, cwd=host.root / "scripts")
    assert host.is_ours("101") == (0, "")
    assert host.is_ours("102") == (0, "")


def test_ours_accepts_env_root_given_through_a_symlink(host: FakeHost) -> None:
    link = host.tmp / "link_to_repo"
    link.symlink_to(host.root)
    host.add_proc(103, cwd=link, env={"AH_ROOT": str(link)}, sid=100)
    assert host.is_ours("103") == (0, "")


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("sibling_prefix_cwd", "outside"),
        ("foreign_cwd_with_our_env", "outside"),
        ("our_cwd_without_env", "no AH_ROOT"),
        ("our_cwd_other_checkout_env", "is not"),
        ("not_in_proc", "not visible"),
        ("not_a_number", "not a number"),
    ],
)
def test_not_ours(host: FakeHost, case: str, reason: str) -> None:
    pid = "301"
    if case == "sibling_prefix_cwd":  # <root>2 must not match <root>
        host.add_proc(301, cwd=host.tmp / "repo2", env={"AH_ROOT": str(host.root)}, sid=1)
    elif case == "foreign_cwd_with_our_env":
        host.add_proc(301, cwd=host.tmp / "other_job", env={"AH_ROOT": str(host.root)}, sid=1)
    elif case == "our_cwd_without_env":
        host.add_proc(301, cwd=host.root, env={"PATH": "/usr/bin"}, sid=1)
    elif case == "our_cwd_other_checkout_env":
        host.add_proc(301, cwd=host.root, env={"AH_ROOT": str(host.tmp / "repo2")}, sid=1)
    elif case == "not_a_number":
        pid = "[N/A]"
    rc, why = host.is_ours(pid)
    assert rc == 1 and reason in why, why


def test_stat_parsing_survives_odd_process_names(host: FakeHost) -> None:
    host.add_proc(401, cwd=host.root, env={"AH_ROOT": str(host.root)}, sid=400, start=777, comm="Isaac (Sim) x")
    r = host.bash('ah_proc_stat_field 401 6; ah_proc_stat_field 401 22')
    assert r.stdout.split() == ["400", "777"], r.stderr


# ---------------------------------------------------------------- ownership seen from a code snapshot


def test_snapshot_job_booting_under_a_linked_dir_is_ours(host: FakeHost) -> None:
    """SONIC boots with the cwd in SONIC_DIR (<snap>/submodules/...) and in Hydra's run dir (<snap>/runs/...). /proc
    shows those cwds resolved through the snapshot's links, i.e. under <repo>/. With AH_ROOT=<snap> they are ours."""
    snap = host.snapshot()
    sonic = snap / "submodules" / "GR00T-WholeBodyControl"
    hydra = snap / "runs" / "tracking" / "launch" / "hydra"
    for d in (sonic, hydra):
        d.mkdir(parents=True)
    for pid, cwd in ((701, sonic), (702, hydra), (703, snap)):
        host.add_proc(pid, cwd=cwd.resolve(), env={"AH_ROOT": str(snap)}, sid=700)
        assert host.is_ours(str(pid), AH_ROOT=str(snap)) == (0, ""), cwd


def test_repo_job_in_a_linked_dir_stays_foreign_to_the_snapshot(host: FakeHost) -> None:
    """Same cwd (<repo>/submodules/...) but started from the repo checkout (AH_ROOT=<repo>): foreign to the snapshot,
    ours to the repo. A snapshot job there is foreign to the repo. AH_ROOT, not the cwd, keeps the checkouts apart."""
    snap = host.snapshot()
    sonic = snap / "submodules" / "GR00T-WholeBodyControl"
    sonic.mkdir(parents=True)
    host.add_proc(711, cwd=sonic.resolve(), env={"AH_ROOT": str(host.root)}, sid=710)
    rc, why = host.is_ours("711", AH_ROOT=str(snap))
    assert rc == 1 and f"its AH_ROOT '{host.root}' is not" in why, why
    assert host.is_ours("711") == (0, "")
    host.add_proc(712, cwd=sonic.resolve(), env={"AH_ROOT": str(snap)}, sid=712)
    rc, why = host.is_ours("712")
    assert rc == 1 and f"its AH_ROOT '{snap}' is not" in why, why


@pytest.mark.parametrize("case", ["unrelated_cwd", "repo_root_cwd", "link_to_slash", "link_to_parent"])
def test_snapshot_links_do_not_widen_ownership(host: FakeHost, case: str) -> None:
    """AH_ROOT=<snap> in its environment, but the cwd is neither in the snapshot nor in a dir its links point to:
    foreign. A link to / (seen from a process whose cwd is /, e.g. a daemon) or to a parent of the snapshot (here the
    repo root) does not count as a data dir."""
    snap = host.snapshot()
    cwd = host.tmp / "other_job"
    if case == "repo_root_cwd":
        cwd = host.root
    elif case == "link_to_slash":
        (snap / "everything").symlink_to("/", target_is_directory=True)
        cwd = Path("/")
    elif case == "link_to_parent":
        (snap / "repo").symlink_to("../..", target_is_directory=True)
        cwd = host.root / "scripts"
    host.add_proc(721, cwd=cwd, env={"AH_ROOT": str(snap)}, sid=720)
    rc, why = host.is_ours("721", AH_ROOT=str(snap))
    assert rc == 1 and "outside" in why, why


def test_packed_launch_from_snapshot_joins_its_own_booting_job(host: FakeHost) -> None:
    """End to end: the snapshot's SONIC job boots in <repo>/runs/... (Hydra run dir) on GPU 4. A packed launch from
    the snapshot joins it; a packed launch from the repo checkout refuses the GPU (exit 3, not ours)."""
    snap = host.snapshot()
    hydra = snap / "runs" / "tracking" / "launch" / "hydra"
    hydra.mkdir(parents=True)
    host.add_gpu(4, used=3410, free=20725, util=25)
    host.add_proc(801, cwd=hydra.resolve(), env={"PATH": "/usr/bin", "AH_ROOT": str(snap)}, sid=800)
    host.add_app(4, 801, 3398, ".envs/sonic/bin/python")
    r = host.run_job(4, "logs/snap_b.log", "true", AH_GPU_SHARE="2", AH_ROOT=str(snap))
    assert r.returncode == 0, r.stderr
    assert "GPU 4 shareable: 1 of our jobs" in r.stderr
    assert "[run_job] EXIT_CODE=0" in wait_exit_line(host.root / "logs" / "snap_b.log")  # the snapshot's logs link
    r = host.run_job(4, "logs/repo_c.log", "true", AH_GPU_SHARE="2")
    assert r.returncode == 3, r.stderr
    assert "not ours: pid 801" in r.stderr and f"its AH_ROOT '{snap}' is not" in r.stderr, r.stderr


# ---------------------------------------------------------------- limits (ah_gpu_check_share)


def test_job_cap_counts_sessions_not_processes(host: FakeHost) -> None:
    host.add_gpu(4, used=7000, free=17000)
    host.ours(101, sid=100)
    host.ours(102, sid=100)  # same job (same session), second CUDA process
    host.add_app(4, 101, 3398)
    host.add_app(4, 102, 3398)
    assert host.check(4, 2)[0] == 0  # one job on the GPU, cap 2
    host.ours(201, sid=200)
    host.add_app(4, 201, 100)
    rc, err = host.check(4, 2)
    assert rc == 1 and "already has 2 of our jobs" in err
    assert host.check(4, 3)[0] == 0


def test_free_memory_floor(host: FakeHost) -> None:
    host.add_gpu(4, used=19500, free=5000)
    host.ours(101, sid=100)
    host.add_app(4, 101, 19490)
    rc, err = host.check(4, 4)
    assert rc == 1 and "need 6000 MiB" in err
    assert host.check(4, 4, AH_GPU_MIN_FREE_MIB="4000")[0] == 0


def test_unexplained_memory_refuses(host: FakeHost) -> None:
    host.add_gpu(4, used=9000, free=15000)
    host.ours(101, sid=100)
    host.add_app(4, 101, 3398)
    rc, err = host.check(4, 4)
    assert rc == 1 and "unlisted process" in err


def test_unexplained_memory_within_driver_reserve_is_fine(host: FakeHost) -> None:
    host.add_gpu(4, used=3410, free=20725)  # 12 MiB above the process sum, as measured on the GPU host
    host.ours(101, sid=100)
    host.add_app(4, 101, 3398)
    assert host.check(4, 2)[0] == 0


def test_utilisation_without_any_listed_process_refuses(host: FakeHost) -> None:
    host.add_gpu(4, used=3, free=24133, util=60)
    rc, err = host.check(4, 2)
    assert rc == 1 and "no listed process" in err


def test_process_query_failure_refuses(host: FakeHost) -> None:
    host.add_gpu(4)
    (host.nv / "fail_apps").write_text("")
    rc, err = host.check(4, 2)
    assert rc == 1 and "could not list compute processes" in err


def test_missing_gpu_and_bad_args_refuse(host: FakeHost) -> None:
    host.add_gpu(2)
    assert host.check(7, 2)[0] == 1
    assert host.check("x", 2)[0] == 1
    assert host.check(1, 0)[0] == 1


def test_accept_path_survives_errexit_context(host: FakeHost) -> None:
    """Called WITHOUT `if`/`||` under set -euo pipefail, the accept path must not abort half-way."""
    host.add_gpu(4, used=3410, free=20725)
    host.ours(101, sid=100)
    host.add_app(4, 101, 3398)
    r = host.bash("ah_gpu_check_share 4 2; echo AFTER")
    assert r.returncode == 0 and r.stdout.strip() == "AFTER", r.stderr


# ---------------------------------------------------------------- jobs still starting (registry)


def test_starting_jobs_count_and_reserve_memory(host: FakeHost) -> None:
    host.add_gpu(4)  # looks idle: the registered job has no CUDA context yet
    host.ours(501, sid=501, start=9000)
    host.register(4, 501, 9000)
    rc, err = host.check(4, 1)
    assert rc == 1 and "1 starting" in err
    assert host.check(4, 2)[0] == 0
    host.add_gpu(4, used=3, free=10000)
    rc, err = host.check(4, 2)  # 10000 - 6000 reserved < 6000
    assert rc == 1 and "after reserving" in err


def test_registered_job_already_on_gpu_counts_once(host: FakeHost) -> None:
    host.add_gpu(4, used=3410, free=20725)
    host.ours(501, sid=501, start=9000)  # session leader (bash wrapper)
    host.ours(502, sid=501, start=9001)  # its python child on the GPU
    host.add_app(4, 502, 3398)
    host.register(4, 501, 9000)
    assert host.check(4, 2)[0] == 0
    rc, err = host.check(4, 1)
    assert rc == 1 and "(1 on the GPU, 0 starting" in err


def test_registry_prunes_dead_and_reused_pids(host: FakeHost) -> None:
    host.add_gpu(4)
    host.ours(601, sid=601, start=1111)
    alive = host.register(4, 601, 1111)
    reused = host.register(4, 602, 2222)
    host.ours(602, sid=602, start=3333)  # pid 602 now belongs to a newer process
    dead = host.register(4, 603, 4444)  # no /proc entry
    r = host.bash("ah_job_registry_alive 4")
    assert r.stdout.split() == ["601"]
    assert alive.exists() and not reused.exists() and not dead.exists()


def test_real_proc_registration_lock_release_and_cap(host: FakeHost) -> None:
    """Real /proc: a shared launch registers its job, does not leave the lock to the job, and the job counts as
    'starting' for the next shared launch; default mode ignores the registry exactly as before."""
    host.add_gpu(4)
    r = host.run_job(4, "logs/s.log", "sleep", "30", fake_proc=False, AH_GPU_SHARE="1")
    assert r.returncode == 0, r.stderr
    pid = int((host.root / "logs" / "s.log.pid").read_text())
    try:
        entry = host.root / ".tmp" / "run_job" / "gpu4" / str(pid)
        assert entry.exists() and entry.read_text().split()[1].endswith("logs/s.log")
        lock = host.root / ".tmp" / "run_job" / "gpu4.lock"
        free = subprocess.run(["flock", "-n", str(lock), "true"], capture_output=True, timeout=10)
        assert free.returncode == 0, "the job must not inherit the GPU lock"
        again = host.run_job(4, "logs/t.log", "true", fake_proc=False, AH_GPU_SHARE="1")
        assert again.returncode == 3 and "1 starting" in again.stderr
        assert host.run_job(4, "logs/t.log", "true", fake_proc=False, AH_GPU_SHARE="2").returncode == 0
        dflt = host.run_job(4, "logs/u.log", "true", fake_proc=False)
        assert dflt.returncode == 0, dflt.stderr  # idle check only, as before
    finally:
        try:
            os.killpg(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    t0 = time.monotonic()
    while Path(f"/proc/{pid}").exists() and time.monotonic() - t0 < 15:
        time.sleep(0.1)
    r = host.bash("ah_job_registry_alive 4", fake_proc=False)
    assert str(pid) not in r.stdout.split()
