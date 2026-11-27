"""Tests for logging, gpu, config and run-manifest (issues 125, 126, 010.1, 010.2)."""

import json
import multiprocessing as mp
import os
import re
import stat
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from agentic_humanoids.common import config as C
from agentic_humanoids.common import gpu as G
from agentic_humanoids.common import logging as L
from agentic_humanoids.common import runs as R
from agentic_humanoids.common.errors import AHError, ErrorCode

ROOT = Path(__file__).resolve().parents[2]


# ----------------------------------------------------------------------------------------- logging
def test_logging_1000_lines_valid_json_and_quiet_stderr(tmp_path, capfd):
    p = tmp_path / "l.jsonl"
    L.configure_logging(p)
    lg = L.get_logger("test")
    with L.request_context("req-1", stage="generation", run_id="run-9"):
        for i in range(1000):
            L.log_event(lg, "info", f"line {i}", i=i)
    lg.debug("dbg")
    lines = p.read_text().splitlines()
    recs = [json.loads(x) for x in lines]
    assert len(recs) == 1000  # the DEBUG line is below the file level
    assert (
        recs[0]["request_id"] == "req-1"
        and recs[0]["stage"] == "generation"
        and recs[0]["run_id"] == "run-9"
    )
    assert recs[5]["fields"]["i"] == 5 and recs[-1]["request_id"] == "req-1"
    assert re.match(r"\d{4}-\d\d-\d\dT", recs[0]["ts"])
    assert capfd.readouterr().err == ""  # nothing below WARNING reaches stderr
    lg.warning("careful")
    assert "careful" in capfd.readouterr().err


def test_logging_exception_and_reconfigure(tmp_path):
    L.configure_logging(tmp_path / "a.jsonl")
    L.configure_logging(tmp_path / "b.jsonl")  # replaces handlers, no duplicates
    lg = L.get_logger("x")
    try:
        raise RuntimeError("boom")
    except RuntimeError:
        lg.exception("failed")
    assert not (tmp_path / "a.jsonl").read_text()
    rec = json.loads((tmp_path / "b.jsonl").read_text().splitlines()[0])
    assert "RuntimeError" in rec["exc"] and rec["level"] == "ERROR"
    assert sum(getattr(h, "_ah_handler", False) for h in L.get_logger("").handlers) == 2


# ----------------------------------------------------------------------------------------- gpu
CSV_BOTH = "8, 9500, 49140, 50\n9, 900, 49140, 10\n0, 44000, 49140, 90"
CSV_NEITHER = "8, 45000, 49140, 50\n9, 46000, 49140, 10\n3, 2000, 49140, 5\n4, 30000, 49140, 5"
CSV_NONE = "8, 48000, 49140, 50\n9, 48500, 49140, 10"


def test_pick_gpu_cases():
    assert G.pick_gpu(20, [8, 9], gpus=G.parse_nvidia_smi_csv(CSV_BOTH), environ={}) == 9
    assert G.pick_gpu(20, [8, 9], gpus=G.parse_nvidia_smi_csv(CSV_NEITHER), environ={}) == 3
    with pytest.raises(AHError) as e:
        G.pick_gpu(20, [8, 9], gpus=G.parse_nvidia_smi_csv(CSV_NONE), environ={})
    assert e.value.code is ErrorCode.SERVICE_UNAVAILABLE
    assert G.pick_gpu(20, gpus=G.parse_nvidia_smi_csv(CSV_BOTH), environ={"AH_GPU": "4"}) == 4


def test_env_dicts_and_lock(tmp_path):
    e = G.isaac_env(8, tmpdir="/x")
    assert {
        "CUDA_VISIBLE_DEVICES",
        "CUDA_DEVICE_ORDER",
        "OMNI_KIT_ACCEPT_EULA",
        "WANDB_MODE",
        "TMPDIR",
    } <= set(e)
    assert G.jax_env(9)["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"
    lock = tmp_path / "lock"
    lock.touch()
    os.chmod(lock, 0o644)
    G.ensure_isaac_lock_permissions(lock)
    assert stat.S_IMODE(lock.stat().st_mode) == 0o666


TMPDIR_SH = Path(__file__).resolve().parents[2] / "scripts" / "env" / "tmpdir.sh"


@pytest.fixture()
def short_root():
    """A scratch dir with a short path (pytest's tmp_path alone is already longer than the 75-byte TMPDIR limit)."""
    import shutil
    import tempfile

    d = Path(tempfile.mkdtemp(prefix="ah", dir="/tmp"))
    yield d
    shutil.rmtree(d, ignore_errors=True)


def _snapshot_layout(base: Path, repo_name: str = "repo") -> tuple[Path, Path]:
    """A repo root plus a snapshot root nested under it whose ``.tmp`` links back, like scripts/eval/snapshot_code.sh."""
    repo = base / repo_name
    snap = repo / ".snapshots" / ("m4_" + "0" * 12)
    snap.mkdir(parents=True)
    (snap / ".tmp").symlink_to("../../.tmp", target_is_directory=True)  # dangling until job_tmpdir creates the target
    return repo, snap


def test_job_tmpdir_resolves_snapshot_link_and_fits_socket_limit(short_root):
    repo, snap = _snapshot_layout(short_root)
    t = G.job_tmpdir(snap)
    assert t == (repo / ".tmp").resolve() and t.is_dir()
    assert len(str(snap / ".tmp")) > len(str(t))  # the unresolved snapshot path is the long one
    assert len(str(t / "pymp-abcdefgh" / "listener-abcdefgh")) <= 107


def test_job_tmpdir_falls_back_for_deep_checkouts(tmp_path):
    deep = tmp_path / ("d" * (G.MAX_TMPDIR_LEN + 1))
    t = G.job_tmpdir(deep)
    assert t == Path("/tmp") / f"ah-{os.getuid()}"
    assert t.is_dir() and t.stat().st_uid == os.getuid() and stat.S_IMODE(t.stat().st_mode) & 0o077 == 0


E_ACUTE = "\u00e9"  # one character, two bytes in UTF-8


@pytest.mark.skipif(sys.platform != "linux", reason="bash helper, GNU readlink -m")
@pytest.mark.skipif(os.fsencode(E_ACUTE) != b"\xc3\xa9", reason="needs a UTF-8 file-system encoding")
@pytest.mark.parametrize("locale", ["C.UTF-8", "C"])
def test_shell_twin_matches_python(short_root, tmp_path, locale):
    """Same answer from ah_job_tmpdir and job_tmpdir for a snapshot (link resolved), a deep checkout and a non-ASCII
    checkout whose .tmp fits in characters but not in bytes (both take the fallback), in a UTF-8 and the C locale.
    Calling the shell helper leaves the caller's locale as it was (its LC_ALL=C is function-local)."""
    env = {**os.environ, "LC_ALL": locale}
    count = 'x="$3"; echo "${#x}"'  # characters of one e-acute in the calling shell: 1 in a UTF-8 locale, 2 in C
    in_caller = subprocess.run(["bash", "-c", count, "_", "", "", E_ACUTE], env=env, capture_output=True, text=True,
                               check=True).stdout.strip()  # fmt: skip
    if locale != "C" and in_caller != "1":
        pytest.skip(f"locale {locale} is not installed")
    _, snap = _snapshot_layout(short_root)
    wide = short_root / (E_ACUTE * 40)
    assert len(str(wide / ".tmp")) <= G.MAX_TMPDIR_LEN < len(os.fsencode(str(wide / ".tmp")))  # 61 chars, 101 bytes
    script = f'set -eu; source "$1"; ah_job_tmpdir "$2"; {count}'  # called in this shell, not in $(...)
    for root in (snap, tmp_path / ("d" * (G.MAX_TMPDIR_LEN + 1)), wide):
        r = subprocess.run(
            ["bash", "-c", script, "_", str(TMPDIR_SH), str(root), E_ACUTE],
            env=env, capture_output=True, text=True, check=True,
        )  # fmt: skip
        out, after = r.stdout.splitlines()
        assert Path(out) == G.job_tmpdir(root), root
        assert after == in_caller  # the caller still counts characters as before
    assert G.job_tmpdir(wide) == Path("/tmp") / f"ah-{os.getuid()}"


_MANAGER = (
    "import multiprocessing as mp, tempfile\n"
    "print(tempfile.gettempdir(), flush=True)\n"
    "m = mp.Manager()\n"
    "print(m.address, flush=True)\n"
    "m.shutdown()\n"
)


def _start_manager(tmpdir: Path) -> subprocess.CompletedProcess:
    """Starts ``mp.Manager()`` in a fresh interpreter with ``TMPDIR=tmpdir``; stdout: the temp dir used, the socket."""
    env = {**os.environ, "TMPDIR": str(tmpdir)}
    return subprocess.run([sys.executable, "-c", _MANAGER], env=env, capture_output=True, text=True, timeout=60)


def _dir_of_len(base: Path, n_bytes: int) -> Path:
    """Creates ``base/<padding>``, a directory whose path is exactly ``n_bytes`` bytes long."""
    pad = n_bytes - len(os.fsencode(str(base))) - 1
    assert pad >= 1, base
    d = base / ("t" * pad)
    d.mkdir()
    assert len(os.fsencode(str(d))) == n_bytes
    return d


def test_mp_manager_fits_exactly_max_tmpdir_len(short_root):
    """Pins the OS limit and the constant together against a real socket: mp.Manager() starts with a TMPDIR of exactly
    MAX_TMPDIR_LEN bytes and fails with 'AF_UNIX path too long' with one byte more."""
    base = short_root.resolve()
    ok = _dir_of_len(base, G.MAX_TMPDIR_LEN)
    r = _start_manager(ok)
    assert r.returncode == 0, r.stderr[-500:]
    used, address = r.stdout.splitlines()
    assert used == str(ok) and address.startswith(f"{ok}/")  # the socket really lives in that TMPDIR
    over = _dir_of_len(base, G.MAX_TMPDIR_LEN + 1)
    r = _start_manager(over)
    assert r.stdout.splitlines()[:1] == [str(over)]  # tempfile used it (no silent fallback to /tmp)
    assert r.returncode != 0 and "AF_UNIX path too long" in r.stderr, r.stderr[-500:]


def test_mp_manager_starts_under_job_tmpdir_of_a_snapshot(short_root):
    """The bug this guards: run from a code snapshot, mp.Manager() failed with 'AF_UNIX path too long' because the
    snapshot's own <snap>/.tmp path is too long even when the repository's .tmp fits. Here the repository's .tmp is
    exactly MAX_TMPDIR_LEN bytes: the unresolved snapshot path fails, job_tmpdir(snap) (the link resolved) works."""
    base = short_root.resolve()
    repo_name = "r" * (G.MAX_TMPDIR_LEN - len(os.fsencode(str(base))) - len("/") - len("/.tmp"))
    repo, snap = _snapshot_layout(base, repo_name)
    t = G.job_tmpdir(snap)  # also creates <repo>/.tmp, the link's target
    assert t == repo / ".tmp" and len(os.fsencode(str(t))) == G.MAX_TMPDIR_LEN  # the link resolved, no fallback
    unresolved = snap / ".tmp"
    assert unresolved.is_dir() and len(os.fsencode(str(unresolved))) > G.MAX_TMPDIR_LEN
    r = _start_manager(unresolved)
    assert r.returncode != 0 and "AF_UNIX path too long" in r.stderr, r.stderr[-500:]
    r = _start_manager(t)
    assert r.returncode == 0, r.stderr[-500:]
    assert r.stdout.splitlines()[0] == str(t)

# ----------------------------------------------------------------------------------------- config
@pytest.fixture()
def cfgroot(tmp_path):
    (tmp_path / "sim").mkdir()
    (tmp_path / "sim" / "base.yaml").write_text(
        yaml.safe_dump(
            {
                "config_version": 1,
                "name": "base",
                "seed": 1,
                "params": {"a": 1, "b": {"c": 2}},
                "paths": ["x"],
            }
        )
    )
    (tmp_path / "sim" / "child.yaml").write_text(
        yaml.safe_dump(
            {"extends": "sim/base", "name": "child", "params": {"b": {"d": 3}}, "paths": ["y", "z"]}
        )
    )
    return tmp_path


def test_merge_precedence_and_extends(cfgroot):
    d = C.load_config_dict("sim/child", ["seed=5"], root=cfgroot)
    assert d["name"] == "child" and d["seed"] == 5
    assert d["params"] == {"a": 1, "b": {"c": 2, "d": 3}}  # dicts merge
    assert d["paths"] == ["y", "z"]  # lists replace


@pytest.mark.parametrize(
    "ov,key,val",
    [
        ("seed=7", "seed", 7),
        ("params.a=true", "params.a", True),
        ("params.a=1e-3", "params.a", 1e-3),
        ("paths=[1, 2]", "paths", [1, 2]),
        ("params.b.c=null", "params.b.c", None),
        ("name=hello world", "name", "hello world"),
        ("params.new.deep=3", "params.new.deep", 3),
        ("params.a=-2.5", "params.a", -2.5),
        ("name='quoted'", "name", "quoted"),
    ],
)
def test_override_parsing(cfgroot, ov, key, val):
    d = C.load_config_dict("sim/base", [ov], root=cfgroot)
    node = d
    for p in key.split("."):
        node = node[p]
    assert node == val


def test_override_errors(cfgroot):
    with pytest.raises(C.ConfigError):
        C.apply_overrides({}, ["novalue"])
    with pytest.raises(C.ConfigError) as e:
        C.apply_overrides({"a": 1}, ["a.b=2"])
    assert e.value.info.detail["key"] == "a.b"


def test_env_interpolation(cfgroot, monkeypatch):
    monkeypatch.setenv("AH_T_N", "3")
    (cfgroot / "sim" / "env.yaml").write_text(
        'config_version: 1\nname: "${env:AH_T_NAME:-dflt}"\nseed: "${env:AH_T_N}"\n'
        'params: {p: "/a/${env:AH_T_N}/b"}\npaths: []\n'
    )
    d = C.load_config_dict("sim/env", root=cfgroot)
    assert d["name"] == "dflt" and d["seed"] == 3 and d["params"]["p"] == "/a/3/b"
    (cfgroot / "sim" / "bad.yaml").write_text('config_version: 1\nname: "${env:AH_T_MISSING}"\n')
    with pytest.raises(C.ConfigError) as e:
        C.load_config_dict("sim/bad", root=cfgroot)
    assert e.value.info.detail["key"] == "name"


def test_model_validation_errors_name_key(cfgroot):
    ok = C.load_config("sim/base", model=C.ExampleConfig, root=cfgroot)
    assert ok.name == "base"
    with pytest.raises(C.ConfigError) as e:
        C.load_config("sim/base", ["bogus=1"], model=C.ExampleConfig, root=cfgroot)
    assert e.value.info.detail["key"] == "bogus"
    with pytest.raises(C.ConfigError) as e:
        C.load_config("sim/base", ["seed=notanint"], model=C.ExampleConfig, root=cfgroot)
    assert e.value.info.detail["key"] == "seed"
    with pytest.raises(C.ConfigError) as e:
        C.load_config("sim/base", ["config_version=2"], model=C.ExampleConfig, root=cfgroot)
    assert e.value.info.detail["key"] == "config_version"
    with pytest.raises(C.ConfigError):
        C.load_config("sim/nope", root=cfgroot)


@pytest.mark.parametrize("group", C.CONFIG_GROUPS)
def test_sample_configs_roundtrip(group, tmp_path):
    cfg = C.load_config(f"{group}/example", model=C.ExampleConfig)
    p = C.dump_resolved(cfg, tmp_path / "r.yaml")
    again = C.load_config(p, model=C.ExampleConfig)
    assert again == cfg and C.config_hash(again) == C.config_hash(cfg)


# ----------------------------------------------------------------------------------------- runs
REQUIRED = {
    "run_id",
    "experiment",
    "status",
    "git_sha",
    "git_dirty",
    "submodule_shas",
    "versions",
    "config",
    "config_hash",
    "seeds",
    "host",
    "gpu_id",
    "command",
    "started_utc",
    "finished_utc",
    "error",
    "parent_run_id",
    "schema_version",
}


def test_manifest_keys_and_layout(tmp_path):
    with R.RunContext(
        "exp", config={"config_version": 1}, seeds={"global": 1}, gpu_id=9, runs_root=tmp_path
    ) as r:
        assert json.loads((r.dir / "manifest.json").read_text())["status"] == "running"
        for s in R.SUBDIRS:
            assert (r.dir / s).is_dir()
        r.write_metrics({"success": 1.0, "x": 2})
    m = json.loads((r.dir / "manifest.json").read_text())
    assert REQUIRED <= set(m) and set(R.MANIFEST_KEYS) <= set(m)
    assert (
        m["status"] == "ok"
        and m["gpu_id"] == 9
        and set(m["submodule_shas"]) == {"DreamControl", "GR00T-WholeBodyControl"}
    )
    idx = [json.loads(x) for x in (tmp_path / "exp" / "index.jsonl").read_text().splitlines()]
    assert len(idx) == 1 and idx[0]["run_id"] == r.run_id and idx[0]["metrics"]["success"] == 1.0


def test_error_status(tmp_path):
    with pytest.raises(ValueError):
        with R.RunContext("exp", runs_root=tmp_path) as r:
            raise ValueError("bad thing")
    m = json.loads((r.dir / "manifest.json").read_text())
    assert m["status"] == "error" and m["error"]["code"] == "INVALID_REQUEST"


def _worker(args):
    (root,) = args
    with R.RunContext("par", config={"config_version": 1}, runs_root=root) as r:
        pass
    return r.run_id


def test_eight_parallel_runs_unique(tmp_path):
    with mp.get_context("fork").Pool(8) as pool:
        ids = pool.map(_worker, [(str(tmp_path),)] * 8)
    assert len(set(ids)) == 8
    lines = (tmp_path / "par" / "index.jsonl").read_text().splitlines()
    assert len(lines) == 8 and all(json.loads(x)["status"] == "ok" for x in lines)


def test_killed_run_leaves_valid_running_manifest(tmp_path):
    code = (
        "import os, sys\n"
        "from agentic_humanoids.common.runs import RunContext\n"
        f"r = RunContext('killed', runs_root={str(tmp_path)!r}).__enter__()\n"
        "print(r.dir, flush=True)\n"
        "os._exit(9)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    d = Path(out.stdout.strip())
    m = json.loads((d / "manifest.json").read_text())  # parses -> not partial
    assert m["status"] == "running" and not list(d.glob("*.tmp"))


def test_atomic_manifest_write_and_index(tmp_path):
    R.write_manifest(tmp_path / "m.json", {"a": 1})
    R.write_manifest(tmp_path / "m.json", {"a": 2})
    assert json.loads((tmp_path / "m.json").read_text()) == {"a": 2}
    assert [p.name for p in tmp_path.iterdir()] == ["m.json"]
    R.append_index(tmp_path / "i.jsonl", {"k": 1})
    R.append_index(tmp_path / "i.jsonl", {"k": 2})
    assert len((tmp_path / "i.jsonl").read_text().splitlines()) == 2
