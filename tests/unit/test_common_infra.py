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
