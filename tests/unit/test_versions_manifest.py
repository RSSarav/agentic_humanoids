"""Tests for scripts/tools/versions_manifest.py (issue 002). CPU only, seconds; no env is modified."""

from __future__ import annotations

import copy
import doctest
import importlib.util
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "tools" / "versions_manifest.py"


def _load():
    spec = importlib.util.spec_from_file_location("versions_manifest", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod


vm = _load()


def _ctx(tmp_path: Path, **kw) -> vm.Ctx:
    root = tmp_path / "repo"
    root.mkdir(exist_ok=True)
    return vm.Ctx(root=root, home=tmp_path, hf_home=tmp_path / ".cache" / "hf", **kw)


def _fake_env(python="3.10.22", packages=None, vcs=None, freeze=None):
    packages = {"torch": "2.8.0", "numpy": "1.26.4"} if packages is None else packages
    return {"python": python, "packages": packages, "vcs": vcs or {}, "editable": {},
            "freeze": freeze if freeze is not None else [f"{k}=={v}" for k, v in packages.items()]}


def test_doctests_pass():
    res = doctest.testmod(vm, optionflags=doctest.ELLIPSIS)
    assert res.failed == 0 and res.attempted >= 15


def test_wrong_hash_in_temp_copy_of_real_manifest_is_detected(tmp_path):
    """Spec 002 test: corrupt one hash in a temp copy of configs/versions.yaml -> check fails."""
    real = REPO / "configs" / "versions.yaml"
    if not real.is_file():
        pytest.skip("configs/versions.yaml not generated on this host")
    m = yaml.safe_load(real.read_text())
    ctx = vm.Ctx.from_env(REPO)
    small = [f for f in m["files"] if f.get("hashed") and f["size"] < 1_000_000]
    if not small or not vm.expand_path(small[0]["path"], ctx).is_file():
        pytest.skip("no small recorded file present on this host")
    m["files"] = [copy.deepcopy(small[0])]
    copy_path = tmp_path / "versions.yaml"
    copy_path.write_text(yaml.safe_dump(m))
    ok = vm.check_manifest(yaml.safe_load(copy_path.read_text()), ctx, sections=["files"])
    assert ok.failed == 0
    m["files"][0]["sha256"] = "f" * 64
    copy_path.write_text(yaml.safe_dump(m))
    bad = vm.check_manifest(yaml.safe_load(copy_path.read_text()), ctx, sections=["files"])
    assert bad.failed == 1 and bad.findings[0].status == "MISMATCH" and "sha256" in bad.findings[0].detail


def test_real_manifest_has_no_host_absolute_paths():
    real = REPO / "configs" / "versions.yaml"
    if not real.is_file():
        pytest.skip("configs/versions.yaml not generated on this host")
    text = real.read_text()
    assert str(REPO) not in text and str(Path.home()) not in text


def test_hash_limit_lists_big_files_by_size_only(tmp_path):
    ctx = _ctx(tmp_path, hash_limit=10)
    big = ctx.root / "big.pt"
    big.write_bytes(b"x" * 20)
    m = vm.build_manifest(ctx, envs={}, files=[("big", "big.pt", "checkpoint", "t")], hf_models=[],
                          env_query=lambda p, k: None, head_of=lambda p: None)
    rec = m["files"][0]
    assert rec["sha256"] is None and rec["hashed"] is False and rec["size"] == 20
    assert vm.check_manifest(m, ctx, sections=["files"]).failed == 0
    big.write_bytes(b"x" * 21)
    rep = vm.check_manifest(m, ctx, sections=["files"])
    assert rep.failed == 1 and "size 21 != 20" in rep.findings[0].detail


def test_fast_mode_skips_hash_but_checks_size(tmp_path):
    ctx = _ctx(tmp_path)
    (ctx.root / "w.pt").write_bytes(b"abc")
    m = vm.build_manifest(ctx, envs={}, files=[("w", "w.pt", "checkpoint", "t")], hf_models=[],
                          env_query=lambda p, k: None, head_of=lambda p: None)
    (ctx.root / "w.pt").write_bytes(b"abd")  # same size, different content
    assert vm.check_manifest(m, ctx, sections=["files"], fast=True).failed == 0
    assert vm.check_manifest(m, ctx, sections=["files"], fast=False).failed == 1
    (ctx.root / "w.pt").unlink()
    rep = vm.check_manifest(m, ctx, sections=["files"], fast=True)
    assert rep.findings[0].status == "MISSING"


def test_missing_file_at_write_time_is_recorded_and_informational(tmp_path):
    ctx = _ctx(tmp_path)
    m = vm.build_manifest(ctx, envs={}, files=[("gone", "nope.pt", "checkpoint", "t")], hf_models=[],
                          env_query=lambda p, k: None, head_of=lambda p: None)
    assert m["files"][0]["missing"] is True
    rep = vm.check_manifest(m, ctx, sections=["files"])
    assert rep.failed == 0 and rep.findings[0].status == "INFO"


def test_env_versions_and_vcs_pins_are_compared(tmp_path):
    ctx = _ctx(tmp_path)
    vcs = {"pyroki": {"url": "https://g/pyroki.git", "commit": "a" * 40}}
    m = vm.build_manifest(ctx, envs={"trajgen": ["torch", "numpy"], "dreamcontrol": ["torch"]}, files=[], hf_models=[],
                          env_query=lambda p, k: _fake_env(vcs=vcs) if "trajgen" in str(p) else None,
                          head_of=lambda p: None)
    assert m["envs"]["trajgen"]["present"] and not m["envs"]["dreamcontrol"]["present"]
    assert m["env_freeze"]["trajgen"] == ["torch==2.8.0", "numpy==1.26.4"]
    same = vm.check_manifest(m, ctx, sections=["envs", "env_freeze"],
                             env_query=lambda p, k: _fake_env(vcs=vcs) if "trajgen" in str(p) else None)
    assert same.failed == 0
    assert {f.key: f.status for f in same.findings}["envs/dreamcontrol"] == "INFO"
    drift = _fake_env(packages={"torch": "2.9.0", "numpy": "1.26.4"}, vcs={"pyroki": {"url": "u", "commit": "b" * 40}},
                      freeze=["torch==2.9.0", "numpy==1.26.4", "extra==1"])
    rep = vm.check_manifest(m, ctx, sections=["envs", "env_freeze"],
                            env_query=lambda p, k: drift if "trajgen" in str(p) else None)
    by_key = {f.key: f for f in rep.findings}
    assert by_key["envs/trajgen"].status == "MISMATCH"
    assert "torch 2.9.0!=2.8.0" in by_key["envs/trajgen"].detail and "pyroki@" in by_key["envs/trajgen"].detail
    assert by_key["env_freeze/trajgen"].detail == "changed torch 2.8.0->2.9.0; added extra==1"
    gone = vm.check_manifest(m, ctx, sections=["envs"], env_query=lambda p, k: None)
    assert {f.key: f.status for f in gone.findings}["envs/trajgen"] == "MISSING"


def test_upstream_pins_compared_with_checked_out_head(tmp_path):
    ctx = _ctx(tmp_path)
    pins = ctx.root / vm.PINS_FILE
    pins.parent.mkdir(parents=True)
    pins.write_text("# pins\nDreamControl https://g/DC.git " + "e" * 40 + "\n")
    m = vm.build_manifest(ctx, envs={}, files=[], hf_models=[], env_query=lambda p, k: None,
                          head_of=lambda p: "e" * 40)
    assert m["upstream"]["DreamControl"]["path"] == "submodules/DreamControl"
    assert vm.check_manifest(m, ctx, sections=["upstream"], head_of=lambda p: "e" * 40).failed == 0
    rep = vm.check_manifest(m, ctx, sections=["upstream"], head_of=lambda p: "d" * 40)
    assert rep.failed == 1 and "!= pin eeeeeeeeee" in rep.findings[0].detail


def _fake_hf(ctx: vm.Ctx, repo_id: str, rev: str, payload: bytes = b"weights") -> Path:
    base = ctx.hf_home / "hub" / ("models--" + repo_id.replace("/", "--"))
    (base / "refs").mkdir(parents=True, exist_ok=True)
    (base / "refs" / "main").write_text(rev)
    snap = base / "snapshots" / rev
    snap.mkdir(parents=True, exist_ok=True)
    (snap / "model.safetensors").write_bytes(payload)
    (snap / "config.json").write_text("{}")
    return snap


def test_hf_models_revision_and_files(tmp_path):
    ctx = _ctx(tmp_path)
    snap = _fake_hf(ctx, "org/m", "r1")
    m = vm.build_manifest(ctx, envs={}, files=[], hf_models=["org/m", "org/absent"],
                          env_query=lambda p, k: None, head_of=lambda p: None)
    rec = m["hf_models"]["org/m"]
    assert rec["revision"] == "r1" and len(rec["files"]) == 2
    assert all(f["path"].startswith("${HF_HOME}/hub/models--org--m/snapshots/r1/") for f in rec["files"])
    assert m["hf_models"]["org/absent"] == {"revision": None, "files": []}
    assert vm.check_manifest(m, ctx, sections=["hf_models"]).failed == 0
    (snap / "model.safetensors").write_bytes(b"weightz")
    rep = vm.check_manifest(m, ctx, sections=["hf_models"])
    assert rep.failed == 1 and rep.findings[0].key == "hf_models/org/m/model.safetensors"
    _fake_hf(ctx, "org/m", "r2")
    rep = vm.check_manifest(m, ctx, sections=["hf_models"])
    assert rep.findings[0].status == "MISMATCH" and "r2 != r1" in rep.findings[0].detail


def test_schema_mismatch_fails(tmp_path):
    rep = vm.check_manifest({"schema": "other/9"}, _ctx(tmp_path))
    assert rep.failed == 1 and rep.findings[0].key == "schema"


def test_cli_write_then_check_roundtrip(tmp_path, monkeypatch, capsys):
    root = tmp_path / "repo"
    (root / "assets" / "dreamcontrol" / "glove").mkdir(parents=True)
    (root / "assets" / "dreamcontrol" / "glove" / "our_vab_idx.pkl").write_bytes(b"idx")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    out = root / "configs" / "versions.yaml"
    assert vm.main(["--write", "--root", str(root)]) == 0
    m = yaml.safe_load(out.read_text())
    assert m["schema"] == vm.SCHEMA and not any(e["present"] for e in m["envs"].values())
    glove = [f for f in m["files"] if f["name"] == "glove_idx"][0]
    assert glove["size"] == 3 and glove["path"] == "assets/dreamcontrol/glove/our_vab_idx.pkl"
    assert vm.main(["--check", "--root", str(root)]) == 0
    assert "VERSIONS_CHECK: PASS" in capsys.readouterr().out
    (root / "assets" / "dreamcontrol" / "glove" / "our_vab_idx.pkl").write_bytes(b"IDX")
    assert vm.main(["--check", "--root", str(root), "--quiet"]) == 1
    text = capsys.readouterr().out
    assert "MISMATCH files/glove_idx" in text and "VERSIONS_CHECK: FAIL (1 mismatches" in text
