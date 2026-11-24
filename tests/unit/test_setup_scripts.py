"""Tests for scripts/setup/ (issue 013/116): check_setup.sh and check_doc_paths.py. CPU only, no GPU, no installs."""

from __future__ import annotations

import doctest
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
CHECK_SETUP = REPO / "scripts" / "setup" / "check_setup.sh"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


cdp = _load("check_doc_paths", REPO / "scripts" / "setup" / "check_doc_paths.py")


def test_check_doc_paths_doctests():
    res = doctest.testmod(cdp)
    assert res.failed == 0 and res.attempted >= 6


def test_check_doc_paths_on_fake_repo(tmp_path, capsys):
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "ok.sh").write_text("")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "other.md").write_text("")
    (tmp_path / "docs" / "g.md").write_text(
        "Run `scripts/ok.sh` then `scripts/<name>.sh`.\n```bash\nscripts/ok.sh --out runs/x\nscripts/gone.sh\n```\n"
        "[o](other.md) [n](nope.md#a) [w](https://example.org) [s](#sec)\n")
    assert cdp.main(["--root", str(tmp_path), "docs/g.md"]) == 1
    out = capsys.readouterr().out.splitlines()
    assert out[:2] == ["MISSING docs/g.md:4 scripts/gone.sh", "MISSING docs/g.md:6 nope.md"]
    assert out[-1] == "DOC_PATHS: FAIL (2 missing; 3 paths, 2 links checked in 1 files)"
    assert cdp.main(["--root", str(tmp_path), "docs/none.md"]) == 2


@pytest.mark.parametrize("doc", ["README.md", "internal/Docs/REPRODUCE.md", "internal/Docs/LICENSES_AUDIT.md"])
def test_project_docs_reference_existing_paths(doc, capsys):
    if not (REPO / doc).is_file():
        pytest.skip(f"{doc} not present")
    assert cdp.main(["--root", str(REPO), doc]) == 0, capsys.readouterr().out


def test_check_setup_syntax_and_help():
    assert subprocess.run(["bash", "-n", str(CHECK_SETUP)], check=False).returncode == 0
    r = subprocess.run(["bash", str(CHECK_SETUP), "--help"], capture_output=True, text=True, check=False)
    assert r.returncode == 0 and "Clean-setup check (issue 013)" in r.stdout and "--gpu" in r.stdout
    r = subprocess.run(["bash", str(CHECK_SETUP), "--bogus"], capture_output=True, text=True, check=False)
    assert r.returncode == 2


def test_check_setup_fails_cleanly_on_an_empty_repo(tmp_path):
    """An empty AH_ROOT: required pieces are reported FAIL, the script still finishes with a verdict line."""
    shutil.copytree(REPO / "scripts" / "setup", tmp_path / "scripts" / "setup")
    env = {**os.environ, "AH_ROOT": str(tmp_path)}
    r = subprocess.run(["bash", str(tmp_path / "scripts" / "setup" / "check_setup.sh"), "--no-tests"],
                       capture_output=True, text=True, env=env, timeout=300, check=False)
    assert r.returncode == 1
    lines = r.stdout.splitlines()
    assert lines[-1].startswith("SETUP_CHECK: FAIL (")
    assert any(x.startswith("[FAIL] repo: missing:") for x in lines)
    assert any(x.startswith("[FAIL] env trajgen: missing .envs/trajgen") for x in lines)
    assert any(x.startswith("[WARN] env dreamcontrol: not built") for x in lines)
    assert (tmp_path / "logs" / "check_setup.log").read_text().splitlines()[-1] == lines[-1]
