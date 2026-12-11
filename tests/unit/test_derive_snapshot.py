"""Tests for ``scripts/eval/derive_snapshot.sh``: a code snapshot derived from an earlier one plus only the listed paths.

The script runs on a scratch fake repo under pytest's tmp dir: copies of ``snapshot_code.sh``, ``derive_snapshot.sh`` and
``run_m4_benchmarks.sh`` plus tiny ``src/ configs/ library/ scripts/ tests/ schemas/ pyproject.toml`` trees, committed to a local git
repo with the user's git config switched off. Nothing is written into this checkout. Pinned here:
  * the derived snapshot equals the base except the overlay paths, which equal the repository's; repository changes that are
    not listed stay out, and an overlaid directory replaces the base's directory entirely;
  * its name follows snapshot_code.sh's hash rule; ``SNAPSHOT.json`` adds ``base`` {id, hash} and ``overlay``; data links as
    snapshot_code.sh; a re-run reuses it unchanged;
  * a tampered or incomplete base, a path outside the code trees (or a whole tree, a missing path, ``..``) and a run from
    inside a snapshot are refused, leaving no partial dir;
  * the derived snapshot's ``run_m4_benchmarks.sh`` exports its own id as ``AH_CODE_SNAPSHOT``.

Run (CPU only, a few seconds):
    .envs/sonic/bin/python -m pytest -q tests/unit/test_derive_snapshot.py
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = {n: REPO / "scripts" / "eval" / n for n in ("snapshot_code.sh", "derive_snapshot.sh", "run_m4_benchmarks.sh")}
TREES = ["src", "configs", "library", "scripts", "tests", "schemas", "pyproject.toml"]
LINKS = ["assets", "submodules", ".envs", "runs", "logs", ".tmp", "internal", "docs", "services"]

pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or not all(shutil.which(t) for t in ("bash", "rsync", "sha256sum", "git", "diff")),
    reason="needs bash, rsync, GNU coreutils, diffutils and git (Linux)",
)

FILES = {
    "src/pkg/__init__.py": "X = 1\n",
    "src/pkg/api.py": "def f():\n    return 1\n",
    "configs/a.yaml": "config_version: 1\n",
    "library/sensors.yaml": "category: sensor\n",
    "configs/sub/keep.yaml": "keep: 1\n",
    "configs/sub/gone.yaml": "gone: 1\n",
    "scripts/lib.sh": "echo v1\n",
    "tests/test_x.py": "def test_x():\n    pass\n",
    "schemas/s.json": "{}\n",
    "pyproject.toml": "[project]\nname = 'fake'\n",
    ".gitignore": "/.snapshots/\n/runs/\n__pycache__/\n*.pyc\n",
    "runs/.keep": "",
}
# AH_PYTHON test double for run_m4_benchmarks.sh --plan (which execs it): prints what the launcher exported.
FAKE_PY = '#!/usr/bin/env bash\necho "AH_CODE_SNAPSHOT=${AH_CODE_SNAPSHOT-<unset>} AH_ROOT=${AH_ROOT}"\n'


def _env(**extra: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "AH_CODE_SNAPSHOT")}
    env |= {"GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid",
            "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.invalid"}  # fmt: skip
    return env | extra


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=cwd, env=_env(), check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    for rel, text in FILES.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    (root / "scripts" / "eval").mkdir(parents=True)
    for name, src in SCRIPTS.items():
        shutil.copy2(src, root / "scripts" / "eval" / name)
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "init")
    return root


def _run(script: Path, *args: str, **env: str) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(script), *args], cwd=script.parents[3], env=_env(**env), capture_output=True, text=True, timeout=60)


def _base(repo: Path) -> tuple[Path, dict]:
    r = _run(repo / "scripts" / "eval" / "snapshot_code.sh")
    assert r.returncode == 0, r.stderr
    snap = repo / r.stdout.strip()
    return snap, json.loads((snap / "SNAPSHOT.json").read_text())


def _derive(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return _run(repo / "scripts" / "eval" / "derive_snapshot.sh", *args)


def _files(root: Path) -> dict[str, bytes]:
    """Every copied file of a snapshot tree (the hash's file set): rel path -> bytes."""
    out = {}
    for t in TREES:
        p = root / t
        for q in [p] if p.is_file() else sorted(p.rglob("*")):
            rel = q.relative_to(root).as_posix()
            if q.is_file() and "__pycache__" not in rel.split("/") and not rel.endswith(".pyc"):
                out[rel] = q.read_bytes()
    return out


def _expected_hash(root: Path) -> str:
    """snapshot_code.sh's naming rule: sha256 of the C-sorted ``sha256sum`` lines of every copied file, first 12 hex."""
    f = _files(root)
    lines = "".join(f"{hashlib.sha256(f[r]).hexdigest()}  {r}\n" for r in sorted(f, key=str.encode))
    return hashlib.sha256(lines.encode()).hexdigest()[:12]


def _snapshots(repo: Path) -> list[str]:
    return sorted(p.name for p in (repo / ".snapshots").iterdir())


# ------------------------------------------------------------------------------------- the derived copy
def test_base_made_before_library_existed_still_derives(repo):
    """A base snapshot from before library/ joined the trees (no library/, hash over the other trees) is still a valid base;
    an overlay below library/ brings the catalogue in."""
    base, brec = _base(repo)
    shutil.rmtree(base / "library")
    h_old = _expected_hash(base)
    (base / "SNAPSHOT.json").write_text((base / "SNAPSHOT.json").read_text().replace(brec["hash"], h_old))
    r = _derive(repo, base.relative_to(repo).as_posix(), "src/pkg/__init__.py")
    assert r.returncode == 0, r.stderr
    snap = repo / r.stdout.strip()
    assert not (snap / "library").exists() and json.loads((snap / "SNAPSHOT.json").read_text())["trees"] == [t for t in TREES if t != "library"]
    (repo / "library" / "sensors.yaml").write_text("category: sensor\nlibrary_version: 2\n")  # (unchanged = the base's own copy)
    r = _derive(repo, base.relative_to(repo).as_posix(), "library/sensors.yaml")
    assert r.returncode == 0, r.stderr
    snap = repo / r.stdout.strip()
    assert (snap / "library" / "sensors.yaml").read_text() == "category: sensor\nlibrary_version: 2\n"
    assert json.loads((snap / "SNAPSHOT.json").read_text())["trees"] == TREES


def test_derived_snapshot_is_the_base_plus_only_the_overlay(repo):
    base, brec = _base(repo)
    (repo / "src" / "pkg" / "__init__.py").write_text("X = 2\n")             # listed: comes in
    (repo / "configs" / "post").mkdir()
    (repo / "configs" / "post" / "new.yaml").write_text("new: 1\n")           # listed (new directory): comes in
    (repo / "src" / "pkg" / "api.py").write_text("def f():\n    return 2\n")  # NOT listed: stays as in the base
    (repo / "scripts" / "lib.sh").write_text("echo v2\n")                     # NOT listed
    (repo / "tests" / "test_new.py").write_text("def test_n():\n    pass\n")  # NOT listed
    overlay = ["src/pkg/__init__.py", "configs/post/"]
    r = _derive(repo, base.relative_to(repo).as_posix(), *overlay)
    assert r.returncode == 0, r.stderr
    snap = repo / r.stdout.strip()
    h = _expected_hash(snap)
    assert r.stdout == f".snapshots/m4_{h}\n" and h != brec["hash"]
    rec = json.loads((snap / "SNAPSHOT.json").read_text())
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", rec.pop("created_utc"))
    assert rec == {"id": f"m4_{h}", "hash": h, "trees": TREES, "parent_git_sha": _git(repo, "rev-parse", "HEAD"), "parent_git_dirty": True,
                   "base": {"id": brec["id"], "hash": brec["hash"]}, "overlay": ["src/pkg/__init__.py", "configs/post"]}  # fmt: skip
    got, was, now = _files(snap), _files(base), _files(repo)
    listed = {"src/pkg/__init__.py", "configs/post/new.yaml"}
    assert set(got) == set(was) | listed
    assert {k for k in got if got[k] != was.get(k)} == listed and all(got[k] == now[k] for k in listed)
    assert got["src/pkg/api.py"] == was["src/pkg/api.py"] != now["src/pkg/api.py"] and "tests/test_new.py" not in got
    for d in LINKS:
        assert os.readlink(snap / d) == f"../../{d}"
    assert (snap / "runs").resolve() == (repo / "runs").resolve() and _snapshots(repo) == sorted([base.name, snap.name])


def test_overlaid_directory_replaces_the_base_directory(repo):
    base, _ = _base(repo)
    (repo / "configs" / "sub" / "gone.yaml").unlink()
    (repo / "configs" / "sub" / "added.yaml").write_text("added: 1\n")
    r = _derive(repo, base.relative_to(repo).as_posix(), "configs/sub")
    assert r.returncode == 0, r.stderr
    snap = repo / r.stdout.strip()
    assert sorted(p.name for p in (snap / "configs" / "sub").iterdir()) == ["added.yaml", "keep.yaml"]


def test_rerun_reuses_the_derived_snapshot_unchanged(repo):
    base, _ = _base(repo)
    (repo / "src" / "pkg" / "__init__.py").write_text("X = 3\n")
    args = (base.relative_to(repo).as_posix(), "src/pkg/__init__.py")
    first = _derive(repo, *args)
    snap = repo / first.stdout.strip()
    before = (snap / "SNAPSHOT.json").read_text(), (snap / "SNAPSHOT.json").stat().st_mtime_ns
    again = _derive(repo, *args)
    assert first.returncode == again.returncode == 0 and again.stdout == first.stdout
    assert ((snap / "SNAPSHOT.json").read_text(), (snap / "SNAPSHOT.json").stat().st_mtime_ns) == before
    assert _snapshots(repo) == sorted([base.name, snap.name])


# ------------------------------------------------------------------------------------- refusals
def test_tampered_base_is_refused(repo):
    base, _ = _base(repo)
    (base / "scripts" / "lib.sh").write_text("echo tampered\n")
    r = _derive(repo, base.relative_to(repo).as_posix(), "src/pkg/__init__.py")
    assert r.returncode == 1 and r.stdout == "" and "modified after it was made" in r.stderr
    assert _snapshots(repo) == [base.name]                                    # nothing new, no partial dir


def test_base_without_a_complete_record_is_refused(repo):
    base, _ = _base(repo)
    (base / "SNAPSHOT.json").write_text("{}\n")
    r = _derive(repo, base.relative_to(repo).as_posix(), "src/pkg/__init__.py")
    assert r.returncode == 1 and "records no snapshot id and hash" in r.stderr and _snapshots(repo) == [base.name]


@pytest.mark.parametrize("bad, why", [
    ("docs/x.md", "outside the snapshot trees"),
    ("runs/.keep", "outside the snapshot trees"),
    ("src", "not a whole tree"),
    ("pyproject.toml", "not a whole tree"),
    ("/etc/hostname", "repository-relative"),
    ("src/../configs/a.yaml", "'..' components"),
    ("src/pkg/missing.py", "does not exist"),
    ("src/pkg/x y.py", "repository-relative"),
])  # fmt: skip
def test_bad_overlay_paths_are_refused(repo, bad, why):
    base, _ = _base(repo)
    r = _derive(repo, base.relative_to(repo).as_posix(), "src/pkg/__init__.py", bad)
    assert r.returncode == 1 and r.stdout == "" and why in r.stderr, r.stderr
    assert _snapshots(repo) == [base.name]


def test_refuses_to_run_inside_a_snapshot(repo):
    base, _ = _base(repo)
    r = _run(base / "scripts" / "eval" / "derive_snapshot.sh", base.relative_to(repo).as_posix(), "src/pkg/__init__.py")
    assert r.returncode == 1 and "is itself a code snapshot" in r.stderr and not (base / ".snapshots").exists()


# ------------------------------------------------------------------------------------- launcher
def test_m4_launcher_in_the_derived_snapshot_exports_its_id(repo, tmp_path):
    base, brec = _base(repo)
    (repo / "src" / "pkg" / "__init__.py").write_text("X = 4\n")
    r = _derive(repo, base.relative_to(repo).as_posix(), "src/pkg/__init__.py")
    snap = repo / r.stdout.strip()
    rec = json.loads((snap / "SNAPSHOT.json").read_text())
    fake = tmp_path / "fakepy"
    fake.write_text(FAKE_PY)
    fake.chmod(0o755)
    p = subprocess.run(["bash", str(snap / "scripts" / "eval" / "run_m4_benchmarks.sh"), "--plan"],
                       env=_env(AH_PYTHON=str(fake), AH_CODE_SNAPSHOT="m4_stale"), capture_output=True, text=True, timeout=60)  # fmt: skip
    assert p.returncode == 0 and p.stdout.startswith(f"AH_CODE_SNAPSHOT={rec['id']} AH_ROOT="), p.stderr
    assert rec["id"] != brec["id"] and str(snap) in p.stdout
