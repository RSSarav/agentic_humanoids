"""Tests for the benchmark code snapshot (``scripts/eval/snapshot_code.sh``) and the provenance read from it.

The script runs on a scratch fake repo under pytest's tmp dir: copies of ``snapshot_code.sh`` and ``run_m4_benchmarks.sh``
plus tiny ``src/ configs/ library/ scripts/ tests/ schemas/ pyproject.toml`` trees, committed to a local git repo with the user's git
config switched off. Nothing is written into this checkout. Pinned here:
  * the name hashes EVERY copied tree: a scripts/-, tests/-, schemas/- or pyproject.toml-only change gives a new snapshot;
  * ``SNAPSHOT.json`` (id, hash, trees, parent git HEAD + dirty flag, created_utc) and the ``../../<dir>`` data links;
  * a complete, unmodified snapshot is reused; anything else at its path is refused and left as it was;
  * a failed, raced, edited-while-copied or interrupted build leaves no ``.partial`` directory;
  * the snapshot's ``run_m4_benchmarks.sh`` exports ``AH_CODE_SNAPSHOT`` (unset outside a snapshot);
  * ``common.runs.code_snapshot`` / ``code_snapshot_id`` / ``git_info``, ``RunContext`` and the sweep run-dir manifest read
    the snapshot record instead of asking git (which answers for the parent's current worktree).

Run (CPU only, a few seconds):
    .envs/sonic/bin/python -m pytest -q tests/unit/test_code_snapshot.py
Expected output (last line):
    NN passed in X.XXs
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from agentic_humanoids.common import runs as R
from agentic_humanoids.eval import rundir

REPO = Path(__file__).resolve().parents[2]
SNAPSHOT_SH = REPO / "scripts" / "eval" / "snapshot_code.sh"
M4_SH = REPO / "scripts" / "eval" / "run_m4_benchmarks.sh"
TREES = ["src", "configs", "library", "scripts", "tests", "schemas", "pyproject.toml"]
LINKS = ["assets", "submodules", ".envs", "runs", "logs", ".tmp", "internal", "docs", "services"]
REAL_RSYNC = shutil.which("rsync")

pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or not all(shutil.which(t) for t in ("bash", "rsync", "sha256sum", "git")),
    reason="needs bash, rsync, GNU coreutils and git (Linux)",
)

FILES = {
    "src/pkg/__init__.py": "X = 1\n",
    "src/pkg/__pycache__/mod.cpython-311.pyc": "cache",  # neither hashed nor copied
    "src/pkg/stale.pyc": "cache",
    "configs/a.yaml": "config_version: 1\n",
    "library/sensors.yaml": "category: sensor\n",
    "scripts/lib.sh": "echo v1\n",
    "tests/test_x.py": "def test_x():\n    pass\n",
    "schemas/s.json": "{}\n",
    "pyproject.toml": "[project]\nname = 'fake'\n",
    ".gitignore": "/.snapshots/\n/runs/\n__pycache__/\n*.pyc\n",
    "runs/.keep": "",
}

# rsync test double (first on PATH): runs the real rsync, then misbehaves as FAKE_RSYNC_MODE says.
FAKE_RSYNC = r"""#!/usr/bin/env bash
dest="${@: -1}"; part="${dest%/}"; snap="${part%.partial.*}"
[[ "${FAKE_RSYNC_MODE}" == edit_first ]] && printf 'echo edited\n' > scripts/lib.sh
"${REAL_RSYNC}" "$@" || exit $?
case "${FAKE_RSYNC_MODE}" in
  fail) exit 23 ;;
  hang) touch "${FAKE_RSYNC_MARK}"; sleep 60 ;;
  race_complete) cp -a "${part}" "${snap}"; h="${snap##*/m4_}"
                 for d in ${FAKE_LINKS}; do ln -s "../../${d}" "${snap}/${d}"; done
                 printf '{"id": "m4_%s", "hash": "%s", "by": "racer"}\n' "${h}" "${h}" > "${snap}/SNAPSHOT.json" ;;
  race_incomplete) mkdir -p "${snap}"; touch "${snap}/junk" ;;
esac
"""

# AH_PYTHON test double for run_m4_benchmarks.sh --plan (which execs it): prints what the launcher exported.
FAKE_PY = '#!/usr/bin/env bash\necho "AH_CODE_SNAPSHOT=${AH_CODE_SNAPSHOT-<unset>} AH_ROOT=${AH_ROOT}"\n'


def _env(**extra: str) -> dict[str, str]:
    """os.environ without git overrides and the user's git config, plus ``extra``."""
    env = {k: v for k, v in os.environ.items() if k not in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "AH_CODE_SNAPSHOT")}
    env |= {"GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid",
            "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.invalid"}  # fmt: skip
    return env | extra


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=cwd, env=_env(), check=True, capture_output=True, text=True).stdout.strip()


def _make_repo(root: Path, *, git: bool = True) -> Path:
    for rel, text in FILES.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    (root / "scripts" / "eval").mkdir(parents=True)
    shutil.copy2(SNAPSHOT_SH, root / "scripts" / "eval" / "snapshot_code.sh")
    shutil.copy2(M4_SH, root / "scripts" / "eval" / "run_m4_benchmarks.sh")
    if git:
        _git(root, "init", "-q")
        _git(root, "add", "-A")
        _git(root, "commit", "-qm", "init")
    return root


def _expected_hash(root: Path) -> str:
    """The naming scheme re-implemented: sha256 of the C-sorted ``sha256sum`` lines of every copied file, first 12 hex."""
    rels = []
    for t in TREES:
        p = root / t
        for q in [p] if p.is_file() else sorted(p.rglob("*")):
            rel = q.relative_to(root).as_posix()
            if q.is_file() and not q.is_symlink() and "__pycache__" not in rel.split("/")[:-1] and not rel.endswith(".pyc"):
                rels.append(rel)
    lines = "".join(f"{hashlib.sha256((root / r).read_bytes()).hexdigest()}  {r}\n" for r in sorted(rels, key=str.encode))
    return hashlib.sha256(lines.encode()).hexdigest()[:12]


def _snapshot(repo: Path, *, script: Path | None = None, **env: str) -> subprocess.CompletedProcess:
    script = script or repo / "scripts" / "eval" / "snapshot_code.sh"
    return subprocess.run(["bash", str(script)], cwd=repo.parent, env=_env(**env), capture_output=True, text=True, timeout=60)


def _ok(repo: Path, **env: str) -> tuple[Path, dict]:
    r = _snapshot(repo, **env)
    assert r.returncode == 0, r.stderr
    snap = repo / r.stdout.strip()
    return snap, json.loads((snap / "SNAPSHOT.json").read_text())


def _partials(repo: Path) -> list[str]:
    return sorted(p.name for p in (repo / ".snapshots").glob("*.partial.*")) if (repo / ".snapshots").exists() else []


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    return _make_repo(tmp_path / "repo")


@pytest.fixture
def fake_rsync(tmp_path: Path) -> dict[str, str]:
    """Env that puts the rsync test double first on PATH (pass FAKE_RSYNC_MODE on top)."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "rsync").write_text(FAKE_RSYNC)
    (bindir / "rsync").chmod(0o755)
    return {"PATH": f"{bindir}{os.pathsep}{os.environ['PATH']}", "REAL_RSYNC": REAL_RSYNC or "rsync", "FAKE_LINKS": " ".join(LINKS)}


# ------------------------------------------------------------------------------------- layout + record
def test_snapshot_record_links_and_hash_over_every_tree(repo):
    r = _snapshot(repo)
    h = _expected_hash(repo)
    assert r.returncode == 0 and r.stdout == f".snapshots/m4_{h}\n", r.stderr
    snap = repo / ".snapshots" / f"m4_{h}"
    rec = json.loads((snap / "SNAPSHOT.json").read_text())
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", rec.pop("created_utc"))
    assert rec == {"id": f"m4_{h}", "hash": h, "trees": TREES, "parent_git_sha": _git(repo, "rev-parse", "HEAD"),
                   "parent_git_dirty": False}  # fmt: skip
    for d in LINKS:
        assert os.readlink(snap / d) == f"../../{d}"
    assert (snap / "runs").resolve() == (repo / "runs").resolve()
    for rel in FILES:
        if rel.startswith(tuple(TREES)) and "pycache" not in rel and not rel.endswith(".pyc"):
            assert (snap / rel).read_text() == FILES[rel]
    assert not list(snap.rglob("__pycache__")) and not list(snap.rglob("*.pyc"))
    assert (snap / "scripts" / "eval" / "snapshot_code.sh").is_file() and _partials(repo) == []


def test_unchanged_tree_reuses_the_snapshot_without_rewriting_it(repo):
    snap, _ = _ok(repo)
    before = (snap / "SNAPSHOT.json").read_text(), (snap / "SNAPSHOT.json").stat().st_mtime_ns
    r = _snapshot(repo)
    assert r.returncode == 0 and repo / r.stdout.strip() == snap
    assert ((snap / "SNAPSHOT.json").read_text(), (snap / "SNAPSHOT.json").stat().st_mtime_ns) == before
    assert [p.name for p in (repo / ".snapshots").iterdir()] == [snap.name]


@pytest.mark.parametrize("rel", ["library/sensors.yaml", "scripts/lib.sh", "tests/test_x.py", "schemas/s.json", "pyproject.toml"])
def test_change_outside_src_and_configs_gives_a_new_snapshot(repo, rel):
    """The bug this guards: the name hashed src/ + configs/ only, so a scripts/-only fix silently reused the old copy."""
    old, _ = _ok(repo)
    (repo / rel).write_text(FILES[rel] + "\n# v2\n")
    new, rec = _ok(repo)
    assert new != old and rec["hash"] == _expected_hash(repo)
    assert (new / rel).read_text() == (repo / rel).read_text() != (old / rel).read_text()
    assert rec["parent_git_dirty"] is True and _partials(repo) == []


# ------------------------------------------------------------------------------------- refusals
def test_existing_dir_without_record_is_refused(repo):
    snap = repo / ".snapshots" / f"m4_{_expected_hash(repo)}"
    snap.mkdir(parents=True)
    r = _snapshot(repo)
    assert r.returncode == 1 and r.stdout == "" and "has no SNAPSHOT.json" in r.stderr
    assert list(snap.iterdir()) == [] and _partials(repo) == []


def test_existing_dir_with_mismatching_record_is_refused(repo):
    h = _expected_hash(repo)
    snap = repo / ".snapshots" / f"m4_{h}"
    snap.mkdir(parents=True)
    (snap / "SNAPSHOT.json").write_text(json.dumps({"id": f"m4_{h}", "hash": "0" * 12}))
    r = _snapshot(repo)
    assert r.returncode == 1 and r.stdout == "" and f"records hash '{'0' * 12}', not {h}" in r.stderr
    assert sorted(p.name for p in snap.iterdir()) == ["SNAPSHOT.json"] and _partials(repo) == []


def test_snapshot_modified_after_it_was_made_is_refused(repo):
    snap, _ = _ok(repo)
    (snap / "scripts" / "lib.sh").write_text("echo tampered\n")
    r = _snapshot(repo)
    assert r.returncode == 1 and "modified after it was made" in r.stderr
    assert (snap / "scripts" / "lib.sh").read_text() == "echo tampered\n"  # never overwritten


@pytest.mark.parametrize("damage", ["missing_link", "real_dir", "symlinked_snapshot"])
def test_snapshot_with_broken_links_is_refused(repo, tmp_path, damage):
    """A missing data link would make a launch write runs/ or logs/ into the snapshot instead of the repo."""
    snap, _ = _ok(repo)
    if damage == "missing_link":
        (snap / "runs").unlink()
    elif damage == "real_dir":
        (snap / "logs").unlink()
        (snap / "logs").mkdir()
    else:
        moved = tmp_path / "elsewhere"
        snap.rename(moved)
        snap.symlink_to(moved, target_is_directory=True)
    r = _snapshot(repo)
    assert r.returncode == 1 and r.stdout == "" and ("is not the link" in r.stderr or "is a symlink" in r.stderr), r.stderr


def test_refuses_to_run_inside_a_snapshot(repo):
    snap, _ = _ok(repo)
    r = _snapshot(repo, script=snap / "scripts" / "eval" / "snapshot_code.sh")
    assert r.returncode == 1 and "is itself a code snapshot" in r.stderr and not (snap / ".snapshots").exists()


# ------------------------------------------------------------------------------------- atomic build
def test_failed_copy_leaves_no_partial(repo, fake_rsync):
    r = _snapshot(repo, FAKE_RSYNC_MODE="fail", **fake_rsync)
    assert r.returncode == 1 and "copying the code" in r.stderr
    assert list((repo / ".snapshots").iterdir()) == []


def test_tree_edited_during_the_copy_is_refused(repo, fake_rsync):
    r = _snapshot(repo, FAKE_RSYNC_MODE="edit_first", **fake_rsync)
    assert r.returncode == 1 and "changed while it was copied" in r.stderr
    assert list((repo / ".snapshots").iterdir()) == []


def test_race_with_a_complete_snapshot_reuses_it(repo, fake_rsync):
    """Another run published the same hash while this one was copying: reuse it, keep its record, drop the partial."""
    r = _snapshot(repo, FAKE_RSYNC_MODE="race_complete", **fake_rsync)
    snap = repo / ".snapshots" / f"m4_{_expected_hash(repo)}"
    assert r.returncode == 0 and repo / r.stdout.strip() == snap, r.stderr
    assert json.loads((snap / "SNAPSHOT.json").read_text())["by"] == "racer" and _partials(repo) == []


def test_race_with_an_incomplete_dir_is_refused(repo, fake_rsync):
    r = _snapshot(repo, FAKE_RSYNC_MODE="race_incomplete", **fake_rsync)
    snap = repo / ".snapshots" / f"m4_{_expected_hash(repo)}"
    assert r.returncode == 1 and "has no SNAPSHOT.json" in r.stderr
    assert sorted(p.name for p in snap.iterdir()) == ["junk"] and _partials(repo) == []


def test_interrupted_build_leaves_no_partial(repo, fake_rsync, tmp_path):
    mark = tmp_path / "copying"
    script = repo / "scripts" / "eval" / "snapshot_code.sh"
    env = _env(FAKE_RSYNC_MODE="hang", FAKE_RSYNC_MARK=str(mark), **fake_rsync)
    p = subprocess.Popen(["bash", str(script)], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
    try:
        deadline = time.monotonic() + 30
        while not mark.exists():
            assert p.poll() is None and time.monotonic() < deadline, "the build did not reach the copy"
            time.sleep(0.05)
        assert len(_partials(repo)) == 1  # the build was in progress
        os.killpg(p.pid, signal.SIGTERM)
        p.communicate(timeout=30)
    finally:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
    assert p.returncode in (1, 143) and list((repo / ".snapshots").iterdir()) == []  # 143: the TERM trap ran


# ------------------------------------------------------------------------------------- parent git provenance
def test_tree_inside_another_repo_records_null_git(tmp_path):
    """Without its own .git, git would answer for the enclosing repo: the record says null instead."""
    outer = tmp_path / "outer"
    outer.mkdir()
    (outer / "f").write_text("x\n")
    _git(outer, "init", "-q")
    _git(outer, "add", "-A")
    _git(outer, "commit", "-qm", "outer")
    _, rec = _ok(_make_repo(outer / "inner", git=False))
    assert rec["parent_git_sha"] is None and rec["parent_git_dirty"] is None


# ------------------------------------------------------------------------------------- launcher
def test_m4_launcher_exports_the_snapshot_id(repo, tmp_path):
    snap, rec = _ok(repo)
    fake = tmp_path / "fakepy"
    fake.write_text(FAKE_PY)
    fake.chmod(0o755)

    def plan(root: Path) -> subprocess.CompletedProcess:
        script = root / "scripts" / "eval" / "run_m4_benchmarks.sh"
        env = _env(AH_PYTHON=str(fake), AH_CODE_SNAPSHOT="m4_stale")
        return subprocess.run(["bash", str(script), "--plan"], env=env, capture_output=True, text=True, timeout=60)

    r = plan(snap)
    assert r.returncode == 0 and r.stdout.startswith(f"AH_CODE_SNAPSHOT={rec['id']} AH_ROOT="), r.stderr
    r = plan(repo)
    assert r.returncode == 0 and r.stdout.startswith("AH_CODE_SNAPSHOT=<unset> AH_ROOT="), r.stderr
    (snap / "SNAPSHOT.json").write_text("{}\n")
    r = plan(snap)
    assert r.returncode == 2 and r.stdout == "" and 'no "id"' in r.stderr


# ------------------------------------------------------------------------------------- Python readers
@pytest.fixture
def snap_env(repo, monkeypatch):
    """A snapshot of ``repo`` and a NEW parent commit after it (git asked inside the snapshot now answers that one)."""
    snap, rec = _ok(repo)
    (repo / "scripts" / "lib.sh").write_text("echo v3\n")
    _git(repo, "commit", "-qam", "v3")
    head = _git(repo, "rev-parse", "HEAD")
    assert _git(snap, "rev-parse", "HEAD") == head != rec["parent_git_sha"]
    for k, v in _env().items():
        if k.startswith("GIT_"):
            monkeypatch.setenv(k, v)
    for k in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "AH_CODE_SNAPSHOT"):
        monkeypatch.delenv(k, raising=False)
    return snap, rec, head


def test_code_snapshot_and_git_info_read_the_record_not_git(repo, snap_env, monkeypatch):
    snap, rec, head = snap_env
    monkeypatch.setenv("AH_ROOT", str(snap))
    assert R.code_snapshot() == rec and R.code_snapshot_id() == rec["id"]
    assert R.git_info() == {"git_sha": rec["parent_git_sha"], "git_dirty": False}
    monkeypatch.setenv("AH_CODE_SNAPSHOT", "m4_" + "a" * 12)
    assert R.code_snapshot_id() == "m4_" + "a" * 12 and R.code_snapshot_id(snap) == rec["id"]
    monkeypatch.delenv("AH_CODE_SNAPSHOT")
    monkeypatch.setenv("AH_ROOT", str(repo))
    assert R.code_snapshot() is None and R.code_snapshot_id() is None
    assert R.git_info() == {"git_sha": head, "git_dirty": False}
    assert R.git_info(repo / "src") == {"git_sha": None, "git_dirty": None}  # not the work-tree top level


def test_unreadable_record_is_still_a_snapshot(tmp_path):
    (tmp_path / "SNAPSHOT.json").write_text("not json")
    assert R.code_snapshot(tmp_path) == {} and R.code_snapshot_id(tmp_path) is None
    assert R.git_info(tmp_path) == {"git_sha": None, "git_dirty": None}


def test_run_context_manifest_records_the_snapshot(snap_env, monkeypatch, tmp_path):
    snap, rec, _ = snap_env
    monkeypatch.setenv("AH_ROOT", str(snap))
    with R.RunContext("exp", runs_root=tmp_path / "runs") as run:
        pass
    m = json.loads((run.dir / "manifest.json").read_text())
    assert set(R.MANIFEST_KEYS) <= set(m)
    assert (m["code_snapshot"], m["git_sha"], m["git_dirty"]) == (rec["id"], rec["parent_git_sha"], False)


def test_sweep_run_dir_provenance_records_the_snapshot(repo, snap_env, monkeypatch, tmp_path):
    snap, rec, head = snap_env

    def manifest(run_id: str) -> dict:
        rundir._provenance.cache_clear()
        return rundir.read_json(rundir.start_run(tmp_path / "exp", run_id, {}, "h") / "manifest.json")

    try:
        monkeypatch.setenv("AH_ROOT", str(snap))
        m = manifest("r1")
        assert (m["code_snapshot"], m["git_sha"], m["git_dirty"]) == (rec["id"], rec["parent_git_sha"], False)
        monkeypatch.setenv("AH_ROOT", str(repo))
        m = manifest("r2")
        assert (m["code_snapshot"], m["git_sha"], m["git_dirty"]) == (None, head, False)
        monkeypatch.setenv("AH_CODE_SNAPSHOT", rec["id"])  # what the snapshot's launcher exports to its workers
        assert manifest("r3")["code_snapshot"] == rec["id"]
    finally:
        rundir._provenance.cache_clear()
