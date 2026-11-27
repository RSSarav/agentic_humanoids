"""Repo-relative result paths from a code snapshot (``AH_ROOT`` = the snapshot, whose ``runs/`` is a symlink to the shared
outputs): API-1 (``motiongen.api._rel``, ``motiongen.service.config.repo_relative``), API-2 (``orchestrator.execute_skill._rel``)
and the eval worker (``eval.worker._rel``) record ``runs/...``, not an absolute path into the snapshot directory; paths
outside the repo stay absolute. Also API-1's ``git_sha`` from the snapshot's ``SNAPSHOT.json``. CPU only, any env."""

from __future__ import annotations

import json
from pathlib import Path

import pytest


def _api1(p):
    from agentic_humanoids.motiongen.api import _rel

    return _rel(Path(p))


def _service(p):
    from agentic_humanoids.motiongen.service.config import repo_relative

    return repo_relative(p)


def _api2(p):
    from agentic_humanoids.orchestrator.execute_skill import _rel

    return _rel(p)


def _worker(p):
    from agentic_humanoids.eval.worker import _rel

    return _rel(p)


RELS = pytest.mark.parametrize("rel", [_api1, _service, _api2, _worker], ids=["api1", "service", "api2", "worker"])


@pytest.fixture()
def snapshot(tmp_path, monkeypatch) -> dict[str, Path]:
    """``<tmp>/repo/runs`` (the shared outputs), ``<tmp>/snap`` with ``runs -> ../repo/runs`` and its own ``configs/``,
    ``<tmp>/elsewhere``; ``AH_ROOT`` points at the snapshot."""
    repo, snap, other = tmp_path / "repo", tmp_path / "snap", tmp_path / "elsewhere"
    (repo / "runs" / "M4_candidates" / "u" / "cand").mkdir(parents=True)
    (repo / "runs" / "M4_candidates" / "u" / "cand" / "motion.npz").write_bytes(b"")
    (snap / "configs").mkdir(parents=True)
    (snap / "runs").symlink_to(repo / "runs", target_is_directory=True)
    other.mkdir()
    monkeypatch.setenv("AH_ROOT", str(snap))
    return {"repo": repo, "snap": snap, "other": other}


@RELS
def test_path_under_the_snapshot_runs_symlink_is_repo_relative(snapshot, rel):
    p = snapshot["snap"] / "runs" / "M4_candidates" / "u" / "cand" / "motion.npz"
    assert not str(p.resolve()).startswith(str(snapshot["snap"].resolve()))   # the symlink leaves the snapshot
    assert rel(p) == "runs/M4_candidates/u/cand/motion.npz"
    assert rel(snapshot["snap"] / "configs" / "x.yaml") == "configs/x.yaml"   # a real snapshot tree


@RELS
def test_path_outside_the_repo_stays_absolute(snapshot, rel):
    for p in (snapshot["other"] / "m.npz", snapshot["snap"] / "runs" / ".." / ".." / "elsewhere" / "m.npz"):
        out = rel(p)
        assert Path(out).is_absolute() and Path(out).resolve() == p.resolve(), (p, out)


@RELS
def test_resolved_fallback_for_a_symlinked_root(snapshot, rel, monkeypatch):
    """A path given through the physical location of a symlinked root still comes back repo-relative."""
    link = snapshot["snap"].parent / "snap_link"
    link.symlink_to(snapshot["snap"], target_is_directory=True)
    monkeypatch.setenv("AH_ROOT", str(link))
    assert rel(snapshot["snap"] / "configs" / "x.yaml") == "configs/x.yaml"


@RELS
def test_normal_checkout_unchanged(rel, monkeypatch):
    monkeypatch.delenv("AH_ROOT", raising=False)
    from agentic_humanoids.motiongen.config import repo_root

    assert rel(repo_root() / "runs" / "motiongen" / "requests" / "r1" / "motion.npz") == "runs/motiongen/requests/r1/motion.npz"
    assert rel("/elsewhere/motion.npz") == "/elsewhere/motion.npz"


def test_api1_motion_path_of_a_candidate_set_written_from_a_snapshot(snapshot):
    """The CAND flow: a relative ``options.out_dir`` resolved against the snapshot root (``resolve_path``)."""
    from agentic_humanoids.motiongen.api import _rel
    from agentic_humanoids.motiongen.config import resolve_path

    out = resolve_path("runs/M4_candidates/z1.00_y-0.20_d0.30__g0") / "cand_z1.00_y-0.20_d0.30__g0" / "motion.npz"
    assert _rel(out) == "runs/M4_candidates/z1.00_y-0.20_d0.30__g0/cand_z1.00_y-0.20_d0.30__g0/motion.npz"


def test_api1_git_sha_comes_from_the_snapshot_marker(snapshot):
    from agentic_humanoids.motiongen.api import _git_sha

    assert _git_sha() is None                                        # snapshot without git metadata or marker
    marker = {"id": "m4_0123456789ab", "hash": "0123456789ab", "trees": ["src", "configs", "scripts", "tests", "schemas",
              "pyproject.toml"], "parent_git_sha": "f" * 40, "parent_git_dirty": True, "created_utc": "2026-01-01T00:00:00Z"}  # fmt: skip
    (snapshot["snap"] / "SNAPSHOT.json").write_text(json.dumps(marker))
    assert _git_sha() == "f" * 40
    (snapshot["snap"] / "SNAPSHOT.json").write_text(json.dumps({**marker, "parent_git_sha": None}))
    assert _git_sha() is None
    (snapshot["snap"] / "SNAPSHOT.json").write_text("{not json")     # unreadable marker: the checkout's git (none here)
    assert _git_sha() is None
