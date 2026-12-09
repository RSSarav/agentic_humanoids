"""Tests for scripts/tools/release_scan.py (P4-licence pre-release scan). CPU only, seconds; builds throwaway repos."""

from __future__ import annotations

import doctest
import importlib.util
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "tools" / "release_scan.py"
CONFIG = REPO / "configs" / "release_scan.yaml"

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs the git CLI")


def _load():
    spec = importlib.util.spec_from_file_location("release_scan", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod


rs = _load()
CFG = yaml.safe_load(CONFIG.read_text())
# fixture values assembled from parts so that scanning this repository does not flag its own tests
HOME = "/" + "home"
INTERNAL = "inter" + "nal/"


def _commit(repo: Path, files: dict[str, str | bytes], msg: str) -> None:
    for rel, content in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content if isinstance(content, bytes) else content.encode())
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.org",
                    "commit", "-qm", msg], check=True)


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    r = tmp_path / "r"
    subprocess.run(["git", "init", "-q", str(r)], check=True)
    fake_key = "sk-ant-" + "a1B2" * 8  # assembled so this test file itself does not match the rule
    _commit(r, {"src/a.py": f"KEY = '{fake_key}'\n", "docs/n.md": f"see {INTERNAL}Plans/x.md\n"}, "first")
    _commit(r, {"src/a.py": "KEY = None\n", "big.bin": b"\0" * (CFG["large_blob_bytes"] + 1),
                "docs/run.md": f"ssh gpubox-bob\ncd {HOME}/bob/repo\n"}, "second")
    (r / "cluster.env").write_text(f"HOST=gpubox-bob\nREPO={HOME}/bob/repo\n")
    return r


def test_committed_config_rules_compile():
    for name, rx in CFG["rules"].items():
        re.compile(rx)
    assert any(k.startswith("secret_") for k in CFG["rules"])
    assert CFG["large_blob_bytes"] <= CFG["max_text_blob_bytes"]


def test_history_scan_finds_removed_secret(repo: Path):
    cfg = dict(CFG, local_term_files=["cluster.env"])
    res = rs.scan_repo(repo, ["--all"], cfg)
    secret = [h for h in res.hits if h.rule == "secret_anthropic_key"]
    assert [(h.path, h.excerpt) for h in secret] == [("src/a.py", "sk-a...")]  # redacted, found in history
    assert res.n_secret == 1 and res.n_commits == 2
    rules = {h.rule for h in res.hits}
    assert {"internal_reference", "abs_home_path", "local_term"} <= rules
    assert [p for p, _ in res.large] == ["big.bin"]
    # local terms are reported by file:variable, never by value
    assert all("bob" not in h.excerpt for h in res.hits if h.rule == "local_term")
    # ... labelled by kind, so a user name and a host part can be told apart
    assert {h.excerpt for h in res.hits if h.rule == "local_term"} >= {
        "cluster.env:HOST[value]", "cluster.env:HOST[host-part1]", "cluster.env:REPO[value]"}
    assert res.term_files_loaded == ["cluster.env"] and res.term_files_missing == []
    assert len(res.revs) == 1 and res.revs[0][0].startswith("refs/heads/") and len(res.revs[0][1]) == 40
    assert res.committer_emails == {"t@example.org"} and res.names == {"t"}


def test_private_ipv4_rule_skips_version_pins_only():
    rx = re.compile(CFG["rules"]["private_ipv4"])
    ip = "10.1" + ".2.3"
    for text in (f"HOST={ip}", f"x={ip}", f"ip: {ip}", f"ROBOT_IP=192.168{'.1.5'}"):
        assert rx.search(text), text
    for text in (f"pkg=={ip}", f"v1.{ip}", "tensorrt==10.3" + ".7.77"):
        assert not rx.search(text), text


def test_missing_term_files_are_reported(repo: Path):
    res = rs.scan_repo(repo, ["HEAD"], dict(CFG, local_term_files=["cluster.env", "nope.env"]), tree_only=True)
    assert res.term_files_missing == ["nope.env"] and res.n_terms > 0
    out = "\n".join(rs.summarize(res, CFG))
    assert "missing: ['nope.env']" in out and "WARNING" in out


def test_tree_scan_skips_gitlinks_and_scans_tags(repo: Path):
    sub = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], check=True, capture_output=True,
                         text=True).stdout.strip()
    subprocess.run(["git", "-C", str(repo), "update-index", "--add", "--cacheinfo", f"160000,{sub},vendor/x"],
                   check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.org",
                    "commit", "-qm", "gitlink"], check=True)
    res = rs.scan_repo(repo, ["HEAD"], CFG, tree_only=True)  # must not raise on the gitlink
    assert res.n_blobs > 0
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.org",
                    "tag", "-a", "v0", "-m", f"see {INTERNAL}Notes"], check=True)
    res = rs.scan_repo(repo, ["--all"], CFG)
    assert res.n_tags == 1 and any(h.path == "tag:v0" and h.rule == "internal_reference" for h in res.hits)


def test_tree_scan_sees_only_current_files(repo: Path):
    res = rs.scan_repo(repo, ["HEAD"], CFG, tree_only=True)
    assert res.n_secret == 0 and res.n_commits == 0
    assert any(h.rule == "internal_reference" for h in res.hits)


def test_summary_and_exit_code(repo: Path, monkeypatch, capsys):
    monkeypatch.setattr(rs, "REPO", repo)
    shutil.copy(CONFIG, repo / "scan.yaml")
    assert rs.main(["--config", "scan.yaml", "--local-files"]) == 1  # a secret in history fails the run
    out = capsys.readouterr().out
    assert re.search(r"RELEASE_SCAN: secrets=1 hygiene=\d+ large=1", out)
    assert "revisions (" in out and "committer e-mails" in out
    js = repo / "out" / "scan.json"
    assert rs.main(["--config", "scan.yaml", "--tree", "--local-files", "--json", str(js)]) == 0
    data = json.loads(js.read_text())
    assert data["counts"]["secret_anthropic_key"]["hits"] == 0 and len(data["revs"][0][1]) == 40
    assert rs.main(["--config", "scan.yaml", "--tree", "--local-files"]) == 0


def test_doctests():
    res = doctest.testmod(rs, optionflags=doctest.ELLIPSIS)
    assert res.failed == 0 and res.attempted > 0
