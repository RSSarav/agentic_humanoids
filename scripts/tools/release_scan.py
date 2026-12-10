#!/usr/bin/env python3
"""Pre-release scan of the git history: secrets, host names, absolute paths, ``internal/`` references, large blobs.

Reads every blob reachable from the given revisions once (``git rev-list --objects``), matches text blobs line by
line against the regex rules in ``configs/release_scan.yaml``, and also searches for the literal values found in the
git-ignored local files listed there (``configs/cluster.env``, ``configs/real/hosts.env``: ssh aliases, user names,
checkout paths). Commit messages and author e-mails are scanned too. Nothing is modified: it never rewrites history.
Matched values are redacted in the output; local-file terms are reported by variable name only.

Usage (from the repository root; any Python >= 3.10 with PyYAML)::

    python3 scripts/tools/release_scan.py                       # all refs (local + remote branches)
    python3 scripts/tools/release_scan.py --revs origin/main    # history of what main would publish
    python3 scripts/tools/release_scan.py --tree                # only the files at HEAD (a fresh clone)
    python3 scripts/tools/release_scan.py --json logs/release_scan.json
    python3 scripts/tools/release_scan.py --local-files /abs/path/of/main/checkout/configs/cluster.env  # from a worktree

Example output (last lines)::

    rule secret_private_key                0 hits
    rule abs_home_path                     3 hits in 2 files
    large blobs (>= 1048576 B): 4
    RELEASE_SCAN: secrets=0 hygiene=31 large=4

Exit code: 0 if no ``secret_*`` rule matched, 1 otherwise (hygiene hits never fail the run).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = "configs/release_scan.yaml"


@dataclass
class Hit:
    """One match: rule, where it was found and a redacted excerpt.

    >>> Hit("abs_home_path", "docs/a.md", 3, "/Use...").rule
    'abs_home_path'
    """

    rule: str
    path: str
    line: int
    excerpt: str


@dataclass
class ScanResult:
    """All hits plus the large blobs, with summary counters.

    >>> r = ScanResult(hits=[Hit("secret_x", "a", 1, "abcd...")])
    >>> (r.n_secret, r.n_hygiene)
    (1, 0)
    """

    hits: list[Hit] = field(default_factory=list)
    large: list[tuple[str, int]] = field(default_factory=list)
    n_blobs: int = 0
    n_commits: int = 0
    author_emails: set[str] = field(default_factory=set)

    @property
    def n_secret(self) -> int:
        return sum(1 for h in self.hits if h.rule.startswith("secret_"))

    @property
    def n_hygiene(self) -> int:
        return len(self.hits) - self.n_secret


def redact(value: str, keep: int) -> str:
    """Keep the first ``keep`` characters of a matched value.

    >>> redact("sk-ant-abcdefghijkl", 4)
    'sk-a...'
    >>> redact("abc", 4)
    'abc'
    """
    return value if len(value) <= keep else value[:keep] + "..."


def local_terms(root: Path, files: list[str], min_chars: int) -> dict[str, str]:
    """Literal terms from ``KEY=VALUE`` lines of git-ignored local files; returns ``{term: "file:KEY"}``.

    A ``user@host`` value yields the whole value, the user and the host; a host or ssh alias (no ``/``) also
    yields its ``-``/``.``-separated parts; a path yields the path and its component after ``home``/``Users``.
    Missing files are skipped.

    >>> import tempfile
    >>> d = Path(tempfile.mkdtemp()); _ = (d / "c.env").write_text("H=alice@box1\\nR=/home/alice/repo\\n# X=y\\n")
    >>> sorted(local_terms(d, ["c.env"], 4).items())
    [('/home/alice/repo', 'c.env:R'), ('alice', 'c.env:H'), ('alice@box1', 'c.env:H'), ('box1', 'c.env:H')]
    >>> _ = (d / "a.env").write_text("HOST=gpubox-bob\\n")
    >>> sorted(local_terms(d, ["a.env"], 4))
    ['gpubox', 'gpubox-bob']
    """
    terms: dict[str, str] = {}
    for rel in files:
        path = root / rel
        if not path.is_file():
            continue
        for raw in path.read_text().splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = (s.strip().strip("'\"") for s in line.split("=", 1))
            cands = [value]
            if "@" in value:
                cands += value.split("@", 1)
            if "/" in value:
                parts = [p for p in value.split("/") if p]
                cands += [parts[i + 1] for i, p in enumerate(parts[:-1]) if p in ("home", "Users")]
            else:
                cands += re.split(r"[-.@]", value)
            for c in cands:
                if len(c) >= min_chars:
                    terms.setdefault(c, f"{Path(rel).name}:{key}")
    return terms


def scan_text(text: str, path: str, rules: dict[str, re.Pattern[str]], terms: dict[str, str],
              keep: int) -> list[Hit]:
    """Match one text against the regex rules and the literal local terms.

    >>> rules = {"abs_home_path": re.compile(r"/home/[a-z]+")}
    >>> [(h.rule, h.line, h.excerpt) for h in scan_text("x\\ncd /home/bob", "f", rules, {"box1": "c.env:H"}, 4)]
    [('abs_home_path', 2, '/hom...')]
    >>> [(h.rule, h.excerpt) for h in scan_text("ssh box1", "f", {}, {"box1": "c.env:H"}, 4)]
    [('local_term', 'c.env:H')]
    """
    hits: list[Hit] = []
    for i, line in enumerate(text.splitlines(), 1):
        for name, rx in rules.items():
            for m in rx.finditer(line):
                hits.append(Hit(name, path, i, redact(m.group(0), keep)))
        for term, origin in terms.items():
            if term in line:
                hits.append(Hit("local_term", path, i, origin))
    return hits


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True,
                          text=True, errors="replace").stdout


def _blobs(root: Path, revs: list[str], tree_only: bool = False) -> list[tuple[str, str, int]]:
    """``(sha, path, size)`` of every blob reachable from ``revs`` (first path seen per blob).

    ``tree_only``: only the files of the single revision ``revs[0]`` (``git ls-tree -r``), no history.
    """
    paths: dict[str, str] = {}
    if tree_only:
        for row in _git(root, "ls-tree", "-r", revs[0]).splitlines():
            meta, _, path = row.partition("\t")
            paths.setdefault(meta.split()[2], path)
    else:
        for row in _git(root, "rev-list", "--objects", *revs).splitlines():
            sha, _, path = row.partition(" ")
            if path and sha not in paths:
                paths[sha] = path
    if not paths:
        return []
    out = subprocess.run(["git", "-C", str(root), "cat-file", "--batch-check=%(objectname) %(objecttype) %(objectsize)"],
                         input="\n".join(paths), check=True, capture_output=True, text=True).stdout
    blobs = []
    for row in out.splitlines():
        sha, kind, size = row.split()
        if kind == "blob":
            blobs.append((sha, paths[sha], int(size)))
    return blobs


def scan_repo(root: Path, revs: list[str], cfg: dict, tree_only: bool = False) -> ScanResult:
    """Scan blobs and commit messages reachable from ``revs``; ``cfg`` is ``configs/release_scan.yaml`` loaded.

    ``tree_only=True`` scans only the files of ``revs[0]`` (what a fresh clone shows), not history or messages.

    >>> import tempfile
    >>> d = Path(tempfile.mkdtemp()); _ = subprocess.run(["git", "init", "-q", str(d)], check=True)
    >>> _ = (d / "a.txt").write_text("key = '" + "AKIA" + "ABCDEFGHIJKLMNOP'\\n")  # split: no match in this file
    >>> _ = subprocess.run(["git", "-C", str(d), "add", "."], check=True)
    >>> _ = subprocess.run(["git", "-C", str(d), "-c", "user.name=t", "-c", "user.email=t@example.org",
    ...                     "commit", "-qm", "init"], check=True)
    >>> cfg = {"rules": {"secret_aws_access_key": r"\\bAKIA[0-9A-Z]{16}\\b"}, "redact_keep": 4}
    >>> r = scan_repo(d, ["--all"], cfg)
    >>> [(h.rule, h.path, h.excerpt) for h in r.hits], r.n_blobs, r.n_commits
    ([('secret_aws_access_key', 'a.txt', 'AKIA...')], 1, 1)
    >>> scan_repo(d, ["HEAD"], cfg, tree_only=True).n_commits
    0
    """
    keep = int(cfg.get("redact_keep", 4))
    rules = {k: re.compile(v) for k, v in cfg.get("rules", {}).items()}
    terms = local_terms(root, list(cfg.get("local_term_files", [])), int(cfg.get("min_term_chars", 4)))
    large_at = int(cfg.get("large_blob_bytes", 1 << 20))
    max_text = int(cfg.get("max_text_blob_bytes", 2 << 20))
    res = ScanResult()
    blobs = _blobs(root, revs, tree_only)
    res.n_blobs = len(blobs)
    for sha, path, size in blobs:
        if size >= large_at:
            res.large.append((path, size))
        if size > max_text:
            continue
        data = subprocess.run(["git", "-C", str(root), "cat-file", "blob", sha], check=True,
                              capture_output=True).stdout
        if b"\0" in data[:8192]:
            continue
        res.hits += scan_text(data.decode("utf-8", "replace"), path, rules, terms, keep)
    if tree_only:
        return res
    log =_git(root, "log", "--format=%H%x00%ae%x00%B%x1e", *revs)
    for rec in filter(None, (r.strip("\n") for r in log.split("\x1e"))):
        sha, email, body = rec.split("\x00", 2)
        res.n_commits += 1
        res.author_emails.add(email)
        res.hits += scan_text(body, f"commit:{sha[:10]}", rules, terms, keep)
    return res


def summarize(res: ScanResult, cfg: dict) -> list[str]:
    """Report lines: per-rule counts with examples, large blobs, and the final ``RELEASE_SCAN`` line.

    >>> summarize(ScanResult(hits=[Hit("email_address", "a.md", 2, "ab@c...")]), {"rules": {"email_address": "x"}})[-1]
    'RELEASE_SCAN: secrets=0 hygiene=1 large=0'
    """
    by_rule: dict[str, list[Hit]] = defaultdict(list)
    for h in res.hits:
        by_rule[h.rule].append(h)
    n_ex = int(cfg.get("examples_per_rule", 5))
    lines = [f"scanned {res.n_blobs} blobs, {res.n_commits} commits"]
    for rule in [*cfg.get("rules", {}), "local_term"]:
        hs = by_rule.get(rule, [])
        files = sorted({h.path for h in hs})
        lines.append(f"rule {rule:32s} {len(hs)} hits" + (f" in {len(files)} files" if hs else ""))
        for h in hs[:n_ex]:
            lines.append(f"    {h.path}:{h.line}  {h.excerpt}")
    lines.append(f"distinct author e-mails: {len(res.author_emails)} "
                 f"({', '.join(sorted(redact(e, 3) for e in res.author_emails))})")
    lines.append(f"large blobs (>= {cfg.get('large_blob_bytes', 1 << 20)} B): {len(res.large)}")
    for path, size in sorted(res.large, key=lambda x: -x[1]):
        lines.append(f"    {size:>12d}  {path}")
    lines.append(f"RELEASE_SCAN: secrets={res.n_secret} hygiene={res.n_hygiene} large={len(res.large)}")
    return lines


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; returns 1 if any ``secret_*`` rule matched.

    >>> main(["--help"])  # doctest: +SKIP
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=DEFAULT_CONFIG, help="repo-relative YAML with rules and limits")
    ap.add_argument("--revs", nargs="+", default=[], help="revisions to scan (default: every ref)")
    ap.add_argument("--tree", action="store_true",
                    help="scan only the files of the first --revs revision (default HEAD), not history")
    ap.add_argument("--local-files", nargs="*", default=None,
                    help="override local_term_files (absolute, or relative to the repo root)")
    ap.add_argument("--json", default=None, help="also write all hits as JSON to this path")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load((REPO / args.config).read_text())
    if args.local_files is not None:
        cfg["local_term_files"] = args.local_files
    revs = args.revs or (["HEAD"] if args.tree else ["--all"])
    res = scan_repo(REPO, revs, cfg, tree_only=args.tree)
    print("\n".join(summarize(res, cfg)))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps({"hits": [h.__dict__ for h in res.hits],
                                               "large": res.large}, indent=1))
    return 1 if res.n_secret else 0


if __name__ == "__main__":
    sys.exit(main())
