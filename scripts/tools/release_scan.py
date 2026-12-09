#!/usr/bin/env python3
"""Pre-release scan of the git history: secrets, host names, absolute paths, ``internal/`` references, large blobs.

Reads every blob reachable from the given revisions once (``git rev-list --objects``), matches text blobs line by
line against the regex rules in ``configs/release_scan.yaml``, and also searches for the literal values found in the
git-ignored local files listed there (``configs/cluster.env``, ``configs/real/hosts.env``: ssh aliases, user names,
checkout paths). Commit messages, author and committer names and e-mails, and annotated tag messages are scanned
too. Nothing is modified: it never rewrites history. Matched values are redacted in the output; local-file terms are
reported by variable name and kind only (``cluster.env:AH_CLUSTER_HOST[user]``). The report starts with the exact
revisions scanned (ref name and commit SHA) and which local term files were loaded or missing.

Usage (from the repository root; any Python >= 3.10 with PyYAML)::

    python3 scripts/tools/release_scan.py                       # all refs (local + remote branches)
    python3 scripts/tools/release_scan.py --revs origin/main    # history of what main would publish
    python3 scripts/tools/release_scan.py --tree                # only the files at HEAD (a fresh clone)
    python3 scripts/tools/release_scan.py --json logs/release_scan.json   # hits, counts and scanned refs as JSON
    python3 scripts/tools/release_scan.py --local-files <main checkout>/configs/cluster.env  # from a worktree

Example output, excerpt of a real run (``--tree --revs HEAD`` at ``c8c30cc``, P4-licence review fixes;
``logs/p4fix_scan_head_tree.log``)::

    revisions (1):
        c8c30cc9ec12  HEAD
    local terms: 8 from ['cluster.env']; missing: ['hosts.env']
    WARNING: local term files missing; the local_term count below does not cover them (pass --local-files <main checkout>/configs/cluster.env ...)
    rule secret_assignment                0 hits
    rule abs_home_path                    2 hits in 2 files
        scripts/remote/clifford/README.md:80  /hom...
        tests/unit/test_run_job_share.py:149  /hom...
    large blobs (>= 1048576 B): 1
             1597332  configs/sim/hand_collision_vertices.npz
    RELEASE_SCAN: secrets=0 hygiene=601 large=1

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
    """All hits plus the large blobs, with summary counters and what was scanned.

    >>> r = ScanResult(hits=[Hit("secret_x", "a", 1, "abcd...")])
    >>> (r.n_secret, r.n_hygiene)
    (1, 0)
    """

    hits: list[Hit] = field(default_factory=list)
    large: list[tuple[str, int]] = field(default_factory=list)
    n_blobs: int = 0
    n_commits: int = 0
    n_tags: int = 0
    revs: list[tuple[str, str]] = field(default_factory=list)  # (ref or revision, commit SHA)
    author_emails: set[str] = field(default_factory=set)
    committer_emails: set[str] = field(default_factory=set)
    names: set[str] = field(default_factory=set)  # author and committer names
    term_files_loaded: list[str] = field(default_factory=list)
    term_files_missing: list[str] = field(default_factory=list)
    n_terms: int = 0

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


def term_files_status(root: Path, files: list[str]) -> tuple[list[str], list[str]]:
    """Split the configured local term files into ``(loaded, missing)``, as given.

    >>> term_files_status(Path("."), ["no/such/file.env"])
    ([], ['no/such/file.env'])
    """
    loaded = [f for f in files if (root / f).is_file()]
    return loaded, [f for f in files if f not in loaded]


def local_terms(root: Path, files: list[str], min_chars: int) -> dict[str, str]:
    """Literal terms from ``KEY=VALUE`` lines of git-ignored local files; returns ``{term: "file:KEY[kind]"}``.

    Kinds: ``value`` (the whole value), ``user`` / ``host`` (the two sides of ``user@host``), ``host-partN``
    (``-``/``.``-separated parts of a host or ssh alias, 1-based), ``path-user`` (the component after
    ``home``/``Users`` in a path). Missing files are skipped here; ``term_files_status`` reports them.

    >>> import tempfile
    >>> d = Path(tempfile.mkdtemp()); home = "/" + "home"  # assembled: no home-path hit in this file
    >>> _ = (d / "c.env").write_text(f"H=alice@box1\\nR={home}/carol/repo\\n# X=y\\n")
    >>> sorted(local_terms(d, ["c.env"], 4).values())
    ['c.env:H[host]', 'c.env:H[user]', 'c.env:H[value]', 'c.env:R[path-user]', 'c.env:R[value]']
    >>> _ = (d / "a.env").write_text("HOST=gpubox-bob\\n")
    >>> sorted(local_terms(d, ["a.env"], 4).items())
    [('gpubox', 'a.env:HOST[host-part1]'), ('gpubox-bob', 'a.env:HOST[value]')]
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
            cands = [(value, "value")]
            if "@" in value:
                user, host = value.split("@", 1)
                cands += [(user, "user"), (host, "host")]
            if "/" in value:
                parts = [p for p in value.split("/") if p]
                cands += [(parts[i + 1], "path-user") for i, p in enumerate(parts[:-1]) if p in ("home", "Users")]
            else:
                host = value.split("@", 1)[-1]
                cands += [(p, f"host-part{i}") for i, p in enumerate(re.split(r"[-.]", host), 1)]
            for c, kind in cands:
                if len(c) >= min_chars:
                    terms.setdefault(c, f"{Path(rel).name}:{key}[{kind}]")
    return terms


def scan_text(text: str, path: str, rules: dict[str, re.Pattern[str]], terms: dict[str, str],
              keep: int) -> list[Hit]:
    """Match one text against the regex rules and the literal local terms.

    >>> rules = {"abs_home_path": re.compile(r"/" + r"home/[a-z]+")}
    >>> text = "x\\ncd /" + "home/bob"  # assembled: no home-path hit in this file
    >>> [(h.rule, h.line, h.excerpt) for h in scan_text(text, "f", rules, {"box1": "c.env:H"}, 4)]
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
            _mode, kind, sha = meta.split()
            if kind == "blob":  # skip gitlinks (submodule commits), which cat-file reports as missing
                paths.setdefault(sha, path)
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
        fields = row.split()
        if len(fields) != 3:  # "<sha> missing"
            continue
        sha, kind, size = fields
        if kind == "blob":
            blobs.append((sha, paths[sha], int(size)))
    return blobs


def resolve_revs(root: Path, revs: list[str]) -> list[tuple[str, str]]:
    """``(name, commit SHA)`` of what ``revs`` covers; ``--all`` expands to every ref, other ``--`` flags are kept.

    >>> import tempfile
    >>> d = Path(tempfile.mkdtemp()); _ = subprocess.run(["git", "init", "-q", "-b", "main", str(d)], check=True)
    >>> _ = subprocess.run(["git", "-C", str(d), "-c", "user.name=t", "-c", "user.email=t@example.org",
    ...                     "commit", "-q", "--allow-empty", "-m", "x"], check=True)
    >>> [(n, len(s)) for n, s in resolve_revs(d, ["--all"])]
    [('refs/heads/main', 40)]
    """
    out: list[tuple[str, str]] = []
    for rev in revs:
        if rev == "--all":
            for row in _git(root, "for-each-ref", "--format=%(refname) %(objectname)").splitlines():
                name, sha = row.split()
                out.append((name, sha))
        elif rev.startswith("--"):
            out.append((rev, ""))
        else:
            out.append((rev, _git(root, "rev-parse", "--verify", rev + "^{commit}").strip()))
    return out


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
    term_files = list(cfg.get("local_term_files", []))
    terms = local_terms(root, term_files, int(cfg.get("min_term_chars", 4)))
    large_at = int(cfg.get("large_blob_bytes", 1 << 20))
    max_text = int(cfg.get("max_text_blob_bytes", 2 << 20))
    res = ScanResult(revs=resolve_revs(root, revs), n_terms=len(terms))
    res.term_files_loaded, res.term_files_missing = term_files_status(root, term_files)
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
    # identities are counted as distinct sets below; e-mail matches on them would only repeat those sets
    id_rules = {k: v for k, v in rules.items() if k != "email_address"}
    log = _git(root, "log", "--format=%H%x00%ae%x00%ce%x00%an%x00%cn%x00%B%x1e", *revs)
    for rec in filter(None, (r.strip("\n") for r in log.split("\x1e"))):
        sha, ae, ce, an, cn, body = rec.split("\x00", 5)
        res.n_commits += 1
        res.author_emails.add(ae)
        res.committer_emails.add(ce)
        res.names.update((an, cn))
        res.hits += scan_text(body, f"commit:{sha[:10]}", rules, terms, keep)
        res.hits += scan_text(f"{an} <{ae}>\n{cn} <{ce}>", f"commit:{sha[:10]}:ident", id_rules, terms, keep)
    # annotated tags (published with `git push --tags`): tagger identity and message
    tags = _git(root, "for-each-ref", "refs/tags",
                "--format=%(objecttype)%00%(refname:short)%00%(taggername) %(taggeremail)%00%(contents)%1e")
    for rec in filter(None, (r.strip("\n") for r in tags.split("\x1e"))):
        kind, name, ident, body = rec.split("\x00", 3)
        if kind != "tag":
            continue
        res.n_tags += 1
        res.hits += scan_text(f"{ident}\n{body}", f"tag:{name}", id_rules, terms, keep)
    return res


def summarize(res: ScanResult, cfg: dict) -> list[str]:
    """Report lines: per-rule counts with examples, large blobs, and the final ``RELEASE_SCAN`` line.

    >>> lines = summarize(ScanResult(hits=[Hit("email_address", "a.md", 2, "ab@c...")], term_files_missing=["cfg/c.env"]),
    ...                   {"rules": {"email_address": "x"}})
    >>> lines[1], lines[-1]
    ("local terms: 0 from no file; missing: ['c.env']", 'RELEASE_SCAN: secrets=0 hygiene=1 large=0')
    """
    by_rule: dict[str, list[Hit]] = defaultdict(list)
    for h in res.hits:
        by_rule[h.rule].append(h)
    n_ex = int(cfg.get("examples_per_rule", 5))
    lines = [f"revisions ({len(res.revs)}):"]
    lines += [f"    {sha[:12] or '-':12s}  {name}" for name, sha in res.revs]
    loaded = [Path(f).name for f in res.term_files_loaded]  # file names only: no checkout path in the report
    missing = [Path(f).name for f in res.term_files_missing]
    lines.append(f"local terms: {res.n_terms} from {loaded or 'no file'}; missing: {missing or 'none'}")
    if res.term_files_missing:
        lines.append("WARNING: local term files missing; the local_term count below does not cover them "
                     "(pass --local-files <main checkout>/configs/cluster.env ...)")
    lines.append(f"scanned {res.n_blobs} blobs, {res.n_commits} commits, {res.n_tags} annotated tags")
    for rule in [*cfg.get("rules", {}), "local_term"]:
        hs = by_rule.get(rule, [])
        files = sorted({h.path for h in hs})
        lines.append(f"rule {rule:32s} {len(hs)} hits" + (f" in {len(files)} files" if hs else ""))
        for h in hs[:n_ex]:
            lines.append(f"    {h.path}:{h.line}  {h.excerpt}")
    for what, vals in (("author e-mails", res.author_emails), ("committer e-mails", res.committer_emails),
                       ("author/committer names", res.names)):
        lines.append(f"distinct {what}: {len(vals)} ({', '.join(sorted(redact(v, 3) for v in vals))})")
    lines.append(f"large blobs (>= {cfg.get('large_blob_bytes', 1 << 20)} B): {len(res.large)}")
    for path, size in sorted(res.large, key=lambda x: -x[1]):
        lines.append(f"    {size:>12d}  {path}")
    lines.append(f"RELEASE_SCAN: secrets={res.n_secret} hygiene={res.n_hygiene} large={len(res.large)}")
    return lines


def to_json(res: ScanResult, cfg: dict) -> dict:
    """Machine-readable result: scanned refs, per-rule hit/file counts, every (redacted) hit, large blobs.

    >>> to_json(ScanResult(hits=[Hit("abs_home_path", "a", 1, "/hom...")]), {"rules": {"abs_home_path": "x"}})["counts"]
    {'abs_home_path': {'hits': 1, 'files': 1}, 'local_term': {'hits': 0, 'files': 0}}
    """
    counts = {}
    for rule in [*cfg.get("rules", {}), "local_term"]:
        hs = [h for h in res.hits if h.rule == rule]
        counts[rule] = {"hits": len(hs), "files": len({h.path for h in hs})}
    return {"revs": res.revs, "n_blobs": res.n_blobs, "n_commits": res.n_commits, "n_tags": res.n_tags,
            "term_files_loaded": [Path(f).name for f in res.term_files_loaded],
            "term_files_missing": [Path(f).name for f in res.term_files_missing],
            "n_terms": res.n_terms, "n_author_emails": len(res.author_emails),
            "n_committer_emails": len(res.committer_emails), "n_names": len(res.names),
            "n_secret": res.n_secret, "n_hygiene": res.n_hygiene, "counts": counts,
            "hits": [h.__dict__ for h in res.hits], "large": res.large}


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
        Path(args.json).write_text(json.dumps(to_json(res, cfg), indent=1))
    return 1 if res.n_secret else 0


if __name__ == "__main__":
    sys.exit(main())
