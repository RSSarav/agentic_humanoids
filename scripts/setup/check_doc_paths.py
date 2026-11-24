#!/usr/bin/env python3
"""Check that every repo path a Markdown guide mentions exists (issues 013/116; launches nothing).

Scanned: inline code spans, fenced code blocks and relative Markdown links. A token counts as a repo
path when it starts with a known top-level entry (``scripts/``, ``src/``, ``configs/``, ``internal/``,
``tests/``, ``services/``, ``schemas/``, ``assets/``, ``submodules/``, ``.envs/``, ``README.md``,
``pyproject.toml``). Tokens with placeholders or globs (``< > { } * $``, ``...``) are skipped, and so are
outputs (``runs/``, ``logs/``), which a fresh setup does not have yet.

Usage (repo root)::

    python3 scripts/setup/check_doc_paths.py README.md internal/Docs/REPRODUCE.md

Example output::

    DOC_PATHS: PASS (212 paths, 31 links checked in 2 files)
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

PREFIXES = ("scripts/", "src/", "configs/", "internal/", "tests/", "services/", "schemas/", "assets/",
            "submodules/", ".envs/", "README.md", "pyproject.toml")
_SKIP_CHARS = set("<>{}*$")
_INLINE = re.compile(r"`([^`\n]+)`")
_LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
_SPLIT = re.compile(r"[\s=:'\"(),;|]+")


@dataclass(frozen=True)
class Ref:
    """One path reference found in a document.

    Example:
        >>> Ref("README.md", 3, "scripts/ci/run_checks.sh", "path").kind
        'path'
    """

    doc: str
    line: int
    target: str
    kind: str  # "path" (repo-root relative) or "link" (relative to the document)


def candidate_paths(text: str) -> list[str]:
    """Repo-path tokens in a code snippet (placeholders, globs and outputs skipped).

    Example:
        >>> candidate_paths("scripts/remote/clifford/run_job.sh <gpu> logs/x.log .envs/sonic/bin/python scripts/a.py --out runs/z")
        ['scripts/remote/clifford/run_job.sh', '.envs/sonic/bin/python', 'scripts/a.py']
        >>> candidate_paths("src/agentic_humanoids/motiongen/{config,api}.py internal/results/*.md")
        []
    """
    out = []
    for tok in _SPLIT.split(text):
        tok = tok.strip("`").rstrip(".")
        if not tok.startswith(PREFIXES) or "..." in tok or _SKIP_CHARS & set(tok):
            continue
        out.append(tok.rstrip("/"))
    return out


def find_refs(doc: Path, text: str) -> list[Ref]:
    """All path references (code spans, fenced blocks, relative links) with line numbers.

    Example:
        >>> md = "Run `scripts/ci/run_checks.sh`.\\n```bash\\npython3 scripts/x.py\\n```\\nSee [g](../g.md) and [w](https://x.org).\\n"
        >>> [(r.line, r.target, r.kind) for r in find_refs(Path("d/a.md"), md)]
        [(1, 'scripts/ci/run_checks.sh', 'path'), (3, 'scripts/x.py', 'path'), (5, '../g.md', 'link')]
    """
    refs: list[Ref] = []
    in_fence = False
    for n, line in enumerate(text.splitlines(), start=1):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        chunks = [line] if in_fence else _INLINE.findall(line)
        for chunk in chunks:
            refs += [Ref(str(doc), n, p, "path") for p in candidate_paths(chunk)]
        if not in_fence:
            for target in _LINK.findall(line):
                if not re.match(r"^[a-z]+:", target) and not target.startswith("#"):
                    refs.append(Ref(str(doc), n, target.split("#", 1)[0], "link"))
    return refs


def missing_refs(refs: list[Ref], root: Path) -> list[Ref]:
    """References whose target does not exist (paths from the repo root, links from the document).

    Example:
        >>> import tempfile
        >>> r = Path(tempfile.mkdtemp()); (r / "scripts").mkdir(); _ = (r / "scripts" / "a.sh").write_text("")
        >>> [x.target for x in missing_refs([Ref("README.md", 1, "scripts/a.sh", "path"), Ref("README.md", 2, "scripts/b.sh", "path")], r)]
        ['scripts/b.sh']
    """
    bad = []
    for ref in refs:
        base = root if ref.kind == "path" else (root / ref.doc).parent
        if ref.target and not (base / ref.target).exists():
            bad.append(ref)
    return bad


def main(argv: list[str] | None = None) -> int:
    """CLI: exit 0 when every referenced path exists, 1 otherwise (2 when a document is missing).

    Example:
        >>> import tempfile, os
        >>> r = Path(tempfile.mkdtemp()); _ = (r / "README.md").write_text("see `scripts/none.sh`\\n")
        >>> main(["--root", str(r), "README.md"])
        MISSING README.md:1 scripts/none.sh
        DOC_PATHS: FAIL (1 missing; 1 paths, 0 links checked in 1 files)
        1
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("docs", nargs="+", help="Markdown files, relative to --root")
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[2]), help="repo root")
    a = ap.parse_args(argv)
    root = Path(a.root)
    refs: list[Ref] = []
    for d in a.docs:
        p = root / d
        if not p.is_file():
            print(f"DOC_PATHS: FAIL (document not found: {d})")
            return 2
        refs += find_refs(Path(d), p.read_text(encoding="utf-8"))
    bad = missing_refs(refs, root)
    for ref in bad:
        print(f"MISSING {ref.doc}:{ref.line} {ref.target}")
    n_path = sum(r.kind == "path" for r in refs)
    counts = f"{n_path} paths, {len(refs) - n_path} links checked in {len(a.docs)} files"
    print(f"DOC_PATHS: {'PASS' if not bad else 'FAIL'} ({f'{len(bad)} missing; ' if bad else ''}{counts})")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
