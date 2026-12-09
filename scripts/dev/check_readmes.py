#!/usr/bin/env python3
"""Documentation gate (ticket 114): READMEs, docstrings and sample input/output, CPU only, any env.

Checks, relative to the repository root (or ``--root``):
  1. **README presence:** every directory under src/, services/, scripts/ and configs/ that holds ``*.py``, ``*.sh`` or
     ``*.yaml`` files (caches excluded) has a ``README.md``.
  2. **Module README content:** each module README (``src/agentic_humanoids/<module>/README.md``, ``services/*/README.md``)
     covers the required sections: purpose, environment, public interface, example, tests, configuration. Headings
     vary between modules, so each section is matched by a set of accepted words (see ``SECTIONS``).
  3. **Docstrings:** every public (no leading underscore) top-level function/class and public method under src/ and
     services/ has a docstring; the share that also carries a runnable sample (``>>>`` or ``Example``) is reported.
  4. **Top-level README links:** ``README.md`` at the root links every module README.
Writes ``runs/docs/readme_audit.json`` (git-ignored) and prints a short summary; exit 1 on any gap in 1-4
(missing samples only fail with ``--require-examples``).

Run:  python3 scripts/dev/check_readmes.py [--root .] [--require-examples] [--out runs/docs/readme_audit.json]
Example summary line: "README presence: 21/68 directories ... FAIL"
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
from pathlib import Path

CODE_ROOTS = ("src", "services", "scripts", "configs")
CODE_EXT = (".py", ".sh", ".yaml", ".yml")
SKIP_PARTS = {"__pycache__", ".pytest_cache", ".ruff_cache", "submodules", "runs", "logs", "assets", ".envs", ".tmp"}
# required module-README sections -> regex alternatives accepted anywhere in a heading (or, for env/config, the text)
SECTIONS = {
    "purpose": r"purpose|what it does|how it works|overview|pipeline|^\#\s",
    "environment": r"environment|\benvs?\b",
    "public interface": r"public interface|public api|\bapi\b|interface|endpoints|functions|files",
    "example": r"example|usage|\brun\b|quick ?start",
    "tests": r"test",
    "configuration": r"config",
}


def code_dirs(root: Path) -> list[Path]:
    """Directories under the code roots that hold code or config files.

    >>> import tempfile; t = Path(tempfile.mkdtemp()); (t / "src/m").mkdir(parents=True); _ = (t / "src/m/a.py").write_text("")
    >>> [str(p.relative_to(t)) for p in code_dirs(t)]
    ['src/m']
    """
    out = []
    for base in CODE_ROOTS:
        for d, dirnames, files in os.walk(root / base):
            dirnames[:] = sorted(x for x in dirnames if x not in SKIP_PARTS and not x.endswith(".egg-info"))
            if any(f.endswith(CODE_EXT) for f in files):
                out.append(Path(d))
    return sorted(out)


def module_readmes(root: Path) -> list[Path]:
    """Module READMEs that must carry the full section set.

    >>> import tempfile; t = Path(tempfile.mkdtemp()); (t / "src/agentic_humanoids/m").mkdir(parents=True)
    >>> _ = (t / "src/agentic_humanoids/m/README.md").write_text("# m"); module_readmes(t)[0].name
    'README.md'
    """
    pkg = root / "src/agentic_humanoids"
    mods = [p / "README.md" for p in sorted(pkg.iterdir()) if p.is_dir() and not p.name.startswith(("_", "."))] if pkg.exists() else []
    svc = sorted((root / "services").glob("*/README.md")) if (root / "services").exists() else []
    return [p for p in mods if p.exists()] + svc


def missing_sections(text: str) -> list[str]:
    """Required sections a README text does not cover (headings, or the full text for environment/configuration).

    >>> missing_sections("# x\\n## Purpose\\n## Environment\\n## Public interface\\n## Example\\n## Tests\\nconfigs/x.yaml")
    []
    >>> missing_sections("# x\\n## Purpose")[:2]
    ['environment', 'public interface']
    """
    heads = "\n".join(h.lower() for h in re.findall(r"(?m)^#+ .*$", text))
    low = text.lower()
    miss = []
    for name, pat in SECTIONS.items():
        hay = low if name in ("environment", "configuration") else heads
        if not re.search(pat, hay, flags=re.M):
            miss.append(name)
    return miss


def docstring_gaps(root: Path) -> tuple[int, list[str], list[str]]:
    """``(n_public, undocumented, without_sample)`` for public top-level functions/classes and public methods.

    >>> import tempfile; t = Path(tempfile.mkdtemp()); (t / "src").mkdir()
    >>> _ = (t / "src/a.py").write_text('def f():\\n    \\"\\"\\"Doc.\\n\\n    >>> f()\\n    \\"\\"\\"\\ndef g():\\n    pass\\n')
    >>> n, und, nos = docstring_gaps(t); (n, len(und), len(nos))
    (2, 1, 0)
    """
    n, und, nos = 0, [], []
    for base in ("src", "services"):
        for p in sorted((root / base).rglob("*.py")) if (root / base).exists() else []:
            if any(part in SKIP_PARTS for part in p.relative_to(root).parts):  # inside root only: root may sit under .tmp/
                continue
            try:
                tree = ast.parse(p.read_text())
            except SyntaxError:
                und.append(f"{p.relative_to(root)}: syntax error")
                continue
            for node in tree.body:
                items = [node]
                if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):  # private class: methods not public
                    items += [m for m in node.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))]
                for m in items:
                    if not isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) or m.name.startswith("_"):
                        continue
                    n += 1
                    ref = f"{p.relative_to(root)}:{m.lineno} {m.name}"
                    ds = ast.get_docstring(m)
                    if not ds:
                        und.append(ref)
                    elif not re.search(r">>>|Example", ds):
                        nos.append(ref)
    return n, und, nos


def unlinked_modules(root: Path) -> list[str]:
    """Module READMEs not linked from the top-level README.md (all of them if it is missing).

    >>> import tempfile; t = Path(tempfile.mkdtemp()); unlinked_modules(t)
    []
    """
    mods = [str(p.relative_to(root)) for p in module_readmes(root)]
    top = root / "README.md"
    if not top.exists():
        return mods
    text = top.read_text()
    return [m for m in mods if m not in text and str(Path(m).parent) + "/" not in text and str(Path(m).parent) + ")" not in text]


def audit(root: Path) -> dict:
    """Run all checks and return the report dict (``ok`` is the overall verdict, examples excluded).

    >>> import tempfile; t = Path(tempfile.mkdtemp()); audit(t)["ok"]
    True
    """
    dirs = code_dirs(root)
    no_readme = [str(d.relative_to(root)) for d in dirs if not (d / "README.md").exists()]
    sect = {str(p.relative_to(root)): missing_sections(p.read_text()) for p in module_readmes(root)}
    sect = {k: v for k, v in sect.items() if v}
    n, und, nos = docstring_gaps(root)
    unl = unlinked_modules(root)
    return {"code_dirs": len(dirs), "dirs_without_readme": no_readme, "module_readme_missing_sections": sect,
            "public_items": n, "undocumented": und, "without_sample": nos, "unlinked_module_readmes": unl,
            "ok": not (no_readme or sect or und or unl)}  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[2]))
    ap.add_argument("--out", default="runs/docs/readme_audit.json")
    ap.add_argument("--require-examples", action="store_true")
    a = ap.parse_args(argv)
    root = Path(a.root).resolve()
    r = audit(root)
    out = root / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(r, indent=1))
    ok = r["ok"] and (not a.require_examples or not r["without_sample"])
    nd, nr = r["code_dirs"], len(r["dirs_without_readme"])
    print(f"README presence: {nd - nr}/{nd} directories {'OK' if not nr else 'FAIL'}")
    print(f"module README sections: {len(r['module_readme_missing_sections'])} READMEs with gaps")
    n = r["public_items"]
    print(f"docstrings: {n - len(r['undocumented'])}/{n} public items documented; "
          f"{n - len(r['undocumented']) - len(r['without_sample'])} with a sample input/output")
    print(f"top-level README links: {len(r['unlinked_module_readmes'])} module READMEs not linked")
    for k in ("dirs_without_readme", "undocumented", "unlinked_module_readmes"):
        for x in r[k][:3]:
            print(f"  {k}: {x}")
    print(f"report: {a.out} -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
