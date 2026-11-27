#!/usr/bin/env python3
"""Draft a ``README.md`` for source sub-packages that have none, built only from what the code already states.

Each README gets: the package docstring (purpose), one line per file (the file's first docstring line), the environment
note found in the docstrings, the tests that import the package, and a link to the parent module README. Nothing is
invented: a file without a docstring is listed as such. Existing READMEs are never overwritten.

Usage:
    python3 scripts/dev/draft_dir_readmes.py src/agentic_humanoids/sim/scenes [more dirs ...]   # write missing READMEs
    python3 scripts/dev/draft_dir_readmes.py --dry-run src/agentic_humanoids/sim/scenes         # print instead

Example (pure helpers):

>>> first_line("Kick scene (issue 067.1): one ball.\\n\\nMore text.")
'Kick scene (issue 067.1): one ball.'
>>> env_note(["Pure numpy.", "sonic env, lazy"])          # the package's own statement wins
'Any env (pure Python / numpy) for the package itself; some files may need more (see below).'
>>> env_note(["", "rtx capture, sonic env + GPU"])
'`sonic` env (Isaac Sim / GPU-side code); see the files below.'
"""
from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def first_line(doc: str | None) -> str:
    """First non-empty line of a docstring ('' if none)."""
    for line in (doc or "").strip().splitlines():
        if line.strip():
            return line.strip()
    return ""


def md_docstring(doc: str) -> str:
    r"""Make a docstring render in Markdown: blank line before an indented block that follows a non-indented line.

    >>> md_docstring("Example:\n    x = 1")
    'Example:\n\n    x = 1'
    """
    out: list[str] = []
    for line in doc.splitlines():
        if line.startswith("    ") and out and out[-1].strip() and not out[-1].startswith("    "):
            out.append("")
        out.append(line)
    return "\n".join(out)


def module_doc(path: Path) -> str | None:
    """Module docstring of a Python file (None if absent or unparsable)."""
    try:
        return ast.get_docstring(ast.parse(path.read_text()))
    except (SyntaxError, UnicodeDecodeError, FileNotFoundError):
        return None


def env_note(docs: list[str]) -> str:
    """Environment summary from docstring text (``docs[0]`` = the package docstring, which wins when it says pure)."""
    head = (docs[0] if docs else "").lower()
    if re.search(r"pure[- ](python|numpy)|any env", head):
        return "Any env (pure Python / numpy) for the package itself; some files may need more (see below)."
    text = " ".join(docs).lower()
    if "trajgen" in text and "sonic" not in text:
        return "`trajgen` env (Python 3.10: diffusion, PyRoki/JAX)."
    if re.search(r"\bsonic env\b|isaac|\bgpu\b", text):
        return "`sonic` env (Isaac Sim / GPU-side code); see the files below."
    if "pure python" in text or "pure numpy" in text or "any env" in text:
        return "Any env (pure Python / numpy)."
    return "See the parent module README."


def find_tests(dotted: str) -> list[str]:
    """Test files that import the package (by dotted name)."""
    out = []
    for p in sorted((REPO / "tests").rglob("test_*.py")):
        try:
            if dotted in p.read_text():
                out.append(str(p.relative_to(REPO)))
        except UnicodeDecodeError:
            continue
    return out


def header_comment(path: Path) -> str:
    r"""First meaningful header line of a non-Python file: the first ``#`` comment (after any shebang) of a shell/YAML file.

    >>> import tempfile, pathlib
    >>> f = pathlib.Path(tempfile.mkdtemp()) / "a.yaml"; _ = f.write_text("# Tracker config (issue 054).\nfps: 50\n")
    >>> header_comment(f)
    'Tracker config (issue 054).'
    """
    try:
        lines = path.read_text().splitlines()
    except (UnicodeDecodeError, FileNotFoundError):
        return ""
    for line in lines[:40]:
        t = line.strip()
        if t.startswith("#!") or t in ("#", "# ---", "---") or set(t) <= {"#", "-", "=", " "}:
            continue
        if t.startswith("#"):
            return t.lstrip("#").strip()
        if t:
            return ""
    return ""


def file_purpose(path: Path) -> str:
    """Purpose line of any file: Python docstring, else header comment, else empty."""
    if path.suffix == ".py":
        return first_line(module_doc(path)) or header_comment(path)
    return header_comment(path)


def draft_folder(d: Path) -> str:
    """Markdown README for a non-package folder (``configs/...``, ``scripts/...``): one line per file and sub-folder."""
    rel = d.relative_to(REPO)
    kind = rel.parts[0]
    intro = {"configs": "Configuration files (YAML, validated by the owning module's pydantic models). Every tunable "
                        "number lives in `configs/`; the owning module is named in each file's header comment.",
             "scripts": "Entry-point scripts (run from the repository root). Long output goes to `logs/`; GPU jobs go "
                        "through `scripts/remote/clifford/run_job.sh <gpu> logs/<name>.log <command...>`."}.get(kind, "")
    files = sorted(p for p in d.iterdir() if p.is_file() and p.name != "README.md" and not p.name.endswith(".pyc"))
    subs = sorted(p for p in d.iterdir() if p.is_dir() and p.name != "__pycache__")
    lines = [f"# `{rel}/`", "", intro, "",
             "This README is drafted from each file's own docstring or header comment (`scripts/dev/draft_dir_readmes.py`).",
             "", "| File | Purpose (from the file) |", "|---|---|"]
    lines += [f"| `{p.name}` | {file_purpose(p) or '(no header)'} |" for p in files]
    lines += [f"| `{p.name}/` | see `{p.name}/README.md` |" for p in subs]
    return "\n".join(lines) + "\n"


def draft(d: Path) -> str:
    """Markdown README text for directory ``d`` (a package under ``src/``)."""
    rel = d.relative_to(REPO)
    dotted = ".".join(rel.parts[1:])
    init_doc = module_doc(d / "__init__.py") or ""
    files = sorted(p for p in d.glob("*.py") if p.name != "__init__.py")
    docs = [init_doc] + [module_doc(p) or "" for p in files]
    lines = [f"# `{dotted}`", "", md_docstring(init_doc.strip()) or "(The package has no docstring.)", "",
             (f"Part of the [`{rel.parts[2]}` module](../README.md). " if len(rel.parts) > 2 else
              "Module READMEs are linked from the top-level `README.md` and `docs/index.md`. ") +
             "This README is drafted from the code's own docstrings (`scripts/dev/draft_dir_readmes.py`).", "",
             "## Files", "", "| File | Purpose (first docstring line) |", "|---|---|"]
    for p in files:
        lines.append(f"| `{p.name}` | {first_line(module_doc(p)) or '(no module docstring)'} |")
    subs = sorted(p for p in d.iterdir() if p.is_dir() and (p / "__init__.py").exists())
    for s in subs:
        lines.append(f"| `{s.name}/` | {first_line(module_doc(s / '__init__.py')) or '(sub-package)'} |")
    lines += ["", "## Environment", "", env_note(docs), "", "## Tests", ""]
    t = find_tests(dotted)
    lines += ([f"- `{x}`" for x in t] if t else ["No test imports this package directly; see the parent module's tests."])
    if t:
        lines += ["", "```bash", ".envs/sonic/bin/python -m pytest -q -m \"not sim and not gpu\" " + " ".join(t[:6]), "```"]
    return "\n".join(lines) + "\n"


def main() -> int:
    """Write (or print with ``--dry-run``) READMEs for the given directories that have none."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    for raw in a.dirs:
        d = (REPO / raw).resolve()
        target = d / "README.md"
        if target.exists():
            print(f"skip (exists): {raw}")
            continue
        text = draft(d) if d.relative_to(REPO).parts[0] == "src" else draft_folder(d)
        if a.dry_run:
            print(text)
        else:
            target.write_text(text)
            print(f"wrote {target.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
