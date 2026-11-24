#!/usr/bin/env python3
"""Check the architecture doc (issue 115) and the methods draft (issue 122) against the repository.

Checks per Markdown file (default: ``internal/Docs/architecture/README.md`` and ``internal/Docs/writeup/methods_draft.md``):

1. **paths**     every repo path token (``src/ services/ scripts/ configs/ internal/ tests/ submodules/ assets/``) exists;
                 ``runs/`` tokens (host-local, gitignored) only with ``--check-runs``; templated tokens (``<id>``,
                 ``{a,b}``, ``*``) and lines marked ``(proposed)`` or ``[planned]`` are skipped.
2. **mermaid**   every fenced mermaid block is non-empty, declares a known diagram type and has balanced brackets
                 outside quoted labels.
3. **includes**  a mermaid block whose first line is ``%% file: <path>`` equals that file (path relative to the doc's
                 directory); ``--sync`` rewrites such blocks from their files first (the ``.mmd`` file is the source).
4. **states**    a mermaid block with ``%% sync: <py file>:<NAME> fail=A,B`` has exactly the edges of the dict ``NAME``
                 in that file (read with ``ast``, nothing imported); ``fail=`` adds an edge from every state that has
                 outgoing transitions to each listed failure state, so the diagram need not draw them.
5. **schemas**   a json block right after ``<!-- schema: Name -->`` validates against ``agentic_humanoids.schemas.Name``
                 (skipped with a note when pydantic or the package cannot be imported; ``--require-schemas`` makes
                 that a problem). Run with ``.envs/sonic/bin/python`` to include it.
6. **claims**    (methods draft) every sentence naming DreamVLA is about its Table 3 (names it or quotes a number),
                 carries ``[U]``, or is the fixed "to our reading of the arXiv HTML" sentence; sentences are split
                 within paragraphs and list items, so a sentence may span lines; the section whose heading contains "Contribution"
                 has no unhedged outcome verb (removes, eliminates, fixes, solves).

Run (repo root)::

    python3 scripts/dev/check_arch_paths.py                   # paths, mermaid, includes, states, claims
    .envs/sonic/bin/python scripts/dev/check_arch_paths.py    # + JSON examples against the 007 pydantic models
    python3 scripts/dev/check_arch_paths.py --sync            # first copy diagrams/*.mmd into the README blocks

Output (one line, exit code 1 when PROBLEMS > 0)::

    docs 2 | paths 126 ok 0 missing (runs/ skipped 8) | mermaid 8 | includes 8 | state edges 23 | schemas 5 | PROBLEMS 0
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DOCS = ("internal/Docs/architecture/README.md", "internal/Docs/writeup/methods_draft.md")
PREFIXES = ("src", "services", "scripts", "configs", "internal", "tests", "submodules", "assets", "runs")
PATH_RE = re.compile(r"(?<![\w./-])(?:%s)/[A-Za-z0-9_./-]*[A-Za-z0-9_/]" % "|".join(PREFIXES))
TEMPLATE_CHARS = "<{*["
MERMAID_TYPES = ("flowchart", "graph", "stateDiagram", "stateDiagram-v2", "sequenceDiagram", "classDiagram",
                 "erDiagram", "gantt", "pie", "journey", "mindmap", "timeline")
FENCE_RE = re.compile(r"^```(\w*)\s*$")
SCHEMA_RE = re.compile(r"<!--\s*schema:\s*(\w+)\s*-->")
DREAMVLA_OK = ("[U]", "Table 3", "to our reading of the arXiv HTML we found no drift analysis", "68.0", "81.0", "24.84", "25.51",
               "30.0", "88.6", "74.0", "17.30", "75.95")
UNHEDGED = re.compile(r"(?<![\w-])(removes|eliminates|fixes|solves)\b", re.IGNORECASE)  # "re-solves" is a term


def find_repo_paths(text: str, include_runs: bool = False) -> tuple[list[str], int]:
    """Return the repo path tokens in ``text`` (deduplicated, in order) and the number of skipped ``runs/`` tokens.

    Example:
        >>> find_repo_paths("see `src/a/b.py` and `src/<module>/README.md`\\nnew: `src/x.py` (proposed)\\nruns/z.npz")
        (['src/a/b.py'], 1)
        >>> find_repo_paths("runs/z.npz and configs/x.yaml.", include_runs=True)
        (['runs/z.npz', 'configs/x.yaml'], 0)
    """
    out: list[str] = []
    skipped_runs = 0
    for line in text.replace("<br/>", " ").splitlines():
        if "(proposed)" in line or "[planned]" in line:
            continue
        for m in PATH_RE.finditer(line):
            tok, nxt = m.group(0), line[m.end():m.end() + 2]
            if any(c in nxt for c in TEMPLATE_CHARS):
                continue
            if tok.startswith("runs/") and not include_runs:
                skipped_runs += 1
                continue
            tok = tok.rstrip(".")
            if tok not in out:
                out.append(tok)
    return out, skipped_runs


def missing_paths(paths: list[str], root: Path = ROOT) -> list[str]:
    """Return the paths that do not exist under ``root``.

    Example:
        >>> missing_paths(["scripts/dev/check_arch_paths.py", "src/no_such_module/x.py"])
        ['src/no_such_module/x.py']
    """
    return [p for p in paths if not (root / p).exists()]


def fenced_blocks(text: str) -> list[dict]:
    """Return fenced code blocks as dicts ``{lang, start, end, body, schema}`` (1-based line numbers of the fences).

    ``schema`` is the name from a ``<!-- schema: Name -->`` comment on the last non-blank line before the fence.

    Example:
        >>> b = fenced_blocks("<!-- schema: Foo -->\\n```json\\n{}\\n```\\n```mermaid\\nflowchart LR\\n```")
        >>> [(x["lang"], x["start"], x["end"], x["body"], x["schema"]) for x in b]
        [('json', 2, 4, '{}', 'Foo'), ('mermaid', 5, 7, 'flowchart LR', None)]
    """
    lines = text.splitlines()
    blocks: list[dict] = []
    i = 0
    while i < len(lines):
        m = FENCE_RE.match(lines[i])
        if m and m.group(1):
            j = i + 1
            while j < len(lines) and lines[j].strip() != "```":
                j += 1
            k = i - 1
            while k >= 0 and not lines[k].strip():
                k -= 1
            sm = SCHEMA_RE.search(lines[k]) if k >= 0 else None
            blocks.append({"lang": m.group(1), "start": i + 1, "end": j + 1, "body": "\n".join(lines[i + 1:j]),
                           "schema": sm.group(1) if sm else None})
            i = j + 1
        else:
            i += 1
    return blocks


def _strip_quoted(line: str) -> str:
    return re.sub(r'"[^"]*"', '""', line)


def check_mermaid(body: str) -> list[str]:
    """Return problems of one mermaid block (empty list = ok).

    Example:
        >>> check_mermaid("flowchart LR\\n  A[\\"x (y\\"] --> B")
        []
        >>> check_mermaid("%% only a comment")
        ['empty diagram']
        >>> check_mermaid("flowchart LR\\n  A[x --> B")
        ['unbalanced brackets on line 2: A[x --> B']
        >>> check_mermaid("bogus\\nA --> B")
        ["unknown diagram type 'bogus'"]
    """
    rows = [ln for ln in body.splitlines() if ln.strip() and not ln.strip().startswith("%%")]
    if len(rows) < 2:
        return ["empty diagram"]
    kind = rows[0].split()[0]
    if kind not in MERMAID_TYPES:
        return [f"unknown diagram type '{kind}'"]
    problems = []
    pairs = {")": "(", "]": "[", "}": "{"}
    for n, ln in enumerate(body.splitlines(), 1):
        if ln.strip().startswith("%%"):
            continue
        stack: list[str] = []
        ok = True
        for ch in _strip_quoted(ln):
            if ch in "([{":
                stack.append(ch)
            elif ch in ")]}":
                if not stack or stack.pop() != pairs[ch]:
                    ok = False
                    break
        if not ok or stack:
            problems.append(f"unbalanced brackets on line {n}: {ln.strip()}")
    return problems


def _eval_node(node: ast.AST, env: dict):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, (ast.Tuple, ast.List)):
        return tuple(_eval_node(e, env) for e in node.elts)
    if isinstance(node, ast.Dict):
        return {_eval_node(k, env): _eval_node(v, env) for k, v in zip(node.keys, node.values)}
    if isinstance(node, ast.Name) and node.id in env:
        return env[node.id]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _eval_node(node.left, env) + _eval_node(node.right, env)
    raise ValueError(f"unsupported expression {ast.dump(node)[:60]}")


def module_constant(py_file: Path, name: str):
    """Evaluate the top-level constant ``name`` of a Python file without importing it (literals, names, ``+``).

    Example:
        >>> t = module_constant(ROOT / "src/agentic_humanoids/orchestrator/state_machine.py", "TRANSITIONS")
        >>> t["DECIDE"]
        ('GROUND', 'NEEDS_CLARIFICATION', 'ABORTED', 'ERROR')
    """
    env: dict = {}
    for stmt in ast.parse(py_file.read_text()).body:
        targets, value = [], None
        if isinstance(stmt, ast.Assign):
            targets, value = [t.id for t in stmt.targets if isinstance(t, ast.Name)], stmt.value
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
            targets, value = [stmt.target.id], stmt.value
        for t in targets:
            try:
                env[t] = _eval_node(value, env)
            except ValueError:
                pass
    if name not in env:
        raise KeyError(f"{name} is not a literal top-level constant of {py_file}")
    return env[name]


def diagram_edges(body: str) -> set[tuple[str, str]]:
    """Return the ``A --> B`` edges of a stateDiagram block (``[*]`` edges ignored).

    Example:
        >>> sorted(diagram_edges("stateDiagram-v2\\n  [*] --> A\\n  A --> B : go\\n  B --> [*]"))
        [('A', 'B')]
    """
    edges = set()
    for ln in body.splitlines():
        m = re.match(r"^\s*([A-Za-z_]\w*)\s*-->\s*([A-Za-z_]\w*)\b", ln)
        if m:
            edges.add((m.group(1), m.group(2)))
    return edges


def check_state_sync(body: str, root: Path = ROOT) -> tuple[list[str], int]:
    """Compare a stateDiagram carrying ``%% sync: file:NAME fail=A,B`` with the code; return (problems, n code edges).

    Example:
        >>> d = ("%% sync: src/agentic_humanoids/orchestrator/state_machine.py:TRANSITIONS fail=ABORTED,ERROR\\n"
        ...      "stateDiagram-v2\\n  OBSERVE --> PERCEIVE")
        >>> probs, n = check_state_sync(d); n, len(probs), probs[0]
        (23, 8, 'missing in diagram: DECIDE --> GROUND')
    """
    m = re.search(r"%%\s*sync:\s*(\S+):(\w+)(?:\s+fail=([\w,]+))?", body)
    if not m:
        return [], 0
    trans = module_constant(root / m.group(1), m.group(2))
    code = {(a, b) for a, bs in trans.items() for b in bs}
    fail = [f for f in (m.group(3) or "").split(",") if f]
    drawn = diagram_edges(body)
    drawn |= {(a, f) for a, bs in trans.items() if bs for f in fail}
    probs = [f"missing in diagram: {a} --> {b}" for a, b in sorted(code - drawn)]
    probs += [f"not in code: {a} --> {b}" for a, b in sorted(drawn - code)]
    return probs, len(code)


def sync_includes(doc: Path) -> bool:
    """Rewrite every mermaid block starting with ``%% file: <path>`` from that file; return True if the doc changed.

    Example:
        >>> import tempfile
        >>> d = Path(tempfile.mkdtemp()); _ = (d / "a.mmd").write_text("%% file: a.mmd\\nflowchart LR\\n  A --> B\\n")
        >>> doc = d / "doc.md"; _ = doc.write_text("x\\n```mermaid\\n%% file: a.mmd\\nold\\n```\\n")
        >>> sync_includes(doc), doc.read_text().splitlines()[3]
        (True, 'flowchart LR')
    """
    text = doc.read_text()
    lines = text.splitlines()
    for b in reversed(fenced_blocks(text)):
        first = b["body"].splitlines()[0] if b["body"] else ""
        m = re.match(r"%%\s*file:\s*(\S+)", first)
        if b["lang"] == "mermaid" and m:
            src = (doc.parent / m.group(1)).read_text().rstrip("\n").splitlines()
            lines[b["start"]:b["end"] - 1] = src
    new = "\n".join(lines) + "\n"
    if new != text:
        doc.write_text(new)
        return True
    return False


def check_includes(doc: Path, blocks: list[dict]) -> tuple[list[str], int]:
    """Return (problems, count) for ``%% file:`` mermaid blocks that differ from their source file.

    Example:
        >>> import tempfile
        >>> d = Path(tempfile.mkdtemp()); _ = (d / "a.mmd").write_text("%% file: a.mmd\\nflowchart LR\\n")
        >>> check_includes(d / "doc.md", [{"lang": "mermaid", "start": 1, "body": "%% file: a.mmd\\nflowchart TD"}])
        (['line 1: block differs from a.mmd (run with --sync)'], 1)
    """
    probs, n = [], 0
    for b in blocks:
        m = re.match(r"%%\s*file:\s*(\S+)", b["body"])
        if b["lang"] != "mermaid" or not m:
            continue
        n += 1
        src = doc.parent / m.group(1)
        if not src.exists():
            probs.append(f"line {b['start']}: {m.group(1)} does not exist")
        elif src.read_text().rstrip("\n") != b["body"].rstrip("\n"):
            probs.append(f"line {b['start']}: block differs from {m.group(1)} (run with --sync)")
    return probs, n


def load_schemas():
    """Return the ``agentic_humanoids.schemas`` module, or None when it (or pydantic) cannot be imported.

    Example:
        >>> load_schemas() is None or hasattr(load_schemas(), "SkillRequest")
        True
    """
    sys.path.insert(0, str(ROOT / "src"))
    try:
        import agentic_humanoids.schemas as schemas  # noqa: PLC0415
        return schemas
    except Exception:  # noqa: BLE001 - missing pydantic in a bare python3 is expected
        return None


def check_schema_block(schemas, name: str, body: str) -> str | None:
    """Validate one JSON example against ``schemas.<name>``; return a problem string or None.

    Example:
        >>> s = load_schemas()
        >>> s is None or check_schema_block(s, "SkillRequest", '{"skill_id": "press_button"}') is None
        True
        >>> s is None or "validation" in check_schema_block(s, "SkillRequest", '{"num_candidates": 0}')
        True
    """
    model = getattr(schemas, name, None)
    if model is None:
        return f"unknown schema {name}"
    try:
        model.model_validate(json.loads(body))
    except Exception as e:  # noqa: BLE001 - report, never raise
        return f"{name} validation failed: {str(e).splitlines()[0]}"
    return None


def check_claims(text: str) -> list[str]:
    """Return DreamVLA-sentence and unhedged-contribution problems of a methods draft (code blocks ignored).

    Example:
        >>> check_claims("## 1 Contributions\\nThis removes drift.\\n## 2 Other\\nDreamVLA does X.")
        ['unhedged outcome verb in the contribution section: This removes drift.', 'DreamVLA sentence not allowed: DreamVLA does X.']
        >>> check_claims("DreamVLA reports, for nominal SONIC,\\nButton 68.0 %. We re-solves nothing here.")
        []
    """
    probs: list[str] = []
    in_code, in_contrib = False, False
    paras: list[str] = []
    cur: list[str] = []
    for ln in text.splitlines() + [""]:
        if ln.startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        if ln.startswith("#"):
            in_contrib = "contribution" in ln.lower()
        elif in_contrib and UNHEDGED.search(ln):
            probs.append(f"unhedged outcome verb in the contribution section: {ln.strip()[:120]}")
        starts_item = re.match(r"^\s*(?:[-*|#]|\d+\.)\s?", ln) is not None
        if (not ln.strip() or starts_item) and cur:
            paras.append(" ".join(cur))
            cur = []
        if ln.strip() and not ln.startswith("#"):
            cur.append(ln.strip())
    for sent in (s for para in paras for s in re.split(r"(?<=[.!?])\s+", para)):
        if "DreamVLA" in sent and not any(tok.lower() in sent.lower() for tok in DREAMVLA_OK):
            probs.append(f"DreamVLA sentence not allowed: {sent.strip()[:120]}")
    return probs


def main(argv: list[str] | None = None) -> int:
    """Run every check on the given docs; print one summary line (+ one line per problem); return 0 or 1.

    Example:
        >>> main(["--quiet"])  # the committed docs pass
        0
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("docs", nargs="*", default=list(DEFAULT_DOCS))
    ap.add_argument("--sync", action="store_true", help="rewrite '%%%% file:' mermaid blocks from their files first")
    ap.add_argument("--check-runs", action="store_true", help="also require runs/ paths to exist (host-local)")
    ap.add_argument("--require-schemas", action="store_true", help="fail when the schemas cannot be imported")
    ap.add_argument("--quiet", action="store_true", help="print nothing (exit code only)")
    a = ap.parse_args(argv)
    schemas = load_schemas()
    problems: list[str] = []
    n_paths = n_skip = n_mmd = n_inc = n_edges = n_json = 0
    for rel in a.docs:
        doc = ROOT / rel
        if a.sync:
            sync_includes(doc)
        text = doc.read_text()
        paths, skipped = find_repo_paths(text, include_runs=a.check_runs)
        n_paths, n_skip = n_paths + len(paths), n_skip + skipped
        problems += [f"{rel}: missing path {p}" for p in missing_paths(paths)]
        blocks = fenced_blocks(text)
        for b in blocks:
            if b["lang"] == "mermaid":
                n_mmd += 1
                problems += [f"{rel}:{b['start']}: {p}" for p in check_mermaid(b["body"])]
                sp, ne = check_state_sync(b["body"])
                n_edges += ne
                problems += [f"{rel}:{b['start']}: {p}" for p in sp]
            elif b["lang"] == "json" and b["schema"]:
                if schemas is None:
                    if a.require_schemas:
                        problems.append(f"{rel}:{b['start']}: schemas not importable (use .envs/sonic/bin/python)")
                    continue
                n_json += 1
                err = check_schema_block(schemas, b["schema"], b["body"])
                if err:
                    problems.append(f"{rel}:{b['start']}: {err}")
        ip, ni = check_includes(doc, blocks)
        n_inc += ni
        problems += [f"{rel}: {p}" for p in ip]
        if "methods" in Path(rel).name:
            problems += [f"{rel}: {p}" for p in check_claims(text)]
    schema_txt = str(n_json) if schemas is not None else "skipped (pydantic not importable)"
    if not a.quiet:
        for p in problems:
            print("PROBLEM", p)
        print(f"docs {len(a.docs)} | paths {n_paths - sum('missing path' in p for p in problems)} ok "
              f"{sum('missing path' in p for p in problems)} missing (runs/ skipped {n_skip}) | mermaid {n_mmd} | "
              f"includes {n_inc} | state edges {n_edges} | schemas {schema_txt} | PROBLEMS {len(problems)}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
