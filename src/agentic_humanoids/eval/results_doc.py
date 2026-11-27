"""Results write-up: numbers in a generated doc section come from placeholders resolved against a tracked snapshot of the
analysis outputs (``configs/eval/results_doc.yaml`` ``data_root``), never typed by hand.

Placeholders (in a template):

* ``{{summary:<file>#<key>|<fmt>}}``: ``<file>`` is relative to the data root. JSON: ``<key>`` is a dotted path (list
  indices are integers). CSV: ``<file>[col=val,...]`` must select exactly one row, and ``<key>`` is a column, or
  ``<column>.<i>`` for item ``i`` of a ``;``-separated cell (the analysis writes intervals as ``lo;hi``).
  ``|<fmt>`` is optional: a Python format spec applied to the number (``.3f``, ``.1%``, ``+.1f``; ``d`` rounds to an int).
* ``{{lit:<text>}}``: a deliberately literal value, rendered verbatim and counted by :func:`check`.

A generated section sits in its doc between ``<!-- BEGIN GENERATED: <name> ... -->`` and ``<!-- END GENERATED: <name> -->``.

Example:
    >>> import tempfile
    >>> root = Path(tempfile.mkdtemp()); (root / "E1").mkdir()
    >>> _ = (root / "E1/verdict.json").write_text(json.dumps({"verdict": "supported", "median_ci": [-557.0, -524.0]}))
    >>> _ = (root / "E1/summary.csv").write_text("arm,successes,n\\nA,0,70\\nB,35,70\\n")
    >>> render("H1 {{summary:E1/verdict.json#verdict}}: B {{summary:E1/summary.csv[arm=B]#successes|d}}/"
    ...        "{{summary:E1/summary.csv[arm=B]#n|d}}, CI upper {{summary:E1/verdict.json#median_ci.1|.1f}}", root)
    ('H1 supported: B 35/70, CI upper -524.0', [])
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from agentic_humanoids.common.config import ConfigModel, load_config

__all__ = ["ReportSource", "Section", "ResultsDocConfig", "load_results_doc_config", "ResultsDocError", "parse_placeholder",
           "resolve", "render", "bare_table_numbers", "splice", "section_text", "snapshot", "check"]  # fmt: skip

PLACEHOLDER = re.compile(r"\{\{(summary|lit):(.*?)\}\}")
_SPEC = re.compile(r"^(?P<file>[^\[#|]+)(?:\[(?P<sel>[^\]]*)\])?#(?P<key>[^|]+)(?:\|(?P<fmt>.+))?$")
_NUM = re.compile(r"(?<![\w.-])[-+]?\d+(?:\.\d+)?")  # a standalone number, not part of E1 / API-2 / z1.00
_SEP = re.compile(r"^\|\s*:?-{3,}")
_CODE = re.compile(r"`[^`]*`")


class ReportSource(BaseModel):
    """A report directory and the files copied from it into the snapshot."""

    dir: str
    files: list[str]


class Section(BaseModel):
    """A generated section: its template (relative to ``data_root``) and the doc it is rendered into."""

    template: str
    doc: str


class ResultsDocConfig(ConfigModel):
    """``configs/eval/results_doc.yaml``.

    Example:
        >>> c = load_results_doc_config(); c.data_root, c.experiments["E1"], c.sections["benchmark"].doc
        ('docs/results_data', 'runs/E1_m4r5', 'docs/results.md')
    """

    data_root: str
    experiments: dict[str, str]
    analysis_files: list[str]
    reports: dict[str, ReportSource] = {}
    sections: dict[str, Section]


def load_results_doc_config(name: str = "eval/results_doc", overrides: list[str] | None = None) -> ResultsDocConfig:
    """Load the write-up config.

    Example:
        >>> load_results_doc_config(overrides=["data_root=/tmp/x"]).data_root
        '/tmp/x'
    """
    return load_config(name, overrides, model=ResultsDocConfig)  # type: ignore[return-value]


class ResultsDocError(ValueError):
    """A placeholder that does not resolve (bad syntax, missing file, no unique row, missing key, empty value)."""


def parse_placeholder(body: str) -> dict[str, Any]:
    """Split the body of a ``summary`` placeholder into file, row selector, key and format.

    Example:
        >>> parse_placeholder("E1/dr_on/summary.csv[arm=B,dr=on]#success_rate|.3f")
        {'file': 'E1/dr_on/summary.csv', 'sel': {'arm': 'B', 'dr': 'on'}, 'key': 'success_rate', 'fmt': '.3f'}
        >>> parse_placeholder("E1/verdict.json#verdict")["sel"] is None
        True
    """
    m = _SPEC.match(body.strip())
    if not m:
        raise ResultsDocError(f"bad placeholder syntax: {body!r}")
    sel = None
    if m["sel"] is not None:
        try:
            sel = dict(kv.split("=", 1) for kv in m["sel"].split(",") if kv)
        except ValueError:
            raise ResultsDocError(f"bad row selector (want col=val,...): {m['sel']!r}") from None
    return {"file": m["file"].strip(), "sel": sel, "key": m["key"].strip(), "fmt": m["fmt"]}


def _load(path: Path, cache: dict[Path, Any]) -> Any:
    if path not in cache:
        if not path.is_file():
            raise ResultsDocError(f"no such data file: {path.parent.name}/{path.name}")
        if path.suffix == ".csv":
            with path.open(newline="") as fh:
                cache[path] = list(csv.DictReader(fh))
        else:
            cache[path] = json.loads(path.read_text())
    return cache[path]


def _fmt(value: Any, fmt: str | None) -> str:
    if value is None or value == "" or (isinstance(value, float) and value != value):
        raise ResultsDocError("empty value")
    if fmt is None:
        return str(value)
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ResultsDocError(f"format {fmt!r} needs a number, got {value!r}") from None
    s = format(int(round(v)), fmt) if fmt.endswith("d") else format(v, fmt)
    return s[1:] if re.fullmatch(r"-0(\.0*)?%?", s) else s  # no "-0.0"


def resolve(body: str, root: str | Path, cache: dict[Path, Any] | None = None) -> str:
    """Resolve one ``summary`` placeholder body against the data root.

    Example:
        >>> import tempfile
        >>> root = Path(tempfile.mkdtemp()); _ = (root / "t.csv").write_text("arm,rate\\nA,0.5\\nA,0.4\\n")
        >>> resolve("t.csv[arm=A]#rate", root)
        Traceback (most recent call last):
        ...
        agentic_humanoids.eval.results_doc.ResultsDocError: t.csv[arm=A]: 2 rows match (want exactly 1)
    """
    cache = {} if cache is None else cache
    p = parse_placeholder(body)
    data = _load(Path(root) / p["file"], cache)
    if isinstance(data, list) and data and isinstance(data[0], dict) and Path(p["file"]).suffix == ".csv":
        sel = p["sel"] or {}
        rows = [r for r in data if all(r.get(k) == v for k, v in sel.items())]
        if len(rows) != 1:
            raise ResultsDocError(f"{p['file']}[{','.join(f'{k}={v}' for k, v in sel.items())}]: {len(rows)} rows match (want exactly 1)")
        key, row = p["key"], rows[0]
        if key in row:
            return _fmt(row[key], p["fmt"])
        col, _, idx = key.rpartition(".")
        if col in row and idx.isdigit() and row[col]:  # "lo;hi" list cells: <col>.<i>
            parts = row[col].split(";")
            if int(idx) < len(parts):
                return _fmt(parts[int(idx)], p["fmt"])
        raise ResultsDocError(f"{p['file']}: no column {key!r}")
    cur = data
    for part in p["key"].split("."):
        try:
            cur = cur[int(part)] if isinstance(cur, list) else cur[part]
        except (KeyError, IndexError, ValueError, TypeError):
            raise ResultsDocError(f"{p['file']}: no key {p['key']!r} (failed at {part!r})") from None
    return _fmt(cur, p["fmt"])


def render(template: str, root: str | Path) -> tuple[str, list[str]]:
    """Replace every placeholder; unresolvable ones become ``??`` and are listed as ``"line N: <error>"``.

    Example:
        >>> import tempfile
        >>> root = Path(tempfile.mkdtemp()); _ = (root / "v.json").write_text('{"n": 70}')
        >>> render("n = {{summary:v.json#n|d}}, k = {{summary:v.json#k}}, {{lit:x 5 seeds}}", root)
        ('n = 70, k = ??, x 5 seeds', ["line 1: v.json: no key 'k' (failed at 'k')"])
    """
    cache: dict[Path, Any] = {}
    problems: list[str] = []
    out = []
    for i, line in enumerate(template.splitlines(keepends=True), 1):
        def sub(m: re.Match) -> str:
            if m[1] == "lit":
                return m[2]
            try:
                return resolve(m[2], root, cache)
            except ResultsDocError as e:
                problems.append(f"line {i}: {e}")
                return "??"
        out.append(PLACEHOLDER.sub(sub, line))
    return "".join(out), problems


def bare_table_numbers(template: str) -> list[tuple[int, str]]:
    """Table body cells of a template that contain a number outside a placeholder or code span (header rows are skipped).

    Example:
        >>> t = "| arm | n |\\n|---|---|\\n| B | {{summary:x.csv[arm=B]#n|d}} |\\n| `m4r5` C3, API-2 | 35/70 |\\n"
        >>> bare_table_numbers(t)
        [(4, '35/70')]
    """
    lines = template.splitlines()
    hits = []
    for i, line in enumerate(lines):
        s = line.strip()
        if not s.startswith("|") or _SEP.match(s) or (i + 1 < len(lines) and _SEP.match(lines[i + 1].strip())):
            continue
        masked = PLACEHOLDER.sub("\u00a7", s)  # placeholders may contain "|" (the format separator)
        for cell in masked.strip("|").split("|"):
            if _NUM.search(_CODE.sub("", cell)):
                hits.append((i + 1, cell.strip()))
    return hits


def _markers(name: str) -> tuple[re.Pattern, str, str]:
    begin = f"<!-- BEGIN GENERATED: {name} (from {{tpl}} by scripts/eval/results_doc.py render; edit the template) -->"
    end = f"<!-- END GENERATED: {name} -->"
    pat = re.compile(rf"<!-- BEGIN GENERATED: {re.escape(name)}\b[^>]*-->\n(.*?)<!-- END GENERATED: {re.escape(name)} -->", re.S)
    return pat, begin, end


def section_text(doc: str, name: str) -> str | None:
    """The current body of generated section ``name`` in ``doc`` (``None`` when absent).

    Example:
        >>> section_text(splice("# R\\n", "bench", "body\\n", "t.md.in"), "bench")
        'body\\n'
    """
    m = _markers(name)[0].search(doc)
    return m[1] if m else None


def splice(doc: str, name: str, body: str, template: str = "the template") -> str:
    """Put ``body`` into generated section ``name`` (appended at the end of ``doc`` when the section is absent).

    Example:
        >>> d = splice("# R\\n", "bench", "v1\\n", "t.md.in"); splice(d, "bench", "v2\\n", "t.md.in").count("v2"), d.count("v1")
        (1, 1)
    """
    pat, begin, end = _markers(name)
    block = f"{begin.format(tpl=template)}\n{body if body.endswith(chr(10)) else body + chr(10)}{end}"
    if pat.search(doc):
        return pat.sub(lambda _m: block, doc, count=1)
    return doc + ("" if doc.endswith("\n\n") else "\n" if doc.endswith("\n") else "\n\n") + block + "\n"


def _sha16(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def snapshot(cfg: ResultsDocConfig, repo: str | Path) -> dict[str, Any]:
    """Copy the configured analysis outputs into ``data_root`` and write ``MANIFEST.json`` (sha16, bytes, source per file).

    Files listed in the config that a source does not have are recorded under ``absent``; a missing source directory is
    an error.

    Example:
        >>> import tempfile
        >>> repo = Path(tempfile.mkdtemp()); a = repo / "runs/E1_x/_analysis"; a.mkdir(parents=True)
        >>> _ = (a / "verdict.json").write_text('{"verdict": "supported"}')
        >>> c = ResultsDocConfig(config_version=1, data_root="d", experiments={"E1": "runs/E1_x"},
        ...                      analysis_files=["verdict.json", "selection.csv"], sections={})
        >>> m = snapshot(c, repo); sorted(m["files"]), m["absent"]
        (['E1/verdict.json'], ['E1/selection.csv'])
    """
    repo = Path(repo)
    root = repo / cfg.data_root
    jobs: list[tuple[str, Path]] = []
    for alias, d in cfg.experiments.items():
        src = repo / d / "_analysis"
        if not src.is_dir():
            raise ResultsDocError(f"no analysis directory for {alias}: {d}/_analysis")
        jobs += [(f"{alias}/{f}", src / f) for f in cfg.analysis_files]
    for alias, rs in cfg.reports.items():
        if not (repo / rs.dir).is_dir():
            raise ResultsDocError(f"no report directory for {alias}: {rs.dir}")
        jobs += [(f"{alias}/{f}", repo / rs.dir / f) for f in rs.files]
    files, absent = {}, []
    for rel, src in jobs:
        if not src.is_file():
            absent.append(rel)
            continue
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        files[rel] = {"sha16": _sha16(dst), "bytes": dst.stat().st_size, "source": str(src.relative_to(repo))}
    manifest = {"files": files, "absent": absent}
    (root / "MANIFEST.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return manifest


def check(cfg: ResultsDocConfig, repo: str | Path, sections: list[str] | None = None) -> dict[str, Any]:
    """Trace every number of the generated sections: placeholders resolve, no hand-typed table numbers, the rendered text
    matches the doc, and the snapshot files match ``MANIFEST.json``. ``ok`` is true only when all four hold.

    Example:
        >>> import tempfile
        >>> repo = Path(tempfile.mkdtemp()); (repo / "d").mkdir(); (repo / "docs").mkdir()
        >>> _ = (repo / "d/v.json").write_text('{"n": 70}')
        >>> _ = (repo / "d/MANIFEST.json").write_text(json.dumps({"files": {"v.json": {"sha16": _sha16(repo / "d/v.json")}}}))
        >>> _ = (repo / "d/t.md.in").write_text("| arm | n |\\n|---|---|\\n| B | {{summary:v.json#n|d}} |\\n")
        >>> c = ResultsDocConfig(config_version=1, data_root="d", experiments={}, analysis_files=[],
        ...                      sections={"s": Section(template="t.md.in", doc="docs/r.md")})
        >>> _ = (repo / "docs/r.md").write_text("# R\\n"); check(c, repo)["ok"]
        False
        >>> _ = (repo / "docs/r.md").write_text(splice("# R\\n", "s", render((repo / "d/t.md.in").read_text(), repo / "d")[0], "t.md.in"))
        >>> r = check(c, repo); r["ok"], r["sections"]["s"]["placeholders"]
        (True, 1)
    """
    repo = Path(repo)
    root = repo / cfg.data_root
    out: dict[str, Any] = {"sections": {}, "data": {"changed": [], "missing": []}}
    man_p = root / "MANIFEST.json"
    man = json.loads(man_p.read_text()) if man_p.is_file() else {"files": {}}
    if not man_p.is_file():
        out["data"]["missing"].append("MANIFEST.json")
    for rel, meta in man.get("files", {}).items():
        p = root / rel
        if not p.is_file():
            out["data"]["missing"].append(rel)
        elif _sha16(p) != meta.get("sha16"):
            out["data"]["changed"].append(rel)
    ok = not out["data"]["missing"] and not out["data"]["changed"]
    for name, sec in cfg.sections.items():
        if sections and name not in sections:
            continue
        tpl = (root / sec.template).read_text()
        body, problems = render(tpl, root)
        body = body if body.endswith("\n") else body + "\n"  # as splice() stores it
        doc_p = repo / sec.doc
        current = section_text(doc_p.read_text(), name) if doc_p.is_file() else None
        rep = {"placeholders": len(PLACEHOLDER.findall(tpl)), "literals": sum(1 for m in PLACEHOLDER.finditer(tpl) if m[1] == "lit"),
               "unresolved": problems, "bare_numbers": [f"line {i}: {c}" for i, c in bare_table_numbers(tpl)],
               "stale": current != body}  # fmt: skip
        out["sections"][name] = rep
        ok = ok and not problems and not rep["bare_numbers"] and not rep["stale"]
    out["ok"] = ok
    return out
