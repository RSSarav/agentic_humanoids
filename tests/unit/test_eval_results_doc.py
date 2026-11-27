"""Tests for the results write-up tooling (``agentic_humanoids.eval.results_doc``, ``scripts/eval/results_doc.py``,
``scripts/dev/trace_numbers.py``).

Run (CPU):
    .envs/sonic/bin/python -m pytest -q tests/unit/test_eval_results_doc.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from agentic_humanoids.eval.results_doc import (ResultsDocConfig, ResultsDocError, Section, bare_table_numbers, check,
                                                load_results_doc_config, parse_placeholder, render, resolve, section_text,
                                                snapshot, splice)  # fmt: skip

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture()
def data(tmp_path: Path) -> Path:
    (tmp_path / "E1/dr_on").mkdir(parents=True)
    (tmp_path / "E1/verdict.json").write_text(json.dumps({"verdict": "supported", "median_ci": [-557.0, -524.0],
                                                          "spearman": {"B": {"rho": -0.3724, "p": None}}}))  # fmt: skip
    (tmp_path / "E1/dr_on/summary.csv").write_text("arm,successes,n_scored,success_lo,empty\nA,0,70,0.0,\nB,35,70,0.385714,\n")
    (tmp_path / "E1/dr_on/paired.csv").write_text("arm_a,arm_b,metric,diff,ci\nA,B,success,0.5,0.3857;0.6143\n")
    return tmp_path


def test_parse_placeholder_parts():
    assert parse_placeholder("a/b.csv[arm=B,dr=on]#ci.1|+.3f") == {"file": "a/b.csv", "sel": {"arm": "B", "dr": "on"},
                                                                    "key": "ci.1", "fmt": "+.3f"}  # fmt: skip
    for bad in ("no-key.json", "f.csv[arm]#x"):
        with pytest.raises(ResultsDocError):
            parse_placeholder(bad)


def test_resolve_json_csv_and_list_cells(data: Path):
    assert resolve("E1/verdict.json#verdict", data) == "supported"
    assert resolve("E1/verdict.json#median_ci.0|.1f", data) == "-557.0"
    assert resolve("E1/verdict.json#spearman.B.rho|.2f", data) == "-0.37"
    assert resolve("E1/dr_on/summary.csv[arm=B]#successes|d", data) == "35"
    assert resolve("E1/dr_on/summary.csv[arm=B]#success_lo|.1%", data) == "38.6%"
    assert resolve("E1/dr_on/summary.csv[arm=A]#success_lo|.3f", data) == "0.000"
    assert resolve("E1/dr_on/paired.csv[arm_a=A,arm_b=B,metric=success]#ci.1|+.3f", data) == "+0.614"


@pytest.mark.parametrize("body, msg", [
    ("E1/nope.json#x", "no such data file"),
    ("E1/dr_on/summary.csv[arm=C]#successes", "0 rows match"),
    ("E1/dr_on/summary.csv#successes", "2 rows match"),
    ("E1/dr_on/summary.csv[arm=B]#missing", "no column"),
    ("E1/dr_on/summary.csv[arm=B]#empty", "empty value"),
    ("E1/verdict.json#spearman.B.p", "empty value"),
    ("E1/verdict.json#verdict|.2f", "needs a number"),
    ("E1/verdict.json#median_ci.5", "no key"),
])  # fmt: skip
def test_resolve_errors(data: Path, body: str, msg: str):
    with pytest.raises(ResultsDocError, match=msg):
        resolve(body, data)


def test_render_literal_and_problems(data: Path):
    text, problems = render("k {{summary:E1/dr_on/summary.csv[arm=B]#successes|d}}\n{{lit:x 5}} {{summary:E1/x.json#y}}\n", data)
    assert text == "k 35\nx 5 ??\n"
    assert problems == ["line 2: no such data file: E1/x.json"]


def test_negative_zero_is_printed_as_zero(data: Path):
    (data / "z.json").write_text('{"v": -0.0001}')
    assert resolve("z.json#v|.2f", data) == "0.00"


def test_bare_table_numbers_rules():
    t = ("| sigma | 0 | 1 |\n|---|---|---|\n"                         # header row numbers are allowed
         "| B | {{summary:f.csv[arm=B]#x|.3f}} | {{lit:0.5}} |\n"      # placeholders (with |) and literals are fine
         "| E1 API-2 z1.00 `m4r5 8` | ok | - |\n"                      # identifiers and code spans are fine
         "| runs | 35/70 | [0.1, -0.2] |\n"                           # hand-typed numbers are flagged
         "text 5 outside tables\n")  # fmt: skip
    assert bare_table_numbers(t) == [(5, "35/70"), (5, "[0.1, -0.2]")]


def test_splice_and_section_text_round_trip():
    doc = "# Results\n\nintro\n"
    once = splice(doc, "bench", "v1\n", "t.md.in")
    assert section_text(once, "bench") == "v1\n" and once.startswith(doc)
    twice = splice(once, "bench", "v2", "t.md.in")
    assert section_text(twice, "bench") == "v2\n" and "v1" not in twice and twice.count("BEGIN GENERATED") == 1
    assert section_text(doc, "bench") is None


def test_snapshot_copies_and_records_absent(tmp_path: Path):
    a = tmp_path / "runs/E1_x/_analysis"
    (a / "dr_on").mkdir(parents=True)
    (a / "verdict.json").write_text("{}")
    (a / "dr_on/summary.csv").write_text("arm\nB\n")
    (tmp_path / "runs/rep").mkdir()
    (tmp_path / "runs/rep/by_arm.csv").write_text("arm\nB\n")
    cfg = ResultsDocConfig(config_version=1, data_root="docs/d", experiments={"E1": "runs/E1_x"},
                           analysis_files=["verdict.json", "dr_on/summary.csv", "selection.csv"],
                           reports={"timing": {"dir": "runs/rep", "files": ["by_arm.csv"]}}, sections={})  # fmt: skip
    m = snapshot(cfg, tmp_path)
    assert sorted(m["files"]) == ["E1/dr_on/summary.csv", "E1/verdict.json", "timing/by_arm.csv"]
    assert m["absent"] == ["E1/selection.csv"]
    assert m["files"]["E1/verdict.json"]["source"] == "runs/E1_x/_analysis/verdict.json"
    assert json.loads((tmp_path / "docs/d/MANIFEST.json").read_text())["files"] == m["files"]
    bad = cfg.model_copy(update={"experiments": {"E9": "runs/none"}})
    with pytest.raises(ResultsDocError, match="no analysis directory"):
        snapshot(bad, tmp_path)


def test_check_detects_stale_doc_and_changed_data(tmp_path: Path):
    a = tmp_path / "runs/E1_x/_analysis"
    a.mkdir(parents=True)
    (a / "verdict.json").write_text('{"verdict": "supported"}')
    cfg = ResultsDocConfig(config_version=1, data_root="d", experiments={"E1": "runs/E1_x"}, analysis_files=["verdict.json"],
                           sections={"s": Section(template="t.md.in", doc="r.md")})  # fmt: skip
    snapshot(cfg, tmp_path)
    (tmp_path / "d/t.md.in").write_text("H1 {{summary:E1/verdict.json#verdict}}\n")
    (tmp_path / "r.md").write_text("# R\n")
    rep = check(cfg, tmp_path)
    assert not rep["ok"] and rep["sections"]["s"]["stale"]
    body, _ = render((tmp_path / "d/t.md.in").read_text(), tmp_path / "d")
    (tmp_path / "r.md").write_text(splice("# R\n", "s", body, "t.md.in"))
    assert check(cfg, tmp_path)["ok"]
    (tmp_path / "d/E1/verdict.json").write_text('{"verdict": "edited by hand"}')
    rep = check(cfg, tmp_path)
    assert not rep["ok"] and rep["data"]["changed"] == ["E1/verdict.json"]


def test_config_loads():
    c = load_results_doc_config()
    assert c.sections["benchmark"].template == "benchmark.md.in"
    assert {"E1", "E2", "E3", "E4", "ABL", "E1W"} <= set(c.experiments)


def test_committed_results_doc_traces():
    """The tracked docs/results.md benchmark section matches a fresh render of the tracked snapshot."""
    cfg = load_results_doc_config()
    if not (ROOT / cfg.data_root / "MANIFEST.json").is_file():
        pytest.skip("no results snapshot in this checkout")
    rep = check(cfg, ROOT)
    assert rep["ok"], rep


def test_trace_numbers_script_exit_code():
    r = subprocess.run([sys.executable, str(ROOT / "scripts/dev/trace_numbers.py")], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "-> OK" in r.stdout
