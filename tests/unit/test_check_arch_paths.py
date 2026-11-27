"""Tests for scripts/dev/check_arch_paths.py (issues 115 / 122: architecture doc + methods draft checker).

Run (CPU, any env; schema checks only run where pydantic + the package import, e.g. .envs/sonic):
    .envs/sonic/bin/python -m pytest -p no:cacheprovider tests/unit/test_check_arch_paths.py \
        --doctest-modules scripts/dev/check_arch_paths.py -q
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("check_arch_paths", ROOT / "scripts/dev/check_arch_paths.py")
cap = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cap)

ARCH = ROOT / "internal/Docs/architecture/README.md"
DIAGRAMS = ROOT / "internal/Docs/architecture/diagrams"
# The architecture sources and the methods draft are not distributed with the repository; tests that read them skip
# when they are absent (a fresh clone).
needs_sources = pytest.mark.skipif(not ARCH.is_file(), reason="architecture sources not present in this checkout")


def test_paths_skip_templates_planned_and_runs():
    text = ("`src/agentic_humanoids/orchestrator/` and `src/agentic_humanoids/<module>/README.md`\n"
            "`tests/unit/test_orchestrator_*.py`, internal/results/phase3_M3B_completed.{md,mp4}\n"
            "`src/agentic_humanoids/nothing.py` (proposed)\n"
            "runs/a/b.json and configs/orchestrator.yaml.")
    paths, skipped = cap.find_repo_paths(text)
    assert paths == ["src/agentic_humanoids/orchestrator/", "configs/orchestrator.yaml"]
    assert skipped == 1
    assert cap.missing_paths(paths) == []
    assert cap.missing_paths(["src/agentic_humanoids/not_a_module/x.py"]) == ["src/agentic_humanoids/not_a_module/x.py"]


def test_paths_inside_mermaid_labels_are_found():
    paths, _ = cap.find_repo_paths('A["x<br/>src/agentic_humanoids/tracking/sonic_tracker.py"]')
    assert paths == ["src/agentic_humanoids/tracking/sonic_tracker.py"]


def test_mermaid_checks():
    assert cap.check_mermaid('flowchart LR\n  A["label (with ] bracket"] --> B') == []
    assert cap.check_mermaid("stateDiagram-v2\n  [*] --> A\n  A --> [*]") == []
    assert cap.check_mermaid("flowchart LR\n  A(x --> B")[0].startswith("unbalanced brackets on line 2")
    assert cap.check_mermaid("%% file: x.mmd\n%% comment") == ["empty diagram"]
    assert cap.check_mermaid("nonsense\n A --> B") == ["unknown diagram type 'nonsense'"]


@needs_sources
def test_state_sync_matches_code_and_detects_drift():
    body = (DIAGRAMS / "06_api3_states.mmd").read_text()
    probs, n = cap.check_state_sync(body)
    assert probs == [] and n == 23
    probs, _ = cap.check_state_sync(body + "\n  DONE --> OBSERVE\n")
    assert probs == ["not in code: DONE --> OBSERVE"]
    probs, _ = cap.check_state_sync(body.replace("  VERIFY --> GROUND : more plan steps\n", ""))
    assert probs == ["missing in diagram: VERIFY --> GROUND"]


def test_module_constant_reads_tuple_concatenation(tmp_path):
    py = tmp_path / "m.py"
    py.write_text('_F = ("X",)\nT: dict = {"A": ("B",) + _F, "B": ()}\n')
    assert cap.module_constant(py, "T") == {"A": ("B", "X"), "B": ()}
    with pytest.raises(KeyError):
        cap.module_constant(py, "MISSING")


def test_includes_sync_round_trip(tmp_path):
    (tmp_path / "d.mmd").write_text("%% file: d.mmd\nflowchart LR\n  A --> B\n")
    doc = tmp_path / "doc.md"
    doc.write_text("# t\n\n```mermaid\n%% file: d.mmd\n```\n\ntext\n")
    probs, n = cap.check_includes(doc, cap.fenced_blocks(doc.read_text()))
    assert n == 1 and "differs" in probs[0]
    assert cap.sync_includes(doc) is True
    assert cap.sync_includes(doc) is False
    assert cap.check_includes(doc, cap.fenced_blocks(doc.read_text())) == ([], 1)
    assert doc.read_text().endswith("```\n\ntext\n")


@needs_sources
def test_every_diagram_file_is_embedded_in_the_architecture_doc():
    text = ARCH.read_text()
    for f in sorted(DIAGRAMS.glob("*.mmd")):
        assert f"%% file: diagrams/{f.name}" in text, f.name


def test_claims_rules():
    bad = cap.check_claims("## 2. Contributions\nThe layer eliminates drift.\n\n## 3. X\nDreamVLA has no planner.\n")
    assert len(bad) == 2
    ok = ("## 2. Contributions\nIt aims to reduce drift; the servo re-solves the block.\n\n## 12. Related\n"
          "DreamVLA (arXiv 2611.10872) Table 3 reports two rows:\n- Button 68.0 %\n"
          "We cite DreamVLA only as context [U].\n")
    assert cap.check_claims(ok) == []


@needs_sources
def test_schema_examples_validate_where_pydantic_is_available():
    schemas = cap.load_schemas()
    if schemas is None:
        pytest.skip("pydantic / agentic_humanoids.schemas not importable in this interpreter")
    blocks = [b for b in cap.fenced_blocks(ARCH.read_text()) if b["lang"] == "json" and b["schema"]]
    assert {b["schema"] for b in blocks} == {"MotionRequest", "MotionResult", "SkillRequest", "ExecutionResult",
                                             "TaskResult"}
    for b in blocks:
        assert cap.check_schema_block(schemas, b["schema"], b["body"]) is None, b["schema"]
    assert "validation failed" in cap.check_schema_block(schemas, "SkillRequest", '{"skill_id": ""}')
    assert cap.check_schema_block(schemas, "NoSuchModel", "{}") == "unknown schema NoSuchModel"


@needs_sources
def test_committed_docs_pass():
    assert cap.main(["--quiet"]) == 0
