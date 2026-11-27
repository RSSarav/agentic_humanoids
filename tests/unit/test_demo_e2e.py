"""Storyboard / config tests of the end-to-end demo video (``configs/demo_e2e.yaml``, ``scripts/demo_e2e/*``). CPU only.

Run: .envs/sonic/bin/python -m pytest tests/unit/test_demo_e2e.py -q
"""

from __future__ import annotations

import copy
import doctest
import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
CFG = REPO / "configs/demo_e2e.yaml"


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def be():
    return _load("build_e2e_demo", "scripts/demo_e2e/build_e2e_demo.py")


@pytest.fixture(scope="module")
def sb(be):
    return be.load_storyboard(CFG)


def _local_inputs(storyboard) -> list[str]:
    """Repo-relative input paths the storyboard reads from git-ignored, host-local folders (``internal/``, ``runs/``)."""
    out: list[str] = []

    def walk(x, key=""):
        if key == "output":
            return
        if isinstance(x, dict):
            for k, v in x.items():
                walk(v, k)
        elif isinstance(x, list):
            for v in x:
                walk(v, key)
        elif isinstance(x, str) and x.startswith(("internal/", "runs/")):
            out.append(x)

    walk(storyboard)
    return sorted(set(out))


def _missing_inputs(storyboard) -> list[str]:
    return [p for p in _local_inputs(storyboard) if not (REPO / p).exists()]


def _skip_without_inputs(storyboard) -> None:
    """These tests check provenance against clips and result notes that exist only on the host that produced them
    (``internal/`` and ``runs/`` are git-ignored), so they skip cleanly elsewhere instead of failing."""
    miss = _missing_inputs(storyboard)
    if miss:
        pytest.skip(f"{len(miss)} host-local demo input(s) absent (e.g. {miss[0]}); run on the host with the results")


def test_storyboard_valid_and_run_substituted(be, sb):
    assert be.validate_storyboard(sb) == []
    assert "{run}" not in str(sb)
    assert sb["output"]["max_mb"] <= 60 and sb["output"]["width"] == 1280 and sb["output"]["height"] == 720


def test_six_stages_in_order_each_with_module_and_command(sb):
    stages = [s["stage"] for s in sb["segments"] if s.get("stage") is not None]
    assert sorted(set(stages)) == [1, 2, 3, 4, 5, 6]
    assert stages == sorted(stages), "stages must appear in pipeline order"
    for s in sb["segments"]:
        if s.get("stage") is not None:
            assert s.get("module") and s.get("command"), s["id"]


def test_story_order_title_architecture_stages_results_appendix_closing(sb):
    ids = [s["id"] for s in sb["segments"]]
    assert ids[0] == "title" and ids[1] == "architecture" and ids[-1] == "closing"
    first_stage = next(i for i, s in enumerate(sb["segments"]) if s.get("stage") is not None)
    assert ids.index("results_card") > first_stage
    assert ids.index("results_card") < ids.index("appendix_card")


def test_run_numbers_are_read_from_json_not_typed(sb):
    run = sb["run_dir"]
    for s in sb["segments"]:
        if s.get("stage") is None:
            continue
        for key in ("numbers", "lines"):
            for e in s.get(key, []) or []:
                if isinstance(e, dict) and e["source"].startswith(run):
                    assert e.get("fields"), f"{s['id']}: run numbers must come through fields"


def test_markdown_provenance(be, sb):
    """Every number on a Markdown-sourced line appears in its results file (run JSON files may be absent in a clone)."""
    _skip_without_inputs(sb)
    if not (REPO / "internal/results").is_dir():
        pytest.skip("internal/ not present in this clone")
    problems = be.bd.verify_numbers(sb, REPO, skip_missing_runs=True)
    assert problems == []


def test_disclosures_cover_agent_and_grasp(sb):
    text = str(sb).lower()
    assert "replayed" in sb["disclosure"].lower() and "simulation only" in sb["disclosure"].lower()
    assert "attachment" in text
    pick = next(s for s in sb["segments"] if s["id"] == "e_pick_gen")
    assert "attachment" in pick["disclosure_extra"].lower()


def test_diagram_edges_reference_boxes_and_render(be, sb):
    ids = {b["id"] for b in sb["diagram"]["boxes"]}
    for e in sb["diagram"]["edges"]:
        assert e[0] in ids and e[1] in ids
    p = be.E2EPainter(sb.get("style", {}), 1280, 720)
    seg = next(s for s in sb["segments"] if s["kind"] == "diagram")
    assert p.diagram(seg, sb["diagram"], sb["disclosure"]).size == (1280, 720)


def test_validator_rejects_bad_storyboards(be, sb):
    bad = copy.deepcopy(sb)
    bad["output"]["max_mb"] = 61
    stage = next(s for s in bad["segments"] if s.get("stage") is not None)
    stage.pop("command")
    errs = be.validate_storyboard(bad)
    assert "output.max_mb above 60" in errs and any("module and command" in e for e in errs)


def test_planned_duration_in_range(be, sb):
    """With nominal durations for the run clips (8, 6 and 30 s at speed 1), the plan stays within 3-5 min."""
    _skip_without_inputs(sb)
    nominal = {"s4_candidates": 8.0, "s4_ik": 6.0, "s5_execution": 30.0}

    def probe(path):
        name = Path(path).stem
        dur = next((v for k, v in nominal.items() if name.endswith(k.split("_", 1)[1])), None)
        return {"duration": dur if dur is not None else be.bd.probe_video(path)["duration"], "width": 640, "height": 480, "fps": 25.0}

    def fake_resolve(clip, root=REPO):
        p = root / clip["path"]
        if p.is_file():
            return p, "path"
        fb = clip.get("fallback")
        if fb and (root / fb).is_file():
            return root / fb, "fallback"
        return p, "missing"

    if not (REPO / "internal/results").is_dir():
        pytest.skip("internal/ not present in this clone")
    orig = be.bd.resolve_clip
    be.bd.resolve_clip = fake_resolve
    try:
        tl = be.plan(sb, REPO, probe)
    finally:
        be.bd.resolve_clip = orig
    total = sum(r["duration_s"] for r in tl)
    assert sb["output"]["min_s"] <= total <= sb["output"]["max_s"], total


@pytest.mark.parametrize("rel", ["scripts/demo_e2e/build_e2e_demo.py", "scripts/demo_e2e/run_e2e.py",
                                 "scripts/demo_e2e/render_stages.py", "scripts/demo_e2e/api1_request.py"])
def test_doctests(rel):
    if rel.endswith("build_e2e_demo.py"):  # its examples read the host-local demo inputs
        _skip_without_inputs(_load("build_e2e_demo_sb", rel).load_storyboard(CFG))
    mod = _load(Path(rel).stem + "_dt", rel)
    r = doctest.testmod(mod, optionflags=doctest.ELLIPSIS)
    assert r.failed == 0
