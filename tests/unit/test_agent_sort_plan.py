"""Ticket G1 acceptance (docs/plan_generalist_mvp.md section 5): replay cassette ``sort_001`` validates 6 steps with ids
intact, the agent is unblocked for the sort without changing any text it sees, and ``task: sort`` wires API-3.

The sort deployment is a list of agent config overrides (``configs/pipeline_sort.yaml`` ``agent.overrides``, also in the
golden case): ``place`` (catalogue status ``planned``) runs with the orchestrator's engineered executor, ``cube`` /
``bucket`` are accepted classes, ``max_steps`` 10. "the cubes" / "the buckets" is a collective reference, so validation
neither asks which cube nor rewrites an id.
"""

from __future__ import annotations

import pytest

from agentic_humanoids.agent.config import load_agent_config
from agentic_humanoids.agent.fixtures import GoldenSet, default_golden_dir
from agentic_humanoids.agent.llm.replay import ReplayProvider
from agentic_humanoids.agent.models import Plan, Subgoal
from agentic_humanoids.agent.pipeline import check_case, run_case
from agentic_humanoids.agent.semantics import load_agent_registry
from agentic_humanoids.agent.tools import catalogue_text
from agentic_humanoids.agent.validation import validate_plan
from agentic_humanoids.orchestrator.pipeline import load_pipeline_config

GS = GoldenSet.load()
CASE = GS.get("sort_001")
SCENE = GS.scene(CASE)
CASSETTE = default_golden_dir() / "cassettes" / "provider_contract.jsonl"
PAIRS = [("pick_side_table", "cube_red"), ("place", "bucket_red"), ("pick_side_table", "cube_green"),
         ("place", "bucket_green"), ("pick_side_table", "cube_blue"), ("place", "bucket_blue")]  # fmt: skip


def _sort_cfg(*extra: str):
    return load_agent_config([*CASE.agent_overrides, *extra])


def _deployed():
    cfg = _sort_cfg()
    return load_agent_registry(cfg.registry_profile).for_deployment(cfg.executable_skills, cfg.extra_accepts), cfg


def _plan(pairs):
    return Plan(steps=[Subgoal(step_id=f"s{i + 1}", skill_id=k, object_id=o, depends_on=[f"s{i}"] if i else [])
                       for i, (k, o) in enumerate(pairs)])  # fmt: skip


def _ids(res):
    return [(s.skill_id, s.object_id) for s in res.plan.steps]


def test_case_overrides_are_the_sort_pipelines():
    assert CASE.agent_overrides == load_pipeline_config(path="configs/pipeline_sort.yaml").agent.overrides
    assert load_pipeline_config(path="configs/pipeline_sort.yaml").task == "sort"


@pytest.mark.parametrize("provider", ["by_case", "by_hash"])
def test_sort_001_validates_six_steps_with_ids_intact(provider):
    prov = ReplayProvider(store=GS) if provider == "by_case" else ReplayProvider(cassette=CASSETTE, mode="by_hash")
    out = run_case(CASE, GS, provider=prov)
    assert check_case(CASE, out) == []
    first = out.first
    assert first.status.value == "PLAN" and _ids(first) == PAIRS and first.assumptions == []
    assert first.validation["ok"] and first.validation["non_executable_steps"] == []
    assert out.task_status.value == "SUCCEEDED" and out.execute_calls == [k for k, _ in PAIRS]
    assert sorted(out.grounded_targets) == sorted(o for _, o in PAIRS)


def test_ids_stay_intact_under_pick_nearest_too():
    reg, cfg = _deployed()
    rep = validate_plan(_plan(PAIRS), SCENE, CASE.instruction, reg, cfg.model_copy(update={"ambiguity_policy": "pick_nearest"}))
    assert rep.ok and rep.executable and _ids(rep) == PAIRS and rep.assumptions == []


def test_collective_reference_needs_the_plural_and_every_candidate():
    reg, cfg = _deployed()
    two = validate_plan(_plan(PAIRS[:2]), SCENE, CASE.instruction, reg, cfg)  # one cube of three: still a choice
    assert not two.ok and two.errors[0].code.value == "AMBIGUOUS_INSTRUCTION"
    singular = validate_plan(_plan(PAIRS), SCENE, "Put the cube into the bucket.", reg, cfg)
    assert not singular.ok and singular.errors[0].code.value == "AMBIGUOUS_INSTRUCTION"
    synonyms = validate_plan(_plan(PAIRS), SCENE, "Sort the blocks into the bins by colour.", reg, cfg)
    assert synonyms.ok and _ids(synonyms) == PAIRS


def test_without_the_sort_deployment_the_plan_stays_plan_only():
    """Default agent config: place is planned (plan-only) and cube is not an accepted class; nothing changed there."""
    cfg = load_agent_config(["registry_profile=all_skills"])
    reg = load_agent_registry("all_skills")
    rep = validate_plan(_plan(PAIRS), SCENE, CASE.instruction, reg, cfg)
    assert not rep.ok and rep.errors[0].detail["cause"] == "class_incompatible"
    reg_cube = reg.for_deployment([], {"pick_side_table": ["cube"]})
    rep = validate_plan(_plan(PAIRS), SCENE, CASE.instruction, reg_cube, cfg)
    assert rep.ok and not rep.executable and rep.non_executable_steps == ["s2", "s4", "s6"]


def test_the_deployment_changes_no_text_the_agent_sees_except_accepts():
    base = load_agent_registry("all_skills")
    reg, _ = _deployed()
    for sid in ("place", "pick_side_table", "return_to_ready", "shift_stance"):
        a, b = base.get(sid), reg.get(sid)
        assert (a.description, a.status, a.requires, a.effects) == (b.description, b.status, b.requires, b.effects)
    assert reg.get("place").status == "planned" and reg.get("place").executable
    assert reg.get("pick_side_table").accepts_classes == ("mug", "ball", "bottle", "cube")
    old, new = catalogue_text(base).splitlines(), catalogue_text(reg).splitlines()
    changed = [(o, n) for o, n in zip(old, new, strict=True) if o != n]
    assert [n.split(":")[0] for _, n in changed] == ["- pick_side_table", "- place"]
    for o, n in changed:  # only the accepts list differs
        assert o.split(" accepts=")[0] == n.split(" accepts=")[0]
        assert o.split(" requires=")[1] == n.split(" requires=")[1]


def test_deployment_settings_are_checked():
    reg = load_agent_registry("all_skills")
    with pytest.raises(ValueError, match="not in the skill catalogue"):
        reg.for_deployment(["fly"])
    with pytest.raises(ValueError, match="not in the skill catalogue"):
        reg.for_deployment([], {"fly": ["cube"]})
    assert reg.for_deployment() is reg


def test_task_sort_pipeline_runs_the_replayed_plan_through_api3_on_the_fake():
    """build_pipeline(task=sort): perceive the sort scene, the replayed sort_001 plan, ground, API-2 per step (a spy
    executor here: no API-1 / physics on CPU)."""
    import dataclasses

    from agentic_humanoids.orchestrator.execute_instruction import execute_instruction
    from agentic_humanoids.orchestrator.pipeline import build_pipeline
    from agentic_humanoids.schemas import ExecutionResult, ExecutionStatus, Provenance

    p = build_pipeline(load_pipeline_config(path="configs/pipeline_sort.yaml"), fake=True)
    assert p.describe()["task"] == "sort" and p.describe()["pick_task"] == "t200_sort"
    calls = []

    def spy(req, k):
        calls.append((req.skill_id, req.object_id))
        return ExecutionResult(request_id=req.request_id, skill_id=req.skill_id, status=ExecutionStatus.SUCCEEDED,
                               metrics={"success": True}, provenance=Provenance(skill_id=req.skill_id))  # fmt: skip

    rt = dataclasses.replace(p.runtime(), executor=spy)
    res = execute_instruction(CASE.instruction, None, rt, p.agent_cfg("sort_001"))
    assert res.status.value == "SUCCEEDED", res.errors
    assert [(d.skill_id, d.object_id) for d in res.decisions] == PAIRS and calls == PAIRS
    assert not res.provenance.extra.get("plan_only")
