#!/usr/bin/env python
"""Demo for milestone phase3_M3C: replay golden instructions and write the decision/validation table.

Run: .envs/sonic/bin/python scripts/agent/run_demo.py   (CPU only, no GPU, no network, no LLM)
Writes internal/results/phase3_M3C_completed.md
"""

from __future__ import annotations

import logging
from pathlib import Path

from agentic_humanoids.agent.fixtures import GoldenSet
from agentic_humanoids.agent.pipeline import check_case, run_case

ROOT = Path(__file__).resolve().parents[2]
CASES = [
    ("direct_001", "R4 E1"), ("direct_002", "R4 E2"), ("spatial_001", "R4 E3"), ("amb_001", "R4 E4"),
    ("direct_009", "R4 E5"), ("attr_003", "R4 E6"), ("multi_002", "R4 E7"), ("multi_001", "R4 E8"),
    ("infeas_001", "R4 E9"), ("fault_010", "R4 E10b"),
    ("play_001", "155 dance"), ("play_002", "155 squat"), ("play_003", "155 lunge"), ("play_005", "155 kick (side unstated)"),
    ("amb_009", "155 ambiguous"), ("play_infeas_001", "155 unknown motion"),
]  # fmt: skip


def decision(out) -> str:
    f = out.first
    if f.plan is not None and f.status.value in ("PLAN", "ERROR"):
        return " -> ".join(f"{s.skill_id}({s.object_id or s.motion})" for s in f.plan.steps)
    if f.clarification is not None:
        return f"ask_clarification{f.clarification.candidate_object_ids}"
    if f.infeasible is not None:
        return f"report_infeasible({f.infeasible.reason_code})"
    return "-"


def main() -> None:
    logging.disable(logging.CRITICAL)
    gs = GoldenSet.load()
    rows = []
    for cid, tag in CASES:
        c = gs.get(cid)
        out = run_case(c, gs)
        ok = not check_case(c, out)
        rows.append(
            f"| {tag} | `{cid}` | {c.registry_profile} | {c.instruction} | `{decision(out)}` | {out.validate_} | "
            f"{out.error_codes[0] if out.error_codes else '-'} | {out.task_status.value} | {out.execute_calls or '-'} | {'ok' if ok else 'MISMATCH'} |"
        )  # fmt: skip
    n = len(gs.cases)
    bad = sum(1 for c in gs.cases.values() if check_case(c, run_case(c, gs)))
    txt = (
        """# phase3_M3C — replayed agent: instruction -> decision -> validation

Agent source: **replay (pre-built outputs)**; no live LLM, no API key, no GPU. These rows prove the pipeline
(tools, parsing, validation, grounding, fake executor), not model accuracy. Scene numbers are illustrative fixtures.

| R4 | case | profile | instruction | replayed decision | validate | error | task status | executor calls | pipeline_expect |
|---|---|---|---|---|---|---|---|---|---|
"""
        + "\n".join(rows)
        + f"""

Whole golden set: {n} cases, {bad} pipeline_expect mismatches.
Rows 8 (`multi_001`) is the plan-only ball-to-basket case: ball on a table, `place` is a planned catalogue entry, so it is validated and grounded but not executed (ABORTED, plan_only).

Re-run: `.envs/sonic/bin/python scripts/agent/run_demo.py`
Tests: `.envs/trajgen/bin/python -m pytest tests/unit/test_agent_*.py --doctest-modules src/agentic_humanoids/agent -q` (same with `.envs/sonic`)
"""
    )
    out_path = ROOT / "internal" / "results" / "phase3_M3C_completed.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)  # internal/ is not in a fresh clone
    out_path.write_text(txt)
    print(f"wrote {out_path}; {n} cases, {bad} mismatches")


if __name__ == "__main__":
    main()
