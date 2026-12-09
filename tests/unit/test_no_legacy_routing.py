"""CI guard (plan_generalist_mvp, M2): the skill-id routing tables must not come back.

Routing is data since M2: ``configs/skills.yaml`` (pipeline id per skill variant) -> ``configs/motiongen/profiles.yaml``
(pipeline -> reach profile + variant -> bundle). This test greps ``src/`` (code and READMEs) for the old table names
and requires zero hits.

The orchestrator still has ``PICK_SKILLS`` / ``WALK_SKILLS`` / ``EXECUTABLE_SKILLS`` until lane B's M4 ticket removes
them; those files are listed in ``PENDING_M4`` and the test fails when that list is stale (a listed file no longer has
a hit), so the list can only shrink. Any env, pure python.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
PATTERN = re.compile(r"\b(SKILL_VARIANT|VARIANT_SKILL|PIPELINE_IDS|PICK_SKILLS|WALK_SKILLS|EXECUTABLE_SKILLS)\b")

#: repo-relative files allowed to keep the orchestrator tables until M4 (lane B) removes them
PENDING_M4 = {
    "src/agentic_humanoids/orchestrator/README.md",
    "src/agentic_humanoids/orchestrator/execute_skill.py",
    "src/agentic_humanoids/orchestrator/walk.py",
    "src/agentic_humanoids/orchestrator/pick/README.md",
    "src/agentic_humanoids/orchestrator/pick/__init__.py",
    "src/agentic_humanoids/orchestrator/pick/execute.py",
    "src/agentic_humanoids/orchestrator/pick/instruction.py",
}
M2_SYMBOLS = {"SKILL_VARIANT", "VARIANT_SKILL", "PIPELINE_IDS"}


def _hits() -> dict[str, list[tuple[int, str]]]:
    out: dict[str, list[tuple[int, str]]] = {}
    for p in sorted(SRC.rglob("*")):
        if p.suffix not in (".py", ".md", ".yaml", ".yml") or not p.is_file():
            continue
        for i, line in enumerate(p.read_text(errors="replace").splitlines(), 1):
            for m in PATTERN.finditer(line):
                out.setdefault(p.relative_to(ROOT).as_posix(), []).append((i, m.group(1)))
    return out


def test_no_legacy_routing_tables_in_src():
    bad = {f: h for f, h in _hits().items() if f not in PENDING_M4}
    assert not bad, f"legacy routing tables are back (route through profiles.yaml / the catalogue): {bad}"


def test_motiongen_tables_are_gone_everywhere_in_src():
    m2 = {f: [h for h in hs if h[1] in M2_SYMBOLS] for f, hs in _hits().items()}
    assert not {f: h for f, h in m2.items() if h}, m2


def test_pending_m4_allowlist_is_not_stale():
    hits = _hits()
    stale = sorted(f for f in PENDING_M4 if f not in hits)
    assert not stale, f"no legacy table left in {stale}: remove them from PENDING_M4"
