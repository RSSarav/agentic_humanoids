#!/usr/bin/env python
"""Export JSON Schemas of the API models to schemas/json/*.json (contract artifacts, issue 007).

Usage:  python scripts/tools/export_json_schemas.py            # (re)write
        python scripts/tools/export_json_schemas.py --check    # exit 1 if checked-in files differ

The models are imported from this checkout's ``src`` (put first on ``sys.path``), never from whatever
``agentic_humanoids`` the interpreter has installed: an env shared by several worktrees has the package installed
editable from one of them, and exporting or checking against that tree compares the goldens with the wrong models.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from agentic_humanoids.schemas import (  # noqa: E402
    ExecutionResult,
    MotionRequest,
    MotionResult,
    SceneGraph,
    SkillRequest,
    TaskRequest,
    TaskResult,
    WorldState,
)
from agentic_humanoids.schemas.agent import (  # noqa: E402
    AskClarificationCall,
    ReportInfeasibleCall,
    SelectSkillCall,
)
from agentic_humanoids.schemas.skill import ConstraintPreset, SkillSpec  # noqa: E402
from agentic_humanoids.schemas.ui_events import ui_events_json_schema  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "schemas" / "json"
MODELS = [
    MotionRequest,
    MotionResult,
    SkillRequest,
    ExecutionResult,
    TaskRequest,
    TaskResult,
    SceneGraph,
    SelectSkillCall,
    AskClarificationCall,
    ReportInfeasibleCall,
    WorldState,
    SkillSpec,
    ConstraintPreset,
]
#: non-model schemas: file name -> JSON Schema factory (the UI event union, ticket M7)
EXTRA = {"ui_events.json": ui_events_json_schema}


def render() -> dict[str, str]:
    """Return ``{filename: json_text}`` for every exported model.

    Example:
        >>> sorted(render())[0]
        'AskClarificationCall.json'
    """
    out = {
        m.__name__ + ".json": json.dumps(m.model_json_schema(), indent=2, sort_keys=True) + "\n"
        for m in MODELS
    }
    out |= {name: json.dumps(fn(), indent=2, sort_keys=True) + "\n" for name, fn in EXTRA.items()}
    return out


def main() -> int:
    """CLI entry."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    files = render()
    if a.check:
        bad = [n for n, t in files.items() if not (OUT / n).exists() or (OUT / n).read_text() != t]
        print("OK" if not bad else f"DIFF: {bad}")
        return 1 if bad else 0
    OUT.mkdir(parents=True, exist_ok=True)
    for n, t in files.items():
        (OUT / n).write_text(t)
    print(f"wrote {len(files)} schemas to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
