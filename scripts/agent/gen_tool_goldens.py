#!/usr/bin/env python
"""Write the golden tool-spec JSON files (issue 072) under tests/data/agent_golden/golden_tools/.

Run: .envs/sonic/bin/python scripts/agent/gen_tool_goldens.py   (re-run after an intentional tool/registry change)
"""

from __future__ import annotations

import json

from agentic_humanoids.agent.config import load_agent_config
from agentic_humanoids.agent.fixtures import GoldenSet, default_golden_dir
from agentic_humanoids.agent.semantics import load_agent_registry
from agentic_humanoids.agent.tools import build_tools

#: golden name -> (scene id, registry profile, provider format)
GOLDENS = {
    "p0_btn_lr.neutral": ("btn_lr", "p0", "neutral"),
    "p0_btn_lr.openai": ("btn_lr", "p0", "openai"),
    "p0_btn_lr.anthropic": ("btn_lr", "p0", "anthropic"),
    "all_skills_table_ball_basket.neutral": ("table_ball_basket", "all_skills", "neutral"),
}


def render(scene_id: str, profile: str, fmt: str) -> str:
    gs = GoldenSet.load()
    tools = build_tools(
        load_agent_registry(profile), gs.scene(scene_id), fmt, cfg=load_agent_config()
    )
    if fmt == "neutral":
        tools = [t.to_neutral() for t in tools]
    return json.dumps(tools, indent=1, sort_keys=True) + "\n"


def main() -> None:
    out = default_golden_dir() / "golden_tools"
    out.mkdir(parents=True, exist_ok=True)
    for name, args in GOLDENS.items():
        (out / f"{name}.json").write_text(render(*args))
    print(f"wrote {len(GOLDENS)} golden tool files to {out}")


if __name__ == "__main__":
    main()
