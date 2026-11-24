"""Rule-based mock provider (issue 073): a deterministic *test double*, never an agent baseline.

Keyword -> skill (from the registry ids and aliases), class/colour tokens -> object, more than one match ->
``ask_clarification``, no skill -> ``report_infeasible``. It reads the instruction and scene from the prompt markers
``<instruction>`` / ``<scene_graph>`` built by the planner. No randomness.

Example:
    >>> from agentic_humanoids.agent.llm.mock import MockProvider
    >>> import json
    >>> scene = json.dumps({"objects": [{"object_id": "button_1", "class": "button", "centroid": [1.6, 0.1, 1.2], "distance_m": 1.6}]})
    >>> msgs = [{"role": "user", "content": f"<scene_graph>\\n{scene}\\n</scene_graph>\\n<instruction>\\nPress the button\\n</instruction>"}]
    >>> mp = MockProvider({"press_button": ["press the button", "press"]})
    >>> r = mp.complete(msgs, [])
    >>> r.tool_calls[0].name, r.tool_calls[0].arguments["steps"][0]["object_id"]
    ('plan_sequence', 'button_1')
"""

from __future__ import annotations

import json
import re
from typing import Any

from agentic_humanoids.agent.llm.base import LLMResponse, response_from_raw

__all__ = ["MockProvider"]


class MockProvider:
    """Deterministic rule-based provider.

    Example:
        >>> MockProvider({"sit": ["sit"]}).name
        'mock'
    """

    name = "mock"
    model = "mock-v1"

    def __init__(self, keywords: dict[str, list[str]], colors: list[str] | None = None):
        self.keywords = keywords
        self.colors = colors or ["red", "green", "blue", "yellow"]

    @classmethod
    def from_registry(cls, registry: Any) -> MockProvider:
        """Keyword table from enabled skill ids, id tokens and registry aliases.

        Example:
            >>> from agentic_humanoids.agent.semantics import load_agent_registry
            >>> "press_button" in MockProvider.from_registry(load_agent_registry("p0")).keywords
            True
        """
        kw = {}
        for s in registry.enabled():
            kw[s.skill_id] = [s.skill_id.replace("_", " "), s.skill_id.split("_")[0], *s.aliases]
        return cls(kw)

    def complete(
        self, messages, tools, images=None, temperature=0.0, seed=None, *, model=None, metadata=None
    ):
        """Rule-based response for the last user message.

        Example:
            >>> MockProvider({}).complete([{"role": "user", "content": "<instruction>\\nflip\\n</instruction>"}], []).tool_calls[0].name
            'report_infeasible'
        """
        text = messages[-1]["content"] if messages else ""
        m_ins = re.search(r"<instruction>\s*(.*?)\s*</instruction>", text, re.S)
        m_sc = re.search(r"<scene_graph>\s*(.*?)\s*</scene_graph>", text, re.S)
        instr = (m_ins.group(1) if m_ins else text).lower()
        objs = json.loads(m_sc.group(1))["objects"] if m_sc else []
        skill = None
        for sid, words in sorted(
            self.keywords.items(), key=lambda kv: -max((len(w) for w in kv[1]), default=0)
        ):
            if any(re.search(rf"\b{re.escape(w.lower())}\b", instr) for w in words):
                skill = sid
                break
        if skill is None:
            raw: Any = {"tool_name": "report_infeasible", "reason": "no catalogue skill matches the instruction",
                        "reason_code": "no_matching_skill"}  # fmt: skip
        else:
            words = set(re.findall(r"[a-z]+", instr))
            cands = [o for o in objs if o.get("class", o.get("class_name", "")) in words]
            cols = [w for w in words if w in self.colors]
            if cols:
                cands = [o for o in cands if o.get("color_name") in cols]
            if not cands:
                raw = {"tool_name": "report_infeasible", "reason": "no matching object in the scene",
                       "reason_code": "no_matching_object"}  # fmt: skip
            elif len(cands) > 1 and not ({"left", "right", "nearest", "closest"} & words):
                raw = {"tool_name": "ask_clarification", "question": "Which one do you mean?",
                       "reason": "multiple_matches", "candidate_object_ids": [o["object_id"] for o in cands]}  # fmt: skip
            else:
                if len(cands) > 1:
                    key = (
                        (lambda o: -o["centroid"][1])
                        if "left" in words
                        else (
                            (lambda o: o["centroid"][1])
                            if "right" in words
                            else (lambda o: o.get("distance_m", 0))
                        )
                    )
                    cands = [sorted(cands, key=key)[0]]
                raw = {"tool_name": "plan_sequence", "steps": [{"step_id": "s1", "skill_id": skill,
                       "object_id": cands[0]["object_id"], "slow_down_factor": 1.0, "depends_on": []}],
                       "assumptions": []}  # fmt: skip
        resp = response_from_raw(raw, model or self.model)
        return LLMResponse(**{**resp.model_dump(), "cassette_hit": None})
