"""Golden fixture set (issue 145): one JSON case per file, ``expected`` separate from ``replay_response``.

Layout (``tests/data/agent_golden/``)::

    scenes/<scene_id>.scene_graph.json   SceneGraph snapshots (oracle perception, robot_base frame)
    cases/<case_id>.json                 one case per file (authored by scripts/agent/gen_golden.py)
    registry_profiles.yaml               p0 | all_skills
    cassettes/provider_contract.jsonl    sha256-keyed cassette for the provider-contract test

``expected`` = what a CORRECT agent returns (scorer reference, frozen before replay outputs are attached);
``replay_response`` = what the fake model returns (equals ``expected`` for positives, differs for fault injection);
``pipeline_expect`` = what the downstream code must do with ``replay_response``. ``agent_overrides`` (optional) are
dotted ``configs/agent/agent.yaml`` overrides of a deployment, e.g. ``sort_001`` carries the sort pipeline's
(``configs/pipeline_sort.yaml`` ``agent.overrides``).

Example:
    >>> gs = GoldenSet.load()
    >>> len(gs.cases) >= 60
    True
    >>> c = gs.get("direct_001")
    >>> (c.registry_profile, c.expected["tool"], c.replay_response["tool_name"])
    ('p0', 'plan_sequence', 'plan_sequence')
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from agentic_humanoids.agent.config import load_agent_config, repo_root
from agentic_humanoids.agent.llm.base import ReplayMiss
from agentic_humanoids.agent.models import RobotState
from agentic_humanoids.schemas import SceneGraph

__all__ = ["GoldenCase", "Followup", "GoldenSet", "default_golden_dir", "CATEGORIES"]

CATEGORIES = (
    "direct", "attribute", "spatial", "paraphrase", "ambiguous", "infeasible",
    "oov", "multi_step", "fault", "policy",
)  # fmt: skip


def default_golden_dir() -> Path:
    """``tests/data/agent_golden`` (or the ``paths.golden_dir`` of ``configs/agent/agent.yaml``).

    Example:
        >>> default_golden_dir().name
        'agent_golden'
    """
    return repo_root() / load_agent_config().paths.get("golden_dir", "tests/data/agent_golden")


class Followup(BaseModel):
    """A later conversation turn: a user reply to a clarification, or a replan after a failed step.

    Example:
        >>> Followup(kind="user_reply", user_reply="the right one", replay_response={"tool_name": "t"}).kind
        'user_reply'
    """

    model_config = ConfigDict(extra="forbid")
    kind: str
    user_reply: str | None = None
    expected: dict[str, Any] = Field(default_factory=dict)
    replay_response: Any = None
    repair_response: Any = None


class GoldenCase(BaseModel):
    """One golden instruction case (see module docstring for the field meanings).

    Example:
        >>> c = GoldenCase(case_id="x_001", category="direct", scene_id="s", instruction="Press it",
        ...                expected={"tool": "plan_sequence"}, replay_response={"tool_name": "plan_sequence"})
        >>> c.registry_profile, c.ambiguity_policy
        ('p0', 'ask')
    """

    model_config = ConfigDict(extra="forbid")
    case_id: str
    category: str
    description: str = ""
    registry_profile: str = "p0"
    ambiguity_policy: str = "ask"
    agent_overrides: list[str] = Field(default_factory=list)  # dotted configs/agent/agent.yaml overrides (a deployment)
    scene_id: str
    robot_state: RobotState = Field(default_factory=RobotState)
    instruction: str
    expected: dict[str, Any]
    replay_response: Any
    repair_response: Any = None
    followups: list[Followup] = Field(default_factory=list)
    pipeline_expect: dict[str, Any] = Field(default_factory=dict)
    fake_executor: dict[str, Any] = Field(default_factory=dict)


class GoldenSet:
    """All cases + scenes; also the ``CaseStore`` behind :class:`ReplayProvider`.

    Example:
        >>> gs = GoldenSet.load()
        >>> sg = gs.scene(gs.get("direct_001"))
        >>> sg.ids()
        ['button_1']
    """

    def __init__(self, cases: dict[str, GoldenCase], root: Path):
        self.cases, self.root = cases, root
        self._scenes: dict[str, SceneGraph] = {}
        prof = yaml.safe_load((root / "registry_profiles.yaml").read_text())["profiles"]
        for c in cases.values():
            if c.registry_profile not in prof:
                raise ValueError(f"{c.case_id}: unknown registry_profile {c.registry_profile!r}")

    @classmethod
    def load(cls, root: str | Path | None = None) -> GoldenSet:
        """Load every ``cases/*.json`` (sorted by case id).

        Example:
            >>> sorted(GoldenSet.load().cases)[0]
            'amb_001'
        """
        root = Path(root) if root else default_golden_dir()
        cases = {}
        for p in sorted((root / "cases").glob("*.json")):
            c = GoldenCase.model_validate(json.loads(p.read_text()))
            if p.stem != c.case_id:
                raise ValueError(f"{p.name}: case_id {c.case_id!r} does not match the file name")
            cases[c.case_id] = c
        return cls(cases, root)

    def get(self, case_id: str) -> GoldenCase:
        """Case by id (KeyError if missing).

        Example:
            >>> GoldenSet.load().get("direct_001").instruction
            'Press the elevator button'
        """
        return self.cases[case_id]

    def scene(self, case_or_id: GoldenCase | str) -> SceneGraph:
        """The ``SceneGraph`` of a case (or of a scene id), cached.

        Example:
            >>> gs = GoldenSet.load(); gs.scene("btn_lr").ids()
            ['button_1', 'button_2']
        """
        sid = case_or_id.scene_id if isinstance(case_or_id, GoldenCase) else case_or_id
        if sid not in self._scenes:
            p = self.root / "scenes" / f"{sid}.scene_graph.json"
            self._scenes[sid] = SceneGraph.model_validate(json.loads(p.read_text()))
        return self._scenes[sid]

    def by_category(self) -> dict[str, list[str]]:
        """Case ids grouped by category.

        Example:
            >>> sorted(GoldenSet.load().by_category())[:2]
            ['ambiguous', 'attribute']
        """
        out: dict[str, list[str]] = {}
        for c in self.cases.values():
            out.setdefault(c.category, []).append(c.case_id)
        return out

    def find(self, scene_id: str | None, instruction: str, profile: str, policy: str) -> GoldenCase:
        """Locate a case by ``(scene_id, instruction, registry_profile, ambiguity_policy)``.

        Example:
            >>> GoldenSet.load().find("btn_lr", "Press the left button", "p0", "ask").case_id
            'spatial_001'
        """
        hits = [
            c for c in self.cases.values()
            if c.instruction == instruction and c.registry_profile == profile
            and c.ambiguity_policy == policy and (scene_id is None or c.scene_id == scene_id)
        ]  # fmt: skip
        hits = [h for h in hits if h.category != "fault"] or hits
        if len(hits) != 1:
            raise ReplayMiss(
                f"{len(hits)} golden cases match ({scene_id!r}, {instruction!r}, {profile}, {policy})",
                {},
            )
        return hits[0]

    def lookup_response(self, metadata: dict[str, Any]) -> Any:
        """``CaseStore`` implementation: stored raw response for ``metadata`` (case_id | scene/instruction, turn, call).

        ``call == "repair"`` returns ``repair_response`` and, when absent, repeats the previous (still invalid)
        response: a model that cannot repair itself.

        Example:
            >>> GoldenSet.load().lookup_response({"case_id": "direct_001", "turn": 0, "call": "initial"})["tool_name"]
            'plan_sequence'
        """
        cid = metadata.get("case_id")
        case = (
            self.get(cid) if cid in self.cases
            else self.find(metadata.get("scene_id"), metadata.get("instruction", ""),
                           metadata.get("registry_profile", "p0"), metadata.get("ambiguity_policy", "ask"))
        )  # fmt: skip
        turn = int(metadata.get("turn", 0))
        if turn == 0:
            main, rep = case.replay_response, case.repair_response
        elif turn - 1 < len(case.followups):
            fu = case.followups[turn - 1]
            main, rep = fu.replay_response, fu.repair_response
        else:
            raise ReplayMiss(
                f"{case.case_id}: no response for turn {turn}", {"case_id": case.case_id}
            )
        if metadata.get("call") == "repair":
            return rep if rep is not None else main
        return main
