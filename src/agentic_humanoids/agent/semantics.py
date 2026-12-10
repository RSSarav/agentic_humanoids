"""Agent-facing skill view, read from the skill catalogue ``configs/skills.yaml`` (the one source; ticket G1).

Each catalogue entry gives the agent its id, status, aliases, playback range (``executor``), the tool text
(``agent.description``), the p0 switch (``agent.enabled``) and its planning semantics (``semantics``:
``accepts_classes``, ``requires`` / ``effects`` in the catalogue's closed predicate vocabulary, and ``arguments`` /
``arguments_required`` / ``deployment_only``). The LLM never authors any of them. Before G1 the semantics lived in a
second file, ``configs/skill_semantics.yaml``, ANDed with the catalogue's flag; that file is gone and there is no
fallback: a missing or invalid catalogue raises.

Example:
    >>> from agentic_humanoids.agent.semantics import load_agent_registry
    >>> reg = load_agent_registry("p0")
    >>> reg.enabled_ids()
    ['press_button', 'press_button_stand', 'play_motion']
    >>> sorted(load_agent_registry("all_skills").get("place").requires)[:2]
    ['holding(*)', 'reachable($obj)']
    >>> load_agent_registry("all_skills").get("place").status, reg.source
    ('planned', 'skills.yaml')
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

from agentic_humanoids.agent.predicates import DEFAULT_ARITY, parse_predicate

__all__ = ["AgentSkill", "AgentRegistry", "load_agent_registry"]


@dataclass(frozen=True)
class AgentSkill:
    """Merged agent-facing description of one skill.

    Example:
        >>> s = load_agent_registry("p0").get("press_button")
        >>> (s.status, s.accepts_classes, s.effects, s.in_registry)
        ('supported', ('button',), ('pressed($obj)',), True)
    """

    skill_id: str
    description: str
    status: str  # supported | experimental | unsupported | planned
    in_registry: bool  # present in skills.yaml (always True since G1; kept for callers that patch it)
    accepts_classes: tuple[str, ...]
    requires: tuple[str, ...]
    effects: tuple[str, ...]
    slow_down_range: tuple[float, float] = (1.0, 3.0)
    aliases: tuple[str, ...] = ()
    agent_enabled: bool = False  # p0 flag (catalogue ``agent.enabled``)
    takes_motion: bool = False  # registry target_kind == named_clip: takes ``Subgoal.motion`` (a clip name), no object
    deployment_only: bool = False  # catalogue ``semantics.deployment_only``: needs a runtime capability (walk_to: SONIC planner);
    #                               visible only when a deployment enables it, never through the ``all_skills`` profile
    arguments: dict | None = field(default=None, compare=False, hash=False)  # semantics ``arguments``: JSON-schema
    #   properties of an object-less parametric skill (rotate_wrist: side, axis, angle_deg, target_deg); a loop tool only
    arguments_required: tuple[str, ...] | None = None  # semantics ``arguments_required``: the tool schema's ``required``
    #   (None = every argument; rotate_wrist: side, axis, plus exactly one of angle_deg / target_deg checked by the skill)
    deployment_executable: bool = False  # a ``planned`` skill the deployment runs (``AgentConfig.executable_skills``,
    #   :meth:`AgentRegistry.for_deployment`); the catalogue status and every text the agent sees stay unchanged

    @property
    def takes_arguments(self) -> bool:
        """True for an object-less skill with semantic arguments (``rotate_wrist``). ``plan_sequence`` has no field
        for them, so such a skill is a loop-mode tool only (:func:`~agentic_humanoids.agent.tools.derive_tools`) and
        the ``all_skills`` plan profile does not show it.

        Example:
            >>> r = load_agent_registry("all_skills")
            >>> r.get("rotate_wrist").takes_arguments, r.get("play_motion").takes_arguments
            (True, False)
            >>> sorted(r.get("rotate_wrist").arguments), r.get("rotate_wrist").arguments_required
            (['angle_deg', 'axis', 'side', 'target_deg'], ('side', 'axis'))
        """
        return self.arguments is not None and not self.accepts_classes

    @property
    def option_arguments(self) -> dict:
        """Optional semantic arguments of an object skill (how to do it: ``pick_side_table`` ``hand``, ``place``
        ``release_height_m`` / ``release_point``); added to its loop tool next to ``object_id``. ``{}`` if none.

        Example:
            >>> r = load_agent_registry("all_skills")
            >>> sorted(r.get("place").option_arguments), r.get("rotate_wrist").option_arguments
            (['release_height_m', 'release_point'], {})
        """
        return dict(self.arguments or {}) if self.accepts_classes else {}

    @property
    def executable(self) -> bool:
        """True if the catalogue status is ``supported`` or ``experimental``, or the deployment runs this ``planned``
        skill (``deployment_executable``); otherwise (``planned`` / ``unsupported``) plan-only for the plan-mode validator.

        Example:
            >>> r = load_agent_registry("all_skills")
            >>> (r.get("reach").executable, r.get("sit").executable, r.get("place").executable)
            (True, False, False)
            >>> r.for_deployment(["place"]).get("place").executable
            True
        """
        return self.in_registry and (self.status in ("supported", "experimental") or self.deployment_executable)

    @property
    def takes_object(self) -> bool:
        """True if the step names a scene object (``accepts_classes`` non-empty; ``[]`` = object-less, e.g. play_motion).

        Example:
            >>> r = load_agent_registry("all_skills")
            >>> (r.get("press_button").takes_object, r.get("play_motion").takes_object)
            (True, False)
        """
        return bool(self.accepts_classes)


@dataclass
class AgentRegistry:
    """Skills visible to the agent under a profile (``p0`` or ``all_skills``).

    Example:
        >>> reg = load_agent_registry("p0")
        >>> reg.exists("kick_ball"), reg.is_enabled("kick_ball"), reg.is_enabled("press_button")
        (True, False, True)
    """

    skills: dict[str, AgentSkill]
    profile: str = "p0"
    source: str = "builtin"
    version: str = ""
    warnings: list[str] = field(default_factory=list)

    def exists(self, skill_id: str) -> bool:
        """Known to the catalogue (whether or not enabled).

        Example:
            >>> load_agent_registry("p0").exists("place"), load_agent_registry("p0").exists("fly")
            (True, False)
        """
        return skill_id in self.skills

    def is_enabled(self, skill_id: str) -> bool:
        """Visible to the agent under the current profile.

        Example:
            >>> load_agent_registry("all_skills").is_enabled("kick_ball")
            True
            >>> load_agent_registry("all_skills").is_enabled("walk_to")  # deployment_only
            False
            >>> load_agent_registry("all_skills").is_enabled("rotate_wrist")  # loop tool (takes_arguments)
            False
        """
        s = self.skills.get(skill_id)
        return bool(s) and (s.agent_enabled or (self.profile == "all_skills" and not s.deployment_only
                                                and not s.takes_arguments))  # fmt: skip

    def get(self, skill_id: str) -> AgentSkill:
        """Skill by canonical id (KeyError if unknown).

        Example:
            >>> load_agent_registry("p0").get("play_motion").takes_motion
            True
        """
        return self.skills[skill_id]

    def enabled_ids(self) -> list[str]:
        """Enabled skill ids in registry order.

        Example:
            >>> len(load_agent_registry("all_skills").enabled_ids()) >= 7
            True
        """
        return [k for k in self.skills if self.is_enabled(k)]

    def enabled(self) -> list[AgentSkill]:
        """Enabled skills in registry order.

        Example:
            >>> [s.skill_id for s in load_agent_registry("p0").enabled()][:1]
            ['press_button']
        """
        return [self.skills[k] for k in self.enabled_ids()]

    def for_deployment(self, executable_skills: Sequence[str] = (), extra_accepts: Mapping[str, Sequence[str]] | None = None) -> AgentRegistry:
        """This registry as a deployment configures it (``AgentConfig.executable_skills`` / ``extra_accepts``).

        ``executable_skills``: ``planned`` catalogue skills the deployment runs with the orchestrator's executor kind
        (the sort's engineered ``place``); they become :attr:`AgentSkill.executable`, while their status (the tool text
        ends "Status: planned.") and description stay the catalogue's. ``extra_accepts``: scene classes the deployment
        adds to a skill's ``accepts_classes`` (the sort's ``cube`` / ``bucket``, as ``configs/agent/loop.yaml``
        ``tools.extra_accepts`` does for the loop tools). Unknown ids and ``unsupported`` skills raise ``ValueError``;
        with nothing to change ``self`` is returned.

        Example:
            >>> reg = load_agent_registry("all_skills")
            >>> d = reg.for_deployment(["place"], {"pick_side_table": ["cube"], "place": ["bucket"]})
            >>> d.get("place").executable, d.get("place").status, d.get("place").description == reg.get("place").description
            (True, 'planned', True)
            >>> d.get("pick_side_table").accepts_classes, reg.for_deployment() is reg
            (('mug', 'ball', 'bottle', 'cube'), True)
            >>> reg.for_deployment(["fly"])
            Traceback (most recent call last):
            ...
            ValueError: executable_skills: 'fly' is not in the skill catalogue (configs/skills.yaml)
        """
        extra = {k: list(v) for k, v in (extra_accepts or {}).items() if v}
        if not executable_skills and not extra:
            return self
        skills = dict(self.skills)
        for field_name, ids in (("executable_skills", list(executable_skills)), ("extra_accepts", list(extra))):
            for sid in ids:
                if sid not in skills:
                    raise ValueError(f"{field_name}: {sid!r} is not in the skill catalogue (configs/skills.yaml)")
        for sid in executable_skills:
            if skills[sid].status == "unsupported":
                raise ValueError(f"executable_skills: {sid!r} is unsupported in the skill catalogue")
            skills[sid] = replace(skills[sid], deployment_executable=True)
        for sid, classes in extra.items():
            acc = skills[sid].accepts_classes
            skills[sid] = replace(skills[sid], accepts_classes=(*acc, *(c for c in classes if c not in acc)))
        return AgentRegistry(skills, self.profile, self.source, self.version, list(self.warnings))

    def with_profile(self, profile: str) -> AgentRegistry:
        """Same skills under another profile.

        Example:
            >>> load_agent_registry("p0").with_profile("all_skills").profile
            'all_skills'
        """
        return AgentRegistry(self.skills, profile, self.source, self.version, self.warnings)


def load_agent_registry(profile: str = "p0", skills_path: str | Path | None = None) -> AgentRegistry:
    """Build the :class:`AgentRegistry` from the skill catalogue (``configs/skills.yaml``, or ``skills_path``).

    Every ``requires`` / ``effects`` predicate is validated against the catalogue's ``predicates`` vocabulary (plus
    :data:`~agentic_humanoids.agent.predicates.DEFAULT_ARITY`) at load time; ``version`` is the first 16 hex digits of
    the catalogue's sha256.

    Example:
        >>> r = load_agent_registry("all_skills")
        >>> (r.source, len(r.skills), r.get("rotate_wrist").arguments_required)
        ('skills.yaml', 19, ('side', 'axis'))
    """
    from agentic_humanoids.skills.catalogue import load_catalogue

    if profile not in ("p0", "all_skills"):
        raise ValueError(f"unknown registry profile {profile!r}")
    cat = load_catalogue(skills_path)
    arity = {**DEFAULT_ARITY, **cat.predicates}
    skills: dict[str, AgentSkill] = {}
    for sid, spec in cat.skills.items():
        sm = spec.semantics
        for text in [*sm.requires, *sm.effects]:
            parse_predicate(text, arity)
        ex = spec.executor
        srange = (float(ex.slow_down_range[0]), float(ex.slow_down_range[1])) if ex is not None else (1.0, 3.0)
        skills[sid] = AgentSkill(
            skill_id=sid, description=spec.agent.description or sid, status=spec.status, in_registry=True,
            takes_motion=spec.target.kind == "named_clip",
            accepts_classes=tuple(sm.accepts_classes), requires=tuple(sm.requires), effects=tuple(sm.effects),
            slow_down_range=srange, aliases=tuple(spec.aliases), agent_enabled=bool(spec.agent.enabled),
            deployment_only=sm.deployment_only,
            arguments=None if sm.arguments is None else {k: dict(v) for k, v in sm.arguments.items()},
            arguments_required=None if sm.arguments_required is None else tuple(sm.arguments_required),
        )  # fmt: skip
    return AgentRegistry(skills, profile, "skills.yaml", cat.version[:16], [])
