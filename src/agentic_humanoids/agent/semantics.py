"""Agent-facing skill view: ``skills.yaml`` (motiongen) merged with ``skill_semantics.yaml`` (agent).

The registry owns generation/execution facts (status, description, aliases, ranges); the semantics file owns
``requires`` / ``effects`` / ``accepts_classes`` / ``agent_enabled`` and, for object-less parametric skills
(``rotate_wrist``), ``arguments`` (the JSON-schema properties of the loop tool). The LLM never authors any of them.
If ``configs/skills.yaml`` is missing, a small built-in list is used (press_button, press_button_stand, reach,
pick_side_table, kick_ball, sit, place) so the module stays usable and testable.

Example:
    >>> from agentic_humanoids.agent.semantics import load_agent_registry
    >>> reg = load_agent_registry("p0")
    >>> reg.enabled_ids()
    ['press_button', 'press_button_stand', 'play_motion']
    >>> sorted(load_agent_registry("all_skills").get("place").requires)[:2]
    ['holding(*)', 'reachable($obj)']
    >>> load_agent_registry("all_skills").get("place").in_registry
    False
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from agentic_humanoids.agent.config import repo_root
from agentic_humanoids.agent.predicates import DEFAULT_ARITY, parse_predicate

__all__ = ["AgentSkill", "AgentRegistry", "load_agent_registry", "BUILTIN_SKILLS"]

#: Used only when configs/skills.yaml is absent: (status, in_registry description).
BUILTIN_SKILLS: dict[str, dict] = {
    "press_button": {"status": "supported", "description": "Walk up to a wall button (about 1.4 to 1.8 m ahead) and press it with the right hand.", "aliases": ["press the button"]},
    "press_button_stand": {"status": "supported", "description": "Stand in place and press a nearby wall button (about 0.35 to 0.45 m in front) with the right hand.", "aliases": ["press button standing"]},
    "reach": {"status": "experimental", "description": "Reach the right hand to a point and hold.", "aliases": ["reach to the point"]},
    "pick_side_table": {"status": "experimental", "description": "Walk to a side table and pick up a cup.", "aliases": []},
    "kick_ball": {"status": "unsupported", "description": "Kick a ball with the right foot.", "aliases": ["kick"]},
    "sit": {"status": "unsupported", "description": "Walk to a chair and sit.", "aliases": ["sit down"]},
}  # fmt: skip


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
    in_registry: bool  # present in skills.yaml (False => plan-only, nothing can execute it)
    accepts_classes: tuple[str, ...]
    requires: tuple[str, ...]
    effects: tuple[str, ...]
    slow_down_range: tuple[float, float] = (1.0, 3.0)
    aliases: tuple[str, ...] = ()
    agent_enabled: bool = False  # p0 flag (semantics AND registry)
    takes_motion: bool = False  # registry target_kind == named_clip: takes ``Subgoal.motion`` (a clip name), no object
    deployment_only: bool = False  # semantics ``deployment_only``: needs a runtime capability (walk_to: SONIC planner);
    #                               visible only when a deployment enables it, never through the ``all_skills`` profile
    arguments: dict | None = field(default=None, compare=False, hash=False)  # semantics ``arguments``: JSON-schema
    #   properties of an object-less parametric skill (rotate_wrist: side, axis, angle_deg, target_deg); a loop tool only
    arguments_required: tuple[str, ...] | None = None  # semantics ``arguments_required``: the tool schema's ``required``
    #   (None = every argument; rotate_wrist: side, axis, plus exactly one of angle_deg / target_deg checked by the skill)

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
        """True if an executor could run it today (in the registry and not ``unsupported``).

        Example:
            >>> r = load_agent_registry("all_skills")
            >>> (r.get("reach").executable, r.get("sit").executable, r.get("place").executable)
            (True, False, False)
        """
        return self.in_registry and self.status in ("supported", "experimental")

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
        """Known to the registry or the semantics file (whether or not enabled)."""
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
        """Skill by canonical id (KeyError if unknown)."""
        return self.skills[skill_id]

    def enabled_ids(self) -> list[str]:
        """Enabled skill ids in registry order.

        Example:
            >>> len(load_agent_registry("all_skills").enabled_ids()) >= 7
            True
        """
        return [k for k in self.skills if self.is_enabled(k)]

    def enabled(self) -> list[AgentSkill]:
        """Enabled skills in registry order."""
        return [self.skills[k] for k in self.enabled_ids()]

    def with_profile(self, profile: str) -> AgentRegistry:
        """Same skills under another profile.

        Example:
            >>> load_agent_registry("p0").with_profile("all_skills").profile
            'all_skills'
        """
        return AgentRegistry(self.skills, profile, self.source, self.version, self.warnings)


def _slow_range(spec) -> tuple[float, float]:
    r = getattr(spec, "slow_down_range", None)
    return (float(r[0]), float(r[1])) if r else (1.0, 3.0)


def load_agent_registry(
    profile: str = "p0",
    skills_path: str | Path | None = None,
    semantics_path: str | Path | None = None,
) -> AgentRegistry:
    """Merge ``skills.yaml`` and ``skill_semantics.yaml`` into an :class:`AgentRegistry`.

    ``skills_path`` may point to a non-existent file to force the built-in fallback.
    Every predicate in the semantics file is validated against the closed vocabulary at load time.

    Example:
        >>> r = load_agent_registry("p0", skills_path="/nonexistent/skills.yaml")
        >>> (r.source, r.enabled_ids())
        ('builtin', ['press_button', 'press_button_stand'])
    """
    if profile not in ("p0", "all_skills"):
        raise ValueError(f"unknown registry profile {profile!r}")
    sem_path = Path(semantics_path or repo_root() / "configs" / "skill_semantics.yaml")
    sem = yaml.safe_load(sem_path.read_text())
    arity = {**DEFAULT_ARITY, **sem.get("predicates", {})}
    sem_skills: dict = sem.get("skills", {})
    warnings: list[str] = []

    reg_specs: dict[str, object] = {}
    named_clip = (
        "named_clip"  # == motiongen.registry.NAMED_CLIP (re-read below when the registry imports)
    )
    source = "builtin"
    version = hashlib.sha256(sem_path.read_bytes()).hexdigest()[:16]
    sk_path = Path(skills_path) if skills_path else None
    try:
        from agentic_humanoids.motiongen.registry import (
            NAMED_CLIP,
            default_skills_path,
            load_registry,
        )

        named_clip = NAMED_CLIP

        p = sk_path or default_skills_path()
        if Path(p).exists():
            r = load_registry(p)
            reg_specs = dict(r.skills)
            source = "skills.yaml"
            version = f"{r.version[:16]}+{version}"
    except Exception as exc:  # registry owned by motiongen; tolerate absence/format drift
        warnings.append(f"skills.yaml not usable ({type(exc).__name__}); using built-in skill list")
        reg_specs = {}
        source = "builtin"

    skills: dict[str, AgentSkill] = {}
    ids = list(reg_specs) if reg_specs else list(BUILTIN_SKILLS)
    for extra in sem_skills:  # semantics-only (planned) skills such as `place`
        if extra not in ids:
            ids.append(extra)
    for sid in ids:
        sm = sem_skills.get(sid, {})
        for text in [*sm.get("requires", []), *sm.get("effects", [])]:
            parse_predicate(text, arity)
        spec = reg_specs.get(sid)
        if spec is not None:
            status = spec.status
            desc = (spec.agent or {}).get("description") or sm.get("description") or sid
            aliases = tuple(getattr(spec, "aliases", []) or [])
            reg_enabled = bool(spec.agent_enabled) and spec.status != "unsupported"
            in_reg, srange = True, _slow_range(spec)
            takes_motion = getattr(spec, "target_kind", None) == named_clip
        elif sid in BUILTIN_SKILLS and not reg_specs:
            b = BUILTIN_SKILLS[sid]
            status, desc, aliases = b["status"], b["description"], tuple(b["aliases"])
            reg_enabled = status == "supported"
            in_reg, srange, takes_motion = True, (1.0, 3.0), False
        else:  # planned: not in skills.yaml
            status, desc, aliases = "planned", sm.get("description", sid), ()
            reg_enabled, in_reg, srange, takes_motion = False, False, (1.0, 3.0), False
        arguments = sm.get("arguments")
        if arguments is not None and (not isinstance(arguments, dict) or not all(isinstance(v, dict) for v in arguments.values())):
            raise ValueError(f"{sid}: semantics 'arguments' must map names to JSON-schema dicts")
        required = sm.get("arguments_required")
        if required is not None and (arguments is None or not set(required) <= set(arguments)):
            raise ValueError(f"{sid}: semantics 'arguments_required' must name entries of 'arguments' (got {required})")
        if required and sm.get("accepts_classes", ["*"]):  # an object skill's arguments are optional "how" choices
            raise ValueError(f"{sid}: an object skill's 'arguments' are optional (no 'arguments_required')")
        if sid not in sem_skills:
            warnings.append(f"{sid}: no entry in skill_semantics.yaml (disabled for the agent)")
        enabled = bool(sm.get("agent_enabled", False)) and reg_enabled
        if bool(sm.get("agent_enabled", False)) and not reg_enabled:
            warnings.append(f"{sid}: agent_enabled in semantics but vetoed by the registry")
        skills[sid] = AgentSkill(
            skill_id=sid, description=desc, status=status, in_registry=in_reg,
            takes_motion=takes_motion,
            accepts_classes=tuple(sm.get("accepts_classes", ["*"])),
            requires=tuple(sm.get("requires", [])), effects=tuple(sm.get("effects", [])),
            slow_down_range=srange, aliases=aliases, agent_enabled=enabled,
            deployment_only=bool(sm.get("deployment_only", False)),
            arguments=None if arguments is None else {k: dict(v) for k, v in arguments.items()},
            arguments_required=None if required is None else tuple(required),
        )  # fmt: skip
    return AgentRegistry(skills, profile, source, version, warnings)
