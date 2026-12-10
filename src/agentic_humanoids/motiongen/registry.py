"""Skill registry (issue 030): ``configs/skills.yaml`` -> validated :class:`SkillSpec` objects (version-1 view).

Since M1 (plan_generalist_mvp) the file is the version-2 skill catalogue (:mod:`agentic_humanoids.skills`); this
registry is its legacy view (:func:`agentic_humanoids.skills.legacy_view`), field for field equal to the version-1
registry, so existing callers are unchanged until M2 moves them onto the catalogue.

Single source of truth for generation (prompt, hint template, pipeline), execution (effector, contact semantics),
success detection (detector id) and the agent (``list(for_agent=True)``). Pure python (pydantic + pyyaml): importable
in all three environments, no numpy/torch/jax.

Example:
    >>> from agentic_humanoids.motiongen.registry import load_registry
    >>> reg = load_registry()
    >>> sorted(s.skill_id for s in reg.list(for_agent=True))
    ['press_button', 'press_button_stand']
    >>> reg.get("play_motion").target_kind      # plays a shipped clip by name: no generation
    'named_clip'
    >>> reg.get("press_button").text_prompt.startswith("a person walks towards")
    True
    >>> reg.get("kick").skill_id            # alias lookup
    'kick_ball'
    >>> len(reg.version)
    64
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from agentic_humanoids.common.errors import AHError, unknown_skill

from .config import repo_root

__all__ = ["SkillSpec", "Registry", "load_registry", "default_skills_path", "NAMED_CLIP", "SONIC_PLANNER", "MECHANICAL",
           "TARGET_FREE"]

#: libyaml's safe loader when PyYAML has it (same document, ~14x faster on the ~31 KB catalogue every API-1 request
#: parses; keeps ``load_registry`` well under its 100 ms budget), else the pure-python one.
_SAFE_YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)

#: ``target_kind`` of a skill that plays a shipped clip chosen by name (``play_motion``): nothing is generated, so
#: ``hint_template``, ``pipeline`` and ``text_prompt`` must be null. The only kind allowed to omit a hint template.
NAMED_CLIP = "named_clip"
#: ``pipeline`` of a skill that SONIC's kinematic planner executes from locomotion commands (``walk_to``,
#: ``orchestrator.walk``): nothing is generated either, so ``hint_template`` and ``text_prompt`` must be null.
SONIC_PLANNER = "sonic_planner"
#: ``pipeline`` of a skill whose reference the orchestrator builds mechanically from the robot's current pose
#: (``rotate_wrist``, ``orchestrator.wrist``: one joint on a minimum-jerk profile): nothing is generated, so
#: ``hint_template`` and ``text_prompt`` must be null.
MECHANICAL = "mechanical"
NOT_GENERATED_PIPELINES = (SONIC_PLANNER, MECHANICAL)
#: ``target_kind`` of a target-free generated skill (M3 ``free_motion``, catalogue ``motion.text_mode: free``): it is
#: generated from ``MotionRequest.text`` alone, with no spatial hint, so a null ``hint_template`` is its normal state.
TARGET_FREE = "none"


class HintBox(BaseModel):
    """Axis-aligned box in HumanML3D axes (x lateral, y up, z forward), metres, human scale.

    Example:
        >>> b = HintBox(lo=(-0.5, 0.9, 0.3), hi=(0.0, 1.4, 0.6))
        >>> round(b.hi[1] - b.lo[1], 3), b.lo
        (0.5, (-0.5, 0.9, 0.3))
    """

    model_config = ConfigDict(extra="forbid")
    lo: tuple[float, float, float]
    hi: tuple[float, float, float]


class SkillSpec(BaseModel):
    """One skill. Fields follow issue 030; extras ``variants``, ``required_inputs``, ``hint_box_hml`` are ours.

    ``status`` also accepts ``planned`` (catalogue v2: a skill that is described but not built; never agent-enabled,
    never generated). ``variant`` is any name, but when ``variants`` is non-empty it must be one of them (M1: the old
    ``stand | approach`` Literal is replaced by the skill's own variant list), so a new variant is data only.

    Example:
        >>> reg = load_registry()
        >>> s = reg.get("press_button_stand")
        >>> s.variant, s.controlled_joints, s.hint_template
        ('stand', [21, 0], 'wrist_press_stand')
        >>> s.hint_box_hml.hi
        (0.0, 1.2, 0.45)
        >>> base = dict(effector={}, contact_semantics="none", target_kind="none")
        >>> SkillSpec(skill_id="wave", status="planned", status_reason="idea", variant="seated",
        ...           variants=["seated"], **base).variant
        'seated'
        >>> try:
        ...     SkillSpec(skill_id="wave", status="supported", variant="seated", variants=["stand"], **base)
        ... except ValueError as e:
        ...     "is not one of variants" in str(e)
        True
    """

    model_config = ConfigDict(extra="forbid")
    skill_id: str
    status: Literal["supported", "experimental", "unsupported", "planned"]
    status_reason: str | None = None
    agent_enabled: bool = False
    text_prompt: str | None = None
    upstream_source: str | None = None
    variant: str | None = None
    variants: list[str] = Field(default_factory=list)
    controlled_joints: list[int] = Field(default_factory=list)
    hint_template: str | None = None
    pipeline: str | None = None
    effector: dict[str, Any]
    contact_semantics: str
    target_kind: str
    required_inputs: list[str] = Field(default_factory=list)
    hint_box_hml: HintBox | None = None
    workspace: str | None = None
    default_slow_down_factor: float = 1.0
    slow_down_range: tuple[float, float] = (1.0, 3.0)
    success_detector: str | None = None
    aliases: list[str] = Field(default_factory=list)
    agent: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _reason_required(self) -> SkillSpec:
        if self.status != "supported" and not self.status_reason:
            raise ValueError(f"{self.skill_id}: status_reason is required when status != supported")
        if self.status in ("unsupported", "planned") and self.agent_enabled:
            raise ValueError(f"{self.skill_id}: {self.status} skills cannot be agent_enabled")
        if self.variant is not None and self.variants and self.variant not in self.variants:
            raise ValueError(f"{self.skill_id}: variant {self.variant!r} is not one of variants {self.variants}")
        if self.target_kind == NAMED_CLIP:
            stray = [k for k in ("hint_template", "pipeline", "text_prompt") if getattr(self, k) is not None]
            if stray:
                raise ValueError(f"{self.skill_id}: a named_clip skill plays a shipped clip and must not set {stray}")
        if self.pipeline in NOT_GENERATED_PIPELINES:
            stray = [k for k in ("hint_template", "text_prompt") if getattr(self, k) is not None]
            if stray:
                raise ValueError(f"{self.skill_id}: a {self.pipeline} skill is not generated and must not set {stray}")
        return self

    @property
    def generates(self) -> bool:
        """False for a ``named_clip`` skill (it plays a shipped clip), a ``sonic_planner`` skill (SONIC's planner
        walks) or a ``mechanical`` skill (the orchestrator builds the reference): nothing goes through API-1.

        Example:
            >>> reg = load_registry()
            >>> reg.get("play_motion").generates, reg.get("walk_to").generates, reg.get("press_button").generates
            (False, False, True)
            >>> reg.get("rotate_wrist").generates
            False
        """
        return self.target_kind != NAMED_CLIP and self.pipeline not in NOT_GENERATED_PIPELINES


def default_skills_path() -> Path:
    """Path of ``configs/skills.yaml``.

    Example:
        >>> default_skills_path().name
        'skills.yaml'
    """
    return repo_root() / "configs" / "skills.yaml"


class Registry:
    """Loaded skill registry.

    Attributes:
        skills: ``{skill_id: SkillSpec}`` in file order.
        version: sha256 hex of the YAML bytes (recorded in motion provenance).

    Example:
        >>> reg = load_registry()
        >>> reg.list(for_agent=True, include_experimental=True)[0].skill_id
        'press_button'
        >>> try:
        ...     reg.get("fly")
        ... except AHError as e:
        ...     e.code.value
        'UNKNOWN_SKILL'
    """

    def __init__(self, skills: dict[str, SkillSpec], version: str, source: Path):
        self.skills = skills
        self.version = version
        self.source = source
        self._alias = {a.lower(): sid for sid, s in skills.items() for a in [sid, *s.aliases]}
        self._alias.update({"kick": "kick_ball"} if "kick_ball" in skills else {})

    def get(self, skill_id: str) -> SkillSpec:
        """Look up a skill by id or alias; raises ``AHError(UNKNOWN_SKILL)`` when absent.

        Example:
            >>> load_registry().get("press_button").pipeline
            'button_approach'
        """
        sid = self._alias.get(str(skill_id).lower())
        if sid is None:
            raise AHError(unknown_skill(f"unknown skill '{skill_id}'", stage="request",
                                        detail={"known": sorted(self.skills)}))
        return self.skills[sid]

    def list(self, for_agent: bool = False, include_experimental: bool = False) -> list[SkillSpec]:
        """All skills, or the agent-visible subset.

        ``for_agent=True`` returns ``status == supported and agent_enabled``; experimental skills are included only
        with ``include_experimental=True`` (and still need ``agent_enabled``).

        Example:
            >>> [s.skill_id for s in load_registry().list(for_agent=True)]
            ['press_button', 'press_button_stand']
            >>> len(load_registry().list())
            15
        """
        out = list(self.skills.values())
        if not for_agent:
            return out
        ok = {"supported"} | ({"experimental"} if include_experimental else set())
        return [s for s in out if s.status in ok and s.agent_enabled]

    def validate_refs(self) -> dict[str, list[str]]:
        """Check that ``hint_template`` (a constraint preset name) and ``pipeline`` ids resolve; return ``{"unresolved": [...], "external": [...]}``.

        Unresolved ids are tolerated only for ``status`` ``unsupported`` or ``planned`` (an unresolved pipeline also for
        ``experimental``); for others a ``ValueError`` is raised.
        A ``named_clip`` (``play_motion``), ``sonic_planner`` (``walk_to``) or ``mechanical`` (``rotate_wrist``) skill has no generation refs: it is
        skipped here (the model validator already guarantees its ``hint_template`` is null). A target-free generated skill
        (``target_kind`` ``none`` with a null ``hint_template``, ``free_motion``) has no hint to resolve; only its pipeline
        is checked.
        ``success_detector`` / ``workspace`` belong to other modules and are listed under ``external`` unchecked.

        Example:
            >>> r = load_registry().validate_refs()
            >>> "kick_ball:pipeline=None" in r["unresolved"], any(u.startswith("press_button") for u in r["unresolved"])
            (True, False)
            >>> any(u.startswith("play_motion") for u in r["unresolved"]), any(u.startswith("free_motion") for u in r["unresolved"])
            (False, False)
        """
        from . import hints as _hints  # lazy name tables (numpy only)
        from .constraints import load_presets, preset_impl
        from .profiles import load_profiles

        templates = set(load_presets()) if preset_impl() == "constraints" else set(_hints.TEMPLATES)

        unresolved, external, bad = [], [], []
        for s in self.skills.values():
            if not s.generates:
                external += [f"{s.skill_id}:{k}={getattr(s, k)}" for k in ("success_detector",) if getattr(s, k)]
                continue
            for kind, val, table in (("hint_template", s.hint_template, templates),
                                     ("pipeline", s.pipeline, set(load_profiles().pipelines))):
                if kind == "hint_template" and val is None and s.target_kind == TARGET_FREE:
                    continue   # text-only generation: no hint by design
                if val in table:
                    continue
                unresolved.append(f"{s.skill_id}:{kind}={val}")
                if s.status not in ("unsupported", "planned") and not (kind == "pipeline" and s.status == "experimental"):
                    bad.append(f"{s.skill_id}:{kind}={val}")
            for kind in ("success_detector", "workspace"):
                if getattr(s, kind):
                    external.append(f"{s.skill_id}:{kind}={getattr(s, kind)}")
        if bad:
            raise ValueError(f"unresolved refs on non-unsupported skills: {bad}")
        return {"unresolved": unresolved, "external": external}

    def dump(self) -> dict[str, Any]:
        """Sorted JSON-able dump incl. the version hash (``--dump`` CLI).

        Example:
            >>> d = load_registry().dump()
            >>> sorted(d)[:2], len(d["skills"])
            (['skills', 'version'], 15)
        """
        return {"version": self.version,
                "skills": {k: v.model_dump(mode="json") for k, v in sorted(self.skills.items())}}


def load_registry(path: str | Path | None = None) -> Registry:
    """Load and validate ``configs/skills.yaml`` (or ``path``).

    A version-2 file (the skill catalogue, :mod:`agentic_humanoids.skills`) is read through
    :func:`agentic_humanoids.skills.legacy_view`, so every entry equals the version-1 registry entry it replaced; a
    version-1 file (no top-level ``version: 2``) is still read directly. ``version`` is the sha256 of the file bytes.

    Example:
        >>> reg = load_registry()
        >>> len(reg.skills), reg.get("sit").status
        (15, 'unsupported')
    """
    p = Path(path) if path else default_skills_path()
    raw = p.read_bytes()
    doc = yaml.load(raw, Loader=_SAFE_YAML_LOADER)
    if isinstance(doc, dict) and doc.get("version") == 2:   # catalogue v2 (M1): the registry is its legacy view
        from agentic_humanoids.skills.catalogue import catalogue_from_doc, legacy_view

        cat = catalogue_from_doc(doc, raw, p)
        skills = {sid: legacy_view(s, cat) for sid, s in cat.skills.items()}
    else:                                                   # version-1 file (kept readable for the parity oracle)
        skills = {sid: SkillSpec(skill_id=sid, **body) for sid, body in doc["skills"].items()}
    return Registry(skills, hashlib.sha256(raw).hexdigest(), p)


if __name__ == "__main__":  # python -m agentic_humanoids.motiongen.registry --dump
    reg = load_registry()
    if "--dump" in sys.argv:
        print(json.dumps(reg.dump(), indent=1, sort_keys=True))
    else:
        for s in reg.list():
            print(f"{s.skill_id:20s} {s.status:12s} agent={s.agent_enabled}")
