"""Skill catalogue (plan_generalist_mvp M1): ``configs/skills.yaml`` version 2 -> validated SkillSpec v2 entries.

The catalogue is the single source of truth for skills: skill ids, generation, the executor kind API-2 dispatches on
(``orchestrator.executors``), the detector, and everything the agent sees (``agent`` + ``semantics``, read by
``agent.semantics.load_agent_registry``; ticket G1 merged the former ``configs/skill_semantics.yaml`` and
``configs/orchestrator_executors.yaml`` into it). Each entry is a
:class:`agentic_humanoids.schemas.skill.SkillSpec`; motion presets resolve against
``configs/motiongen/constraint_presets.yaml``. :func:`legacy_view` turns an entry into the version-1 registry object
(:class:`agentic_humanoids.motiongen.registry.SkillSpec`) so every existing caller keeps working unchanged while the
generic path lands (M2 replaces the callers). Pure python (pydantic + pyyaml): importable in every environment.

Example:
    >>> cat = load_catalogue()
    >>> len(cat.skills), cat.get("press_button").motion.preset, cat.get("rotate_wrist").executor.kind
    (15, 'wrist_press', 'mechanical')
    >>> lv = legacy_view(cat.get("pick_side_table"), cat)
    >>> lv.variant, lv.variants, lv.hint_template, lv.controlled_joints
    ('approach', ['approach', 'stand'], 'wrist_hold_lift', [21, 19])
    >>> len(spec_hash(cat.get("press_button")))
    64
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from agentic_humanoids.common.errors import AHError, unknown_skill
from agentic_humanoids.schemas.skill import ConstraintPreset, SkillSpec

__all__ = ["Catalogue", "load_catalogue", "catalogue_from_doc", "legacy_view", "spec_hash", "default_catalogue_path",
           "EXECUTOR_PIPELINE"]

#: Executor kinds that generate nothing -> the version-1 registry ``pipeline`` value (``None`` for a shipped clip).
#: Compatibility only: the version-1 schema stored the execution backend of these skills in ``pipeline``. The G1 kinds
#: (``engineered_place``, ``ready``, ``walk_bank_step``) had no version-1 entry; they map to ``mechanical`` (the
#: orchestrator builds the reference, nothing goes through API-1), so the legacy ``generates`` is False for them.
EXECUTOR_PIPELINE: dict[str, str | None] = {"named_clip": None, "walk": "sonic_planner", "mechanical": "mechanical",
                                            "engineered_place": "mechanical", "ready": "mechanical",
                                            "walk_bank_step": "mechanical"}

#: libyaml's safe loader when PyYAML was built with it (same document, ~14x faster on the ~31 KB G1 catalogue, which
#: every API-1 request and agent registry build parses), else the pure-python one.
_SAFE_YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


def _repo_root() -> Path:
    from agentic_humanoids.motiongen.config import repo_root  # AH_ROOT-aware; pure python

    return repo_root()


def default_catalogue_path() -> Path:
    """``configs/skills.yaml``.

    Example:
        >>> default_catalogue_path().name
        'skills.yaml'
    """
    return _repo_root() / "configs" / "skills.yaml"


class Catalogue:
    """Loaded catalogue: ``skills`` ``{id: SkillSpec}`` in file order, ``presets`` ``{name: ConstraintPreset}``,
    ``version`` (sha256 of the catalogue bytes), ``source`` and ``predicates`` (the agent's closed predicate
    vocabulary ``{name: arity}``, used by every skill's ``semantics.requires`` / ``effects``).

    Example:
        >>> cat = load_catalogue()
        >>> cat.get("turn the wrist").id, cat.get("kick").id, cat.predicates["holding"]
        ('rotate_wrist', 'kick_ball', 1)
        >>> try:
        ...     cat.get("fly")
        ... except AHError as e:
        ...     e.code.value
        'UNKNOWN_SKILL'
    """

    def __init__(self, skills: dict[str, SkillSpec], presets: dict[str, ConstraintPreset], version: str,
                 source: Path, predicates: dict[str, int] | None = None):
        self.skills = skills
        self.presets = presets
        self.version = version
        self.source = source
        self.predicates = dict(predicates or {})  # agent predicate vocabulary {name: arity} (top-level ``predicates``)
        self._alias = {a.lower(): sid for sid, s in skills.items() for a in [sid, *s.aliases]}

    def get(self, skill_id: str) -> SkillSpec:
        """Look up by id or alias (case-insensitive); ``AHError(UNKNOWN_SKILL)`` when absent.

        Example:
            >>> load_catalogue().get("PRESS_BUTTON").id
            'press_button'
        """
        sid = self._alias.get(str(skill_id).lower())
        if sid is None:
            raise AHError(unknown_skill(f"unknown skill '{skill_id}'", stage="request",
                                        detail={"known": sorted(self.skills)}))
        return self.skills[sid]

    def preset_for(self, spec: SkillSpec, variant: str | None = None) -> ConstraintPreset | None:
        """The constraint preset of ``spec`` (and ``variant``), or ``None`` if it does not generate or the preset is
        not defined yet.

        Example:
            >>> cat = load_catalogue()
            >>> cat.preset_for(cat.get("pick_side_table"), "stand").joint_ids
            [21, 19, 0]
            >>> cat.preset_for(cat.get("sit")) is None, cat.preset_for(cat.get("walk_to")) is None
            (True, True)
        """
        if spec.motion is None:
            return None
        return self.presets.get(spec.motion.resolve(variant).preset or "")


def load_catalogue(path: str | Path | None = None, presets_path: str | Path | None = None) -> Catalogue:
    """Load and validate ``configs/skills.yaml`` (version 2) and the constraint presets.

    Example:
        >>> cat = load_catalogue()
        >>> [s for s in cat.skills][:2], len(cat.presets)
        (['press_button', 'press_button_stand'], 11)
    """
    p = Path(path) if path else default_catalogue_path()
    raw = p.read_bytes()
    return catalogue_from_doc(yaml.load(raw, Loader=_SAFE_YAML_LOADER), raw, p, presets_path)


def catalogue_from_doc(doc: Any, raw: bytes, source: Path, presets_path: str | Path | None = None) -> Catalogue:
    """Build a :class:`Catalogue` from an already parsed YAML document (``raw`` = its bytes, for ``version``).

    Lets a caller that has parsed the file (``motiongen.registry.load_registry``) avoid parsing it twice.

    Example:
        >>> p = default_catalogue_path(); raw = p.read_bytes()
        >>> catalogue_from_doc(yaml.safe_load(raw), raw, p).version == load_catalogue().version
        True
    """
    from agentic_humanoids.motiongen.constraints import load_presets

    if not isinstance(doc, dict) or doc.get("version") != 2:
        raise ValueError(f"{source}: not a version-2 skill catalogue (top-level 'version: 2' missing)")
    skills = {sid: SkillSpec.model_validate({"id": sid, **body}) for sid, body in (doc.get("skills") or {}).items()}
    preds = doc.get("predicates") or {}
    if not isinstance(preds, dict) or not all(isinstance(v, int) and v >= 0 for v in preds.values()):
        raise ValueError(f"{source}: 'predicates' must map predicate names to arities (ints >= 0)")
    return Catalogue(skills, load_presets(presets_path), hashlib.sha256(raw).hexdigest(), Path(source), preds)


def legacy_view(spec: SkillSpec, catalogue: Catalogue | None = None) -> Any:
    """The version-1 registry object (:class:`agentic_humanoids.motiongen.registry.SkillSpec`) of a catalogue entry.

    Field mapping: ``variant``/``variants`` = ``motion.default_variant``/variant names; ``hint_template`` = the
    default variant's preset name; ``pipeline`` = its generation pipeline, or for a skill that generates nothing the
    executor's backend (:data:`EXECUTOR_PIPELINE`); ``controlled_joints`` = the preset's joints (or the explicit list
    when the preset does not exist yet); target, effector, executor timing, detector and agent fields copy over.

    Example:
        >>> cat = load_catalogue()
        >>> v = legacy_view(cat.get("rotate_wrist"), cat)
        >>> v.pipeline, v.target_kind, v.hint_template, v.generates
        ('mechanical', 'joint_command', None, False)
        >>> legacy_view(cat.get("press_button_stand"), cat).controlled_joints
        [21, 0]
        >>> legacy_view(cat.get("place"), cat).pipeline, legacy_view(cat.get("place"), cat).generates
        ('mechanical', False)
    """
    from agentic_humanoids.motiongen.registry import HintBox
    from agentic_humanoids.motiongen.registry import SkillSpec as LegacySpec

    cat = catalogue or load_catalogue()
    m = spec.motion
    ex = spec.executor
    out: dict[str, Any] = {
        "skill_id": spec.id, "status": spec.status, "status_reason": spec.status_reason,
        "agent_enabled": spec.agent.enabled, "upstream_source": spec.upstream_source,
        "effector": dict(spec.target.effector), "contact_semantics": spec.target.contact_semantics,
        "target_kind": spec.target.kind, "required_inputs": list(spec.target.required_inputs),
        "workspace": spec.target.workspace, "success_detector": spec.detector.name if spec.detector else None,
        "aliases": list(spec.aliases),
        "agent": spec.agent.model_dump(exclude={"enabled"}),
    }
    if ex is not None:
        out["default_slow_down_factor"] = ex.slow_down_factor
        out["slow_down_range"] = ex.slow_down_range
    if m is None:
        out.update(text_prompt=None, variant=None, variants=[], controlled_joints=[], hint_template=None,
                   hint_box_hml=None, pipeline=EXECUTOR_PIPELINE.get(ex.kind) if ex is not None else None)
    else:
        eff = m.resolve()
        preset = cat.presets.get(eff.preset or "")
        joints = m.controlled_joints if m.controlled_joints is not None else (preset.joint_ids if preset else [])
        box = eff.hint_box_hml
        out.update(text_prompt=eff.text, variant=m.default_variant, variants=list(m.variants),
                   controlled_joints=list(joints), hint_template=eff.preset, pipeline=eff.pipeline,
                   hint_box_hml=HintBox(lo=box.lo, hi=box.hi) if box else None)
    return LegacySpec(**out)


def spec_hash(spec: SkillSpec, variant: str | None = None, catalogue: Catalogue | None = None) -> str:
    """sha256 of the canonical JSON of the entry plus the resolved motion (preset contents) of ``variant``.

    Stable across YAML formatting and comments; changes when anything that shapes the skill changes (a cache key
    ingredient for M2).

    Example:
        >>> cat = load_catalogue()
        >>> a = spec_hash(cat.get("pick_side_table"), "stand", cat)
        >>> a == spec_hash(cat.get("pick_side_table"), "approach", cat), a == spec_hash(cat.get("pick_side_table"), "stand", cat)
        (False, True)
    """
    cat = catalogue or load_catalogue()
    payload: dict[str, Any] = {"spec": spec.model_dump(mode="json"), "variant": variant}
    if spec.motion is not None:
        eff = spec.motion.resolve(variant)
        preset = cat.presets.get(eff.preset or "")
        payload["resolved"] = {"motion": eff.model_dump(mode="json"),
                               "preset": preset.model_dump(mode="json") if preset else None}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
