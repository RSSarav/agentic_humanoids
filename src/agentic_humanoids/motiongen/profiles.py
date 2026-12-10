"""Named generation profiles (plan_generalist_mvp M2): registries + the bundles of ``configs/motiongen/profiles.yaml``.

Every task-specific step of API-1 is a profile registered under a name, and a skill's generation pipeline is a
*bundle* of names (``configs/motiongen/profiles.yaml``). ``motiongen.api`` resolves a request as::

    skills.yaml motion.pipeline -> pipelines.<pipeline> -> reach profile picks the variant -> bundles.<bundle>

and then calls each named profile through :func:`resolve`. No code branches on a skill id: a new skill that reuses
existing profiles is data only, and a new profile is one ``register_<kind>(name, impl)`` call (``impl`` is a callable
or a lazy ``"module:attr"`` path, so this module stays pure python and importable in every env).

Kinds and the call signature of their implementations (see :mod:`.profile_impls`):

* ``contact_rule``  ``factory(**rule_params) -> postprocess(i, gp, go, jt) -> RetargetOut`` (:mod:`.retarget`, trajgen)
* ``filter``        vocabulary of retarget-stage filters; the value is the tuple of contact rules that implement it
* ``refine``        ``refine(chain, out, bundle, cfg, pcfg) -> dict | None`` (generic DreamControl path, trajgen)
* ``ik``            ``plan(bundle, cfg, options) -> IKPlan``
* ``reach``         ``select(ctx: ReachContext) -> (variant, reach dict)``
* ``import_task``   ``to_motion(candidate, run_validation=True) -> CanonicalMotion``
* ``hint_map``      ``hint_args(skill_id, bundle, cfg) -> (skill or None, cfg for hint_frame.to_hint_frame)``
* ``sampling``      ``params(req, cfg, skill_id, bundle) -> dict``
* ``extra``         ``make(bundle, cfg) -> extra(cand, motion) -> (metrics, reasons)`` or None
* ``config``        ``effective(cfg) -> cfg`` (the motiongen config the bundle generates and hashes with)
* ``bank``          ``plan(bundle_name, bundle, skill_id, cfg) -> BankPlan``

Example:
    >>> p = load_profiles()
    >>> p.generator_impl, sorted(p.pipelines)[:2], p.bundles["press_stand"].contact_rule
    ('legacy', ['button_approach', 'button_stand'], 'max_forward_reach')
    >>> bundle_for("pick_side_table", "stand")[0], bundle_for("press_button")[0]
    ('pick_side_stand', 'press_approach')
    >>> sorted(generatable_skills())
    ['free_motion', 'pick_ground', 'pick_side_table', 'pick_top_table', 'place_generated', 'press_button', 'press_button_stand', 'press_table', 'punch', 'squat']
    >>> generation_status("reach")[1].startswith("press pipeline with a hold")
    True
"""

from __future__ import annotations

import importlib
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .config import repo_root

__all__ = [
    "KINDS", "register_profile", "register_contact_rule", "register_filter", "register_refine", "register_ik",
    "register_reach", "register_import_task", "register_hint_map", "register_sampling", "register_extra",
    "register_config", "register_bank", "registered", "resolve", "Bundle", "PipelineEntry", "Profiles",
    "load_profiles", "default_profiles_path", "pipeline_for", "bundle_for", "generation_status", "generatable_skills",
    "bundle_skills",
    "rule_params",
]

#: Profile kinds (one registry each).
KINDS = ("contact_rule", "filter", "refine", "ik", "reach", "import_task", "hint_map", "sampling", "extra", "config",
         "bank")

_M = "agentic_humanoids.motiongen"
#: Built-in profiles: name -> implementation (lazy "module:attr" paths; resolved on first use).
_REGISTRY: dict[str, dict[str, Any]] = {
    "contact_rule": {"max_forward_reach": f"{_M}.retarget:rule_max_forward_reach",
                     "nearest_to_constraint": f"{_M}.retarget:rule_nearest_to_constraint",
                     "none": f"{_M}.retarget:rule_none"},
    # filter name -> contact rules that implement it (validated against a bundle's rule)
    "filter": {"heading_max_deg": ("max_forward_reach", "nearest_to_constraint"),
               "forward_margin_m": ("max_forward_reach", "nearest_to_constraint"),
               "max_contact_dist_m": ("nearest_to_constraint",),
               "min_wrist_height_m": ("nearest_to_constraint",)},
    "refine": {"press_approach": f"{_M}.generators.dreamcontrol:refine_press_approach",
               "press_stand": f"{_M}.generators.dreamcontrol:refine_press_stand",
               "prepend_blend": f"{_M}.generators.dreamcontrol:refine_prepend_blend",
               "none": f"{_M}.generators.dreamcontrol:refine_none"},
    "ik": {"arm_target": f"{_M}.profile_impls:ik_arm_target", "arm_carry": f"{_M}.profile_impls:ik_arm_carry",
           "none": f"{_M}.profile_impls:ik_none"},
    "reach": {"press_depth": f"{_M}.profile_impls:reach_press_depth",
              "stance_search": f"{_M}.profile_impls:reach_stance_search", "none": f"{_M}.profile_impls:reach_none"},
    "import_task": {"Button_Press": f"{_M}.convert:candidate_to_motion",
                    "Pick": f"{_M}.pick.convert:pick_candidate_to_motion",
                    "Free": f"{_M}.convert:free_candidate_to_motion"},
    "hint_map": {"skill": f"{_M}.profile_impls:hint_map_skill", "pick_profile": f"{_M}.profile_impls:hint_map_pick",
                 "none": f"{_M}.profile_impls:hint_map_none"},
    "sampling": {"skill": f"{_M}.profile_impls:sampling_skill", "pick_profile": f"{_M}.profile_impls:sampling_pick"},
    "extra": {"none": f"{_M}.profile_impls:extra_none", "pick_grasp": f"{_M}.profile_impls:extra_pick_grasp"},
    "config": {"motiongen": f"{_M}.profile_impls:config_motiongen",
               "motiongen_pick": f"{_M}.profile_impls:config_motiongen_pick"},
    "bank": {"button": f"{_M}.profile_impls:bank_button", "pick": f"{_M}.profile_impls:bank_pick"},
}


def register_profile(kind: str, name: str, impl: Any, *, override: bool = False) -> None:
    """Register ``impl`` (a callable, or a ``"module:attr"`` path imported on first use) as profile ``name``.

    Raises ``ValueError`` for an unknown kind, or when ``name`` exists and ``override`` is False.

    Example:
        >>> register_profile("extra", "doc_demo", lambda bundle, cfg: None)
        >>> "doc_demo" in registered("extra"), resolve("extra", "doc_demo")(None, {}) is None
        (True, True)
        >>> try:
        ...     register_profile("extra", "doc_demo", print)
        ... except ValueError as e:
        ...     "already registered" in str(e)
        True
        >>> _ = _REGISTRY["extra"].pop("doc_demo")
    """
    if kind not in KINDS:
        raise ValueError(f"unknown profile kind {kind!r} (kinds: {list(KINDS)})")
    if name in _REGISTRY[kind] and not override:
        raise ValueError(f"{kind} profile {name!r} is already registered (pass override=True to replace it)")
    _REGISTRY[kind][name] = impl


def _register(kind: str) -> Callable[..., None]:
    def reg(name: str, impl: Any, *, override: bool = False) -> None:
        register_profile(kind, name, impl, override=override)

    reg.__name__ = f"register_{kind}"
    reg.__doc__ = (f"Register a ``{kind}`` profile (see :func:`register_profile`).\n\n    Example:\n"
                   f"        >>> callable(register_{kind})\n        True\n")
    return reg


register_contact_rule = _register("contact_rule")
register_filter = _register("filter")
register_refine = _register("refine")
register_ik = _register("ik")
register_reach = _register("reach")
register_import_task = _register("import_task")
register_hint_map = _register("hint_map")
register_sampling = _register("sampling")
register_extra = _register("extra")
register_config = _register("config")
register_bank = _register("bank")


def registered(kind: str) -> list[str]:
    """Names registered for ``kind`` (sorted).

    Example:
        >>> registered("contact_rule")
        ['max_forward_reach', 'nearest_to_constraint', 'none']
    """
    if kind not in KINDS:
        raise ValueError(f"unknown profile kind {kind!r} (kinds: {list(KINDS)})")
    return sorted(_REGISTRY[kind])


def resolve(kind: str, name: str) -> Any:
    """The implementation of profile ``name`` (a lazy ``"module:attr"`` path is imported now and cached).

    Raises ``KeyError`` for an unregistered name.

    Example:
        >>> resolve("config", "motiongen")({"a": 1})
        {'a': 1}
        >>> try:
        ...     resolve("ik", "nope")
        ... except KeyError as e:
        ...     "not registered" in str(e)
        True
    """
    table = _REGISTRY.get(kind)
    if table is None:
        raise KeyError(f"unknown profile kind {kind!r}")
    if name not in table:
        raise KeyError(f"{kind} profile {name!r} is not registered (have {sorted(table)})")
    impl = table[name]
    if isinstance(impl, str) and ":" in impl:
        mod, attr = impl.split(":", 1)
        impl = getattr(importlib.import_module(mod), attr)
        table[name] = impl
    return impl


class Bundle(BaseModel):
    """One generation pipeline as profile names (``profiles.yaml bundles.<name>``).

    ``rule_params`` are the contact rule's arguments (``freeze_for``, ``search``, ``filters``, ...); a bundle with
    ``pick_profile`` takes them (and its prompt / template override, hint map, sampling) from that ``pick.yaml``
    profile instead (:func:`rule_params`).

    ``impl`` pins the :class:`~agentic_humanoids.motiongen.generators.dreamcontrol.DreamControlGenerator`
    implementation for this bundle (``legacy`` | ``generic``; ``None`` = the file-wide ``generator_impl``). A bundle the
    pre-M2 engines cannot run (M14: a new constraint skill, whose prompt and preset only the generic path reads) sets
    ``impl: generic``; the press and pick bundles keep following ``generator_impl``.

    Example:
        >>> b = load_profiles().bundles["press_approach"]
        >>> b.variant, b.retarget, b.rule_params["freeze_for"], b.ik, b.impl
        ('approach', 'approach', 10, 'arm_target', None)
        >>> load_profiles().bundles["punch"].impl
        'generic'
    """

    model_config = ConfigDict(extra="forbid")
    generator: str = "dreamcontrol"
    variant: str
    retarget: str
    contact_rule: str
    rule_params: dict[str, Any] = Field(default_factory=dict)
    pick_profile: str | None = None
    refine: str = "none"
    ik: str = "none"
    import_task: str
    hint_map: str = "skill"
    sampling: str = "skill"
    extra: str = "none"
    config: str = "motiongen"
    bank: str | None = None
    impl: str | None = None


class PipelineEntry(BaseModel):
    """A skills.yaml ``pipeline`` id: its reach profile (variant selection + gate) and ``variant -> bundle``.

    Example:
        >>> load_profiles().pipelines["pick_side"].variants["approach"]
        'pick_side_approach'
    """

    model_config = ConfigDict(extra="forbid")
    reach: str
    variants: dict[str, str] = Field(min_length=1)


class Profiles(BaseModel):
    """``configs/motiongen/profiles.yaml``, validated: every name used is registered, every variant names a bundle,
    and every filter is implemented by its bundle's contact rule. A bundle's ``generator`` must be a registered
    generator (:func:`.generators.registered_generators`), its ``retarget`` weight set must exist in ``motiongen.yaml``
    (``retarget.weights_<name>``) and its ``variant`` must be one the IK post-pass knows (``generation.ik_postpass``),
    so a typo fails at load time instead of at request time.

    Example:
        >>> try:
        ...     Profiles.model_validate({"pipelines": {"p": {"reach": "nope", "variants": {"v": "b"}}}, "bundles": {}})
        ... except ValueError as e:
        ...     "reach profile 'nope'" in str(e)
        True
        >>> b = load_profiles().bundles["press_stand"].model_dump()
        >>> try:
        ...     Profiles.model_validate({"pipelines": {}, "bundles": {"x": {**b, "generator": "dreamcontral",
        ...                                                               "retarget": "sit", "variant": "crouch"}}})
        ... except ValueError as e:
        ...     [k in str(e) for k in ("generator 'dreamcontral'", "weight set 'sit'", "variant 'crouch'")]
        [True, True, True]
    """

    model_config = ConfigDict(extra="forbid")
    config_version: int = 1
    generator_impl: str = "legacy"
    pipelines: dict[str, PipelineEntry]
    not_generated: dict[str, str] = Field(default_factory=dict)
    bundles: dict[str, Bundle]

    @model_validator(mode="after")
    def _names_resolve(self) -> Profiles:
        if self.generator_impl not in ("legacy", "generic"):
            raise ValueError(f"generator_impl must be legacy | generic, got {self.generator_impl!r}")
        from .config import load_config
        from .generators import registered_generators

        gens = set(registered_generators())
        cfg = load_config()
        weight_sets = {k[len("weights_"):] for k in cfg["retarget"] if k.startswith("weights_")}
        ik_variants = set(cfg["generation"]["ik_postpass"])
        errs: list[str] = []
        for pid, p in self.pipelines.items():
            if p.reach not in _REGISTRY["reach"]:
                errs.append(f"pipeline {pid}: reach profile {p.reach!r} is not registered")
            errs += [f"pipeline {pid}: variant {v!r} -> unknown bundle {b!r}" for v, b in p.variants.items()
                     if b not in self.bundles]
            # the config hash and hint-file digest of a request are computed before its variant is known (from the
            # skill's default bundle), so every bundle of one pipeline must run with the same config and hint map
            for kind in ("config", "hint_map"):
                vals = {getattr(self.bundles[b], kind) for b in p.variants.values() if b in self.bundles}
                if len(vals) > 1:
                    errs.append(f"pipeline {pid}: its bundles use different {kind} profiles {sorted(vals)}")
        for bid, b in self.bundles.items():
            for kind in ("contact_rule", "refine", "ik", "import_task", "hint_map", "sampling", "extra", "config"):
                if getattr(b, kind) not in _REGISTRY[kind]:
                    errs.append(f"bundle {bid}: {kind} profile {getattr(b, kind)!r} is not registered")
            if b.generator not in gens:
                errs.append(f"bundle {bid}: generator {b.generator!r} is not registered (have {sorted(gens)})")
            if b.retarget not in weight_sets:
                errs.append(f"bundle {bid}: retarget weight set {b.retarget!r} is not in motiongen.yaml "
                            f"(retarget.weights_*: {sorted(weight_sets)})")
            if b.variant not in ik_variants:
                errs.append(f"bundle {bid}: variant {b.variant!r} is not one of generation.ik_postpass "
                            f"{sorted(ik_variants)}")
            if b.impl not in (None, "legacy", "generic"):
                errs.append(f"bundle {bid}: impl must be legacy | generic | null, got {b.impl!r}")
            if b.bank is not None and b.bank not in _REGISTRY["bank"]:
                errs.append(f"bundle {bid}: bank profile {b.bank!r} is not registered")
            for f in b.rule_params.get("filters") or []:
                for name in f:
                    rules = _REGISTRY["filter"].get(name)
                    if rules is None or b.contact_rule not in rules:
                        errs.append(f"bundle {bid}: filter {name!r} is not implemented by contact rule {b.contact_rule!r}")
        if errs:
            raise ValueError("; ".join(errs))
        return self


def default_profiles_path() -> Path:
    """``configs/motiongen/profiles.yaml``.

    Example:
        >>> default_profiles_path().name
        'profiles.yaml'
    """
    return repo_root() / "configs" / "motiongen" / "profiles.yaml"


@lru_cache(maxsize=8)
def _load(path: str, mtime_ns: int) -> Profiles:
    with open(path) as f:
        return Profiles.model_validate(yaml.safe_load(f))


def load_profiles(path: str | Path | None = None) -> Profiles:
    """Load and validate the profiles file (cached per path and modification time).

    Example:
        >>> load_profiles().bundles["pick_ground"].pick_profile
        'ground'
    """
    p = Path(path) if path else default_profiles_path()
    return _load(str(p), p.stat().st_mtime_ns)


def _catalogue_spec(skill: Any) -> Any:
    """Catalogue (v2) entry of a skill id / alias, or the v2 entry behind a legacy registry spec."""
    from agentic_humanoids.skills import load_catalogue

    sid = skill if isinstance(skill, str) else getattr(skill, "skill_id", None) or getattr(skill, "id")
    return load_catalogue().get(sid)


def pipeline_for(skill: Any, variant: str | None = None, profiles: Profiles | None = None
                 ) -> tuple[str | None, PipelineEntry | None]:  # fmt: skip
    """``(pipeline id, entry)`` of a skill (id, alias or spec) for ``variant`` (default: the catalogue default);
    ``(id or None, None)`` when the skill has no motion section or its pipeline has no entry.

    Example:
        >>> pipeline_for("press_button_stand")[0], pipeline_for("kick_ball"), pipeline_for("walk_to")
        ('button_stand', (None, None), (None, None))
    """
    prof = profiles or load_profiles()
    spec = _catalogue_spec(skill)
    if spec.motion is None:
        return None, None
    pid = spec.motion.resolve(variant if variant in spec.motion.variants else None).pipeline
    return pid, (prof.pipelines.get(pid) if pid else None)


def bundle_for(skill: Any, variant: str | None = None, profiles: Profiles | None = None) -> tuple[str, Bundle]:
    """``(bundle name, Bundle)`` of a skill's ``variant`` (default: the catalogue's ``default_variant`` when the
    pipeline entry has it, else the entry's first variant).

    Raises ``KeyError`` when the skill has no pipeline entry or the variant is not one of the entry's.

    Example:
        >>> bundle_for("pick_ground")[1].contact_rule, bundle_for("press_button_stand", "stand")[0]
        ('nearest_to_constraint', 'press_stand')
    """
    prof = profiles or load_profiles()
    pid, entry = pipeline_for(skill, variant, prof)
    if entry is None:
        raise KeyError(f"skill {skill!r} has no generation pipeline (pipeline {pid!r})")
    if variant is None:
        dv = _catalogue_spec(skill).motion.default_variant
        variant = dv if dv in entry.variants else next(iter(entry.variants))
    v = variant
    if v not in entry.variants:
        raise KeyError(f"pipeline {pid!r} has no variant {v!r} (variants: {sorted(entry.variants)})")
    name = entry.variants[v]
    return name, prof.bundles[name]


def generation_status(skill: Any, profiles: Profiles | None = None) -> tuple[bool, str]:
    """``(generatable, reason)``: a skill is generated when its status is supported/experimental, it has a motion
    section whose pipeline has a profiles entry, and it is not listed under ``not_generated``.

    Example:
        >>> generation_status("press_button"), generation_status("kick_ball")[0], generation_status("play_motion")
        ((True, 'ok'), False, (False, 'no motion section (not generated)'))
    """
    prof = profiles or load_profiles()
    spec = _catalogue_spec(skill)
    if spec.status in ("unsupported", "planned"):
        return False, f"status {spec.status}"
    if spec.motion is None:
        return False, "no motion section (not generated)"
    if spec.id in prof.not_generated:
        return False, prof.not_generated[spec.id]
    pid, entry = pipeline_for(spec.id, None, prof)
    if entry is None:
        return False, f"pipeline {pid!r} has no entry in profiles.yaml"
    return True, "ok"


def generatable_skills(profiles: Profiles | None = None) -> set[str]:
    """Ids of the catalogue skills API-1 generates (:func:`generation_status`).

    Example:
        >>> "press_button_stand" in generatable_skills(), "walk_to" in generatable_skills()
        (True, False)
    """
    from agentic_humanoids.skills import load_catalogue

    prof = profiles or load_profiles()
    return {sid for sid in load_catalogue().skills if generation_status(sid, prof)[0]}


def bundle_skills(bundle_name: str, profiles: Profiles | None = None) -> list[tuple[str, str]]:
    """``(skill id, variant)`` pairs of the generatable skills whose default pipeline maps a variant to ``bundle_name``
    (the reverse lookup, for legacy engines that are called with an adapter variant).

    Example:
        >>> bundle_skills("press_stand"), bundle_skills("pick_side_approach")
        ([('press_button_stand', 'stand')], [('pick_side_table', 'approach')])
    """
    prof = profiles or load_profiles()
    out = []
    for sid in sorted(generatable_skills(prof)):
        _, entry = pipeline_for(sid, None, prof)
        out.extend((sid, v) for v, b in entry.variants.items() if b == bundle_name)
    return out


def rule_params(bundle: Bundle, cfg: dict[str, Any]) -> dict[str, Any]:
    """Arguments of the bundle's contact rule: ``rule_params`` as written, or (``pick_profile`` bundles) the numbers
    of that ``pick.yaml`` profile (``cfg["pick"]`` when the config has it attached, else the file).

    Example:
        >>> from agentic_humanoids.motiongen.config import load_config
        >>> rule_params(load_profiles().bundles["press_approach"], load_config())["filters"]
        [{'heading_max_deg': 60.0}, {'forward_margin_m': 0.05}]
        >>> p = rule_params(load_profiles().bundles["pick_side_approach"], load_config())
        >>> p["freeze_for"], p["search"], p["filters"][0], p["filters"][2]
        (10, 140, {'max_contact_dist_m': 0.15}, {'heading_max_deg': 45.0})
    """
    if bundle.pick_profile is None:
        return dict(bundle.rule_params)
    from .pick.config import load_pick_config, profile_cfg

    pc = profile_cfg(bundle.pick_profile, cfg.get("pick") or load_pick_config())
    filters: list[dict[str, Any]] = [{"max_contact_dist_m": float(pc["max_pick_dist_hml_m"])}]
    filters.append({"min_wrist_height_m": pc.get("min_wrist_height_hml_m")})
    filters.append({"heading_max_deg": pc.get("max_heading_deg")})
    filters.append({"forward_margin_m": pc.get("forward_margin_m")})
    return {"freeze_for": int(pc["freeze_for"]), "search": int(pc["contact_search_frames"]), "filters": filters,
            **bundle.rule_params}
