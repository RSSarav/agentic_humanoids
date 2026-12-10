"""Built-in profile implementations registered by :mod:`.profiles` (reach, ik, hint_map, sampling, extra, config, bank).

Each is a thin wrapper over the function that implemented the step before M2 (press and pick code), so the one generic
API-1 path reproduces both. Pure python at import time (heavy modules import lazily inside the functions); any env.
The contact rules live in :mod:`.retarget` and the refine profiles in :mod:`.generators.dreamcontrol` (trajgen env).

Example:
    >>> from agentic_humanoids.motiongen.config import load_config
    >>> from agentic_humanoids.motiongen.profiles import load_profiles
    >>> b = load_profiles().bundles["press_stand"]
    >>> ik_arm_target(b, load_config(), {}).ik_on, ik_arm_target(b, load_config(), {"ik_postpass": False}).ik_on
    (True, False)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from agentic_humanoids.common.errors import AHError, make_error

__all__ = ["IKPlan", "BankPlan", "ReachContext", "ik_arm_target", "ik_arm_carry", "ik_none", "reach_press_depth",
           "reach_stance_search", "reach_none", "hint_map_skill", "hint_map_pick", "hint_map_none", "hint_files", "sampling_skill",
           "sampling_pick",
           "extra_none", "extra_pick_grasp", "config_motiongen", "config_motiongen_pick", "bank_button", "bank_pick"]


@dataclass
class IKPlan:
    """The target-correcting IK step of a request: on/off, the 130 IK config and an optional replacement solver.

    Example:
        >>> IKPlan(True).ik_fn is None
        True
    """

    ik_on: bool
    ik_cfg: Any = None
    ik_fn: Any = None


@dataclass
class BankPlan:
    """Where ``bank_only`` looks: the bank, its index keys (tried in order) and the gates (``None`` = the bank defaults).

    Example:
        >>> BankPlan(bank=None, keys=["press_button_stand:press_stand", "press_button_stand"]).keys[-1]
        'press_button_stand'
    """

    bank: Any
    keys: list[str]
    max_distance_m: float | None = None
    max_contact_error_m: float | None = None


@dataclass
class ReachContext:
    """What a reach profile sees: the request, its resolved target, the skill, its pipeline entry and the config.

    Example:
        >>> ReachContext(req=None, rt=None, skill_id="press_button", entry=None, cfg={}).variant_asked is None
        True
    """

    req: Any
    rt: Any
    skill_id: str
    entry: Any
    cfg: dict[str, Any]
    default_variant: str | None = None
    variant_asked: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


# ------------------------------------------------------------------------------------------------------------- ik
def ik_arm_target(bundle: Any, cfg: dict[str, Any], options: dict[str, Any]) -> IKPlan:
    """130 ``correct_motion`` with ``configs/motiongen/ik.yaml``; default on/off = ``generation.ik_postpass.<variant>``.

    Example:
        >>> from agentic_humanoids.motiongen.config import load_config
        >>> from agentic_humanoids.motiongen.profiles import load_profiles
        >>> ik_arm_target(load_profiles().bundles["press_approach"], load_config(), {}).ik_cfg is None
        True
    """
    return IKPlan(bool(options.get("ik_postpass", cfg["generation"]["ik_postpass"][bundle.variant])))


def ik_arm_carry(bundle: Any, cfg: dict[str, Any], options: dict[str, Any]) -> IKPlan:
    """Pick IK: correction held over the contact window and carried through the lift (``pick/ik_carry.py``); default
    on/off = ``pick.yaml generation.ik_postpass``.

    Example:
        >>> from agentic_humanoids.motiongen.config import load_config
        >>> from agentic_humanoids.motiongen.profiles import load_profiles
        >>> p = ik_arm_carry(load_profiles().bundles["pick_top_stand"], load_config(), {}); p.ik_on, callable(p.ik_fn)
        (True, True)
    """
    from .pick.api import pick_ik_config, pick_ik_fn
    from .pick.config import load_pick_config

    pcfg = cfg.get("pick") or load_pick_config()
    on = bool(options.get("ik_postpass", pcfg["generation"]["ik_postpass"]))
    return IKPlan(on, pick_ik_config(pcfg), pick_ik_fn(pcfg, bundle.pick_profile))


def ik_none(bundle: Any, cfg: dict[str, Any], options: dict[str, Any]) -> IKPlan:
    """No IK post-pass (free motion).

    Example:
        >>> ik_none(None, {}, {"ik_postpass": True}).ik_on
        False
    """
    return IKPlan(False)


# ---------------------------------------------------------------------------------------------------------- reach
def _variant(ctx: ReachContext) -> str:
    v = ctx.variant_asked or ctx.default_variant or next(iter(ctx.entry.variants))
    if v not in ctx.entry.variants:
        raise AHError(make_error("INVALID_REQUEST", f"skill {ctx.skill_id!r} has no variant {v!r} (variants: "
                                 f"{sorted(ctx.entry.variants)})", stage="request",
                                 detail={"reason": "unknown_variant", "variant": v,
                                         "variants": sorted(ctx.entry.variants)}))  # fmt: skip
    return v


def reach_press_depth(ctx: ReachContext) -> tuple[str, dict[str, Any]]:
    """Variant = the asked one or the skill default; gate = ``motiongen.api.check_reachability`` (target and the 2 cm
    press depth; walk-up: from at least one stance) with the bundle's adapter variant. ``{"reason": "off"}`` when
    ``generation.check_reachability`` is false.

    Example:
        >>> import numpy as np
        >>> from types import SimpleNamespace
        >>> from agentic_humanoids.motiongen.config import load_config
        >>> from agentic_humanoids.motiongen.profiles import load_profiles
        >>> rt = SimpleNamespace(target_rb=np.array([0.30, -0.15, 1.5]), side="right")
        >>> ctx = ReachContext(None, rt, "press_button_stand", load_profiles().pipelines["button_stand"], load_config())
        >>> v, r = reach_press_depth(ctx); v, r["reachable"], r["reason"]
        ('stand', False, 'out_of_reach')
    """
    from .api import check_reachability
    from .profiles import load_profiles

    v = _variant(ctx)
    if not ctx.cfg["generation"]["check_reachability"]:
        return v, {"reason": "off"}
    bundle = load_profiles().bundles[ctx.entry.variants[v]]
    return v, check_reachability(bundle.variant, ctx.rt.target_rb, ctx.rt.side, ctx.cfg)


def reach_stance_search(ctx: ReachContext) -> tuple[str, dict[str, Any]]:
    """Pick variant selection (``pick.yaml``: ``options.variant`` stand | approach | auto, default per skill) and the
    pick reachability models (:func:`agentic_humanoids.motiongen.pick.reach.select_profile`). The chosen ``pick.yaml``
    profile must be the bundle's ``pick_profile``. ``{"reason": "off", "reachable": True}`` when the gate is off.

    Example:
        >>> import numpy as np
        >>> from types import SimpleNamespace
        >>> from agentic_humanoids.motiongen.config import load_config
        >>> from agentic_humanoids.motiongen.profiles import load_profiles
        >>> from agentic_humanoids.schemas.api import MotionRequest
        >>> req = MotionRequest(skill_id="pick_side_table", target={"position": [0.30, 0.15, 0.92]})
        >>> rt = SimpleNamespace(gen_target_rb=np.array([0.30, -0.15, 0.92]), side="left")
        >>> v, r = reach_stance_search(ReachContext(req, rt, "pick_side_table", load_profiles().pipelines["pick_side"],
        ...                                         load_config())); v, r["reachable"]
        ('stand', True)
    """
    from .pick.api import resolve_variant
    from .pick.config import load_pick_config
    from .profiles import load_profiles

    pcfg = ctx.cfg.get("pick") or load_pick_config()
    var, prof, reach = resolve_variant(ctx.req, ctx.rt, pcfg)
    bname = ctx.entry.variants.get(var)
    if bname is None or load_profiles().bundles[bname].pick_profile != prof:
        raise AHError(make_error("INTERNAL", f"pick.yaml maps {ctx.skill_id}/{var} to profile {prof!r}, profiles.yaml "
                                 f"to bundle {bname!r}: the two files disagree", stage="request"))  # fmt: skip
    if not ctx.cfg["generation"]["check_reachability"]:
        reach = {"reason": "off", "reachable": True}
    return var, reach


def reach_none(ctx: ReachContext) -> tuple[str, dict[str, Any]]:
    """No gate (target-free motions): the asked or default variant, ``{"reason": "none", "reachable": True}``.

    Example:
        >>> from types import SimpleNamespace
        >>> reach_none(ReachContext(None, None, "x", SimpleNamespace(variants={"stand": "b"}), {}))
        ('stand', {'reason': 'none', 'reachable': True})
    """
    return _variant(ctx), {"reason": "none", "reachable": True}


# ------------------------------------------------------------------------------------------- hint map / sampling
def hint_map_skill(skill_id: str, bundle: Any, cfg: dict[str, Any]) -> tuple[str | None, dict[str, Any]]:
    """``to_hint_frame(skill=<skill>, cfg=cfg)``: the global map with ``hint_frame.per_skill.<skill>`` applied.

    Example:
        >>> hint_map_skill("press_button", None, {"a": 1})
        ('press_button', {'a': 1})
    """
    return skill_id, cfg


def hint_map_pick(skill_id: str, bundle: Any, cfg: dict[str, Any]) -> tuple[str | None, dict[str, Any]]:
    """``to_hint_frame(skill=None, cfg=hint_cfg(cfg, pick_profile))``: the ``pick.yaml hint_frame.<pick_profile>`` map.

    Example:
        >>> from agentic_humanoids.motiongen.config import load_config
        >>> from agentic_humanoids.motiongen.profiles import load_profiles
        >>> s, c = hint_map_pick("pick_ground", load_profiles().bundles["pick_ground"], load_config())
        >>> s, c["hint_frame"]["calibration_file"].endswith("calib_pick_ground.yaml")
        (None, True)
    """
    from .pick.config import hint_cfg, pick_motiongen_cfg

    return None, hint_cfg(cfg if "pick" in cfg else pick_motiongen_cfg(cfg), bundle.pick_profile)


def _files_skill(skill_id: str, bundle: Any, cfg: dict[str, Any]) -> set[str]:
    from .hint_frame import skill_map_config

    hf = skill_map_config(cfg, skill_id)
    return {str(hf["calibration_file"])} if hf.get("profile") == "file" and hf.get("calibration_file") else set()


def _files_pick(skill_id: str, bundle: Any, cfg: dict[str, Any]) -> set[str]:
    from .pick.config import load_pick_config

    return {str(e["calibration_file"]) for e in (load_pick_config().get("hint_frame") or {}).values()
            if isinstance(e, dict) and e.get("profile") == "file" and e.get("calibration_file")}  # fmt: skip


def hint_map_none(skill_id: str, bundle: Any, cfg: dict[str, Any]) -> tuple[str | None, dict[str, Any]]:
    """Target-free bundles (M3 ``free_motion``): the generator gets no spatial hint, so there is no map to apply and
    no calibration file to hash. Returns ``(None, cfg)`` for symmetry with the other maps; the DreamControl generator
    never calls ``to_hint_frame`` for such a bundle.

    Example:
        >>> hint_map_none("free_motion", None, {"a": 1})
        (None, {'a': 1})
        >>> hint_files("free_motion", type("B", (), {"hint_map": "none"})(), {})
        set()
    """
    return None, cfg


hint_map_skill.files = _files_skill    # type: ignore[attr-defined]
hint_map_pick.files = _files_pick      # type: ignore[attr-defined]


def hint_files(skill_id: str, bundle: Any, cfg: dict[str, Any]) -> set[str]:
    """Calibration files (repo-relative paths) a bundle's hint map reads, from the map's ``files`` attribute (empty for a
    map without one): ``skill`` = the file of the skill's effective map (``cfg`` applied); ``pick_profile`` = every
    ``calibration_file`` of ``pick.yaml hint_frame`` (all profiles; ``cfg`` not applied, as before M2).

    Example:
        >>> from agentic_humanoids.motiongen.config import load_config
        >>> from agentic_humanoids.motiongen.profiles import load_profiles
        >>> b = load_profiles().bundles
        >>> len(hint_files("pick_ground", b["pick_ground"], load_config())) > 1
        True
        >>> cfg = load_config({"hint_frame": {"per_skill": {"press_button": {"profile": "identity"}}}})
        >>> hint_files("press_button", b["press_approach"], cfg)
        set()
    """
    from .profiles import resolve

    fn = getattr(resolve("hint_map", bundle.hint_map), "files", None)
    return set() if fn is None else set(fn(skill_id, bundle, cfg))


def sampling_skill(req: Any, cfg: dict[str, Any], skill_id: str, bundle: Any) -> dict[str, Any]:
    """033.2 ``recommended`` < ``generation.default_sampling`` < ``generation.skill_sampling.<skill>`` < request
    (``motiongen.api._sampling_params``).

    Example:
        >>> from agentic_humanoids.motiongen.config import load_config
        >>> from agentic_humanoids.schemas.api import MotionRequest
        >>> r = MotionRequest(skill_id="press_button_stand", target={"position": [0.3, -0.15, 1.0]})
        >>> sampling_skill(r, load_config(), "press_button_stand", None)["guidance_scale"]
        0.5
    """
    from .api import _sampling_params

    return _sampling_params(req, cfg, skill_id)


def sampling_pick(req: Any, cfg: dict[str, Any], skill_id: str, bundle: Any) -> dict[str, Any]:
    """033.2 ``recommended`` < ``generation.default_sampling`` < ``pick.yaml generation.profile_sampling.<profile>`` <
    request (``motiongen.pick.api.pick_sampling_params``).

    Example:
        >>> from agentic_humanoids.motiongen.config import load_config
        >>> from agentic_humanoids.motiongen.profiles import load_profiles
        >>> from agentic_humanoids.schemas.api import MotionRequest
        >>> r = MotionRequest(skill_id="pick_top_table", target={"position": [0.3, -0.15, 0.92]})
        >>> sampling_pick(r, load_config(), "pick_top_table", load_profiles().bundles["pick_top_stand"])["respacing"]
        'ddim100'
    """
    from .pick.api import pick_sampling_params
    from .pick.config import load_pick_config

    return pick_sampling_params(req, cfg, bundle.pick_profile, cfg.get("pick") or load_pick_config())


# ------------------------------------------------------------------------------------------------- extra / config
def extra_none(bundle: Any, cfg: dict[str, Any]) -> None:
    """No extra metrics or gates.

    Example:
        >>> extra_none(None, {}) is None
        True
    """
    return None


def extra_pick_grasp(bundle: Any, cfg: dict[str, Any]) -> Any:
    """Grasp classification at contact, retarget numbers, the top gate and the IK carry gate (``pick.api.pick_extra``).

    Example:
        >>> from agentic_humanoids.motiongen.config import load_config
        >>> from agentic_humanoids.motiongen.profiles import load_profiles
        >>> callable(extra_pick_grasp(load_profiles().bundles["pick_side_stand"], load_config()))
        True
    """
    from .pick.api import pick_extra
    from .pick.config import load_pick_config

    return pick_extra(bundle.pick_profile, cfg.get("pick") or load_pick_config())


def config_motiongen(cfg: dict[str, Any]) -> dict[str, Any]:
    """The motiongen config as is.

    Example:
        >>> config_motiongen({"x": 1})
        {'x': 1}
    """
    return cfg


def config_motiongen_pick(cfg: dict[str, Any]) -> dict[str, Any]:
    """The motiongen config with ``pick.yaml`` attached under ``pick`` (so the config hash covers it).

    Example:
        >>> from agentic_humanoids.motiongen.config import load_config
        >>> config_motiongen_pick(load_config())["pick"]["bank"]["version"]
        'v1'
    """
    from .pick.config import load_pick_config, pick_motiongen_cfg

    return pick_motiongen_cfg(cfg, load_pick_config())


# ----------------------------------------------------------------------------------------------------------- bank
def bank_button(bundle_name: str, bundle: Any, skill_id: str, cfg: dict[str, Any]) -> BankPlan:
    """The motiongen bank (``motiongen.yaml bank``); keys ``<skill>:<bundle>`` then the pre-M2 key ``<skill>``.

    Example:
        >>> from agentic_humanoids.motiongen.config import load_config
        >>> p = bank_button("press_stand", None, "press_button_stand", load_config()); p.keys, p.bank.root.name
        (['press_button_stand:press_stand', 'press_button_stand'], 'v1')
    """
    from .cache import MotionBank

    return BankPlan(MotionBank.from_config(cfg), [f"{skill_id}:{bundle_name}", skill_id])


def bank_pick(bundle_name: str, bundle: Any, skill_id: str, cfg: dict[str, Any]) -> BankPlan:
    """The pick bank (``pick.yaml bank``) and its gates; keys ``<skill>:<bundle>`` then the pre-M2 key
    ``<skill>:<pick_profile>``.

    Example:
        >>> from agentic_humanoids.motiongen.config import load_config
        >>> from agentic_humanoids.motiongen.profiles import load_profiles
        >>> p = bank_pick("pick_side_stand", load_profiles().bundles["pick_side_stand"], "pick_side_table", load_config())
        >>> p.keys, p.max_distance_m
        (['pick_side_table:pick_side_stand', 'pick_side_table:side_stand'], 0.15)
    """
    from .pick.api import bank_for
    from .pick.config import load_pick_config

    pcfg = cfg.get("pick") or load_pick_config()
    b = pcfg["bank"]
    return BankPlan(bank_for(pcfg), [f"{skill_id}:{bundle_name}", f"{skill_id}:{bundle.pick_profile}"],
                    float(b["max_distance_m"]), float(b["max_contact_error_m"]))
