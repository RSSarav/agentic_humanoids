"""Pick profile helpers of API-1: what the ``pick_*`` bundles of ``configs/motiongen/profiles.yaml`` call.

Since M2 ``motiongen.api.generate_motion`` runs every skill through one path; a pick request differs only by its
bundle, whose profiles wrap these functions (:mod:`agentic_humanoids.motiongen.profile_impls`):

* reach ``stance_search`` -> :func:`resolve_variant` (``options.variant``: ``stand`` | ``approach`` | ``auto`` |
  omitted = the skill default in ``configs/motiongen/pick.yaml``; ``pick_side_table`` defaults to ``auto`` =
  stand-in-place when reachable standing) and the 037 pick reachability models (:mod:`.reach`); TARGET_UNREACHABLE
  carries ``detail = {reason, margin_m, arm, variant, bundle, profile}``;
* ik ``arm_carry`` -> :func:`pick_ik_config` / :func:`pick_ik_fn` (130 IK to the end of the contact window, correction
  carried through the lift, :mod:`.ik_carry`); sampling ``pick_profile`` -> :func:`pick_sampling_params`;
* extra ``pick_grasp`` -> :func:`pick_extra` (grasp metrics + gates, :mod:`.metrics`: ``grasp:not_top`` for
  ``pick_top_table``; ``ik:carry_residual``); bank ``pick`` -> :func:`bank_for` (``runs/motiongen/bank_pick/<version>``);
* import_task ``Pick`` -> :func:`.convert.pick_candidate_to_motion`; generation -> :class:`~.pipeline.PickEngine`
  (through ``motiongen.generators.dreamcontrol``).

Per-candidate ``metrics`` add ``grasp`` (classification at contact), ``pelvis_z_contact_m``, ``retarget`` (pick distance,
wrist height, heading); ``provenance.extra`` adds ``profile``, ``kind``, ``grasp_mode = "attach"``.

Example (CPU, no model: the gate answers in milliseconds):
    >>> from agentic_humanoids.motiongen.api import generate_motion
    >>> r = generate_motion({"skill_id": "pick_ground", "target": {"position": [0.7, -0.15, 0.05], "frame": "robot_base",
    ...                      "frame_pose_world": {"pos": [0, 0, 0]}}})
    >>> r.state.value, r.error.code.value, r.error.detail["reason"], r.error.detail["profile"]
    ('FAILED', 'TARGET_UNREACHABLE', 'out_of_reach', 'ground')
"""

from __future__ import annotations

from typing import Any

from agentic_humanoids.common.errors import AHError, make_error
from agentic_humanoids.schemas.api import MotionRequest

from ..config import resolve_path
from .config import load_pick_config, profile_cfg

__all__ = ["resolve_variant", "pick_ik_config", "pick_ik_fn", "pick_extra", "pick_sampling_params", "bank_for"]


def resolve_variant(req: MotionRequest, rt: Any, pcfg: dict | None = None) -> tuple[str, str, dict[str, Any]]:
    """``(variant, profile, reach)`` of a pick request (``options.variant``; see module docs).

    Raises:
        AHError: INVALID_REQUEST (``detail.reason = "unknown_variant"``) for a variant the skill does not have.

    Example:
        >>> from agentic_humanoids.motiongen.api import resolve_target
        >>> req = MotionRequest(skill_id="pick_side_table", target={"position": [0.30, 0.15, 0.92], "frame": "robot_base",
        ...                     "frame_pose_world": {"pos": [0, 0, 0]}})
        >>> v, p, r = resolve_variant(req, resolve_target(req)); v, p, r["reachable"]
        ('stand', 'side_stand', True)
    """
    from .reach import select_profile

    pcfg = pcfg or load_pick_config()
    var = (req.options or {}).get("variant")
    try:
        return select_profile(req.skill_id, rt.gen_target_rb, var, pcfg)
    except ValueError as exc:
        raise AHError(make_error("INVALID_REQUEST", str(exc), stage="request",
                                 detail={"reason": "unknown_variant", "variant": var,
                                         "variants": sorted(pcfg["skills"][req.skill_id]["variants"])}))  # fmt: skip


def pick_ik_config(pcfg: dict | None = None):
    """The 130 IK config for picks: ``configs/motiongen/ik.yaml`` + ``pick.yaml generation.ik_overrides`` (full
    correction held over the contact window; :mod:`.ik_carry` then carries it through the lift).

    Example:
        >>> c = pick_ik_config(); c.ik.hold_after_frames, c.ik.max_correction_m
        (10, 0.3)
    """
    from ..ik.config import load_ik_config

    return load_ik_config(list((pcfg or load_pick_config())["generation"].get("ik_overrides") or []))


def pick_ik_fn(pcfg: dict | None = None, profile: str | None = None):
    """``ik_fn(motion, target_pelvis) -> IKResult`` for ``motiongen.api._post`` / ``cache.bank_generate``:
    :func:`.ik_carry.correct_pick_motion` with :func:`pick_ik_config`; a profile with ``ik_orientation: palm_down``
    (``top_stand``, the 039 fallback) also turns the hand palm-down (weight ``generation.top_rot_weight``).

    Example:
        >>> callable(pick_ik_fn()), callable(pick_ik_fn(profile="top_stand"))
        (True, True)
    """
    from .ik_carry import correct_pick_motion

    pcfg = pcfg or load_pick_config()
    cfg = pick_ik_config(pcfg)
    iters = int(pcfg["generation"].get("ik_carry_iters", 20))
    pd = bool(profile) and profile_cfg(profile, pcfg).get("ik_orientation") == "palm_down"
    wt = pcfg["generation"].get("top_rot_weight")
    return lambda m, tp: correct_pick_motion(m, tp, cfg=cfg, carry_iters=iters, palm_down=pd, w_rot_target=wt)


def pick_sampling_params(req: MotionRequest, cfg: dict, profile: str, pcfg: dict) -> dict[str, Any]:
    """033.2 ``recommended`` < ``generation.default_sampling`` < ``pick.yaml generation.profile_sampling.<profile>`` <
    the request's ``options.sampling``.

    Example:
        >>> from agentic_humanoids.motiongen.config import load_config
        >>> req = MotionRequest(skill_id="pick_top_table", target={"position": [0.3, -0.15, 0.92]})
        >>> p = pick_sampling_params(req, load_config(), "top_stand", load_pick_config()); p["respacing"], p["guidance_scale"]
        ('ddim100', 0.5)
    """
    import yaml

    params: dict[str, Any] = {}
    sf = cfg["generation"].get("sampling_file")
    if sf and resolve_path(sf).exists():
        with open(resolve_path(sf)) as f:
            params.update((yaml.safe_load(f) or {}).get("recommended", {}) or {})
    params.update(cfg["generation"].get("default_sampling") or {})
    params.update((pcfg["generation"].get("profile_sampling") or {}).get(profile) or {})
    params.update((req.options or {}).get("sampling") or {})
    return params


def pick_extra(profile: str, pcfg: dict):
    """``extra(cand, motion) -> (metrics, reasons)`` hook for ``motiongen.api._post`` / ``cache.bank_generate``: grasp
    metrics at contact, retarget numbers, and the top-approach gate (``grasp:not_top``) for ``kind: top``.

    Example:
        >>> from agentic_humanoids.schemas import CanonicalMotion
        >>> m = CanonicalMotion.standing(40).copy(contact_frame=20, end_effector="right_rubber_hand")
        >>> mx, rx = pick_extra("top_stand", load_pick_config())(None, m); mx["grasp"]["top"], rx
        (False, ['grasp:not_top'])
    """
    from .metrics import grasp_metrics

    pc = profile_cfg(profile, pcfg)
    gate_top = pc["kind"] == "top" and bool(pcfg["generation"].get("top_gate", True))
    carry_tol = pcfg["generation"].get("ik_carry_max_residual_m")

    def extra(cand: dict | None, m) -> tuple[dict[str, Any], list[str]]:
        g = grasp_metrics(m, pcfg, contact_end=(cand or {}).get("contact_end"))
        mx: dict[str, Any] = {"grasp": g, "profile": profile, "kind": pc["kind"]}
        if cand is not None:
            mx["pelvis_z_contact_m"] = cand.get("pelvis_z_contact_m")
            mx["retarget"] = cand.get("retarget_meta")
        ikc = (m.provenance or {}).get("ik_correction") or {}
        carry = ikc.get("carry_residual_max_m") if isinstance(ikc, dict) else None
        mx["ik_carry_residual_max_m"] = carry
        if isinstance(ikc, dict) and ikc.get("palm_down"):
            mx["grasp_pre_ik"] = {"palm_z": ikc.get("palm_z_pre"), "fingers_z": ikc.get("fingers_z_pre"),
                                  "rot_target_deg": ikc.get("rot_target_deg")}
        reasons = ["grasp:not_top"] if gate_top and not g["top"] else []
        if carry_tol is not None and carry is not None and carry > float(carry_tol):
            reasons.append("ik:carry_residual")
        return mx, reasons

    return extra


def bank_for(pcfg: dict | None = None):
    """The pick :class:`~agentic_humanoids.motiongen.cache.MotionBank` (``pick.yaml bank.dir/version``); entries are keyed
    ``<skill_id>:<profile>``.

    Example:
        >>> bank_for().root.as_posix().endswith("runs/motiongen/bank_pick/v1")
        True
    """
    from ..cache import MotionBank

    b = (pcfg or load_pick_config())["bank"]
    return MotionBank(resolve_path(b["dir"]) / str(b["version"]))
