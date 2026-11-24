"""Pick branch of API-1 (``motiongen.api.generate_motion`` routes the pick skills here).

Stages (same as the button skills, timed in ``provenance.extra.stage_timings``):

1. frames + arm (``motiongen.api.resolve_target``: right hand for robot_base y <= 0, mirrored left hand for y > 0);
2. variant -> generation profile (``options.variant``: ``stand`` | ``approach`` | ``auto`` | omitted = the skill default
   in ``configs/motiongen/pick.yaml``; ``pick_side_table`` defaults to ``auto`` = stand-in-place when reachable standing)
   and the 037 reachability gate (:mod:`.reach`): out-of-workspace targets answer TARGET_UNREACHABLE in milliseconds,
   ``detail = {reason, margin_m, arm, variant, profile}``;
3. mode (135): ``live`` | ``cache_first`` | ``bank_only`` (pick bank ``runs/motiongen/bank_pick/<version>``, :mod:`.bank`);
4. live: :class:`~.pipeline.PickEngine` (shares the warm button models) -> ``motiongen.api._post`` with the pick hooks:
   import as task ``Pick`` (:mod:`.convert`), mirror, 130 arm IK to the end of the contact window + correction carried
   through the lift (:mod:`.ik_carry`), 043/044 validation, grasp metrics + gates (:mod:`.metrics`: ``grasp:not_top``
   for ``pick_top_table``; ``ik:carry_residual``), 131 ranking, save.

Per-candidate ``metrics`` add ``grasp`` (classification at contact), ``pelvis_z_contact_m``, ``retarget`` (pick distance,
wrist height, heading); ``provenance.extra`` adds ``variant``, ``profile``, ``kind``, ``grasp_mode = "attach"``.

Example (CPU, no model: the gate answers in milliseconds):
    >>> from agentic_humanoids.motiongen.api import generate_motion
    >>> r = generate_motion({"skill_id": "pick_ground", "target": {"position": [0.7, -0.15, 0.05], "frame": "robot_base",
    ...                      "frame_pose_world": {"pos": [0, 0, 0]}}})
    >>> r.state.value, r.error.code.value, r.error.detail["reason"], r.error.detail["profile"]
    ('FAILED', 'TARGET_UNREACHABLE', 'out_of_reach', 'ground')
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from agentic_humanoids.common.errors import AHError, make_error
from agentic_humanoids.schemas.api import MotionRequest, MotionResult, Provenance

from ..config import resolve_path
from .config import load_pick_config, pick_motiongen_cfg, profile_cfg, profile_spec

__all__ = ["generate_pick", "resolve_variant", "pick_ik_config", "pick_ik_fn", "pick_extra", "pick_sampling_params",
           "bank_for"]

_MODES = ("live", "cache_first", "bank_only")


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


def generate_pick(req: MotionRequest, models: Any, cfg: dict, t0: float, spec: Any, reg: Any) -> MotionResult:
    """API-1 for a pick skill (called by ``motiongen.api._generate`` after the registry lookup; may raise ``AHError``,
    which the API boundary turns into a FAILED result).

    Example: see the module docs (CPU gate) and ``internal/results/phase1_M2A_pick_completed.md`` (GPU).
    """
    from ..api import _fail, _git_sha, _post, config_hash, resolve_target

    pcfg = load_pick_config()
    cfgp = pick_motiongen_cfg(cfg, pcfg)
    g = cfg["generation"]
    rt = resolve_target(req)
    opts = req.options or {}
    seed = int(req.seed if req.seed is not None else g["default_seed"])
    mode = str(opts.get("mode", g["mode"]))
    if mode not in _MODES:
        raise AHError(make_error("INVALID_REQUEST", f"options.mode must be live|cache_first|bank_only, got {mode!r}",
                                 stage="request"))  # fmt: skip
    var, prof, reach = resolve_variant(req, rt, pcfg)
    pc = profile_cfg(prof, pcfg)
    pspec = profile_spec(spec, prof, pcfg)
    prov = Provenance(skill_id=spec.skill_id, prompt=pspec.text_prompt, seed=seed, git_sha=_git_sha(),
                      config_hash=config_hash(cfgp),
                      extra={"variant": var, "profile": prof, "kind": pc["kind"], "grasp_mode": "attach",
                             "arm": rt.side, "mirrored": rt.side == "left", "target_robot_base": rt.target_rb.tolist(),
                             "target_world": rt.target_world.tolist(), "robot_base_pose_world": rt.base_pose_world.to_dict(),
                             "notes": rt.notes, "registry_version": reg.version, "source": "none", "mode": mode})  # fmt: skip
    if not g["check_reachability"]:
        reach = {"reason": "off", "reachable": True}
    prov.extra["reachability"] = reach
    if not reach.get("reachable", True):
        err = make_error("TARGET_UNREACHABLE", f"grasp point {np.round(rt.target_rb, 3).tolist()} (robot_base) is outside "
                         f"the {rt.side} arm workspace of {spec.skill_id}/{prof} ({reach['reason']})", stage="reachability",
                         detail={"reason": reach["reason"], "margin_m": reach.get("margin_m"), "arm": rt.side,
                                 "variant": var, "profile": prof})  # fmt: skip
        return _fail(req.request_id, err, t0, prov)

    from ..blas import limit_blas_threads
    from ..cache import bank_generate, cache_get, cache_key, cache_put

    params = pick_sampling_params(req, cfg, prof, pcfg)
    ik_on = bool(opts.get("ik_postpass", pcfg["generation"]["ik_postpass"]))
    ik_cfg = pick_ik_config(pcfg)
    ik_fn = pick_ik_fn(pcfg, prof)
    out_dir = resolve_path(opts.get("out_dir") or g["out_dir"]) / req.request_id
    extra = pick_extra(prof, pcfg)
    if mode == "bank_only":
        b = pcfg["bank"]
        with limit_blas_threads(int(g.get("blas_threads", 1))):
            return bank_generate(req, rt, pc["variant"], cfgp, prov, out_dir, t0, bank=bank_for(pcfg),
                                 bank_skill=f"{spec.skill_id}:{prof}", ik_cfg=ik_cfg, ik_fn=ik_fn,
                                 max_distance_m=float(b["max_distance_m"]),
                                 max_contact_error_m=float(b["max_contact_error_m"]), extra=extra)  # fmt: skip
    key = cache_key(f"{spec.skill_id}:{prof}", rt, pc["variant"], seed, req.num_candidates, params, ik_on, cfgp)
    if mode == "cache_first":
        hit = cache_get(key, req, rt, cfgp, prov, out_dir, t0)
        if hit is not None:
            return hit
    res, m_rb = _live_pick(req, models, cfg, cfgp, pcfg, spec, prof, pc, rt, seed, params, ik_on, ik_cfg, ik_fn, extra,
                           prov, out_dir, t0)  # fmt: skip
    if mode == "cache_first" and m_rb is not None:
        from ..mirror import mirror_motion

        cache_put(key, res, mirror_motion(m_rb) if rt.side == "left" else m_rb, cfgp)
    return res


def _live_pick(req, models, cfg, cfgp, pcfg, spec, prof, pc, rt, seed, params, ik_on, ik_cfg, ik_fn, extra, prov,
               out_dir: Path, t0: float):  # fmt: skip
    from ..api import _post
    from ..blas import limit_blas_threads
    from .convert import pick_candidate_to_motion
    from .pipeline import PickEngine

    peng = getattr(models, "pick_engine", None) if models is not None else None
    if peng is None:
        base = models.engine if models is not None else None
        if base is None:  # lazily built process engine: apply the configured determinism switch before the GPU
            from ..determinism import determinism_plan, enable_determinism

            enable_determinism(**determinism_plan(cfg))
        peng = PickEngine(base=base, cfg=cfg, pcfg=pcfg)
    run = peng.run(rt.gen_target_rb, spec.skill_id, seed, req.num_candidates, profile=prof, params=params)
    if not run["candidates"]:
        raise AHError(make_error("GENERATION_FAILED", "the generator returned no candidates", stage="generate",
                                 detail={"reason": "no_candidates"}))  # fmt: skip
    st: dict[str, float] = {k: float(v) for k, v in run["timings"].items() if isinstance(v, (int, float))}
    c0 = run["candidates"][0]
    prov.model_shas = {"omnicontrol": c0["provenance"]["model_sha256"]} if c0.get("provenance") else {}
    from ..determinism import determinism_state

    prov.extra.update(hint=run["meta"]["hint"], sampling=run["meta"]["sampling"], source="live",
                      determinism=determinism_state())
    with limit_blas_threads(int(cfg["generation"].get("blas_threads", 1))):
        return _post(req, cfgp, pc["variant"], rt, seed, ik_on, prov, out_dir, t0, run, st,
                     to_motion=pick_candidate_to_motion, ik_cfg=ik_cfg, ik_fn=ik_fn, extra=extra)  # fmt: skip
