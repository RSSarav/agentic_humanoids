"""``DreamControlGenerator``: OmniControl diffusion + PyRoki retarget + refine, driven by a profiles.yaml bundle.

Two implementations, chosen by ``profiles.yaml generator_impl`` (a bundle may pin one with ``impl``, M14):

* ``legacy`` (default until the GPU parity test passes): the pre-M2 engines run the GPU part unchanged —
  :class:`~agentic_humanoids.motiongen.pipelines.button.ButtonEngine` for bundles without a ``pick_profile``,
  :class:`~agentic_humanoids.motiongen.pick.pipeline.PickEngine` for bundles with one. Output is byte-identical to
  pre-M2 API-1 because it is the same code.
* ``generic``: one profile-driven path for every bundle::

      hint_map profile -> to_hint_frame -> build_hint(catalogue prompt + preset of the variant)
      -> OmniControlSampler.sample -> Retargeter.retarget(weights = bundle.retarget,
                                                         postprocess = make_postprocess(bundle.contact_rule))
      -> refine profile (press_approach | press_stand | prepend_blend | none) -> candidates

  It reproduces the two engines step for step (same calls, same order); ``tests/unit/test_motiongen_generator_
  equivalence.py`` checks generic == legacy on CPU with stored solve outputs, ``tests/gpu/test_generator_parity.py``
  on the GPU with real sampling (max |dq| = 0 at K = 8, fixed seeds).

* target-free jobs (M3 ``free_motion``: ``target_gen_rb`` None, bundle ``hint_map: none``) always take the text-only
  path :meth:`DreamControlGenerator._free` (OmniControl with no hint -> retarget with the bundle's contact rule ``none``
  -> refine profile), whatever ``impl`` is. A target-free job that names a preset (M14 ``squat``) gets that preset's
  hint; every constraint of such a preset is absolute (:func:`absolute_preset_hint`).

The refine profiles live here: ``refine(ctx: RefineContext) -> list[dict | None]`` (one entry per retarget output:
``None`` = not refined, ``{"reject": reason}``, or the refined arrays + ``phases``).

Runs models only in ``.envs/trajgen`` (one GPU); building the generator and the job checks are pure python.

Example (GPU, trajgen env)::

    gen = DreamControlGenerator(models=load_models())
    run = gen.generate(GenerationJob(skill_id="press_button_stand", variant="stand", bundle="press_stand", seed=0, k=8,
                                     text="<the catalogue prompt>",
                                     preset="wrist_press_stand", target_gen_rb=(0.3, -0.15, 1.0)))
    len(run["candidates"]), run["candidates"][0]["q27"].shape[1]                       # (8, 27); q27 is (T, 27)

Example (CPU: capabilities only):
    >>> DreamControlGenerator().caps().max_frames
    196
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from agentic_humanoids.common.errors import AHError, make_error

from .base import GenerationJob, GeneratorCaps, StageHook

__all__ = ["DreamControlGenerator", "RefineContext", "refine_press_approach", "refine_press_stand",
           "refine_prepend_blend", "refine_none", "absolute_preset_hint"]


@dataclass
class RefineContext:
    """What a refine profile sees.

    Example:
        >>> RefineContext(chain=None, outs=[], cfg={}).hook("refine:start") is None
        True
    """

    chain: Any
    outs: list[Any]
    cfg: dict[str, Any]
    scfg: dict[str, Any] | None = None             # the pick.yaml profile of a pick bundle
    hook: Callable[[str], None] = field(default=lambda _n: None)


def _press_phases(ref: dict[str, Any]) -> list[tuple[str, int, int]]:
    """Phases of a refined press motion (the formula of ``ButtonEngine.run``)."""
    T, grab = int(ref["joints"].shape[0]), int(ref["grab_idx"])
    press_end = ref["press_end"]
    reach0 = max(20, grab - 30)
    phases = [("hold", 0, 10), ("blend", 10, 20), ("approach", 20, reach0), ("reach", reach0, grab),
              ("contact", grab, press_end), ("retract", press_end, T)]
    return [ph for ph in phases if ph[2] > ph[1]]


def _fail_reason(exc: BaseException) -> str:
    return f"refine_failed:{type(exc).__name__}:{str(exc)[:80]}"


def refine_press_approach(ctx: RefineContext) -> list[dict[str, Any] | None]:
    """Walk-up press refine (``button_refine.refine_approach``) of every retarget-accepted candidate.

    Example (trajgen env)::

        refine_press_approach(RefineContext(rt.chain, outs, cfg))[0]["phases"][-1][0]        # 'retract'
    """
    from ..upstream_adapted import button_refine as br

    res: list[dict[str, Any] | None] = []
    for i, o in enumerate(ctx.outs):
        if o.reject_reason:
            res.append(None)
            continue
        ctx.hook(f"refine:{i}")
        t1 = time.time()
        try:
            ref = br.refine_approach(ctx.chain, o.global_position, o.global_orientation, o.joints, o.grab_idx, ctx.cfg)
        except Exception as exc:  # noqa: BLE001 - reported as a reason, never swallowed silently
            ref = {"reject": _fail_reason(exc)}
        ref = dict(ref)
        if "reject" not in ref:
            ref["phases"] = _press_phases(ref)
        ref["refine_s"] = time.time() - t1
        res.append(ref)
    return res


def refine_press_stand(ctx: RefineContext) -> list[dict[str, Any] | None]:
    """Stand press refine: one batched Adam loop over the accepted candidates (``refine.stand.batched``), else
    ``button_refine.refine_stand`` per candidate.

    Example (trajgen env, GPU)::

        refine_press_stand(RefineContext(rt.chain, outs, cfg))[0]["n_iters"]                  # e.g. 2000
    """
    from ..upstream_adapted import button_refine as br

    res: list[dict[str, Any] | None] = [None] * len(ctx.outs)
    if bool(ctx.cfg["refine"]["stand"].get("batched", True)):
        todo = [i for i, o in enumerate(ctx.outs) if not o.reject_reason]
        t1 = time.time()
        ctx.hook("refine:start")
        batched: dict[int, dict[str, Any]] = {}
        if todo:
            try:
                rs = br.refine_stand_batch(ctx.chain, [ctx.outs[i].joints for i in todo],
                                           [ctx.outs[i].grab_idx for i in todo], ctx.cfg)
                batched = dict(zip(todo, rs))
            except Exception as exc:  # noqa: BLE001 - recorded per candidate
                batched = {i: {"reject": _fail_reason(exc)} for i in todo}
        per = (time.time() - t1) / max(len(todo), 1)
        for i, r in batched.items():
            r = dict(r)
            if "reject" not in r:
                r["phases"] = _press_phases(r)
            r["refine_s"] = per
            res[i] = r
        return res
    import torch

    for i, o in enumerate(ctx.outs):
        if o.reject_reason:
            continue
        ctx.hook(f"refine:{i}")
        t1 = time.time()
        try:
            torch.set_num_threads(int(ctx.cfg["refine"]["stand"].get("omp_threads", 8)))
            r = dict(br.refine_stand(ctx.chain, o.joints, o.grab_idx, ctx.cfg))
        except Exception as exc:  # noqa: BLE001
            r = {"reject": _fail_reason(exc)}
        if "reject" not in r:
            r["phases"] = _press_phases(r)
        r["refine_s"] = time.time() - t1
        res[i] = r
    return res


def refine_prepend_blend(ctx: RefineContext) -> list[dict[str, Any] | None]:
    """Pick refine (``pick.refine.refine_pick``: hold/blend prepend, held pelvis / left arm per the pick profile) of
    EVERY candidate (retarget-rejected ones too, as ``PickEngine`` did).

    Example (trajgen env)::

        refine_prepend_blend(RefineContext(rt.chain, outs, cfg, scfg=profile_cfg("side_stand")))[0]["contact_end"]
    """
    from ..pick import refine as pr

    ctx.hook("refine:start")
    res: list[dict[str, Any] | None] = []
    for o in ctx.outs:
        try:
            res.append(pr.refine_pick(ctx.chain, o.global_position, o.global_orientation, o.joints, o.grab_idx,
                                      ctx.scfg, ctx.cfg))  # fmt: skip
        except Exception as exc:  # noqa: BLE001 - reported as a reason, never swallowed silently
            res.append({"reject": _fail_reason(exc)})
    return res


def refine_none(ctx: RefineContext) -> list[dict[str, Any] | None]:
    """No refinement (the retarget output is the candidate).

    Example:
        >>> refine_none(RefineContext(chain=None, outs=[1, 2], cfg={}))
        [None, None]
    """
    return [None] * len(ctx.outs)


def absolute_preset_hint(spec: Any) -> Any:
    """Hint of a target-free skill whose preset fixes every constrained point in absolute generator coordinates
    (M14 ``squat``: pelvis at a fixed HumanML3D point on a fixed window). ``hints.build_hint`` needs a target; it is
    not read by such a preset, so a placeholder is passed. Raises ``AHError`` INVALID_REQUEST
    (``preset_needs_target``) when the preset reads the target (``pos: target``, a ``target`` axis, an affine contact
    frame), because a target-free request has none.

    Example:
        >>> from agentic_humanoids.motiongen.registry import load_registry
        >>> r = absolute_preset_hint(load_registry().get("squat"))
        >>> r.meta["joint_ids"], r.meta["t_contact"], int(r.mask[:, 0].sum())
        ([0], 40, 8)
        >>> try:
        ...     absolute_preset_hint(load_registry().get("punch"))
        ... except AHError as e:
        ...     e.info.detail["reason"]
        'preset_needs_target'
    """
    from ..constraints import load_presets
    from ..hints import build_hint

    preset = load_presets().get(spec.hint_template or "")
    reads = preset is None or preset.t_contact.affine is not None or any(
        c.pos == "target" or "target" in c.pos.values() for c in preset.constraints)  # fmt: skip
    if reads:
        raise AHError(make_error("INVALID_REQUEST", f"preset {spec.hint_template!r} of target-free skill "
                                 f"{spec.skill_id!r} reads a target", stage="request",
                                 detail={"reason": "preset_needs_target", "preset": spec.hint_template}))  # fmt: skip
    return build_hint(spec, (0.0, 1.0, 0.0))   # placeholder target: no constraint of this preset reads it


class DreamControlGenerator:
    """OmniControl + PyRoki generator (see module docs).

    Args:
        models: warm models (:func:`agentic_humanoids.motiongen.api.load_models`; ``engine`` holds the sampler and the
            retargeter, ``pick_engine`` an optional pick engine). ``None``: the process-wide engine, built lazily.
        cfg: the request's motiongen config (default ``configs/motiongen/motiongen.yaml``).
        impl: ``legacy`` | ``generic`` (default: ``profiles.yaml generator_impl``).

    Example:
        >>> DreamControlGenerator(impl="generic").impl
        'generic'
    """

    name = "dreamcontrol"

    def __init__(self, models: Any = None, cfg: dict[str, Any] | None = None, impl: str | None = None):
        from ..config import load_config
        from ..profiles import load_profiles

        self.models = models
        self.cfg = cfg if cfg is not None else load_config()
        self.profiles = load_profiles()
        self.impl = impl or self.profiles.generator_impl
        if self.impl not in ("legacy", "generic"):
            raise ValueError(f"impl must be legacy | generic, got {self.impl!r}")

    def caps(self) -> GeneratorCaps:
        """196 frames at 20 Hz (OmniControl), text-only or with spatial constraints.

        Example:
            >>> DreamControlGenerator().caps().fps
            20.0
        """
        return GeneratorCaps(name=self.name, max_frames=int(self.cfg["sampler"]["n_frames"]),
                             fps=float(self.cfg["sampler"]["fps"]), text_only=True, spatial_constraints=True)

    def load(self, cfg: dict[str, Any] | None = None) -> None:
        """Build the warm models now (~25 s on a GPU; otherwise lazily on the first job).

        Example (GPU)::

            gen = DreamControlGenerator(); gen.load(); gen.models.engine.sampler is not None     # True
        """
        if self.models is None:
            from ..api import load_models

            self.models = load_models(cfg)

    # ------------------------------------------------------------------------------------------------------------
    def _engine(self) -> Any:
        eng = self.models.engine if self.models is not None else None
        if eng is None:  # lazily built process engine: apply the configured determinism switch before the GPU
            from ..determinism import determinism_plan, enable_determinism
            from ..pipelines.button import get_engine

            enable_determinism(**determinism_plan(self.cfg))
            eng = get_engine()
        return eng

    def generate(self, job: GenerationJob, *, stage_hook: StageHook | None = None) -> dict[str, Any]:
        """K candidates for ``job`` (``{"candidates", "timings", "meta"}``); raises ``AHError`` for request problems.

        Example (CPU: an unknown bundle is refused before any model is touched):
            >>> try:
            ...     DreamControlGenerator().generate(GenerationJob(skill_id="x", variant="v", bundle="nope", seed=0, k=1))
            ... except AHError as e:
            ...     e.code.value
            'INVALID_REQUEST'
        """
        bundle = self.profiles.bundles.get(job.bundle)
        if bundle is None:
            raise AHError(make_error("INVALID_REQUEST", f"unknown profile bundle {job.bundle!r}", stage="request"))
        if job.target_gen_rb is None:
            if bundle.hint_map != "none":
                raise AHError(make_error("INVALID_REQUEST", f"bundle {job.bundle!r} needs a target (only a bundle with "
                                         "hint_map 'none' generates from text alone)", stage="request",
                                         detail={"reason": "target_required", "bundle": job.bundle}))  # fmt: skip
            return self._free(job, bundle, stage_hook)
        if (bundle.impl or self.impl) == "legacy":   # a bundle may pin its implementation (profiles.Bundle.impl)
            return self._legacy(job, bundle, stage_hook)
        return self._generic(job, bundle, stage_hook)

    def _legacy(self, job: GenerationJob, bundle: Any, hook: StageHook | None) -> dict[str, Any]:
        kw = {"stage_hook": hook} if hook is not None else {}
        if bundle.pick_profile is None:
            eng = self.models.engine if self.models is not None else None
            if eng is None:
                eng = self._engine()
            from ..registry import load_registry

            # a request prompt (motiongen/prompt.py) replaces the skill's text; the skill's own text is not forwarded,
            # so a request without one samples exactly as before (the M2 parity gate)
            if job.text is not None and job.text != load_registry().get(job.skill_id).text_prompt:
                kw["text"] = job.text
            return eng.run(job.target_gen_rb, "robot_base", bundle.variant, job.seed, job.k, params=job.sampling, **kw)
        from ..pick.config import load_pick_config
        from ..pick.pipeline import PickEngine

        if job.text is not None and job.text not in _own_pick_texts(job, bundle.pick_profile):
            kw["text"] = job.text  # a request prompt: replaces the pick profile's text (a request without one: as before)
        peng = getattr(self.models, "pick_engine", None) if self.models is not None else None
        if peng is None:
            base = self.models.engine if self.models is not None else None
            if base is None:
                from ..determinism import determinism_plan, enable_determinism

                enable_determinism(**determinism_plan(self.cfg))
            peng = PickEngine(base=base, cfg=self.cfg, pcfg=load_pick_config())
        return peng.run(job.target_gen_rb, job.skill_id, job.seed, job.k, profile=bundle.pick_profile,
                        params=job.sampling, **kw)  # fmt: skip

    # ------------------------------------------------------------------------------------------------------------
    def _free(self, job: GenerationJob, bundle: Any, hook_: StageHook | None) -> dict[str, Any]:
        """Text-only path (M3 ``free_motion``; the M0e probe recipe): OmniControl with ``hints=None`` (or the absolute
        preset hint of :func:`absolute_preset_hint` when ``job.preset`` is set, M14 ``squat``) on ``job.text``
        -> ``Retargeter.retarget(hint_abs=None, weights=bundle.retarget, postprocess=<bundle contact rule>)`` -> refine
        profile -> candidates. Used for target-free jobs whatever ``impl`` is (the legacy engines have no text-only
        path). ``hand_error_m`` is NaN (there is no target) and the contact frame is the rule's nominal frame.

        Example (CPU: a target-free job without text is refused before any model is touched):
            >>> try:
            ...     DreamControlGenerator().generate(GenerationJob(skill_id="free_motion", variant="free",
            ...                                                    bundle="free", seed=0, k=1))
            ... except AHError as e:
            ...     e.code.value, e.info.detail["reason"]
            ('INVALID_REQUEST', 'missing_text')
        """
        from ..pipelines.button import _checkpoint_sha256
        from ..profiles import resolve, rule_params
        from ..registry import load_registry
        from ..sampling import validate_params

        if not job.text:
            raise AHError(make_error("INVALID_REQUEST", "a target-free job needs a text prompt", stage="request",
                                     detail={"reason": "missing_text"}))  # fmt: skip
        hook = hook_ or (lambda _name: None)
        t_all = time.time()
        cfg = resolve("config", bundle.config)(self.cfg)
        p = validate_params({**job.sampling, "seed": job.seed, "num_candidates": job.k})
        K = p.num_candidates
        eng = self._engine()
        if getattr(eng, "sampler", None) is None or getattr(eng, "retargeter", None) is None:
            # e.g. the HTTP service's ``fake`` backend (FakeEngine replaces the reach engine only): a clear refusal
            raise AHError(make_error("GENERATION_FAILED", f"engine {type(eng).__name__} has no text-only path",
                                     stage="generate", retryable=False,
                                     detail={"reason": "text_only_unsupported", "engine": type(eng).__name__}))
        hints = hint_abs = hint_meta = None
        if job.preset:   # M14: a target-free preset with absolute constraints (e.g. squat: the pelvis low point)
            from ..hints import denormalize_hint

            hr = absolute_preset_hint(self._spec(job, bundle))
            hints = np.repeat(hr.hint[None], K, axis=0)
            hint_abs = denormalize_hint(hints)
            hint_meta = {"preset": job.preset, "joint_ids": hr.meta["joint_ids"], "t_contact": hr.meta["t_contact"]}
        t0 = time.time()
        hook("sample:start")
        motion, s_tim = eng.sampler.sample([job.text] * K, hints, p, progress=False)
        sample_s = time.time() - t0

        from ..retarget import make_postprocess, right_hand_fk

        rt = eng.retargeter
        t0 = time.time()
        hook("retarget:start")
        post = make_postprocess(bundle.contact_rule, chain=rt.chain, effector_joint=int(rt.rc["right_hand_joint_index"]),
                                wrist_index=int(rt.rc["right_hand_index"]), motion_xyz=motion,
                                **rule_params(bundle, cfg))  # fmt: skip
        outs = rt.retarget(motion, hint_abs, bundle.retarget, post)
        retarget_s = time.time() - t0
        gz = float(cfg["retarget"]["ground_offset_m"])
        ckpt_sha = _checkpoint_sha256(eng.sampler.checkpoint)
        reg_version = load_registry().version
        t1 = time.time()
        refs = resolve("refine", bundle.refine)(RefineContext(rt.chain, outs, cfg, None, hook))
        cands: list[dict[str, Any]] = []
        for i, o in enumerate(outs):
            reasons = list((o.meta or {}).get("all_reasons") or ([o.reject_reason] if o.reject_reason else []))
            ref = refs[i]
            if ref is not None and "reject" in ref:
                reasons.append(ref["reject"])
                ref = None
            if ref is not None:
                q27, root_pos, root_quat, grab, phases = (ref["joints"], ref["root_pos"], ref["root_quat"],
                                                          ref["grab_idx"], ref.get("phases", []))  # fmt: skip
            else:
                q27, root_pos, root_quat, grab, phases = o.joints, o.global_position, o.global_orientation, o.grab_idx, []
            hand_dc = right_hand_fk(rt.chain, q27, root_pos, root_quat)[grab]
            cands.append({
                "candidate_index": i, "seed": int(job.seed), "variant": bundle.variant, "skill_id": job.skill_id,
                "accepted": not reasons, "reject_reasons": reasons, "refined": ref is not None,
                "joint_names": list(_joint_names()), "q27": np.asarray(q27, dtype=np.float32),
                "root_pos": np.asarray(root_pos, dtype=np.float32), "root_quat_wxyz": np.asarray(root_quat, dtype=np.float32),
                "fps": 20.0, "contact_frame": int(grab), "phases": phases, "ground_offset_m": gz,
                "hand_pos_dc": hand_dc.astype(np.float64), "hand_pos_robot_base": hand_dc + np.array([0.0, 0.0, gz]),
                "hand_error_m": float("nan"), "hit_pos_retarget": o.hit_pos.astype(np.float64), "target_robot_base": None,
                "hint_hml3d": None, "retarget_meta": {k: v for k, v in (o.meta or {}).items() if k != "all_reasons"},
                "provenance": {"skill_id": job.skill_id, "text_prompt": job.text, "hint": hint_meta, "seed": int(job.seed),
                               "candidate_index": i, "sampling": p.effective(), "model_sha256": ckpt_sha,
                               "registry_version": reg_version, "bundle": job.bundle, "text_only": True},
            })  # fmt: skip
        refine_s = time.time() - t1
        timings = {"sample_s": sample_s, "retarget_s": retarget_s, "refine_s": refine_s,
                   "total_s": time.time() - t_all, "sampler_load_s": s_tim.get("load_s", 0.0),
                   "sampler": {k: v for k, v in s_tim.items() if k != "effective"}}
        meta = {"hint": {"text_only": hints is None, "text": job.text, **(hint_meta or {})},
                "n_accepted": sum(c["accepted"] for c in cands),
                "num_candidates": K, "variant": bundle.variant, "sampling": p.effective(),
                "generator": {"name": self.name, "impl": "text_only", "bundle": job.bundle}}  # fmt: skip
        return {"candidates": cands, "timings": timings, "meta": meta}

    def _spec(self, job: GenerationJob, bundle: Any) -> Any:
        """Registry spec carrying the catalogue prompt / preset / hint box of the job's variant (for ``build_hint``)."""
        from agentic_humanoids.skills import load_catalogue

        from ..registry import HintBox, load_registry

        eff = load_catalogue().get(job.skill_id).motion.resolve(job.variant)
        box = eff.hint_box_hml
        return load_registry().get(job.skill_id).model_copy(update={
            "text_prompt": job.text if job.text is not None else eff.text,
            "hint_template": job.preset if job.preset is not None else eff.preset,
            "hint_box_hml": HintBox(lo=box.lo, hi=box.hi) if box else None, "variant": bundle.variant})

    def _generic(self, job: GenerationJob, bundle: Any, hook_: StageHook | None) -> dict[str, Any]:
        from ..hint_frame import to_hint_frame
        from ..hints import build_hint, denormalize_hint
        from ..pipelines.button import _checkpoint_sha256
        from ..profiles import resolve, rule_params
        from ..registry import load_registry
        from ..sampling import validate_params

        hook = hook_ or (lambda _name: None)
        t_all = time.time()
        cfg = resolve("config", bundle.config)(self.cfg)
        pick = bundle.pick_profile is not None
        scfg = None
        if pick:
            from ..pick.config import profile_cfg

            scfg = profile_cfg(bundle.pick_profile, cfg["pick"])
        spec = self._spec(job, bundle)
        p = validate_params({**job.sampling, "seed": job.seed, "num_candidates": job.k})
        K = p.num_candidates
        skill_arg, hcfg = resolve("hint_map", bundle.hint_map)(job.skill_id, bundle, cfg)
        hp = to_hint_frame(job.target_gen_rb, "robot_base", None, skill=skill_arg, cfg=hcfg)
        hr = build_hint(spec, hp.hint)
        hints = np.repeat(hr.hint[None], K, axis=0)

        eng = self._engine()
        t0 = time.time()
        hook("sample:start")
        motion, s_tim = eng.sampler.sample([hr.text] * K, hints, p, progress=False)
        sample_s = time.time() - t0

        from ..retarget import make_postprocess, right_hand_fk

        rt = eng.retargeter
        t0 = time.time()
        hook("retarget:start")
        post = make_postprocess(bundle.contact_rule, chain=rt.chain, effector_joint=int(rt.rc["right_hand_joint_index"]),
                                wrist_index=int(rt.rc["right_hand_index"]), motion_xyz=motion,
                                targets_gen=np.repeat(hp.hint[None], K, axis=0), **rule_params(bundle, cfg))  # fmt: skip
        outs = rt.retarget(motion, denormalize_hint(hints), bundle.retarget, post)
        retarget_s = time.time() - t0

        target_rb = np.asarray(hp.robot_base, dtype=float)
        gz = float(cfg["retarget"]["ground_offset_m"])
        max_err = float(cfg["filters"]["max_hand_error_m"])
        max_pz = scfg.get("max_contact_pelvis_z_m") if scfg else None
        ckpt_sha = _checkpoint_sha256(eng.sampler.checkpoint)
        reg_version = load_registry().version
        t1 = time.time()
        refs = resolve("refine", bundle.refine)(RefineContext(rt.chain, outs, cfg, scfg, hook))
        cands: list[dict[str, Any]] = []
        for i, o in enumerate(outs):
            reasons = list((o.meta or {}).get("all_reasons") or ([o.reject_reason] if o.reject_reason else []))
            ref = refs[i]
            if ref is not None and "reject" in ref:
                reasons.append(ref["reject"])
                ref = None
            if ref is not None:
                q27, root_pos, root_quat, grab = ref["joints"], ref["root_pos"], ref["root_quat"], ref["grab_idx"]
                phases = ref["phases"]
                contact_end = ref.get("contact_end", int(grab) + 1)
            else:
                q27, root_pos, root_quat, grab = o.joints, o.global_position, o.global_orientation, o.grab_idx
                phases, contact_end = [], int(o.grab_idx) + 1
            hand_dc = right_hand_fk(rt.chain, q27, root_pos, root_quat)[grab]
            hand_rb = hand_dc + np.array([0.0, 0.0, gz])
            err = float(np.linalg.norm(hand_rb - target_rb))
            if err > max_err:
                reasons.append("hand_error_exceeds_max")
            cand: dict[str, Any] = {
                "candidate_index": i, "seed": int(job.seed), "variant": bundle.variant, "skill_id": job.skill_id}
            prov: dict[str, Any] = {"skill_id": job.skill_id}
            if pick:
                pelvis_z = float(root_pos[grab, 2]) + gz
                if max_pz is not None and pelvis_z > float(max_pz):
                    reasons.append("pelvis_not_crouched")
                cand.update(profile=bundle.pick_profile, kind=scfg["kind"])
                prov["profile"] = bundle.pick_profile
            cand.update({
                "accepted": not reasons, "reject_reasons": reasons, "refined": ref is not None,
                "joint_names": list(_joint_names()), "q27": np.asarray(q27, dtype=np.float32),
                "root_pos": np.asarray(root_pos, dtype=np.float32),
                "root_quat_wxyz": np.asarray(root_quat, dtype=np.float32), "fps": 20.0, "contact_frame": int(grab)})
            if pick:
                cand["contact_end"] = int(contact_end)
            cand.update({"phases": phases, "ground_offset_m": gz, "hand_pos_dc": hand_dc.astype(np.float64),
                         "hand_pos_robot_base": hand_rb.astype(np.float64), "hand_error_m": err,
                         "hit_pos_retarget": o.hit_pos.astype(np.float64), "target_robot_base": target_rb,
                         "hint_hml3d": hp.hint})
            prov.update({"text_prompt": hr.text, "hint_template": hr.meta["template"],
                         "hint_hml3d": [float(v) for v in hp.hint], "seed": int(job.seed), "candidate_index": i,
                         "sampling": p.effective(), "model_sha256": ckpt_sha})
            if pick:
                cand.update(pelvis_z_contact_m=pelvis_z,
                            retarget_meta={k: v for k, v in (o.meta or {}).items() if k != "all_reasons"},
                            sole_reground=bool(scfg.get("sole_reground", False)),
                            sole_reground_smooth_frames=int(scfg.get("sole_reground_smooth_frames", 5)))
                prov.update(grasp_mode="attach", registry_version=reg_version, hint_map=hp.profile)
            else:
                cand.update(refine_s=(ref or {}).get("refine_s", 0.0), n_iters=(ref or {}).get("n_iters"))
                prov.update(registry_version=reg_version, profile=hp.profile)
            prov.update(in_box=hp.in_box, extrapolation=hr.meta["extrapolation"], clipped=hp.clipped)
            cand["provenance"] = prov
            cands.append(cand)
        refine_s = time.time() - t1
        timings = {"sample_s": sample_s, "retarget_s": retarget_s, "refine_s": refine_s,
                   "total_s": time.time() - t_all, "sampler_load_s": s_tim.get("load_s", 0.0),
                   "sampler": {k: v for k, v in s_tim.items() if k != "effective"}}
        hint = {"hml3d": hp.hint.tolist(), "robot_base": target_rb.tolist(), "in_box": hp.in_box,
                "box_distance_m": hp.box_distance_m, "t_contact": hr.meta["t_contact"],
                "extrapolation": hr.meta["extrapolation"]}
        if pick:
            hint["template"] = hr.meta["template"]
        hint["clipped"] = hp.clipped
        meta: dict[str, Any] = {"hint": hint, "n_accepted": sum(c["accepted"] for c in cands), "num_candidates": K,
                                "variant": bundle.variant}
        if pick:
            meta.update(skill_id=job.skill_id, profile=bundle.pick_profile)
        meta["sampling"] = p.effective()
        meta["generator"] = {"name": self.name, "impl": "generic", "bundle": job.bundle}
        return {"candidates": cands, "timings": timings, "meta": meta}


def _joint_names() -> list[str]:
    """The 27-DoF joint order (``motiongen.retarget.JOINT_NAMES_27``), imported lazily (trajgen env)."""
    from ..retarget import JOINT_NAMES_27

    return JOINT_NAMES_27


def _own_pick_texts(job: GenerationJob, pick_profile: str) -> set[str]:
    """Texts that are NOT a request prompt for a pick job: the catalogue variant's text (what API-1 puts in
    ``job.text`` without ``options.prompt``), the pick profile's ``text_prompt`` and the registry text. The legacy pick
    path forwards ``job.text`` to :class:`~agentic_humanoids.motiongen.pick.pipeline.PickEngine` only when it is none
    of them, so a request without a prompt samples exactly as before.

    Example:
        >>> j = GenerationJob(skill_id="pick_side_table", variant="stand", bundle="pick_side_stand", seed=0, k=1)
        >>> from agentic_humanoids.motiongen.registry import load_registry
        >>> load_registry().get("pick_side_table").text_prompt in _own_pick_texts(j, "side_stand")   # prompts live in YAML only
        True
        >>> "a person reaches out and grabs the cup" in _own_pick_texts(j, "side_stand")
        False
    """
    from ...skills import load_catalogue
    from ..pick.config import profile_spec
    from ..registry import load_registry

    reg = load_registry().get(job.skill_id)
    out = {reg.text_prompt, profile_spec(reg, pick_profile).text_prompt}
    motion = load_catalogue().get(job.skill_id).motion
    if motion is not None:
        out.add(motion.resolve(job.variant).text)
    return {t for t in out if t}
