"""Pick pipeline as a library (038/039/040): hint -> K samples -> retarget -> pick filters -> refine -> candidates.

:class:`PickEngine` shares the warm OmniControl sampler and JAX retargeter of a
:class:`~agentic_humanoids.motiongen.pipelines.button.ButtonEngine` (one model load per process serves the button and
the pick skills). Candidates have the button-candidate layout (``q27``, ``root_pos``, ``root_quat_wxyz``,
``contact_frame``, ``phases``, ``hand_error_m``, ``reject_reasons``, ``provenance`` ...) so API-1's post-processing (import,
mirror, 130 IK, 043/044 validation, 131 ranking) is shared; :func:`agentic_humanoids.motiongen.pick.convert.pick_candidate_to_motion`
imports them as task ``Pick``.

The request is validated (skill, sampling params, hint) before any model or trajgen-only module is imported, so bad
requests fail with INVALID_REQUEST in any env. Generation runs in ``.envs/trajgen`` on one GPU.

Example (CPU; the hook cancels before sampling, nothing is loaded):
    >>> eng = PickEngine(base=object())
    >>> def stop(name):
    ...     raise RuntimeError(f"stopped at {name}")
    >>> try:
    ...     eng.run((0.30, -0.15, 0.92), "pick_side_table", 0, 2, profile="side_stand", stage_hook=stop)
    ... except RuntimeError as e:
    ...     print(e)
    stopped at sample:start

Example (GPU, trajgen)::

    run = PickEngine().run((0.30, -0.15, 0.92), "pick_side_table", seed=0, num_candidates=8, profile="side_stand")
    [(c["candidate_index"], round(c["hand_error_m"], 3), c["reject_reasons"]) for c in run["candidates"]][:2]
"""

from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np

from agentic_humanoids.common.errors import AHError, invalid_request

from ..hint_frame import FrameContext, to_hint_frame
from ..hints import build_hint, denormalize_hint
from ..registry import load_registry
from ..sampling import SamplingParams, validate_params
from .config import hint_cfg, load_pick_config, pick_motiongen_cfg, profile_cfg, profile_spec

__all__ = ["PickEngine", "generate_pick_candidates"]


class PickEngine:
    """Pick generation on top of a (warm) button engine's sampler + retargeter.

    Args:
        base: the engine owning ``sampler`` / ``retargeter`` (default: the process-wide ``get_engine()``).
        cfg: motiongen config (default: ``base.cfg`` or ``configs/motiongen/motiongen.yaml``); pick hint maps are merged.
        pcfg: pick config (default ``configs/motiongen/pick.yaml``).

    Example:
        >>> PickEngine(base=object()).cfg["pick"]["profiles"]["top_stand"]["kind"]
        'top'
    """

    def __init__(self, base: Any = None, cfg: dict | None = None, pcfg: dict | None = None):
        self.pcfg = pcfg or load_pick_config()
        self._base = base
        base_cfg = cfg if cfg is not None else getattr(base, "cfg", None)
        self.cfg = pick_motiongen_cfg(base_cfg, self.pcfg)
        self.registry = load_registry()

    @property
    def base(self):
        """The engine that owns the sampler and the retargeter (lazily the process-wide button engine).

        Example:
            >>> o = object(); PickEngine(base=o).base is o
            True
        """
        if self._base is None:
            from ..pipelines.button import get_engine

            self._base = get_engine()
        return self._base

    def run(self, target_xyz, skill_id: str, seed: int = 0, num_candidates: int = 8, *, profile: str | None = None,
            frame: str = "robot_base", frame_ctx: FrameContext | None = None,
            params: SamplingParams | dict | None = None, stage_hook: Callable[[str], None] | None = None,
            progress: bool = False, text: str | None = None) -> dict[str, Any]:  # fmt: skip
        """Generate K candidates for a RIGHT-handed grasp target (mirror left-arm targets first, as API-1 does).

        Args:
            target_xyz: grasp point (palm point = right_rubber_hand origin at contact), metres in ``frame``.
            skill_id: a skill of ``pick.yaml skills`` (``pick_side_table``, ``pick_top_table``, ``pick_ground``).
            profile: generation profile of ``pick.yaml`` (default: the skill's default variant; ``auto`` is resolved
                with :func:`agentic_humanoids.motiongen.pick.reach.select_profile` on a robot_base target).
            seed / num_candidates / params: sampling (``SamplingParams`` fields).
            stage_hook: ``callable(name)`` at ``sample:start``, ``retarget:start``, ``refine:start`` (may raise to cancel).
            text: a request prompt (``MotionRequest.options.prompt``, :mod:`agentic_humanoids.motiongen.prompt`) that
                replaces the profile's own text in the sampler; the spatial hint is unchanged. ``None`` (default) = the
                profile's text, exactly as before. Candidate provenance ``text_prompt`` is the text the sampler got.

        Returns:
            ``{"candidates": [...], "timings": {sample_s, retarget_s, refine_s, total_s, ...}, "meta": {hint, ...}}``.
            Candidate ``reject_reasons``: retarget filters (``pick_distance_too_far``, ``hand_too_low``,
            ``heading_too_large``, ``moving_forward_after_grab``), ``hand_error_exceeds_max`` (soft when the IK
            post-pass runs), ``pelvis_not_crouched`` (ground), ``refine_failed:*``.

        Example (CPU, request check only):
            >>> try:
            ...     PickEngine(base=object()).run((0.3, -0.15, 0.9), "press_button", 0, 2, profile="side_stand")
            ... except AHError as e:
            ...     e.code.value
            'INVALID_REQUEST'
        """
        hook = stage_hook or (lambda _name: None)
        if skill_id not in self.pcfg["skills"]:
            raise AHError(invalid_request(f"not a pick skill: {skill_id!r} (pick skills: {sorted(self.pcfg['skills'])})",
                                          stage="request"))  # fmt: skip
        t_all = time.time()
        if profile is None:
            from .reach import select_profile

            if frame != "robot_base":
                raise AHError(invalid_request("profile=None needs a robot_base target (or pass profile=)", stage="request"))
            _, profile, _ = select_profile(skill_id, target_xyz, None, self.pcfg)
        if profile not in self.pcfg["skills"][skill_id]["variants"].values():
            raise AHError(invalid_request(f"profile {profile!r} is not a variant of {skill_id!r}", stage="request"))
        scfg = profile_cfg(profile, self.pcfg)
        spec = profile_spec(self.registry.get(skill_id), profile, self.pcfg)
        if text is not None and text != spec.text_prompt:  # the agent's text replaces the profile's in the sampler
            spec = spec.model_copy(update={"text_prompt": text})
        p = validate_params({**(params if isinstance(params, dict) else
                                (params.model_dump() if params is not None else {})),
                             "seed": seed, "num_candidates": num_candidates})
        K = p.num_candidates
        hp = to_hint_frame(target_xyz, frame, frame_ctx, skill=None, cfg=hint_cfg(self.cfg, profile))
        hr = build_hint(spec, hp.hint)
        hints = np.repeat(hr.hint[None], K, axis=0)

        t0 = time.time()
        hook("sample:start")
        base = self.base
        motion, s_tim = base.sampler.sample([hr.text] * K, hints, p, progress=progress)
        sample_s = time.time() - t0

        from ..pipelines.button import _checkpoint_sha256
        from ..upstream_adapted.button_retarget import JOINT_NAMES_27, right_hand_fk
        from .refine import refine_pick
        from .retarget import make_pick_postprocess

        rt = base.retargeter
        t0 = time.time()
        hook("retarget:start")
        post = make_pick_postprocess(rt.chain, rt.rc, motion, np.repeat(hp.hint[None], K, axis=0), scfg)
        outs = rt.retarget(motion, denormalize_hint(hints), str(scfg["retarget"]), postprocess=post)
        retarget_s = time.time() - t0

        target_rb = np.asarray(hp.robot_base, dtype=float)
        gz = float(self.cfg["retarget"]["ground_offset_m"])
        max_err = float(self.cfg["filters"]["max_hand_error_m"])
        max_pz = scfg.get("max_contact_pelvis_z_m")
        ckpt_sha = _checkpoint_sha256(base.sampler.checkpoint)
        hook("refine:start")
        t1 = time.time()
        cands: list[dict[str, Any]] = []
        for i, o in enumerate(outs):
            reasons = list((o.meta or {}).get("all_reasons") or ([o.reject_reason] if o.reject_reason else []))
            ref = None
            try:
                ref = refine_pick(rt.chain, o.global_position, o.global_orientation, o.joints, o.grab_idx, scfg,
                                  self.cfg)  # fmt: skip
            except Exception as exc:  # noqa: BLE001 - reported as a reason, never swallowed silently
                reasons.append(f"refine_failed:{type(exc).__name__}:{str(exc)[:80]}")
            if ref is not None:
                q27, root_pos, root_quat, grab = ref["joints"], ref["root_pos"], ref["root_quat"], ref["grab_idx"]
                phases, contact_end = ref["phases"], ref["contact_end"]
            else:
                q27, root_pos, root_quat, grab = o.joints, o.global_position, o.global_orientation, o.grab_idx
                phases, contact_end = [], int(o.grab_idx) + 1
            hand_dc = right_hand_fk(rt.chain, q27, root_pos, root_quat)[grab]
            hand_rb = hand_dc + np.array([0.0, 0.0, gz])
            err = float(np.linalg.norm(hand_rb - target_rb))
            if err > max_err:
                reasons.append("hand_error_exceeds_max")
            pelvis_z = float(root_pos[grab, 2]) + gz
            if max_pz is not None and pelvis_z > float(max_pz):
                reasons.append("pelvis_not_crouched")
            cands.append({
                "candidate_index": i, "seed": int(seed), "variant": spec.variant, "skill_id": skill_id,
                "profile": profile, "kind": scfg["kind"], "accepted": not reasons, "reject_reasons": reasons, "refined": ref is not None,
                "joint_names": list(JOINT_NAMES_27), "q27": np.asarray(q27, dtype=np.float32),
                "root_pos": np.asarray(root_pos, dtype=np.float32),
                "root_quat_wxyz": np.asarray(root_quat, dtype=np.float32), "fps": 20.0,
                "contact_frame": int(grab), "contact_end": int(contact_end), "phases": phases, "ground_offset_m": gz,
                "hand_pos_dc": hand_dc.astype(np.float64), "hand_pos_robot_base": hand_rb.astype(np.float64),
                "hand_error_m": err, "hit_pos_retarget": o.hit_pos.astype(np.float64),
                "target_robot_base": target_rb, "hint_hml3d": hp.hint, "pelvis_z_contact_m": pelvis_z,
                "retarget_meta": {k: v for k, v in (o.meta or {}).items() if k != "all_reasons"},
                "sole_reground": bool(scfg.get("sole_reground", False)),
                "sole_reground_smooth_frames": int(scfg.get("sole_reground_smooth_frames", 5)),
                "provenance": {"skill_id": skill_id, "profile": profile, "text_prompt": hr.text, "hint_template": hr.meta["template"],
                               "hint_hml3d": [float(v) for v in hp.hint], "seed": int(seed), "candidate_index": i,
                               "sampling": p.effective(), "model_sha256": ckpt_sha, "grasp_mode": "attach",
                               "registry_version": self.registry.version, "hint_map": hp.profile,
                               "in_box": hp.in_box, "extrapolation": hr.meta["extrapolation"], "clipped": hp.clipped},
            })
        refine_s = time.time() - t1
        timings = {"sample_s": sample_s, "retarget_s": retarget_s, "refine_s": refine_s,
                   "total_s": time.time() - t_all, "sampler_load_s": s_tim.get("load_s", 0.0),
                   "sampler": {k: v for k, v in s_tim.items() if k != "effective"}}
        meta = {"hint": {"hml3d": hp.hint.tolist(), "robot_base": target_rb.tolist(), "in_box": hp.in_box,
                         "box_distance_m": hp.box_distance_m, "t_contact": hr.meta["t_contact"],
                         "extrapolation": hr.meta["extrapolation"], "template": hr.meta["template"],
                         "clipped": hp.clipped},   # a calibration-set map's hint_clip moved the hint (HintPoint.clipped)
                "n_accepted": sum(c["accepted"] for c in cands), "num_candidates": K, "variant": spec.variant,
                "skill_id": skill_id, "profile": profile, "sampling": p.effective()}
        return {"candidates": cands, "timings": timings, "meta": meta}


def generate_pick_candidates(target_xyz, skill_id: str, seed: int = 0, num_candidates: int = 8, *,
                             engine: PickEngine | None = None, **kw) -> dict[str, Any]:  # fmt: skip
    """Functional wrapper of :meth:`PickEngine.run` (default engine shares the process-wide button models).

    Example (GPU)::

        run = generate_pick_candidates((0.8, -0.15, 0.3), "pick_ground", seed=0, num_candidates=8, profile="ground")
        run["meta"]["n_accepted"]
    """
    return (engine or PickEngine()).run(target_xyz, skill_id, seed, num_candidates, **kw)
