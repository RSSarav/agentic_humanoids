"""Button-press pipeline as a library (issue 032.3): hint -> K samples -> retarget -> filters -> refine -> candidates.

Both variants:
  * ``approach`` (skill ``press_button``): walk up to the button, press, retract (upstream ``Button_Press_sim``).
  * ``stand``    (skill ``press_button_stand``): stand in place with the pelvis held, press (upstream ``Button_Press_real``).

Public entry point :func:`generate_button_candidates`. It returns plain-numpy candidate dicts (no jax/torch objects) that
the adapter module converts to ``CanonicalMotion``. Every candidate is returned, rejected ones carry reasons.

Frames: ``target_xyz`` is given in ``frame`` (``robot_base`` by default, captured at request time). All candidate
trajectories are expressed in DreamControl's generation world (``dc_gen``), which coincides with ``robot_base`` at motion
start (ADR-06): z up, x forward, root near the origin. ``root_pos`` is raw DreamControl output (lowest link origin at
z = 0): add ``ground_offset_m`` (0.035) to z to place the foot soles at z = 0.

Runs only in ``.envs/trajgen`` on one GPU (start jobs through ``scripts/remote/clifford/run_job.sh``, which sets
``CUDA_VISIBLE_DEVICES`` and ``XLA_PYTHON_CLIENT_PREALLOCATE=false``). Request validation works in any env.

Example (GPU; ~1-2 min per call with the ddim100 default, plus ~2-4 min JAX compile on the first call of a process)::

    from agentic_humanoids.motiongen.pipelines.button import generate_button_candidates
    cands = generate_button_candidates((1.2, -0.15, 1.15), "robot_base", "approach", seed=0, num_candidates=8)
    [(c["candidate_index"], round(c["hand_error_m"], 3), c["accepted"]) for c in cands][:2]
    # [(0, 0.109, True), (1, 0.216, False)]            (illustrative shape; real numbers in the README)
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from agentic_humanoids.common.errors import AHError, invalid_request

from ..config import load_config, resolve_path
from ..hint_frame import FrameContext, to_hint_frame
from ..hints import build_hint, denormalize_hint
from ..registry import load_registry
from ..sampling import SamplingParams, validate_params

__all__ = ["generate_button_candidates", "ButtonEngine", "get_engine", "ButtonRun", "press_bundle_for", "press_skill_for",
           "press_variants"]


def press_variants() -> list[str]:
    """Adapter variants with a press bundle (contact rule ``max_forward_reach`` in ``configs/motiongen/profiles.yaml``).

    Example:
        >>> press_variants()
        ['approach', 'stand']
    """
    from ..profiles import load_profiles

    return sorted({b.variant for b in load_profiles().bundles.values() if b.contact_rule == "max_forward_reach"})


def press_bundle_for(variant: str) -> str:
    """Name of the press bundle (contact rule ``max_forward_reach``) whose adapter variant is ``variant``.

    Raises ``AHError`` INVALID_REQUEST for a variant without one.

    Example:
        >>> press_bundle_for("stand"), press_bundle_for("approach")
        ('press_stand', 'press_approach')
    """
    from ..profiles import load_profiles

    for name, b in load_profiles().bundles.items():
        if b.contact_rule == "max_forward_reach" and b.variant == variant:
            return name
    raise AHError(invalid_request(f"variant must be one of {press_variants()}, got '{variant}'", stage="request"))


def press_skill_for(variant: str) -> str:
    """The skill generated with the press bundle of ``variant`` (``profiles.yaml`` + the skill catalogue; replaces the
    pre-M2 variant -> skill table).

    Example:
        >>> press_skill_for("approach"), press_skill_for("stand")
        ('press_button', 'press_button_stand')
    """
    from ..profiles import bundle_skills

    name = press_bundle_for(variant)
    skills = bundle_skills(name)
    if not skills:
        raise AHError(invalid_request(f"no generatable skill uses bundle {name!r}", stage="request"))
    return skills[0][0]


class ButtonRun(dict):
    """Result of one pipeline call: ``candidates`` (list of dicts), ``timings`` (sample/retarget/refine seconds),
    ``meta`` (hint ``{hml3d, robot_base, in_box, box_distance_m, t_contact, extrapolation, clipped}``, effective
    sampling params, versions). Plain dict subclass (JSON-friendly apart from numpy arrays).

    Example:
        >>> r = ButtonRun(candidates=[], timings={"sample_s": 1.0}, meta={"variant": "stand"})
        >>> r["meta"]["variant"], isinstance(r, dict)
        ('stand', True)
    """


def _checkpoint_sha256(path: Path) -> str:
    """sha256 of the checkpoint, cached next to the run dir keyed on size+mtime (hashing 1 GB takes seconds)."""
    st = path.stat()
    cache = path.parent / f".{path.name}.sha256.json"
    key = f"{st.st_size}-{int(st.st_mtime)}"
    try:
        c = json.loads(cache.read_text())
        if c.get("key") == key:
            return c["sha256"]
    except Exception:
        pass
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    try:
        cache.write_text(json.dumps({"key": key, "sha256": h.hexdigest()}))
    except OSError:
        pass
    return h.hexdigest()


class ButtonEngine:
    """Warm state shared across calls: the OmniControl sampler and the JAX retargeter (built lazily, once).

    Example (GPU)::

        eng = ButtonEngine()
        run = eng.run((1.2, -0.15, 1.15), "robot_base", "approach", seed=0, num_candidates=2)
        sorted(run["timings"])        # ['refine_s', 'retarget_s', 'sample_s', 'total_s']
    """

    def __init__(self, cfg: dict | None = None, sampler=None):
        self.cfg = load_config(cfg)
        self._sampler = sampler
        self._retargeter = None
        self.registry = load_registry()

    @property
    def sampler(self):
        """The (lazily built) :class:`OmniControlSampler` (or the sampler injected in ``__init__``).

        Example:
            >>> stub = object(); ButtonEngine(sampler=stub).sampler is stub
            True
        """
        if self._sampler is None:
            from ..sampler import OmniControlSampler

            self._sampler = OmniControlSampler(cfg=self.cfg)
        return self._sampler

    @property
    def retargeter(self):
        """The (lazily built) :class:`ButtonRetargeter` (JAX solver kept warm; trajgen env only).

        Example (trajgen env)::

            eng = ButtonEngine(); eng.retargeter is eng.retargeter       # True (built once)
            eng.retargeter.chain.get_joint_parameter_names()[:1]         # ['left_hip_pitch_joint']
        """
        if self._retargeter is None:
            from ..upstream_adapted.button_retarget import ButtonRetargeter

            self._retargeter = ButtonRetargeter(self.cfg)
        return self._retargeter

    # ------------------------------------------------------------------
    def run(self, target_xyz, frame: str = "robot_base", variant: str = "approach", seed: int = 0,
            num_candidates: int = 8, *, frame_ctx: FrameContext | None = None,
            params: SamplingParams | dict | None = None, progress: bool = False,
            stage_hook: Callable[[str], None] | None = None, text: str | None = None) -> ButtonRun:
        """Run the full pipeline; see :func:`generate_button_candidates` for the arguments.

        ``stage_hook(name)`` (optional) is called at ``sample:start``, ``retarget:start``, ``refine:start`` (the batched
        stand refine) and ``refine:<i>`` before each per-candidate refine; it may raise to cancel the run (the API-1
        service uses this for job cancellation; the exception propagates unchanged).

        The request is validated before any model or trajgen-only module (jax, isaac_utils) is imported, so bad
        requests fail with INVALID_REQUEST in any env.

        Example (CPU; the hook cancels before sampling, nothing is loaded):
            >>> from agentic_humanoids.common.errors import AHError
            >>> eng = ButtonEngine()
            >>> try:
            ...     eng.run((0.3, -0.15, 1.0), "robot_base", "fly", 0, 2)
            ... except AHError as e:
            ...     print(e.code.value)
            INVALID_REQUEST
            >>> def cancel(name):
            ...     raise RuntimeError(f"cancelled at {name}")
            >>> try:
            ...     eng.run((0.3, -0.15, 1.0), "robot_base", "stand", 0, 2, stage_hook=cancel)
            ... except RuntimeError as e:
            ...     print(e, eng._sampler is None)
            cancelled at sample:start True

        Example (GPU, trajgen)::

            run = eng.run((0.3, -0.15, 1.0), "robot_base", "stand", seed=0, num_candidates=2)
            [c["q27"].shape for c in run["candidates"]], sorted(run["timings"])[:3]
            # [(205, 27), (205, 27)], ['refine_s', 'retarget_s', 'sample_s']
        """
        hook = stage_hook or (lambda _name: None)
        skill = press_skill_for(variant)          # AHError(INVALID_REQUEST) for a variant without a press bundle
        t_all = time.time()
        spec = self.registry.get(skill)
        p = validate_params({**(params if isinstance(params, dict) else
                                (params.model_dump() if params is not None else {})),
                             "seed": seed, "num_candidates": num_candidates})
        K = p.num_candidates
        hp = to_hint_frame(target_xyz, frame, frame_ctx, skill=skill, cfg=self.cfg)
        hr = build_hint(spec, hp.hint)
        hints = np.repeat(hr.hint[None], K, axis=0)
        text = text or hr.text  # a request prompt replaces the skill's text; the hint (the target) stays

        t0 = time.time()
        hook("sample:start")
        motion, s_tim = self.sampler.sample([text] * K, hints, p, progress=progress)
        sample_s = time.time() - t0

        from ..upstream_adapted.button_refine import refine_approach, refine_stand, refine_stand_batch
        from ..upstream_adapted.button_retarget import JOINT_NAMES_27, right_hand_fk

        rt = self.retargeter
        t0 = time.time()
        hook("retarget:start")
        outs = rt.retarget(motion, denormalize_hint(hints), variant)
        retarget_s = time.time() - t0

        target_rb = np.asarray(hp.robot_base, dtype=float)
        gz = float(self.cfg["retarget"]["ground_offset_m"])
        max_err = float(self.cfg["filters"]["max_hand_error_m"])
        ckpt_sha = _checkpoint_sha256(self.sampler.checkpoint)
        cands: list[dict[str, Any]] = []
        refine_total = 0.0
        batched: dict[int, dict[str, Any]] = {}
        if variant == "stand" and bool(self.cfg["refine"]["stand"].get("batched", True)):
            todo = [i for i, o in enumerate(outs) if not o.reject_reason]
            t1 = time.time()
            hook("refine:start")
            if todo:
                try:
                    rs = refine_stand_batch(rt.chain, [outs[i].joints for i in todo], [outs[i].grab_idx for i in todo],
                                            self.cfg)
                    batched = dict(zip(todo, rs))
                except Exception as exc:  # noqa: BLE001 - recorded per candidate below
                    batched = {i: {"reject": f"refine_failed:{type(exc).__name__}:{str(exc)[:80]}"} for i in todo}
            refine_total = time.time() - t1
            per = refine_total / max(len(todo), 1)
        for i, o in enumerate(outs):
            reasons: list[str] = []
            if o.reject_reason:
                reasons.append(o.reject_reason)
            ref: dict[str, Any] | None = None
            t1 = time.time()
            if not reasons and i in batched:
                ref = dict(batched[i])
                if "reject" in ref:
                    reasons.append(ref["reject"])
                    ref = None
            elif not reasons:
                hook(f"refine:{i}")
                try:
                    if variant == "approach":
                        ref = refine_approach(rt.chain, o.global_position, o.global_orientation, o.joints,
                                              o.grab_idx, self.cfg)
                    else:
                        torch_threads = int(self.cfg["refine"]["stand"].get("omp_threads", 8))
                        import torch

                        torch.set_num_threads(torch_threads)
                        ref = refine_stand(rt.chain, o.joints, o.grab_idx, self.cfg)
                    if "reject" in ref:
                        reasons.append(ref["reject"])
                        ref = None
                except Exception as exc:  # noqa: BLE001 - reported as a reason, never swallowed silently
                    reasons.append(f"refine_failed:{type(exc).__name__}:{str(exc)[:80]}")
                    ref = None
            refine_s = per if i in batched else time.time() - t1
            if i not in batched:
                refine_total += refine_s

            if ref is not None:
                q27, root_pos, root_quat, grab = ref["joints"], ref["root_pos"], ref["root_quat"], ref["grab_idx"]
                refined = True
            else:
                q27, root_pos, root_quat, grab = o.joints, o.global_position, o.global_orientation, o.grab_idx
                refined = False
            hand_dc = right_hand_fk(rt.chain, q27, root_pos, root_quat)[grab]
            hand_rb = hand_dc + np.array([0.0, 0.0, gz])
            err = float(np.linalg.norm(hand_rb - target_rb))
            if err > max_err:
                reasons.append("hand_error_exceeds_max")
            T = q27.shape[0]
            press_end = ref["press_end"] if ref else min(grab + 10, T)
            reach0 = max(20 if refined else 0, grab - 30)
            phases = ([("hold", 0, 10), ("blend", 10, 20), ("approach", 20, reach0), ("reach", reach0, grab),
                       ("contact", grab, press_end), ("retract", press_end, T)] if refined else [])
            phases = [ph for ph in phases if ph[2] > ph[1]]
            cands.append({
                "candidate_index": i, "seed": int(seed), "variant": variant, "skill_id": skill,
                "accepted": not reasons, "reject_reasons": reasons, "refined": refined,
                "joint_names": list(JOINT_NAMES_27), "q27": np.asarray(q27, dtype=np.float32),
                "root_pos": np.asarray(root_pos, dtype=np.float32),
                "root_quat_wxyz": np.asarray(root_quat, dtype=np.float32), "fps": 20.0,
                "contact_frame": int(grab), "phases": phases, "ground_offset_m": gz,
                "hand_pos_dc": hand_dc.astype(np.float64), "hand_pos_robot_base": hand_rb.astype(np.float64),
                "hand_error_m": err, "hit_pos_retarget": o.hit_pos.astype(np.float64),
                "target_robot_base": target_rb, "hint_hml3d": hp.hint, "refine_s": refine_s,
                "n_iters": (ref or {}).get("n_iters"),
                "provenance": {"skill_id": skill, "text_prompt": text, "hint_template": hr.meta["template"],
                               "hint_hml3d": [float(v) for v in hp.hint], "seed": int(seed), "candidate_index": i,
                               "sampling": p.effective(), "model_sha256": ckpt_sha,
                               "registry_version": self.registry.version, "profile": hp.profile,
                               "in_box": hp.in_box, "extrapolation": hr.meta["extrapolation"],
                               "clipped": hp.clipped},
            })
        timings = {"sample_s": sample_s, "retarget_s": retarget_s, "refine_s": refine_total,
                   "total_s": time.time() - t_all, "sampler_load_s": s_tim["load_s"],
                   "sampler": {k: v for k, v in s_tim.items() if k != "effective"}}
        # in_box / extrapolation describe the hint actually sent (after a calibration-set map's hint_clip); clipped
        # says the map moved it into its measured range (hint_frame.HintPoint.clipped)
        meta = {"hint": {"hml3d": hp.hint.tolist(), "robot_base": target_rb.tolist(), "in_box": hp.in_box,
                         "box_distance_m": hp.box_distance_m, "t_contact": hr.meta["t_contact"],
                         "extrapolation": hr.meta["extrapolation"], "clipped": hp.clipped},
                "n_accepted": sum(c["accepted"] for c in cands), "num_candidates": K, "variant": variant,
                "sampling": p.effective()}
        return ButtonRun(candidates=cands, timings=timings, meta=meta)


_ENGINE: ButtonEngine | None = None


def get_engine(cfg: dict | None = None) -> ButtonEngine:
    """Process-wide engine (models stay warm between calls).

    Example (GPU)::

        get_engine() is get_engine()      # True
    """
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = ButtonEngine(cfg)
    return _ENGINE


def generate_button_candidates(target_xyz, frame: str = "robot_base", variant: str = "approach", seed: int = 0,
                               num_candidates: int = 8, *, frame_ctx: FrameContext | None = None,
                               params: SamplingParams | dict | None = None, engine: ButtonEngine | None = None,
                               return_run: bool = False, stage_hook: Callable[[str], None] | None = None,
                               text: str | None = None):
    """Generate K button-press candidate motions for a target.

    Args:
        target_xyz: (x forward, y left, z up) metres in ``frame``.
        frame: ``robot_base`` (default) | ``world`` | ``pelvis`` (the latter two need ``frame_ctx``).
        variant: ``"approach"`` (walk-up) or ``"stand"``.
        seed: sampling seed (deterministic for fixed ``num_candidates``).
        num_candidates: K in 1..32 (default 8; one diffusion batch).
        frame_ctx: poses for ``world``/``pelvis`` inputs.
        params: extra :class:`SamplingParams` fields (``respacing``, ``guidance_scale``, ``guide_steps``, ``cfg_scale``).
        engine: reuse a :class:`ButtonEngine`; default is the process-wide warm one.
        return_run: return the full ``ButtonRun`` (adds timings and meta) instead of only the candidate list.
        stage_hook: optional ``callable(stage_name)`` (see :meth:`ButtonEngine.run`), e.g. for cancellation.
        text: prompt that replaces the skill's own text in the sampler (default: the skill's ``text_prompt``); the
            spatial hint built from ``target_xyz`` is unchanged.

    Returns:
        list of K candidate dicts with keys ``candidate_index, accepted, reject_reasons, refined, joint_names (27),
        q27 (T,27) float32 rad, root_pos (T,3), root_quat_wxyz (T,4), fps, contact_frame, phases, ground_offset_m,
        hand_pos_dc, hand_pos_robot_base, hand_error_m, hit_pos_retarget, target_robot_base, hint_hml3d, provenance``.
        ``hand_error_m`` is the kinematic distance between the right_rubber_hand at ``contact_frame`` (robot_base,
        floor at z=0) and the requested target. Raises ``AHError`` (INVALID_REQUEST) for bad inputs.

    Example (GPU)::

        c = generate_button_candidates((1.2, -0.15, 1.15), "robot_base", "stand", seed=0, num_candidates=2,
                                       params={"respacing": "ddim50"})
        c[0]["q27"].shape, c[0]["contact_frame"]      # ((205, 27), 39)
    """
    eng = engine or get_engine()
    kw = {"stage_hook": stage_hook} if stage_hook is not None else {}
    if text is not None:
        kw["text"] = text
    run = eng.run(target_xyz, frame, variant, seed, num_candidates, frame_ctx=frame_ctx, params=params, **kw)
    return run if return_run else run["candidates"]
