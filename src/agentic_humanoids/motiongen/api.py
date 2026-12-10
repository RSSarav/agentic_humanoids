"""In-process ``generate_motion()`` library API (issue 047.1): the function the API-1 HTTP service wraps.

``generate_motion(MotionRequest) -> MotionResult`` turns a button target into one validated, G1-29, sole-grounded,
SONIC-ready :class:`CanonicalMotion` ``.npz`` plus a JSON-serialisable result. Stages (each timed):

1. request check + catalogue lookup + routing (M2, :mod:`.profiles`): the skill's ``pipeline`` entry in
   ``configs/motiongen/profiles.yaml`` -> its reach profile picks the variant -> the variant's profile *bundle*
   (generator, contact rule, refine, IK, importer, hint map, sampling, extra gates, config, bank). No code branches on
   a skill id: ``press_button`` = bundle ``press_approach`` (walk-up), ``press_button_stand`` = ``press_stand``, the
   pick skills = ``pick_*`` bundles;
2. frames: the target is expressed in ``robot_base`` at request time (``frame_pose_world`` of the request, ADR-06);
3. arm rule: right hand for ``y <= 0``, left hand for ``y > 0`` by mirroring (:mod:`.mirror`);
4. reachability (037, the bundle's reach profile): out-of-workspace targets return TARGET_UNREACHABLE in milliseconds
   without sampling (walk-up: reachable from at least one stance along the walk direction);
5. mode (135): ``live`` | ``cache_first`` (exact-match cache keyed by the skill's spec hash) | ``bank_only`` (nearest
   precomputed motion + arm IK);
6. live: the bundle's generator (:mod:`.generators`; ``dreamcontrol``) returns K candidates -> the bundle's importer
   (134: 27->29, +0.035 m ground fix, phases, 043/044 report) -> mirror -> the bundle's IK profile (130) -> re-validate
   (043) -> the bundle's extra gates -> rank (131);
7. the selected motion is placed in world with the robot_base pose and written to
   ``runs/motiongen/requests/<request_id>/motion.npz`` (+ ``result.json``).

Target-free skills (M3, ``free_motion``: catalogue ``target.kind: none`` and ``motion.text_mode: free``) take the same
path with ``MotionRequest.text`` instead of a target: no arm rule, no reach gate (reach profile ``none``), the bundle's
generator gets a job with ``target_gen_rb=None`` and the request's text (DreamControl: text-only OmniControl), the
``Free`` importer, no IK, no contact metrics; the motion is placed at the request's robot pose
(``options.robot_base_pose_world`` / ``pelvis_pose_world``, default the world origin). Every other skill still needs a
target (INVALID_REQUEST ``missing_target``) and refuses ``text`` (``text_not_accepted``).

Errors never raise across this boundary: they come back as ``MotionResult(state=FAILED, error=ErrorInfo)``
(INVALID_REQUEST, UNKNOWN_SKILL, TARGET_UNREACHABLE, GENERATION_FAILED, NO_FEASIBLE_CANDIDATE, INTERNAL).
``motion_path`` is relative to the repository root (``motiongen.config.repo_root()``) unless absolute.

Env: ``.envs/trajgen`` for live generation (one GPU); request checks, cache and bank modes are pure numpy.

Example (GPU; numbers from ``internal/results/phase1_M2A_completed.md``)::

    from agentic_humanoids.motiongen.api import generate_motion, load_models
    from agentic_humanoids.schemas.api import MotionRequest
    models = load_models()                                   # once per process
    req = MotionRequest(skill_id="press_button_stand", seed=0, num_candidates=8,
                        target={"position": [0.30, -0.15, 1.0], "frame": "robot_base",
                                "frame_pose_world": {"pos": [0, 0, 0]}})
    res = generate_motion(req, models=models)
    res.state.value, res.selected_index, res.candidates[res.selected_index].ee_error_mm   # 'SUCCEEDED', 3, 0.4

CPU example (request check only, no model is loaded):

    >>> from agentic_humanoids.schemas.api import MotionRequest
    >>> r = generate_motion(MotionRequest(skill_id="press_button_stand",
    ...     target={"position": [3.0, 0.0, 1.2], "frame": "robot_base", "frame_pose_world": {"pos": [0, 0, 0]}}))
    >>> r.state.value, r.error.code.value, r.error.detail["reason"]
    ('FAILED', 'TARGET_UNREACHABLE', 'out_of_reach')
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from agentic_humanoids.common.errors import AHError, ErrorInfo, from_exception, make_error
from agentic_humanoids.frames.pose import Pose
from agentic_humanoids.frames.transforms import make_robot_base, yaw_only
from agentic_humanoids.schemas import CanonicalMotion, save_npz
from agentic_humanoids.schemas.api import CandidateInfo, JobState, MotionRequest, MotionResult, Provenance, Timings

from .config import load_config, repo_root, resolve_path
from .mirror import mirror_point, side_for_y

__all__ = ["LoadedModels", "load_models", "generate_motion", "ResolvedTarget", "resolve_target", "Route", "route",
           "check_text_and_target", "check_reachability", "config_hash", "expected_config_hash", "hint_files_sha16", "generatable_skills",
           "request_reachability"]  # fmt: skip


@dataclass
class LoadedModels:
    """Warm generation state (OmniControl sampler + JAX retargeter live inside a ``ButtonEngine``), built once per process.

    Example (GPU)::

        models = load_models(); models.engine.sampler.model is not None      # True
    """

    engine: Any
    load_s: float = 0.0
    determinism: dict = field(default_factory=dict)
    pick_engine: Any = None      # optional: a PickEngine-like object for the pick skills (default: built on ``engine``)
    generators: dict = field(default_factory=dict)   # optional: generator name -> instance (overrides the registry,
                                                     # e.g. {"dreamcontrol": FakeGenerator()} in CPU contract tests)


def load_models(cfg: dict | None = None, *, eager: bool = True) -> LoadedModels:
    """Build the process-wide generation engine; ``eager`` loads the sampler and the retargeter now (~25 s). The first
    retarget solve of every new process then compiles for ~2-3 min on this host (~4.3 min with XLA deterministic ops). The
    persistent JAX cache in ``runs/motiongen/jax_cache`` cannot store that solver (jaxls uses host callbacks, which JAX
    never persists), so keep one warm process.

    The determinism switch ``generation.deterministic`` (:mod:`.determinism`) is applied first, before any CUDA/XLA
    work, so call this before other GPU code in the process; ``LoadedModels.determinism`` records what was applied.

    Example (GPU)::

        m = load_models(); round(m.load_s), m.determinism["applied"]          # (25, []) with the default config
        m = load_models({"generation": {"deterministic": {"xla": True}}})     # byte-identical repeats (047.1)
        m.determinism["applied"]                                              # ['xla']
    """
    from .determinism import determinism_plan, enable_determinism

    det = enable_determinism(**determinism_plan(load_config(cfg)))
    from .pipelines.button import ButtonEngine, get_engine

    t0 = time.time()
    eng = get_engine(cfg) if cfg is None else ButtonEngine(cfg)
    if eager:
        _ = eng.sampler.model if hasattr(eng.sampler, "model") else eng.sampler
        _ = eng.retargeter
    return LoadedModels(engine=eng, load_s=time.time() - t0, determinism=det)


@dataclass
class ResolvedTarget:
    """A request target in every frame the pipeline needs (all float64 (3,)).

    ``base_pose_world`` is the ``robot_base`` pose in world at request time; ``target_rb`` the target in ``robot_base``;
    ``side`` the arm (``right``/``left``); ``gen_target_rb`` the right-hand target given to the generator (mirrored
    for the left arm). A target-free request (M3) has ``target_world`` / ``target_rb`` / ``gen_target_rb`` None and
    side ``right``.

    Example:
        >>> rt = ResolvedTarget(Pose(), np.array([0.3, 0.2, 1.0]), np.array([0.3, 0.2, 1.0]), "left", np.array([0.3, -0.2, 1.0]))
        >>> rt.side, rt.gen_target_rb.tolist()
        ('left', [0.3, -0.2, 1.0])
    """

    base_pose_world: Pose
    target_world: np.ndarray | None
    target_rb: np.ndarray | None
    side: str
    gen_target_rb: np.ndarray | None
    notes: list[str] = field(default_factory=list)

    @property
    def target_free(self) -> bool:
        """True for a target-free request (M3 ``free_motion``).

        Example:
            >>> ResolvedTarget(Pose(), None, None, "right", None).target_free
            True
        """
        return self.target_rb is None


def _pose_from(d: Any) -> Pose:
    if isinstance(d, Pose):
        return d
    if hasattr(d, "to_pose"):
        return d.to_pose()
    return Pose(d["pos"], d.get("quat_wxyz", [1.0, 0.0, 0.0, 0.0]))


def resolve_target(req: MotionRequest) -> ResolvedTarget:
    """Express ``req.target`` in ``robot_base`` / world and choose the arm.

    Frames: ``robot_base`` (``frame_pose_world`` = robot_base pose; roll/pitch are dropped), ``pelvis``
    (``frame_pose_world`` = pelvis pose; robot_base = its yaw-only projection), ``world``/``camera`` (need
    ``options.robot_base_pose_world`` or ``options.pelvis_pose_world``). ``end_effector`` ``right_*``/``left_*`` overrides
    the y-sign arm rule.

    A request without a target (M3 ``free_motion``) resolves only the robot pose: ``options.robot_base_pose_world``,
    else ``options.pelvis_pose_world``, else the world origin (noted); the target fields are None.

    Raises:
        AHError: INVALID_REQUEST when the robot pose cannot be determined.

    Example:
        >>> req = MotionRequest(skill_id="press_button_stand", target={"position": [0.3, 0.2, 1.0],
        ...                     "frame": "robot_base", "frame_pose_world": {"pos": [1.0, 0.0, 0.0]}})
        >>> t = resolve_target(req)
        >>> t.side, t.gen_target_rb.round(6).tolist(), t.target_world.round(6).tolist()
        ('left', [0.3, -0.2, 1.0], [1.3, 0.2, 1.0])
        >>> f = resolve_target(MotionRequest(skill_id="free_motion", text="a person bows",
        ...                                  options={"robot_base_pose_world": {"pos": [2.0, 1.0, 0.0]}}))
        >>> f.target_free, f.side, f.base_pose_world.pos.tolist()
        (True, 'right', [2.0, 1.0, 0.0])
    """
    tg = req.target
    notes: list[str] = []
    opts = req.options or {}
    if tg is None:
        if "robot_base_pose_world" in opts:
            base = yaw_only(_pose_from(opts["robot_base_pose_world"]))
        elif "pelvis_pose_world" in opts:
            base = make_robot_base(_pose_from(opts["pelvis_pose_world"]))
        else:
            base = Pose()
            notes.append("no robot pose given: the motion is placed at the world origin")
        return ResolvedTarget(base, None, None, "right", None, notes)
    p = np.asarray(tg.position, dtype=np.float64)
    if tg.frame == "robot_base":
        fp = tg.frame_pose_world.to_pose()
        base = yaw_only(fp)
        if not np.allclose(base.quat, fp.quat, atol=1e-6) or abs(float(fp.pos[2])) > 1e-6:
            notes.append("robot_base frame_pose_world had roll/pitch/z; projected to yaw-only at z=0")
        target_world = base.apply(p)
    elif tg.frame == "pelvis":
        pel = tg.frame_pose_world.to_pose()
        base = make_robot_base(pel)
        target_world = pel.apply(p)
    elif tg.frame in ("world", "camera"):
        if "robot_base_pose_world" in opts:
            base = yaw_only(_pose_from(opts["robot_base_pose_world"]))
        elif "pelvis_pose_world" in opts:
            base = make_robot_base(_pose_from(opts["pelvis_pose_world"]))
        else:
            raise AHError(make_error("INVALID_REQUEST", f"frame '{tg.frame}' needs options.robot_base_pose_world or "
                                     "options.pelvis_pose_world (the robot pose at request time)", stage="request",
                                     detail={"reason": "missing_robot_pose"}))  # fmt: skip
        target_world = p if tg.frame == "world" else tg.frame_pose_world.to_pose().apply(p)
    else:  # pragma: no cover - TargetSpec validates the frame
        raise AHError(make_error("INVALID_REQUEST", f"unsupported frame {tg.frame!r}", stage="request"))
    target_rb = base.inverse().apply(target_world)
    ee = (req.end_effector or "").lower()
    side = "left" if ee.startswith("left") else "right" if ee.startswith("right") else side_for_y(float(target_rb[1]))
    gen = mirror_point(target_rb) if side == "left" else target_rb.copy()
    return ResolvedTarget(base, np.asarray(target_world, float), np.asarray(target_rb, float), side, gen, notes)


def check_reachability(variant: str, target_rb: np.ndarray, side: str, cfg: dict) -> dict[str, Any]:
    """Reachability gate (037, WS-ik's ``button_reachability``: the target and the point 2 cm further along +x, the press
    depth, must both be reachable). Stand: from the standing pelvis. Walk-up: from at least one stance
    ``target - (d, 0, 0)`` with ``d`` in ``generation.approach_walk_m``.

    Returns ``{"reachable": bool, "reason": str, "margin_m": float, "arm": str, ...}``; reason ``skipped`` when the
    workspace map is unavailable (generation then proceeds).

    Example:
        >>> cfg = load_config()
        >>> check_reachability("stand", np.array([0.30, -0.15, 1.0]), "right", cfg)["reachable"]
        True
        >>> check_reachability("stand", np.array([0.30, -0.15, 1.5]), "right", cfg)["reason"]
        'out_of_reach'
    """
    t0 = time.perf_counter()
    try:
        from .ik.reachable_set import button_reachability as is_reachable   # target AND target + press depth (2 cm)
    except Exception as exc:  # noqa: BLE001 - map module missing: do not block generation
        return {"reachable": True, "reason": "skipped", "detail": f"{type(exc).__name__}: {exc}"}
    g = cfg["generation"]
    try:
        if variant == "stand":
            r = is_reachable(target_rb, "robot_base", side)
            out = {"reachable": bool(r.reachable), "reason": r.reason, "margin_m": float(r.margin_m), "arm": side}
        else:
            lo, hi = g["approach_walk_m"]
            best = None
            for d in np.linspace(lo, hi, int(g["approach_walk_steps"])):
                r = is_reachable(target_rb - np.array([d, 0.0, 0.0]), "robot_base", side)
                if best is None or r.margin_m > best[1].margin_m:
                    best = (float(d), r)
                if r.reachable:
                    break
            d, r = best
            out = {"reachable": bool(r.reachable), "reason": r.reason, "margin_m": float(r.margin_m), "arm": side,
                   "stance_walk_m": d}  # fmt: skip
    except Exception as exc:  # noqa: BLE001 - e.g. workspace asset not built
        return {"reachable": True, "reason": "skipped", "detail": f"{type(exc).__name__}: {exc}"[:200]}
    out["check_ms"] = (time.perf_counter() - t0) * 1000.0
    return out


def generatable_skills() -> set[str]:
    """Skill ids this library can generate: catalogue skills whose pipeline has a ``profiles.yaml`` entry (and that are
    not listed under ``not_generated``), see :func:`agentic_humanoids.motiongen.profiles.generation_status`.

    Example:
        >>> sorted(generatable_skills())  # doctest: +NORMALIZE_WHITESPACE
        ['free_motion', 'pick_ground', 'pick_side_table', 'pick_top_table', 'place_generated', 'press_button',
         'press_button_stand', 'press_table', 'punch', 'squat']
    """
    from .profiles import generatable_skills as _gen

    return _gen()


@dataclass
class Route:
    """Where a request goes (M2): the skill, its pipeline entry, the chosen variant, the profile bundle, the resolved
    target, the reach verdict and the effective config (``bundle.config`` applied).

    Example:
        >>> r = route(MotionRequest(skill_id="press_button_stand", target={"position": [0.3, -0.15, 1.0],
        ...                         "frame": "robot_base", "frame_pose_world": {"pos": [0, 0, 0]}}))
        >>> r.skill_id, r.variant, r.bundle_name, r.reach["reachable"]
        ('press_button_stand', 'stand', 'press_stand', True)
    """

    skill_id: str
    pipeline: str
    entry: Any
    variant: str
    bundle_name: str
    bundle: Any
    rt: ResolvedTarget
    reach: dict[str, Any]
    cfg: dict[str, Any]


def _no_pipeline(skill_id: str, why: str) -> AHError:
    return AHError(make_error("INVALID_REQUEST", f"skill '{skill_id}' has no generation pipeline ({why}; generated: "
                              f"{sorted(generatable_skills())})", stage="request",
                              detail={"reason": "no_pipeline", "skill_id": skill_id, "why": why}))  # fmt: skip


def route(req: MotionRequest, cfg: dict | None = None, spec: Any = None) -> Route:
    """Resolve a request to its profile bundle (see module docs, stage 1), the target and the reach verdict.

    ``options.variant`` picks the variant (``auto`` and omitted = the pipeline's reach profile decides; a name the
    pipeline does not have is INVALID_REQUEST ``unknown_variant``). Raises ``AHError`` (UNKNOWN_SKILL, INVALID_REQUEST
    ``no_pipeline`` / ``unknown_variant`` / ``missing_robot_pose``); never touches a model.

    Example:
        >>> req = MotionRequest(skill_id="pick_side_table", target={"position": [0.30, -0.15, 0.92], "frame": "robot_base",
        ...                     "frame_pose_world": {"pos": [0, 0, 0]}})
        >>> r = route(req); r.variant, r.bundle_name, r.bundle.pick_profile, "pick" in r.cfg
        ('stand', 'pick_side_stand', 'side_stand', True)
        >>> route(req.model_copy(update={"options": {"variant": "approach"}})).bundle_name
        'pick_side_approach'
    """
    from agentic_humanoids.skills import load_catalogue

    from .profile_impls import ReachContext
    from .profiles import generation_status, load_profiles, pipeline_for, resolve
    from .registry import load_registry

    cfg = cfg if cfg is not None else load_config()
    spec = spec if spec is not None else load_registry().get(req.skill_id)  # AHError(UNKNOWN_SKILL)
    ok, why = generation_status(spec.skill_id)
    if not ok:
        raise _no_pipeline(spec.skill_id, why)
    check_text_and_target(req, load_catalogue().get(spec.skill_id), cfg)
    prof = load_profiles()
    pid, entry = pipeline_for(spec.skill_id, None, prof)
    rt = resolve_target(req)
    asked = (req.options or {}).get("variant")
    ctx = ReachContext(req=req, rt=rt, skill_id=spec.skill_id, entry=entry, cfg=cfg,
                       default_variant=load_catalogue().get(spec.skill_id).motion.default_variant,
                       variant_asked=None if asked in (None, "auto") else str(asked))  # fmt: skip
    variant, reach = resolve("reach", entry.reach)(ctx)
    name = entry.variants[variant]
    bundle = prof.bundles[name]
    return Route(spec.skill_id, pid, entry, variant, name, bundle, rt, reach, resolve("config", bundle.config)(cfg))


def check_text_and_target(req: MotionRequest, cat_spec: Any, cfg: dict) -> None:
    """Request fields against the skill's catalogue entry (M3): a skill with ``target.kind: none`` must not get a target,
    every other skill needs one; a ``text_mode: free`` skill needs ``text`` (at most ``generation.free_text.max_chars``),
    a fixed-prompt skill refuses it. Raises ``AHError`` INVALID_REQUEST with ``detail.reason`` ``missing_target`` |
    ``target_not_accepted`` | ``missing_text`` | ``text_too_long`` | ``text_not_accepted``.

    Example:
        >>> from agentic_humanoids.skills import load_catalogue
        >>> cat, cfg = load_catalogue(), load_config()
        >>> check_text_and_target(MotionRequest(skill_id="free_motion", text="a person bows"), cat.get("free_motion"), cfg)
        >>> def reason(**kw):
        ...     try:
        ...         check_text_and_target(MotionRequest(**kw), cat.get(kw["skill_id"]), cfg)
        ...     except AHError as e:
        ...         return e.info.detail["reason"]
        >>> reason(skill_id="free_motion"), reason(skill_id="press_button_stand")
        ('missing_text', 'missing_target')
        >>> reason(skill_id="press_button_stand", target={"position": [0.3, -0.15, 1.0]}, text="wave")
        'text_not_accepted'
        >>> reason(skill_id="free_motion", text="x" * 201), reason(skill_id="free_motion", text="a", target={"position": [1, 0, 1]})
        ('text_too_long', 'target_not_accepted')
    """
    sid = cat_spec.id
    target_free = cat_spec.target.kind == "none"
    free_text = cat_spec.motion is not None and cat_spec.motion.text_mode == "free"

    def bad(reason: str, msg: str) -> AHError:
        return AHError(make_error("INVALID_REQUEST", f"skill '{sid}': {msg}", stage="request",
                                  detail={"reason": reason, "skill_id": sid}))  # fmt: skip

    if target_free and req.target is not None:
        raise bad("target_not_accepted", "is target-free and takes no target")
    if not target_free and req.target is None:
        raise bad("missing_target", "needs a target")
    if free_text:
        if not req.text or not req.text.strip():
            raise bad("missing_text", "needs MotionRequest.text (its prompt comes from the request)")
        mx = int(((cfg.get("generation") or {}).get("free_text") or {}).get("max_chars", 200))
        if len(req.text) > mx:
            raise bad("text_too_long", f"text has {len(req.text)} characters (max {mx})")
    elif req.text is not None:
        raise bad("text_not_accepted", "has a fixed catalogue prompt and takes no text")


def request_reachability(req: MotionRequest, cfg: dict | None = None) -> dict[str, Any]:
    """The 037 gate a request would hit, without models (API-1 pre-flight): the reach profile of the skill's pipeline
    (press: :func:`check_reachability`; picks: :func:`agentic_humanoids.motiongen.pick.reach.select_profile`, which
    also resolves ``options.variant``). The gate is evaluated even when ``generation.check_reachability`` is off (the
    caller decides whether to apply it, as before M2). Raises ``AHError`` for request problems (frames, unknown
    variant, a skill without a generation pipeline).

    Example:
        >>> r = request_reachability(MotionRequest(skill_id="pick_ground", target={"position": [0.7, -0.15, 0.05],
        ...     "frame": "robot_base", "frame_pose_world": {"pos": [0, 0, 0]}}))
        >>> r["reachable"], r["reason"], r["profile"], r["bundle"]
        (False, 'out_of_reach', 'ground', 'pick_ground')
    """
    cfg = cfg if cfg is not None else load_config()
    r = route(req, {**cfg, "generation": {**cfg["generation"], "check_reachability": True}})
    out = {**r.reach, "variant": r.variant, "bundle": r.bundle_name, "arm": r.rt.side}
    if r.bundle.pick_profile is not None:
        out["profile"] = r.bundle.pick_profile
    return out


def config_hash(cfg: dict, *, catalogue: bool = True) -> str:
    """sha256 (first 16 hex) of the effective motiongen config plus the bytes of the other files generation reads:
    ``configs/motiongen/ranking.yaml``, ``configs/motiongen/ik.yaml``, ``configs/motiongen/profiles.yaml`` (M2: the
    profile bundles), the ``generation.sampling_file`` (033.2 ``recommended`` block, merged into every request) and,
    with ``catalogue=True`` (provenance), the skill catalogue ``configs/skills.yaml`` and
    ``configs/motiongen/constraint_presets.yaml``. The cache key uses ``catalogue=False`` plus the requested skill's
    :func:`agentic_humanoids.skills.spec_hash` (and the presets file's ``preset_impl`` switch, see
    :func:`.cache.cache_key`), so editing another skill does not invalidate it. The hint-calibration
    files the config names enter by path only; their bytes are covered by :func:`hint_files_sha16`.

    Example:
        >>> len(config_hash(load_config())), config_hash(load_config()) == config_hash(load_config(), catalogue=False)
        (16, False)
    """
    from .profiles import default_profiles_path
    from .registry import default_skills_path

    h = hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode())
    files = [repo_root() / "configs" / "motiongen" / name for name in ("ranking.yaml", "ik.yaml")]
    sf = (cfg.get("generation") or {}).get("sampling_file")
    if sf:
        files.append(resolve_path(sf))
    if catalogue:
        files.append(default_skills_path())
        from .constraints import default_presets_path

        files.append(default_presets_path())    # M1: the constraint presets define the spatial hints
    files.append(default_profiles_path())       # M2: the profile bundles route and shape generation
    for p in files:
        if p.exists():
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


def _validated(req: MotionRequest | dict) -> MotionRequest:
    if isinstance(req, MotionRequest):
        return req
    try:
        return MotionRequest.model_validate(req)
    except Exception as exc:  # noqa: BLE001 - pydantic ValidationError -> INVALID_REQUEST, as generate_motion
        raise AHError(make_error("INVALID_REQUEST", str(exc)[:500], stage="request")) from exc


def _default_bundle(skill_id: str) -> Any:
    """The bundle of the skill's catalogue default variant (all bundles of a pipeline share ``config`` / ``hint_map``)."""
    from .profiles import bundle_for, generation_status

    ok, why = generation_status(skill_id)
    if not ok:
        raise _no_pipeline(skill_id, why)
    return bundle_for(skill_id)[1]


def expected_config_hash(req: MotionRequest | dict, cfg: dict | None = None) -> str:
    """The ``provenance.config_hash`` that ``generate_motion(req, cfg=cfg)`` records, computed without a model (any env).

    Built the way :func:`generate_motion` builds it: catalogue lookup (ids and aliases), then the bundle's ``config``
    profile applied to ``load_config(cfg)`` (press bundles: the motiongen config; pick bundles: with ``pick.yaml``
    attached, :func:`agentic_humanoids.motiongen.pick.config.pick_motiongen_cfg`), hashed by :func:`config_hash`.
    A stored result whose hash differs was made with another config. Raises ``AHError`` INVALID_REQUEST (the dict
    does not validate, or the skill has no generation pipeline) or UNKNOWN_SKILL; otherwise it returns the hash of the
    config ``generate_motion`` runs with, also for outcomes whose result records none (GENERATION_FAILED inside the
    pipeline, target / option errors).

    Example:
        >>> req = {"skill_id": "press_button_stand", "target": {"position": [0.3, -0.15, 1.0]}}
        >>> expected_config_hash(req) == config_hash(load_config()), len(expected_config_hash(req))
        (True, 16)
        >>> expected_config_hash({**req, "skill_id": "pick_ground"}) == expected_config_hash(req)   # pick.yaml attached
        False
        >>> expected_config_hash(req, {"sampler": {"cfg_scale": 3.0}}) == expected_config_hash(req)
        False
    """
    from .profiles import resolve
    from .registry import load_registry

    req = _validated(req)
    spec = load_registry().get(req.skill_id)  # AHError(UNKNOWN_SKILL)
    b = _default_bundle(spec.skill_id)
    return config_hash(resolve("config", b.config)(load_config(cfg)))


def hint_files_sha16(req: MotionRequest | dict, cfg: dict | None = None) -> str | None:
    """sha256 (first 16 hex) over the BYTES of the hint-calibration files the request's hint map reads; ``None`` when its
    map reads no file (identity / constant-offset profiles).

    :func:`config_hash` covers ``motiongen.yaml``, which only NAMES those files: re-fitting a calibration set in place
    changes generation but not the hash. Stored results that must stay comparable (``eval.candidate_cache``) record this
    digest next to the hash, and a re-fit marks them stale. The files come from the bundle's hint-map profile
    (:func:`agentic_humanoids.motiongen.profile_impls.hint_files`): ``skill`` = the file of the skill's effective map
    (``hint_frame`` + ``per_skill.<skill>``, with ``cfg`` applied); ``pick_profile`` = every ``calibration_file`` of
    ``pick.yaml``'s ``hint_frame`` (all profiles; ``cfg`` not applied).
    Raises ``AHError`` like :func:`expected_config_hash` for requests that do not validate or name no known skill.

    Example:
        >>> walk = {"skill_id": "press_button", "target": {"position": [1.6, -0.15, 1.0]}}
        >>> h = hint_files_sha16(walk); len(h), h == hint_files_sha16(walk)       # the 031.2 set (walk-up default)
        (16, True)
        >>> hint_files_sha16(walk, {"hint_frame": {"per_skill": {"press_button": {"profile": "identity"}}}}) is None
        True
    """
    from .profile_impls import hint_files
    from .registry import load_registry

    req = _validated(req)
    spec = load_registry().get(req.skill_id)  # AHError(UNKNOWN_SKILL)
    b = _default_bundle(spec.skill_id)
    files = hint_files(spec.skill_id, b, load_config(cfg))
    if not files:
        return None
    h = hashlib.sha256()
    for f in sorted(files):
        h.update(f.encode() + b"\0" + hashlib.sha256(resolve_path(f).read_bytes()).digest())
    return h.hexdigest()[:16]


def _git_sha() -> str | None:
    """Commit of the running code: ``parent_git_sha`` of ``<repo root>/SNAPSHOT.json`` in a code snapshot (the commit the
    snapshot was taken from; ``None`` when it records none), else the checkout's ``.git`` HEAD (``None`` without git).

    Example:
        >>> sha = _git_sha(); sha is None or isinstance(sha, str)
        True
    """
    snap = repo_root() / "SNAPSHOT.json"
    if snap.is_file():
        try:
            sha = json.loads(snap.read_text()).get("parent_git_sha")
            return str(sha) if sha else None
        except (OSError, ValueError, AttributeError):
            pass  # unreadable marker: fall back to the checkout's own git metadata (a snapshot has none)
    try:
        root = repo_root() / ".git"
        head = (root / "HEAD").read_text().strip()
        if head.startswith("ref: "):
            ref = root / head[5:]
            if ref.exists():
                return ref.read_text().strip()
            packed = root / "packed-refs"
            for line in packed.read_text().splitlines() if packed.exists() else []:
                if line.endswith(head[5:]):
                    return line.split()[0]
            return None
        return head
    except OSError:
        return None


def _fail(req_id: str, err: ErrorInfo, t0: float, prov: Provenance | None = None,
          candidates: list[CandidateInfo] | None = None) -> MotionResult:  # fmt: skip
    """FAILED result; ``provenance.extra.source`` is always set (``none`` when nothing was generated or looked up).

    Example:
        >>> _fail("r", make_error("INVALID_REQUEST", "x"), time.time()).provenance.extra["source"]
        'none'
    """
    prov = prov or Provenance()
    prov.extra.setdefault("source", "none")
    return MotionResult(request_id=req_id, state=JobState.FAILED, error=err, candidates=candidates or [],
                        timings=Timings(total_s=time.time() - t0), provenance=prov or Provenance())  # fmt: skip


def _sampling_params(req: MotionRequest, cfg: dict, skill_id: str | None = None) -> dict[str, Any]:
    """Effective sampling options, merged per key: 033.2 ``recommended`` block < ``generation.default_sampling`` <
    ``generation.skill_sampling.<skill>`` < the request's ``options.sampling``.

    A skill-level ``guide_steps`` schedule belongs to the respacing it was validated with (the respacing in effect at
    the skill level). A request that sets another ``respacing`` without its own ``guide_steps`` drops the skill's
    schedule and gets the lower levels' one: the stand's short burst ``{10, 100, 1}`` was validated with ``ddim100``
    only (033.2 rated ``ddim50`` with it infeasible). The skill's other keys (``guidance_scale``) still apply.

    Example:
        >>> cfg = load_config()
        >>> def stand(sampling=None):
        ...     p = _sampling_params(MotionRequest(skill_id="press_button_stand", target={"position": [0.3, -0.15, 1.0]},
        ...                                        options={"sampling": sampling} if sampling else {}), cfg)
        ...     return p["respacing"], p["guide_steps"], p["guidance_scale"]
        >>> stand()
        ('ddim100', {'steps': 10, 'final_steps': 100, 'final_t_below': 1}, 0.5)
        >>> stand({"respacing": "ddim50"})
        ('ddim50', {'steps': 10, 'final_steps': 500, 'final_t_below': 10}, 0.5)
        >>> stand({"respacing": "ddim50", "guide_steps": {"steps": 5, "final_steps": 50, "final_t_below": 5}})[1]
        {'steps': 5, 'final_steps': 50, 'final_t_below': 5}
    """
    g = cfg["generation"]
    params: dict[str, Any] = {}
    sf = g.get("sampling_file")
    if sf and resolve_path(sf).exists():
        import yaml

        with open(resolve_path(sf)) as f:
            params.update((yaml.safe_load(f) or {}).get("recommended", {}) or {})
    params.update(g.get("default_sampling") or {})
    skill = dict((g.get("skill_sampling") or {}).get(skill_id or req.skill_id) or {})
    asked = dict((req.options or {}).get("sampling") or {})
    validated_with = skill.get("respacing", params.get("respacing"))
    if "guide_steps" in skill and "respacing" in asked and "guide_steps" not in asked \
            and asked["respacing"] != validated_with:
        skill.pop("guide_steps")
    params.update(skill)
    params.update(asked)
    return params


def generate_motion(req: MotionRequest | dict, *, models: LoadedModels | None = None,
                    cfg: dict | None = None) -> MotionResult:  # fmt: skip
    """Run API-1 in-process (see module docs). Never raises for request/generation errors.

    Args:
        req: :class:`MotionRequest` (or its dict). ``options`` keys understood here: ``mode`` (live|cache_first|bank_only),
            ``sampling`` (SamplingParams fields, e.g. ``{"respacing": "ddim100"}``; another ``respacing`` without
            ``guide_steps`` drops the skill's own ``guide_steps``, see :func:`_sampling_params`), ``ik_postpass`` (bool),
            ``save_candidates`` (bool: also write every candidate's npz), ``robot_base_pose_world`` /
            ``pelvis_pose_world`` (for ``world``/``camera`` targets), ``out_dir``, ``prompt`` (text that replaces the
            skill's own in the sampler, the target hint unchanged; press skills, live generation only: :mod:`.prompt`).
        models: warm models from :func:`load_models` (default: the process-wide engine, built lazily).
        cfg: motiongen config overrides (merged over ``configs/motiongen/motiongen.yaml``).

    Returns:
        :class:`MotionResult`: ``SUCCEEDED`` with ``motion_path``, ``selected_index``, ``candidates`` (every candidate with
        ``valid``, ``score``, ``ee_error_mm`` (post-IK contact error), ``rejection_reasons`` and ``metrics``), ``timings``
        and ``provenance`` (``extra.source`` = live|cache|bank, ``extra.stage_timings``); or ``FAILED`` with ``error``
        (``extra.source`` is ``none`` when nothing was generated or looked up, e.g. TARGET_UNREACHABLE).

    Example:
        >>> generate_motion({"skill_id": "fly", "target": {"position": [0.3, 0, 1.0]}}).error.code.value
        'UNKNOWN_SKILL'
    """
    t0 = time.time()
    rid = req.get("request_id", "invalid") if isinstance(req, dict) else req.request_id
    try:
        if isinstance(req, dict):
            req = MotionRequest.model_validate(req)
            rid = req.request_id
    except Exception as exc:  # noqa: BLE001 - pydantic ValidationError -> INVALID_REQUEST
        return _fail(str(rid), make_error("INVALID_REQUEST", str(exc)[:500], stage="request"), t0)
    try:
        return _generate(req, models, load_config(cfg), t0)
    except AHError as exc:
        return _fail(req.request_id, exc.info, t0)
    except Exception as exc:  # noqa: BLE001 - boundary: structured error, never a bare exception
        # anything raised after the request passed validation is a generation failure (048 mapping), whatever its type
        info = from_exception(exc, stage="generate")
        return _fail(req.request_id, make_error("GENERATION_FAILED", info.message[:500], stage="generate",
                                                detail={"exception": type(exc).__name__}), t0)


_MODES = ("live", "cache_first", "bank_only")


def _generate(req: MotionRequest, models: LoadedModels | None, cfg: dict, t0: float) -> MotionResult:
    """One path for every skill (M2): route -> provenance -> mode -> reach gate -> bank | cache | live -> ``_post``.

    Everything skill-specific comes from the request's profile bundle (``configs/motiongen/profiles.yaml``)."""
    from agentic_humanoids.skills import load_catalogue, spec_hash

    from .profiles import resolve
    from .registry import load_registry

    g = cfg["generation"]
    reg = load_registry()
    spec = reg.get(req.skill_id)  # AHError(UNKNOWN_SKILL)
    from .prompt import request_prompt

    prompt = request_prompt(req.options, spec.skill_id, (req.options or {}).get("mode", g["mode"]))  # INVALID_REQUEST
    r = route(req, cfg, spec)
    b, cfg_eff, rt = r.bundle, r.cfg, r.rt
    opts = req.options or {}
    seed = int(req.seed if req.seed is not None else g["default_seed"])
    mode = str(opts.get("mode", g["mode"]))
    cat_spec = load_catalogue().get(spec.skill_id)
    eff = cat_spec.motion.resolve(r.variant)     # the variant's text / preset / hint box (catalogue v2)
    if cat_spec.motion.text_mode == "free":      # M3: the prompt comes from the request (checked in route)
        eff = eff.model_copy(update={"text": req.text})
    extra: dict[str, Any] = {"variant": r.variant, "bundle": r.bundle_name}
    if b.pick_profile is not None:   # the pick bundles disclose the pick.yaml profile and the attachment grasp
        from .pick.config import profile_cfg

        extra.update(profile=b.pick_profile, kind=profile_cfg(b.pick_profile, cfg_eff["pick"])["kind"],
                     grasp_mode="attach")  # fmt: skip
    extra.update(arm=rt.side, mirrored=rt.side == "left",
                 target_robot_base=None if rt.target_free else rt.target_rb.tolist(),
                 target_world=None if rt.target_free else rt.target_world.tolist(),
                 robot_base_pose_world=rt.base_pose_world.to_dict(), target_free=rt.target_free,
                 notes=rt.notes, registry_version=reg.version, source="none", mode=mode,
                 prompt_source="request" if prompt else "skill")  # fmt: skip
    prov = Provenance(skill_id=spec.skill_id, prompt=prompt or eff.text, seed=seed,
                      git_sha=_git_sha(), config_hash=config_hash(cfg_eff), extra=extra)  # fmt: skip
    if mode not in _MODES:
        raise AHError(make_error("INVALID_REQUEST", f"options.mode must be live|cache_first|bank_only, got {mode!r}",
                                 stage="request"))  # fmt: skip
    reach = r.reach
    prov.extra["reachability"] = reach
    if not reach.get("reachable", True):
        detail = {"reason": reach["reason"], "margin_m": reach.get("margin_m"), "arm": rt.side, "variant": r.variant,
                  "bundle": r.bundle_name}  # fmt: skip
        if b.pick_profile is not None:
            detail["profile"] = b.pick_profile
        err = make_error("TARGET_UNREACHABLE", f"target {np.round(rt.target_rb, 3).tolist()} (robot_base) is outside "
                         f"the {rt.side} arm workspace of {spec.skill_id}/{r.bundle_name} ({reach['reason']})",
                         stage="reachability", detail=detail)  # fmt: skip
        return _fail(req.request_id, err, t0, prov)

    from .blas import limit_blas_threads
    from .cache import bank_generate, cache_get, cache_key, cache_put

    params = resolve("sampling", b.sampling)(req, cfg_eff, spec.skill_id, b)
    ik = resolve("ik", b.ik)(b, cfg_eff, opts)
    xtra = resolve("extra", b.extra)(b, cfg_eff)
    out_dir = resolve_path(opts.get("out_dir") or g["out_dir"]) / req.request_id
    if mode == "bank_only":
        if b.bank is None:   # e.g. free_motion: nothing precomputed to look up
            raise AHError(make_error("INVALID_REQUEST", f"skill '{spec.skill_id}' has no motion bank (bundle "
                                     f"{r.bundle_name!r}); use mode live or cache_first", stage="request",
                                     detail={"reason": "no_bank", "bundle": r.bundle_name}))  # fmt: skip
        bp = resolve("bank", b.bank)(r.bundle_name, b, spec.skill_id, cfg_eff)
        with limit_blas_threads(int(g.get("blas_threads", 1))):
            return bank_generate(req, rt, b.variant, cfg_eff, prov, out_dir, t0, bank=bp.bank, bank_skill=bp.keys,
                                 ik_cfg=ik.ik_cfg, ik_fn=ik.ik_fn, max_distance_m=bp.max_distance_m,
                                 max_contact_error_m=bp.max_contact_error_m, extra=xtra)  # fmt: skip
    key = cache_key(f"{spec.skill_id}:{r.bundle_name}", rt, b.variant, seed, req.num_candidates, params, ik.ik_on,
                    cfg_eff, spec_hash=spec_hash(cat_spec, r.variant), text=req.text, prompt=prompt)  # fmt: skip
    if mode == "cache_first":
        hit = cache_get(key, req, rt, cfg_eff, prov, out_dir, t0)
        if hit is not None:
            return hit
    res, motion_rb = _live(req, models, cfg, cfg_eff, r, eff, seed, params, ik, xtra, prov, out_dir, t0, prompt)
    if mode == "cache_first" and motion_rb is not None:
        from .mirror import mirror_motion

        cache_put(key, res, mirror_motion(motion_rb) if rt.side == "left" else motion_rb, cfg_eff)   # stored right-handed
    return res


def _generator(name: str, models: LoadedModels | None, cfg: dict) -> Any:
    """``models.generators[name]`` when set, else the registered generator built on the warm models."""
    gens = getattr(models, "generators", None) or {}
    if name in gens:
        return gens[name]
    from .generators import get_generator

    return get_generator(name, models, cfg)


def _live(req: MotionRequest, models: LoadedModels | None, cfg: dict, cfg_eff: dict, r: Route, eff: Any, seed: int,
          params: dict, ik: Any, xtra: Any, prov: Provenance, out_dir: Path, t0: float,
          prompt: str | None = None):  # fmt: skip
    """Live generation with the bundle's generator; returns ``(MotionResult, selected motion in robot_base or None)``.
    ``prompt``: request text that replaces the variant's own in the sampler (:mod:`.prompt`); the hint is unchanged."""
    from .determinism import determinism_state
    from .generators import REQUIRED_KEYS, GenerationJob, check_run
    from .profiles import resolve

    b = r.bundle
    gen = _generator(b.generator, models, cfg)
    job = GenerationJob(skill_id=r.skill_id, variant=r.variant, bundle=r.bundle_name, seed=seed, k=req.num_candidates,
                        text=prompt or eff.text, preset=eff.preset, sampling=params,
                        target_gen_rb=None if r.rt.target_free else tuple(float(v) for v in r.rt.gen_target_rb))  # fmt: skip
    run = gen.generate(job)
    if not run["candidates"]:
        raise AHError(make_error("GENERATION_FAILED", "the generator returned no candidates", stage="generate",
                                 detail={"reason": "no_candidates"}))  # fmt: skip
    problems = check_run(run, REQUIRED_KEYS)
    if problems:
        raise AHError(make_error("GENERATION_FAILED", f"generator {gen.name!r} broke the candidate contract: "
                                 f"{problems[:5]}", stage="generate",
                                 detail={"reason": "bad_candidates", "problems": problems[:20]}))  # fmt: skip
    st: dict[str, float] = {k: float(v) for k, v in run["timings"].items() if isinstance(v, (int, float))}
    sha = (run["candidates"][0].get("provenance") or {}).get("model_sha256")
    prov.model_shas = {("omnicontrol" if gen.name == "dreamcontrol" else gen.name): sha} if sha else {}
    meta = run.get("meta") or {}
    prov.extra.update(hint=meta.get("hint"), sampling=meta.get("sampling"), source="live",
                      determinism=determinism_state())  # fmt: skip
    prov.extra["generator"] = {"name": gen.name, "impl": getattr(gen, "impl", None)}

    from .blas import limit_blas_threads

    with limit_blas_threads(int(cfg["generation"].get("blas_threads", 1))):
        return _post(req, cfg_eff, b.variant, r.rt, seed, ik.ik_on, prov, out_dir, t0, run, st,
                     to_motion=resolve("import_task", b.import_task), ik_cfg=ik.ik_cfg, ik_fn=ik.ik_fn,
                     extra=xtra)  # fmt: skip


def _post(req: MotionRequest, cfg: dict, variant: str, rt: ResolvedTarget, seed: int, ik_on: bool, prov: Provenance,
          out_dir: Path, t0: float, run: dict, st: dict, *, to_motion=None, ik_cfg=None, ik_fn=None,
          extra=None):  # fmt: skip
    """Per-candidate import -> mirror -> IK -> validate, then rank, select and save (CPU, numpy).

    Hooks (filled from the request's profile bundle; ``None`` = the press defaults): ``to_motion(cand,
    run_validation=True)`` (the ``import_task`` profile) replaces :func:`.convert.candidate_to_motion`; ``ik_cfg`` is the
    :class:`IKConfig` of the 130 post-pass and ``ik_fn(motion, target_pelvis) -> IKResult`` replaces ``correct_motion``
    (the ``ik`` profile; picks: correction carried through the lift); ``extra(cand, motion) -> (metrics: dict, reasons:
    list[str])`` (the ``extra`` profile) adds metrics and gate reasons after IK + validation.
    """
    from agentic_humanoids.adapter.validate import validate

    from .convert import adapter_config, candidate_to_motion, ee_contact_point
    from .mirror import mirror_motion
    from .ranking import RankCandidate, rank

    to_motion = to_motion or candidate_to_motion

    g = cfg["generation"]
    t1 = time.time()
    motions: list[CanonicalMotion | None] = []
    rcands: list[RankCandidate] = []
    infos_metrics: list[dict[str, Any]] = []
    ik_s = imp_s = val_s = 0.0
    soft = set(g.get("ik_soft_reasons") or []) if ik_on else set()
    for c in run["candidates"]:
        # with the IK post-pass on, the pipeline's pre-IK distance filter is informational: the IK correction radius
        # (configs/motiongen/ik.yaml ik.max_correction_m) is the binding limit
        reasons = [r for r in c["reject_reasons"] if r not in soft]
        metrics: dict[str, Any] = {"pipeline_warnings": [r for r in c["reject_reasons"] if r in soft],
                                   "contact_frame": int(c["contact_frame"]), "refined": bool(c["refined"]),
                                   "hand_error_pipeline_m": float(c["hand_error_m"]), "n_frames": int(c["q27"].shape[0])}
        ta = time.time()
        try:
            m = to_motion(c, run_validation=True)
        except Exception as exc:  # noqa: BLE001 - recorded as a reject reason
            imp_s += time.time() - ta
            motions.append(None)
            reasons.append(f"import_failed:{type(exc).__name__}")
            rcands.append(RankCandidate(c["candidate_index"], seed, None, reasons, metrics))
            infos_metrics.append(metrics)
            continue
        if m.provenance.get("dc_commit"):
            prov.submodule_shas = {"DreamControl": str(m.provenance["dc_commit"])}
        if rt.side == "left":
            m = mirror_motion(m)
        if rt.target_free:   # M3: no target, so no contact metrics and no IK; validate and rank on the motion alone
            ta = time.time()
            rep_v, m = validate(m, adapter_config(), contact=True, attach=True)
            val_s += time.time() - ta
            metrics["validation_passed"] = bool(rep_v.passed)
            metrics["validation_errors"] = sorted(rep_v.codes("error"))
            if extra is not None:
                mx, rx = extra(c, m)
                metrics.update(mx)
                reasons.extend(rx)
            motions.append(m)
            rcands.append(RankCandidate(c["candidate_index"], seed, m, reasons, metrics))
            infos_metrics.append(metrics)
            continue
        # requested target, in the motion's frame (= robot_base at request time)
        tgt = rt.target_rb
        r0 = _quat_mat(m.root_quat[0])
        m = m.copy(target={"world": tgt.tolist(), "robot_base": tgt.tolist(),
                           "pelvis": (r0.T @ (tgt - m.root_pos[0].astype(np.float64))).tolist()})
        p_pre = ee_contact_point(m)
        metrics["contact_point_pre_ik_rb"] = [round(float(v), 5) for v in p_pre]
        metrics["contact_error_pre_ik_m"] = float(np.linalg.norm(p_pre - tgt))
        imp_s += time.time() - ta
        if ik_on:
            ta = time.time()
            from .ik.correct import correct_motion, world_to_pelvis

            res = (ik_fn(m, world_to_pelvis(m, tgt)) if ik_fn is not None
                   else correct_motion(m, world_to_pelvis(m, tgt), cfg=ik_cfg))  # fmt: skip
            ik_s += time.time() - ta
            rep = res.report
            metrics["ik"] = {k: rep.get(k) for k in ("status", "delta_m", "residual_m", "iters", "max_joint_speed_rad_s",
                                                     "limits_ok", "max_abs_correction_rad", "solve_s")}  # fmt: skip
            metrics["ik_correction_m"] = float(rep.get("delta_m", 0.0))
            if res.error is None:
                m = res.motion
            elif g.get("gate_on_ik_failure", True):
                reasons.append(f"ik:{res.error.detail.get('reason', res.error.code.value)}")
        ta = time.time()
        p_post = ee_contact_point(m)
        metrics["contact_point_rb"] = [round(float(v), 5) for v in p_post]
        metrics["contact_error_m"] = float(np.linalg.norm(p_post - tgt))
        rep_v, m = validate(m, adapter_config(), contact=True, attach=True)
        val_s += time.time() - ta
        metrics["validation_passed"] = bool(rep_v.passed)
        metrics["validation_errors"] = sorted(rep_v.codes("error"))
        if extra is not None:
            mx, rx = extra(c, m)
            metrics.update(mx)
            reasons.extend(rx)
        motions.append(m)
        rcands.append(RankCandidate(c["candidate_index"], seed, m, reasons, metrics))
        infos_metrics.append(metrics)
    st.update(import_s=imp_s, ik_s=ik_s, validate_s=val_s)

    ranked = rank(rcands, ctx={"target_rb": rt.target_rb})   # None for a target-free request (contact terms skipped)
    st["rank_ms"] = ranked.elapsed_ms
    prov.extra["ranking"] = {"skipped_terms": ranked.skipped_terms, "weights": ranked.weights, "order": ranked.order}
    infos = []
    for rc in rcands:
        row = ranked.row(rc.index)
        mt = dict(rc.metrics)
        mt["terms"] = row["terms"]
        # E2 (issue 151) selection scores, higher = better: s1 = -(131 score), s2 = -(pre-IK contact error)
        mt["cand_feasible"] = not row["gated"]
        mt["score_s1"] = None if row["score"] is None else -float(row["score"])
        pre = mt.get("contact_error_pre_ik_m")
        mt["score_s2"] = None if pre is None else -float(pre)
        err = mt.get("contact_error_m")
        infos.append(CandidateInfo(index=rc.index, valid=not row["gated"], score=row["score"],
                                   ee_error_mm=None if err is None else round(1000.0 * err, 3),
                                   rejection_reasons=row["gate_reasons"], metrics=_jsonable(mt)))  # fmt: skip
    st["generation_s"] = time.time() - t0
    if ranked.error is not None:
        st["total_s"] = time.time() - t0
        prov.extra["stage_timings"] = st
        return _fail(req.request_id, ranked.error, t0, prov, infos), None

    sel = ranked.selected_index
    m_rb = motions[[rc.index for rc in rcands].index(sel)]
    m_rb = _slow_down(m_rb, req.slow_down_factor, prov)
    st["post_s"] = time.time() - t1
    res = _finish(req, m_rb, rt, out_dir, prov, infos, sel, st, t0, save_all=bool((req.options or {}).get(
        "save_candidates", g["save_candidates"])), all_motions=motions)  # fmt: skip
    return res, m_rb


def _quat_mat(q) -> np.ndarray:
    from agentic_humanoids.frames import quat_to_mat

    return quat_to_mat(np.asarray(q, dtype=np.float64))


def _slow_down(m: CanonicalMotion, factor: float, prov: Provenance) -> CanonicalMotion:
    if factor is None or abs(float(factor) - 1.0) < 1e-9:
        return m
    from agentic_humanoids.adapter.timescale import time_scale

    prov.extra["slow_down_factor"] = float(factor)
    return time_scale(m, float(factor))


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def _rel(p: Path) -> str:
    """``p`` relative to the repo root when it lies under it, else ``str(p)`` (absolute, outside the repo).

    Lexical comparison first, so a path inside a code snapshot (``AH_ROOT`` = the snapshot, whose ``runs/`` is a symlink
    to the shared outputs) stays ``runs/...`` instead of an absolute path into the snapshot; then the resolved paths
    (symlinked checkouts). A lexical match that climbs out with ``..`` does not count.

    Example:
        >>> _rel(repo_root() / "runs" / "x" / "motion.npz"), _rel(Path("/elsewhere/motion.npz"))
        ('runs/x/motion.npz', '/elsewhere/motion.npz')
    """
    root = repo_root()
    for a, b in ((p, root), (p.resolve(), root.resolve())):
        try:
            r = a.relative_to(b)
        except ValueError:
            continue
        if ".." not in r.parts:
            return str(r)
    return str(p)


def _finish(req: MotionRequest, m_rb: CanonicalMotion, rt: ResolvedTarget, out_dir: Path, prov: Provenance,
            infos: list[CandidateInfo], sel: int | None, st: dict, t0: float, *, save_all: bool = False,
            all_motions: list | None = None) -> MotionResult:  # fmt: skip
    """Place the selected robot_base motion in world, write ``motion.npz`` + ``result.json``, build the result."""
    from .convert import place_motion

    ta = time.time()
    b = rt.base_pose_world
    m_w = place_motion(m_rb, b.pos, b.quat)
    tgt = dict(m_w.target)
    fpw = {"pos": [float(v) for v in b.pos], "quat_wxyz": [float(v) for v in b.quat]}
    if rt.target_free:   # M3: the importer's FK point is nominal, so the motion carries no target (only the robot pose)
        tgt = {"frame_pose_world": fpw, "target_free": True}
    else:
        tgt.update(world=rt.target_world.tolist(), robot_base=rt.target_rb.tolist(), frame_pose_world=fpw)
    pv = dict(m_w.provenance)
    pv["api1"] = {"request_id": req.request_id, "skill_id": prov.skill_id, "seed": prov.seed,
                  "source": prov.extra.get("source"), "selected_index": sel, "arm": rt.side}  # fmt: skip
    m_w = m_w.copy(target=tgt, provenance=_jsonable(pv))
    out_dir.mkdir(parents=True, exist_ok=True)
    path = save_npz(m_w, out_dir / "motion.npz")
    if save_all and all_motions:
        for i, mm in enumerate(all_motions):
            if mm is not None:
                save_npz(place_motion(mm, b.pos, b.quat), out_dir / f"cand_{i}.npz")
    st["save_s"] = time.time() - ta
    st["total_s"] = time.time() - t0
    prov.extra["stage_timings"] = st
    res = MotionResult(request_id=req.request_id, state=JobState.SUCCEEDED, motion_path=_rel(Path(path)),
                       candidates=infos, selected_index=sel,
                       timings=Timings(generation_s=st.get("generation_s"), total_s=st["total_s"]),
                       provenance=Provenance(**_jsonable(prov.model_dump())))  # fmt: skip
    (out_dir / "result.json").write_text(res.model_dump_json(indent=1))
    return res
