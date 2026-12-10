"""Clip sources for the re-grounded reach: API-1 (generation service over localhost HTTP) and a bank fallback.

``Api1Source`` asks the generation service (WS-api1, ``motiongen.service.client.MotionGenClient``) for a
``press_button_stand`` clip toward the *measured-pelvis-frame* target. The stand generator's clip frame is the
request-time ``robot_base`` with a standing pelvis (z = ``stand_pelvis_z``), so the pelvis-frame target is sent as a
``robot_base`` point of a nominal standing robot at the origin. DreamControl's hint is the palm point (``rubber_hand``),
~``palm_to_patch_m`` behind the fingertip contact patch we target, so the request is shifted back along the press
direction by that amount. Errors (``SERVICE_UNAVAILABLE``, ``TIMEOUT``, ``GENERATION_FAILED``...) are kept in
``last_error``; ``FallbackSource`` then tries the next source (e.g. the bank) and records which one served the clip.

Transports (:func:`make_api1_source`, ``api1:`` block of ``configs/orchestrator.yaml``): ``library`` =
:class:`LibraryApi1Client`, API-1's library ``motiongen.api.generate_motion`` in-process (works in the sonic env for
``bank_only`` / ``cache_first``: the 135 bank over the 037 reachable set, ~0.1-0.5 s); ``http`` = ``MotionGenClient``
to the API-1 service (``live`` diffusion, best-of-K ranked by API-1). For E2 (``all_candidates=True``) the request saves
every candidate (``cand_<i>.npz`` next to ``motion.npz``, same host) and each clip carries API-1's per-candidate scores
in ``provenance["api1_candidate"]`` (``score_s1``, ``score_s2``, ``cand_feasible``; higher score = better).

Example:
    >>> from agentic_humanoids.schemas import CanonicalMotion
    >>> from agentic_humanoids.orchestrator.regrounding import ListSource
    >>> class Down:
    ...     name = "api1"; last_error = None
    ...     def candidates(self, tp, side, k, *, seed=None): return []
    >>> fb = FallbackSource([Down(), ListSource([CanonicalMotion.standing(3)])])
    >>> [lbl for _, lbl in fb.candidates(np.zeros(3), "right", 2)], fb.served_by
    (['list:0'], 'list')
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from agentic_humanoids.common.errors import ErrorInfo
from agentic_humanoids.schemas import CanonicalMotion, load_npz

__all__ = ["Api1Source", "FallbackSource", "LibraryApi1Client", "make_api1_source", "with_motion_prompt"]


class Api1Source:
    """Generate a stand-in-place press clip through API-1 (HTTP job service).

    Args:
        client: a ``MotionGenClient`` (or anything with ``generate_motion(dict) -> MotionResult``).
        skill_id: generation skill (default ``press_button_stand``).
        timeout_s: client deadline per request. press_dir_pelvis: assumed press direction for the palm offset.
        left_mirror: serve left-hand targets by mirroring (default; ``False`` = right hand only, the previous behaviour).

    Example:
        >>> class Fake:
        ...     def generate_motion(self, req, timeout_s=None):
        ...         from agentic_humanoids.schemas.api import MotionResult
        ...         return MotionResult(request_id="r", state="FAILED", error={"code": "SERVICE_UNAVAILABLE", "message": "down"})
        >>> s = Api1Source(Fake()); s.candidates(np.array([0.48, -0.16, 0.18]), "right", 1), s.last_error.code.value
        ([], 'SERVICE_UNAVAILABLE')
    """

    name = "api1"

    def __init__(self, client: Any, skill_id: str = "press_button_stand", timeout_s: float = 900.0, num_candidates: int = 4,
                 stand_pelvis_z: float = 0.778, palm_to_patch_m: float = 0.17, press_dir_pelvis: Sequence[float] = (1.0, 0.0, 0.0),
                 mode: str | None = None, left_mirror: bool = True, ik_postpass: bool | None = None) -> None:  # fmt: skip
        self.client, self.skill_id, self.timeout_s, self.k = client, skill_id, timeout_s, num_candidates
        self.z, self.off, self.d = stand_pelvis_z, palm_to_patch_m, np.asarray(press_dir_pelvis, dtype=np.float64)
        self.mode = mode
        self.ik_postpass = ik_postpass  # None = API-1's default; False = the generated clip without the arm-IK pass
        self.prompt: str | None = None  # the agent's text for the sampler (:meth:`with_prompt`), sent as options.prompt
        self.left_mirror = bool(left_mirror)
        self.last_error: ErrorInfo | None = None
        self.last_result: Any = None

    @property
    def takes_prompt(self) -> bool:
        """True when this source generates live (``mode`` live / cache_first / unset): only then can API-1 honour a
        request prompt (the bank holds clips sampled with the skill's own text).

        Example:
            >>> Api1Source(None, mode="live").takes_prompt, Api1Source(None, mode="bank_only").takes_prompt
            (True, False)
        """
        return self.mode != "bank_only"

    def with_prompt(self, prompt: str | None) -> Api1Source:
        """A copy of this source (same client) whose requests carry ``options.prompt``; ``self`` is unchanged.

        Example:
            >>> s = Api1Source(None, mode="live"); p = s.with_prompt("a person stands in place, touches a small object")
            >>> p.request_for([0.48, -0.16, 0.18], 0)["options"], s.prompt is None
            ({'mode': 'live', 'prompt': 'a person stands in place, touches a small object'}, True)
        """
        import copy

        out = copy.copy(self)
        out.prompt = prompt or None
        return out

    def request_for(self, target_pelvis, seed: int | None, k: int | None = None, save_candidates: bool = False,
                    side: str = "right") -> dict[str, Any]:  # fmt: skip
        """The API-1 request dict for a pelvis-frame contact-patch target (``options.mode`` when a mode is set).

        ``side="left"`` (left-hand press): the request is for the MIRRORED target ``(x, -y, z)``, i.e. what API-2 sends to
        the right-handed generator before mirroring the clip back (:meth:`candidates`); eval's stored sets for left-hand
        cells use this request.

        Example:
            >>> Api1Source(None).request_for([0.48, -0.16, 0.18], 0)["target"]["position"]
            [0.31, -0.16, 0.958]
            >>> Api1Source(None).request_for([0.48, 0.16, 0.18], 0, side="left")["target"]["position"]
            [0.31, -0.16, 0.958]
            >>> Api1Source(None, mode="bank_only").request_for([0.48, -0.16, 0.18], 0, k=8, save_candidates=True)["options"]
            {'mode': 'bank_only', 'save_candidates': True}
        """
        t = np.asarray(target_pelvis, dtype=np.float64).copy()
        if side == "left":
            t[1] = -t[1]
        p = t - self.off * self.d + np.array([0.0, 0.0, self.z])
        req: dict[str, Any] = {"skill_id": self.skill_id, "seed": seed, "num_candidates": int(k or self.k),
                               "target": {"position": [round(float(x), 4) for x in p], "frame": "robot_base",
                                          "frame_pose_world": {"pos": [0.0, 0.0, 0.0], "quat_wxyz": [1.0, 0.0, 0.0, 0.0]}}}  # fmt: skip
        opts = ({"mode": self.mode} if self.mode else {}) | ({"save_candidates": True} if save_candidates else {})
        if self.prompt and self.takes_prompt:
            opts["prompt"] = self.prompt
        if self.ik_postpass is not None:
            opts["ik_postpass"] = bool(self.ik_postpass)
        if opts:
            req["options"] = opts
        return req

    def candidates(self, target_pelvis, side, k, *, seed=None, all_candidates: bool = False, **kw) -> list[tuple[CanonicalMotion, str]]:
        """Generated clip(s) for the pelvis-frame target, or ``[]`` (``last_error`` set).

        Default: API-1's selected (best-of-K) clip ``[(motion, "api1:<job>")]``. ``all_candidates=True`` (E2): every
        candidate API-1 saved, in index order, labelled ``api1:<job>#<i>``, each with ``provenance["api1_candidate"]``.
        The stand-in-place generator is right-handed: ``side="left"`` (with ``left_mirror``, the default) requests the
        mirrored target and mirrors every right-hand clip back (``provenance["left_mirror"]``); a clip that is already
        left-handed (API-1 mirrored it itself) is used as is. ``left_mirror=False``: ``[]`` for the left hand (previous).

        Example:
            >>> Api1Source(None, left_mirror=False).candidates(np.zeros(3), "left", 1)
            []
        """
        if side == "left":
            if not self.left_mirror:
                return []
            from agentic_humanoids.orchestrator.left_hand import mirror_clip_to

            tm = np.asarray(target_pelvis, dtype=np.float64).copy()
            tm[1] = -tm[1]
            out = self.candidates(tm, "right", k, seed=seed, all_candidates=all_candidates, **kw)
            return [(mirror_clip_to(m, "left", target_pelvis_mirrored=tm), lab) for m, lab in out]
        if side != "right":
            return []
        res = self.client.generate_motion(self.request_for(target_pelvis, seed, k if all_candidates else None, all_candidates),
                                          timeout_s=self.timeout_s)  # fmt: skip
        self.last_result = res
        if getattr(res, "error", None) is not None or not getattr(res, "motion_path", None):
            self.last_error = res.error
            return []
        from agentic_humanoids.motiongen.service.client import local_motion_path

        job = getattr(res, "job_id", None) or res.request_id
        infos = {int(c.index): c for c in (getattr(res, "candidates", None) or [])}
        try:
            main = local_motion_path(res)
            if not all_candidates:
                m = load_npz(main)
                sel = getattr(res, "selected_index", None)
                out = [(self._tag(m, infos.get(sel), sel), f"api1:{job}")]
            else:
                srv = ((getattr(res, "provenance", None) and res.provenance.extra) or {}).get("server_motion_path")
                d = Path(srv).parent if srv else Path(main).parent
                files = sorted(d.glob("cand_*.npz"), key=lambda f: int(f.stem.split("_")[1]))
                out = [(self._tag(load_npz(f), infos.get(int(f.stem.split("_")[1])), int(f.stem.split("_")[1])),
                        f"api1:{job}#{int(f.stem.split('_')[1])}") for f in files]  # fmt: skip
                if not out:  # a mode that keeps one clip (bank_only / cache hit): candidate 0 = the selected clip
                    out = [(self._tag(load_npz(main), infos.get(getattr(res, "selected_index", None)), 0), f"api1:{job}#0")]
        except Exception as e:  # noqa: BLE001
            from agentic_humanoids.common.errors import generation_failed

            self.last_error = generation_failed(f"API-1 motion unreadable: {e}", stage="generation")
            return []
        self.last_error = None
        return out

    @staticmethod
    def _tag(m: CanonicalMotion, info: Any, index: int | None) -> CanonicalMotion:
        """Attach API-1's per-candidate scores (E2: higher = better) to the clip's provenance."""
        met = dict(getattr(info, "metrics", None) or {})
        tag = {"index": index, "score_s1": met.get("score_s1"), "score_s2": met.get("score_s2"),
               "cand_feasible": met.get("cand_feasible", getattr(info, "valid", None)), "score_131": getattr(info, "score", None)}  # fmt: skip
        return m.copy(provenance=dict(m.provenance) | {"api1_candidate": tag})


class FallbackSource:
    """Try sources in order; ``served_by`` / ``errors`` record what happened.

    Example:
        >>> FallbackSource([]).name
        'fallback'
    """

    name = "fallback"

    def __init__(self, sources: Sequence[Any]) -> None:
        self.sources = list(sources)
        self.served_by: str | None = None
        self.errors: list[dict[str, Any]] = []
        self.last_error: ErrorInfo | None = None

    def candidates(self, target_pelvis, side, k, *, seed=None, **kw):
        """Candidates of the first source that returns any (``served_by`` names it; ``errors`` lists the ones that failed).

        Example:
            >>> from agentic_humanoids.orchestrator.regrounding import ListSource
            >>> from agentic_humanoids.schemas import CanonicalMotion
            >>> fb = FallbackSource([ListSource([]), ListSource([CanonicalMotion.standing(3)])])
            >>> [lab for _, lab in fb.candidates(np.zeros(3), "right", 2)], fb.served_by, fb.errors
            (['list:0'], 'list', [{'source': 'list', 'error': None}])
        """
        self.served_by, self.errors, self.last_error = None, [], None
        for s in self.sources:
            out = s.candidates(target_pelvis, side, k, seed=seed, **kw)
            if out:
                self.served_by = s.name
                return out
            err = getattr(s, "last_error", None)
            self.last_error = err or self.last_error
            self.errors.append({"source": s.name, "error": None if err is None else err.code.value})
        return []


def with_motion_prompt(source: Any, fallbacks: dict[str, Any] | None, prompt: Any) -> tuple[Any, dict[str, Any] | None, dict[str, Any] | None]:
    """Route the agent's ``motion_prompt`` (``SkillRequest.options``) to the API-1 source that generates live.

    Returns ``(source, fallbacks, record)``; ``record`` is ``None`` without a prompt, else ``{"prompt", "applied",
    "reason"}``. Applied when the primary source is a live :class:`Api1Source` (also inside a ``MirroredSource``), or
    when an escalation source is: that one becomes the primary source, because a bank clip cannot follow the text. A
    prompt no source can honour is recorded as not applied and the sources are returned unchanged.

    Example:
        >>> live, bank = Api1Source(None, mode="live"), Api1Source(None, mode="bank_only")
        >>> s, fb, rec = with_motion_prompt(live, None, "a person stands in place, touches a small object")
        >>> s.prompt, live.prompt, rec["applied"]
        ('a person stands in place, touches a small object', None, True)
        >>> with_motion_prompt(bank, None, "wave")[2]["reason"]
        'motion source cannot generate from text (needs motion.source=api1 with live generation)'
        >>> with_motion_prompt(bank, None, None)[2] is None
        True
    """
    if not prompt:
        return source, fallbacks, None
    text = " ".join(str(prompt).split())

    def live(s: Any) -> Any:  # the same source with the prompt, or None when it cannot take one
        inner = getattr(s, "inner", None)  # MirroredSource
        if isinstance(inner, Api1Source) and inner.takes_prompt:
            return type(s)(inner.with_prompt(text))
        return s.with_prompt(text) if isinstance(s, Api1Source) and s.takes_prompt else None

    primary = live(source)
    if primary is not None:
        return primary, fallbacks, {"prompt": text, "applied": True, "reason": "primary source generates live"}
    for name, fb in (fallbacks or {}).items():
        promoted = live(fb)
        if promoted is not None:
            return promoted, None, {"prompt": text, "applied": True, "reason": f"escalation source {name} made primary"}
    return source, fallbacks, {"prompt": text, "applied": False,
                               "reason": "motion source cannot generate from text (needs motion.source=api1 with live generation)"}  # fmt: skip


class LibraryApi1Client:
    """API-1 in-process: ``motiongen.api.generate_motion`` (the library WS-api1 wraps), same ``generate_motion`` shape as
    ``MotionGenClient``. In the sonic env only ``bank_only`` / ``cache_first`` work (``live`` diffusion needs the trajgen
    env: use the ``http`` transport); a ``live`` request without jax answers ``SERVICE_UNAVAILABLE``.

    Example (CPU; the 037 gate answers before any model or bank is touched):
        >>> r = LibraryApi1Client().generate_motion({"skill_id": "press_button_stand", "options": {"mode": "bank_only"},
        ...     "target": {"position": [0.30, -0.2, 1.6], "frame": "robot_base", "frame_pose_world": {"pos": [0, 0, 0]}}})
        >>> r.state.value, r.error.code.value
        ('FAILED', 'TARGET_UNREACHABLE')
    """

    def generate_motion(self, req: dict[str, Any], timeout_s: float | None = None) -> Any:
        """Run one API-1 request in this process (never raises; ``timeout_s`` is ignored in-process).

        Example:
            >>> callable(LibraryApi1Client().generate_motion)
            True
        """
        import importlib.util

        from agentic_humanoids.motiongen.api import generate_motion
        from agentic_humanoids.schemas.api import MotionResult

        mode = (req.get("options") or {}).get("mode", "live")
        if mode == "live" and importlib.util.find_spec("jax") is None:
            return MotionResult(request_id=str(req.get("request_id", "api1-library")), state="FAILED",
                                error={"code": "SERVICE_UNAVAILABLE", "message": "live API-1 generation needs the trajgen env "
                                       "(jax/torch): set api1.transport=http and run the API-1 service", "stage": "generation"})  # fmt: skip
        return generate_motion(req)


def make_api1_source(cfg: Any, client: Any = None) -> Api1Source | None:
    """The API-1 source of the ``api1:`` config block (None when ``api1.enabled`` is false).

    ``client`` (e.g. a ``MotionGenClient``) overrides the configured transport.

    Example:
        >>> from agentic_humanoids.orchestrator.config import load_orchestrator_config
        >>> s = make_api1_source(load_orchestrator_config()); type(s.client).__name__, s.mode, s.off
        ('LibraryApi1Client', 'bank_only', 0.172)
        >>> make_api1_source(load_orchestrator_config(["api1.enabled=false"])) is None
        True
    """
    a = cfg.api1
    if not a.enabled:
        return None
    if client is None:
        if a.transport == "http":
            from agentic_humanoids.motiongen.service.client import MotionGenClient

            client = MotionGenClient(base_url=a.url) if a.url else MotionGenClient()
        else:
            client = LibraryApi1Client()
    return Api1Source(client, timeout_s=a.timeout_s, num_candidates=a.num_candidates, palm_to_patch_m=a.palm_to_patch_m, mode=a.mode,
                      ik_postpass=a.ik_postpass)
