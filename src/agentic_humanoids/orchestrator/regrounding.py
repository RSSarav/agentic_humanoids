"""Closed-loop target re-grounding (issue 139): plan a stand-in-place press reach in the *measured* pelvis frame.

SONIC (mode 0) reads no root position, so the robot's pelvis drifts away from where an open-loop reference assumes it
is. Joint tracking is good pelvis-relatively (~12-37 mm), so we (1) measure the pelvis pose (``gt`` = simulator state,
``perception`` = injected estimator, ``nominal`` = the request-time ``robot_base`` + clip pelvis height, i.e. open loop),
(2) express the commanded contact point (button face + penetration along the press direction) in that pelvis frame,
(3) take a press clip (bank or API-1), (4) re-solve the arm with the target-correcting IK (issue 130) so the hand's
*front contact patch* lands on the target, (5) predict the contact in world and reject with ``TARGET_UNREACHABLE``
when the predicted error exceeds ``max_contact_error_m`` (30 mm), (6) add the contact dwell.

Reaching high buttons (``reach:`` config): when every bank candidate needs more than ``ik_max_correction_m`` (25 cm) or
fails the posture gate, :func:`plan_press_reach` escalates through ``reach.escalation`` (given ``fallbacks``):
``ext_radius`` = the same candidates with the 0.30 m radius that passed G2A, ``api1`` = API-1's clip for the target
(:mod:`.sources`). Every step is logged in ``ReachPlan.escalation``. :func:`workspace_verdict` classifies a target with
the 037 reachable set (``button_reachability``) so out-of-workspace targets are reported, never executed.
Posture gate (issue 140): a plan whose IK moves any arm joint more than ``max_arm_correction_rad`` is rejected
(``contorted_ik``: the too-close stop of the API-3 run that SONIC could not follow needed 1.99 rad).
Clearance (reach lead-in fix): on the way to the pre-press point the hand's front stays ``press.clearance_m`` behind the
face plane (:func:`~.clearance.enforce_clearance`; ``ik.clearance`` in the plan report). Late re-grounding: after the
whole-body lead-in, :func:`refit_plan` / :meth:`ReGrounder.replan` re-fit the *same* source clip at the re-measured pelvis
(no new generation request), falling back to a full plan there.

Example (pure numpy; synthetic standing clip whose right arm sweeps forward):
    >>> import numpy as np
    >>> from agentic_humanoids.schemas import CanonicalMotion, Phase
    >>> from agentic_humanoids.orchestrator.config import load_orchestrator_config
    >>> m = CanonicalMotion.standing(60); m.q[:, 22] = -1.2 * np.sin(np.linspace(0, np.pi / 2, 60))
    >>> m = m.copy(contact_frame=40, end_effector="right_rubber_hand", phases=[Phase("reach", 10, 40), Phase("contact", 40, 41)])
    >>> src = ListSource([m])
    >>> P = Pose([0.0, 0.0, 0.76])
    >>> from agentic_humanoids.orchestrator.press_clip import press_frame
    >>> pf = press_frame(m, "right", [1, 0, 0])                                # deepest hand front near the contact
    >>> nominal_hand = to_world(P, contact_patch_for(m, "right", [1, 0, 0], frame=pf).centroid)
    >>> face = nominal_hand + [0.03 - 0.0175, -0.02, 0.02]                  # button ~3 cm off the clip's contact point
    >>> plan = plan_press_reach(face, [1, 0, 0], P, src, load_orchestrator_config())
    >>> plan.ok, plan.predicted_error_m < 0.005
    (True, True)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, Sequence

import numpy as np

from agentic_humanoids.common.errors import ErrorInfo, invalid_request, no_feasible_candidate, target_unreachable
from agentic_humanoids.frames import Pose, quat_from_yaw, quat_to_mat, quat_yaw
from agentic_humanoids.orchestrator.config import OrchestratorConfig
from agentic_humanoids.orchestrator.geometry import (
    ContactPatch, contact_patch, load_hand_vertices_cached, robot_base_pose, to_pelvis, to_world,
)  # fmt: skip
from agentic_humanoids.orchestrator.motion_ops import add_dwell
from agentic_humanoids.orchestrator.press_clip import insert_press_stroke, press_frame, with_press_frame
from agentic_humanoids.schemas import CanonicalMotion

__all__ = [
    "ReachPlan", "MotionSource", "ListSource", "BankSource", "plan_press_reach", "contact_patch_for", "nominal_pelvis",
    "PoseProvider", "ReGrounder", "Pose", "to_world", "workspace_verdict", "refit_plan",
]

_IK_CFG_CACHE: dict[float, Any] = {}
#: sources that return the same clips for every seed (regenerating cannot help)
DETERMINISTIC_SOURCES = ("bank", "list")


class MotionSource(Protocol):
    """Anything that returns candidate press clips for a pelvis-frame target (bank, API-1 client, fixed list).

    Example:
        >>> ListSource([]).name, BankSource.name
        ('list', 'bank')
    """

    name: str

    def candidates(self, target_pelvis: np.ndarray, side: str, k: int, *, seed: int | None = None, **kw) -> list[tuple[CanonicalMotion, str]]:
        """Return up to ``k`` ``(motion, label)`` pairs, best first (``kw``: ``press_dir`` (pelvis frame), ``all_candidates``).

        Example:
            >>> ListSource([]).candidates(np.zeros(3), "right", 3)
            []
        """
        ...


class ListSource:
    """Fixed list of clips (tests, replays).

    Example:
        >>> from agentic_humanoids.schemas import CanonicalMotion
        >>> len(ListSource([CanonicalMotion.standing(3)]).candidates(np.zeros(3), "right", 5))
        1
    """

    name = "list"

    def __init__(self, motions: Sequence[CanonicalMotion]) -> None:
        self.motions = list(motions)

    def candidates(self, target_pelvis, side, k, *, seed=None, **kw):
        """The first ``k`` clips, labelled ``list:<i>`` (target, side and seed are ignored).

        Example:
            >>> from agentic_humanoids.schemas import CanonicalMotion
            >>> [lab for _, lab in ListSource([CanonicalMotion.standing(3)] * 3).candidates(np.zeros(3), "right", 2)]
            ['list:0', 'list:1']
        """
        return [(m, f"list:{i}") for i, m in enumerate(self.motions[:k])]


class BankSource:
    """Nearest-contact clips from a :class:`~agentic_humanoids.orchestrator.motion_bank.MotionBank`.

    Example:
        >>> BankSource.name
        'bank'
    """

    name = "bank"

    def __init__(self, bank) -> None:
        self.bank = bank

    def candidates(self, target_pelvis, side, k, *, seed=None, **kw):
        """The ``k`` clips whose contact patch is nearest the pelvis-frame target, labelled ``bank:<clip>`` (seed ignored).

        Example:
            >>> import tempfile
            >>> from agentic_humanoids.schemas import CanonicalMotion, save_npz
            >>> from agentic_humanoids.orchestrator.motion_bank import MotionBank
            >>> d = tempfile.mkdtemp(); _ = save_npz(CanonicalMotion.standing(10).copy(contact_frame=5), f"{d}/a.npz")
            >>> [lab for _, lab in BankSource(MotionBank(d)).candidates(np.array([0.3, -0.2, 0.1]), "right", 3)]
            ['bank:a']
        """
        return [(self.bank.load(e), f"bank:{e['name']}") for e in self.bank.nearest(target_pelvis, k=k, side=side)]


@dataclass
class ReachPlan:
    """Result of :func:`plan_press_reach` (JSON view: :meth:`report`).

    Attributes:
        motion: the corrected clip with dwell (None if planning failed before a clip existed).
        pelvis_pose: pelvis pose the plan was expressed in (measured / nominal / estimated).
        target_world: commanded contact point (face + penetration * press_dir).
        predicted_contact_world: hand contact-patch centroid at the contact frame if the pelvis stays at ``pelvis_pose``.
        predicted_error_m: ``|predicted - target|``; error: ``TARGET_UNREACHABLE`` / ``NO_FEASIBLE_CANDIDATE`` / ...
        raw_motion: the source clip before press-frame / IK / stroke edits (what :func:`refit_plan` re-fits).
        refit: set by :meth:`ReGrounder.replan` (``{"ok": bool, "reason": ...}``); None for a first plan.

    Example:
        >>> p = ReachPlan(None, "right", Pose([0, 0, 0.78]), np.array([0.5, -0.2, 1.0]), np.array([0.5, -0.2, 0.22]), np.array([1.0, 0, 0]))
        >>> p.ok, p.report()["target_pelvis"], p.report()["predicted_error_mm"]
        (False, [0.5, -0.2, 0.22], None)
    """

    motion: CanonicalMotion | None
    side: str
    pelvis_pose: Pose
    target_world: np.ndarray
    target_pelvis: np.ndarray
    press_dir_world: np.ndarray
    tip_local: np.ndarray | None = None
    predicted_contact_world: np.ndarray | None = None
    predicted_error_m: float = float("inf")
    pre_ik_error_m: float = float("inf")
    source: str = ""
    ik_report: dict[str, Any] = field(default_factory=dict)
    error: ErrorInfo | None = None
    plan_s: float = 0.0
    tried: list[dict[str, Any]] = field(default_factory=list)
    radius_m: float | None = None
    escalation: list[dict[str, Any]] = field(default_factory=list)
    candidate: dict[str, Any] | None = None
    raw_motion: CanonicalMotion | None = None
    refit: dict[str, Any] | None = None

    @property
    def ok(self) -> bool:
        """True when a clip exists and no error was set.

        Example:
            >>> ReachPlan(None, "right", Pose(), np.zeros(3), np.zeros(3), np.array([1.0, 0, 0])).ok
            False
        """
        return self.motion is not None and self.error is None

    def report(self) -> dict[str, Any]:
        """JSON-serialisable summary.

        Example:
            >>> sorted(ReachPlan(None, "right", Pose(), np.zeros(3), np.zeros(3), np.ones(3)).report())[:4]
            ['candidate', 'error', 'escalation', 'ik']
        """
        f = lambda a: None if a is None else [round(float(x), 5) for x in np.asarray(a).reshape(-1)]  # noqa: E731
        return {
            "ok": self.ok, "side": self.side, "source": self.source, "pelvis_pos": f(self.pelvis_pose.pos),
            "pelvis_quat": f(self.pelvis_pose.quat), "target_world": f(self.target_world), "target_pelvis": f(self.target_pelvis),
            "press_dir_world": f(self.press_dir_world), "tip_local": f(self.tip_local),
            "predicted_contact_world": f(self.predicted_contact_world),
            "predicted_error_mm": None if not np.isfinite(self.predicted_error_m) else round(1000 * self.predicted_error_m, 2),
            "pre_ik_error_mm": None if not np.isfinite(self.pre_ik_error_m) else round(1000 * self.pre_ik_error_m, 2),
            "plan_s": round(self.plan_s, 4), "tried": self.tried, "radius_m": self.radius_m, "escalation": self.escalation,
            "candidate": self.candidate,
            "ik": {k: v for k, v in self.ik_report.items() if k in ("status", "delta_m", "residual_m", "iters", "solve_s",
                                                                       "max_abs_correction_rad", "limits_ok", "clearance")},
            "error": None if self.error is None else self.error.model_dump(mode="json"),
        }  # fmt: skip


def _ik_cfg(max_corr: float):
    if max_corr not in _IK_CFG_CACHE:
        from agentic_humanoids.motiongen.ik.config import load_ik_config

        _IK_CFG_CACHE[max_corr] = load_ik_config([f"ik.max_correction_m={max_corr}"])
    return _IK_CFG_CACHE[max_corr]


def contact_patch_for(m: CanonicalMotion, side: str, press_dir_pelvis, depth_m: float = 0.01, frame: int | None = None) -> ContactPatch:
    """Hand contact patch (pelvis frame) of ``m`` at its contact frame for a pelvis-frame press direction.

    Example:
        >>> from agentic_humanoids.schemas import CanonicalMotion
        >>> cp = contact_patch_for(CanonicalMotion.standing(3).copy(contact_frame=1), "right", [1, 0, 0])
        >>> cp.centroid.shape, cp.n_vertices > 0
        ((3,), True)
    """
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain

    c = int(m.contact_frame if frame is None else frame)
    wp, wr = ArmChain(side, (0.0, 0.0, 0.0)).tip_pos_rot(np.asarray(m.q[c : c + 1], dtype=np.float64))
    return contact_patch(wp[0], wr[0], press_dir_pelvis, load_hand_vertices_cached(side), depth_m)


def nominal_pelvis(robot_base_at_request: Pose, motion_root_z: float) -> Pose:
    """Open-loop pelvis assumption: the request-time ``robot_base`` lifted to the clip's pelvis height (upright).

    Example:
        >>> nominal_pelvis(Pose([1, 0, 0]), 0.778).pos.tolist()
        [1.0, 0.0, 0.778]
    """
    return Pose([robot_base_at_request.pos[0], robot_base_at_request.pos[1], motion_root_z], robot_base_at_request.quat)


def _fit_candidate(m: CanonicalMotion, label: str, side: str, pelvis: Pose, tw: np.ndarray, d_w: np.ndarray,
                   cfg: OrchestratorConfig, radius_m: float | None = None) -> ReachPlan:  # fmt: skip
    from agentic_humanoids.motiongen.ik.correct import correct_motion

    rc, pc = cfg.regrounding, cfg.press
    radius = float(rc.ik_max_correction_m if radius_m is None else radius_m)
    rot = quat_to_mat(pelvis.quat)
    dp = rot.T @ d_w
    tp = to_pelvis(pelvis, tw)
    plan = ReachPlan(None, side, pelvis, tw, tp, d_w, source=label, radius_m=radius, raw_motion=m)
    if m.contact_frame is None:
        plan.error = invalid_request(f"clip {label} has no contact_frame", stage="orchestrator")
        return plan
    if (m.provenance or {}).get("source") == "ik_reach":  # C5: by construction the hand is on the target at contact_frame
        c_star = int(m.contact_frame)
    else:  # DreamControl: the fingers are deepest before grab_idx (see press_clip)
        c_star = press_frame(m, side, dp, pc.search_before_frames, pc.search_after_frames)
    m = with_press_frame(m, c_star, pc.ik_ramp_frames)
    t_pre = tp - pc.standoff_m * dp  # the DreamControl reach goes to the pre-press point; the stroke does the press
    cp = contact_patch_for(m, side, dp, pc.patch_depth_m)
    plan.pre_ik_error_m = float(np.linalg.norm(cp.centroid - t_pre))
    cur, rep = m, {"status": "skipped"}
    if rc.ik_postpass:
        for _ in range(rc.ik_patch_iters):
            res = correct_motion(m, t_pre, cfg=_ik_cfg(radius), arm=side, tip=tuple(cp.tip_local.tolist()),
                                 check_workspace=False)  # fmt: skip
            rep = res.report
            reason = (res.error.detail or {}).get("reason") if res.error is not None else None
            if reason == "TARGET_CORRECTION_TOO_LARGE" or (res.error is not None and reason != "ik_residual_above_tol"):
                plan.error, plan.ik_report = res.error, rep
                return plan
            cur = res.motion
            cp = contact_patch_for(cur, side, dp, pc.patch_depth_m)
        mac = rep.get("max_abs_correction_rad")
        if mac is not None and float(mac) > rc.max_arm_correction_rad:  # contorted posture SONIC does not follow (140)
            plan.error = target_unreachable(
                f"arm IK changes a joint by {float(mac):.2f} rad > {rc.max_arm_correction_rad:.2f} rad (contorted posture)",
                stage="orchestrator", detail={"reason": "contorted_ik", "max_abs_correction_rad": float(mac)})
            plan.ik_report, plan.motion = rep, cur
            return plan
        cur, stroke = insert_press_stroke(cur, side, cp.tip_local, tp, dp, standoff_m=pc.standoff_m, settle_s=pc.settle_s,
                                          speed_mps=pc.stroke_speed_mps, dwell_s=pc.dwell_s, retract_s=pc.retract_s)  # fmt: skip
        rep = dict(rep) | {"stroke": stroke}
        if pc.clearance_m > 0:  # reach lead-in fix (c): approach the cap only along the press normal (the stroke)
            from agentic_humanoids.orchestrator.clearance import enforce_clearance, stroke_lateral_max

            cur, clr = enforce_clearance(cur, side, cp.tip_local, tp - pc.penetration_m * dp, dp, pc.clearance_m,
                                         int(stroke["pre_press_frame"]))  # fmt: skip
            lat = stroke_lateral_max(cur, side, cp.tip_local, tp, dp)
            rep["clearance"] = clr | {"stroke_lateral_max_m": None if lat is None else round(lat, 5)}
            if not clr["ok"]:
                plan.error = target_unreachable(
                    f"hand path comes within {1000 * clr['min_after_m']:.0f} mm of the face plane before the pre-press point "
                    f"(required {1000 * clr['effective_m']:.0f} mm)", stage="orchestrator",
                    detail={"reason": "clearance", "clearance": clr})  # fmt: skip
                plan.ik_report, plan.motion = rep, cur
                return plan
        cp = contact_patch_for(cur, side, dp, pc.patch_depth_m)
    pred = to_world(pelvis, cp.centroid)
    plan.tip_local, plan.predicted_contact_world, plan.ik_report = cp.tip_local, pred, rep
    plan.predicted_error_m = float(np.linalg.norm(pred - tw))
    if plan.predicted_error_m > rc.max_contact_error_m:
        plan.error = target_unreachable(
            f"predicted contact error {1000 * plan.predicted_error_m:.1f} mm > {1000 * rc.max_contact_error_m:.0f} mm",
            stage="orchestrator", detail={"reason": "predicted_contact_error", "predicted_error_m": plan.predicted_error_m})
        plan.motion = cur
        return plan
    prov = dict(cur.provenance)
    prov["regrounding"] = {"source": label, "pose_source": rc.pose_source, "ik_postpass": rc.ik_postpass, "press_frame": c_star,
                           "target_pelvis": tp.tolist(), "predicted_error_m": plan.predicted_error_m}  # fmt: skip
    plan.motion = cur.copy(provenance=prov) if rc.ik_postpass else add_dwell(cur.copy(provenance=prov), pc.dwell_s)
    return plan


def _reason(p: ReachPlan) -> str | None:
    return None if p.error is None else (p.error.detail or {}).get("reason", p.error.code.value)


def _plan_from(source: MotionSource, side: str, pelvis: Pose, tw, tp, d_w, cfg: OrchestratorConfig, *, seed, radius_m: float,
               k: int) -> tuple[ReachPlan | None, list[dict[str, Any]]]:  # fmt: skip
    """Fit up to ``k`` candidates of ``source`` (stop at the first that passes); returns the best plan + the tried log."""
    dp = quat_to_mat(pelvis.quat).T @ d_w
    best: ReachPlan | None = None
    tried: list[dict[str, Any]] = []
    for m, label in source.candidates(tp, side, k, seed=seed, press_dir=dp):
        p = _fit_candidate(m, label, side, pelvis, tw, d_w, cfg, radius_m)
        tried.append({"source": label, "radius_m": radius_m, "pre_ik_error_mm": round(1000 * p.pre_ik_error_m, 1),
                      "predicted_error_mm": None if not np.isfinite(p.predicted_error_m) else round(1000 * p.predicted_error_m, 2),
                      "error": None if p.error is None else p.error.code.value, "reason": _reason(p)})  # fmt: skip
        if p.ok:
            return p, tried
        if best is None or p.predicted_error_m < best.predicted_error_m:
            best = p
    return best, tried


def _candidate_plan(source: MotionSource, side: str, pelvis: Pose, tw, tp, d_w, cfg: OrchestratorConfig, *, seed,
                    candidate: tuple[int, int]) -> ReachPlan:  # fmt: skip
    """E2 (151): fit exactly candidate ``i`` of ``K`` (no fallback, no escalation) and attach its scores."""
    i, k = int(candidate[0]), int(candidate[1])
    dp = quat_to_mat(pelvis.quat).T @ d_w
    cands = source.candidates(tp, side, k, seed=seed, press_dir=dp, all_candidates=True)
    info: dict[str, Any] = {"candidate_index": i, "num_candidates": k, "available": len(cands), "source": getattr(source, "name", "")}
    idx = [(m_.provenance.get("api1_candidate") or {}).get("index") for m_, _ in cands]
    by_api1 = cfg.regrounding.candidate_match == "api1_index" and any(x is not None for x in idx)
    if by_api1:  # API-1 writes no file for a dropped candidate: match API-1's own index, not the position (eval request)
        pos = next((j for j, x in enumerate(idx) if x is not None and int(x) == i), None)
        info["match"] = "api1_index"
        if pos is None:
            p = ReachPlan(None, side, pelvis, tw, tp, d_w, radius_m=cfg.regrounding.ik_max_correction_m,
                          error=no_feasible_candidate(f"API-1 candidate {i} is not among the {len(cands)} returned (indices "
                                                      f"{[x for x in idx if x is not None]})", stage="generation",
                                                      detail={"reason": "candidate_missing", "available": len(cands)}))  # fmt: skip
            p.candidate = info | {"cand_feasible": False, "score_s1": None, "score_s2": None}
            return p
        i_pos = pos
    elif i >= len(cands):
        err = getattr(source, "last_error", None) or no_feasible_candidate(
            f"candidate_index {i} >= {len(cands)} candidates returned by '{getattr(source, 'name', '')}'", stage="generation",
            detail={"reason": "candidate_index_out_of_range", "available": len(cands)})
        p = ReachPlan(None, side, pelvis, tw, tp, d_w, error=err, radius_m=cfg.regrounding.ik_max_correction_m)
        p.candidate = info | {"cand_feasible": False, "score_s1": None, "score_s2": None}
        return p
    else:
        i_pos = i
    m, label = cands[i_pos]
    p = _fit_candidate(m, label, side, pelvis, tw, d_w, cfg)
    api = dict(m.provenance.get("api1_candidate") or {})
    p.tried = [{"source": label, "radius_m": p.radius_m, "pre_ik_error_mm": round(1000 * p.pre_ik_error_m, 1),
                "error": None if p.error is None else p.error.code.value, "reason": _reason(p)}]  # fmt: skip
    s2 = -float(p.pre_ik_error_m) if np.isfinite(p.pre_ik_error_m) else None  # higher = better (eval E2 direction)
    p.candidate = info | {"label": label, "cand_feasible": bool(p.ok), "score_s1": api.get("score_s1"),
                          "score_s2": s2, "score_s2_source": "orchestrator pre-IK contact error (m), negated",
                          "api1_score_s2": api.get("score_s2"), "api1_cand_feasible": api.get("cand_feasible")}  # fmt: skip
    return p


def plan_press_reach(face_world, press_dir_world, pelvis: Pose, source: MotionSource, cfg: OrchestratorConfig,
                     *, seed: int | None = None, fallbacks: dict[str, Any] | None = None,
                     candidate: tuple[int, int] | None = None, side: str | None = None) -> ReachPlan:  # fmt: skip
    """Plan one stand-in-place press in the frame of ``pelvis`` (see module docstring).

    Args:
        face_world: (3,) button cap rest-face centre (world).
        press_dir_world: (3,) unit press direction (into the wall).
        pelvis: pelvis pose to plan in (measured for C3, :func:`nominal_pelvis` for open loop).
        source: clip provider; cfg: orchestrator config; seed: forwarded to generating sources.
        fallbacks: escalation sources (``{"api1": Api1Source | None}``); None = no escalation (bank radius only).
        candidate: ``(index, K)``: E2 mode, plan exactly that candidate of ``K`` (no fallback, no escalation).
        side: pressing hand (``right`` | ``left``, decided by the caller once per request, e.g.
            :func:`~.left_hand.press_hand`); None = the rule here: left when ``press.allow_left_mirror`` and the target's
            pelvis-frame y > ``press.left_min_y_m``. A left plan needs a source that serves left clips
            (:class:`~.left_hand.MirroredSource`).

    Returns:
        :class:`ReachPlan` (``error`` set instead of raising).

    Example:
        >>> from agentic_humanoids.orchestrator.config import load_orchestrator_config
        >>> plan_press_reach([0.5, 0, 1.0], [1, 0, 0], Pose([0, 0, 0.76]), ListSource([]), load_orchestrator_config()).error.code.value
        'NO_FEASIBLE_CANDIDATE'
    """
    t0 = time.time()
    d_w = np.asarray(press_dir_world, dtype=np.float64)
    d_w = d_w / max(np.linalg.norm(d_w), 1e-12)
    face = np.asarray(face_world, dtype=np.float64).reshape(3)
    tw = face + cfg.press.penetration_m * d_w
    tp = to_pelvis(pelvis, tw)
    if side is None:
        side = "left" if (cfg.press.allow_left_mirror and tp[1] > float(cfg.press.left_min_y_m)) else "right"
    rc = cfg.regrounding
    if candidate is not None:
        best = _candidate_plan(source, side, pelvis, tw, tp, d_w, cfg, seed=seed, candidate=candidate)
        best.plan_s = time.time() - t0
        return best
    best, tried = _plan_from(source, side, pelvis, tw, tp, d_w, cfg, seed=seed, radius_m=rc.ik_max_correction_m, k=rc.bank_top_k)
    esc: list[dict[str, Any]] = []
    if (best is None or not best.ok) and fallbacks is not None:
        for step in cfg.reach.escalation:
            r = cfg.reach.ext_ik_max_correction_m
            src = source if step == "ext_radius" else fallbacks.get(step)
            if src is None or (step == "ext_radius" and r <= rc.ik_max_correction_m):
                esc.append({"step": step, "ran": False, "reason": "not available" if src is None else "radius not larger"})
                continue
            p, t = _plan_from(src, side, pelvis, tw, tp, d_w, cfg, seed=seed, radius_m=r, k=rc.bank_top_k)
            tried += t
            err = None if p is None else p.error
            if p is None:
                err = getattr(src, "last_error", None)
            esc.append({"step": step, "ran": True, "source": getattr(src, "name", ""), "radius_m": r, "ok": bool(p is not None and p.ok),
                        "error": None if err is None else err.code.value,
                        "reason": None if err is None else (err.detail or {}).get("reason", err.code.value)})  # fmt: skip
            if p is not None and p.ok:
                best = p
                break
            if p is not None and (best is None or (np.isfinite(p.predicted_error_m) and p.predicted_error_m < best.predicted_error_m)):
                best = p
    if best is None:
        err = getattr(source, "last_error", None) or no_feasible_candidate(f"motion source '{source.name}' returned no clip",
                                                                          stage="generation")  # fmt: skip
        best = ReachPlan(None, side, pelvis, tw, tp, d_w, error=err, radius_m=rc.ik_max_correction_m)
    elif best.error is not None and _reason(best) == "TARGET_CORRECTION_TOO_LARGE":
        if esc:  # escalation ran and every step still needed more than its radius
            best.error = target_unreachable(
                f"every candidate needs an arm correction beyond the IK radius after escalation ({', '.join(e['step'] for e in esc)})",
                stage="orchestrator", detail={"reason": "beyond_ik_reach", "delta_m": (best.error.detail or {}).get("delta_m"),
                                              "escalation": esc})  # fmt: skip
        elif getattr(source, "name", "") in DETERMINISTIC_SOURCES:
            # a fixed bank cannot be re-sampled: every candidate needs a correction beyond the IK radius -> unreachable
            best.error = target_unreachable(
                f"all {len(tried)} {source.name} candidates need an arm correction > {100 * rc.ik_max_correction_m:.0f} cm",
                stage="orchestrator", detail={"reason": "beyond_bank_ik_reach", "delta_m": (best.error.detail or {}).get("delta_m")})
    best.tried, best.escalation, best.plan_s = tried, esc, time.time() - t0
    return best


def workspace_verdict(face_world, press_dir_world, stance: Pose, cfg: OrchestratorConfig, *, arm: str = "auto") -> dict[str, Any]:
    """037 classification of a press from a stance (``robot_base`` pose, z = floor): is the press reachable?

    The 037 tip is DreamControl's ``rubber_hand`` point, ``reach.palm_to_patch_m`` behind the fingertip patch, so the
    query point = commanded contact point (face + penetration) minus that along the press direction, expressed in the
    stance frame; ``button_reachability`` also requires the point 2 cm deeper (arm ``auto``: mirror rule; ``right`` /
    ``left``: the pressing hand chosen by API-2).

    Example:
        >>> from agentic_humanoids.orchestrator.config import load_orchestrator_config
        >>> cfg = load_orchestrator_config()
        >>> v = workspace_verdict([0.47, -0.2, 1.30], [1, 0, 0], Pose(), cfg); v["reachable"], v["reason"], v["tip_robot_base"]
        (True, 'ok', [0.3155, -0.2, 1.3])
        >>> workspace_verdict([0.47, -0.2, 1.45], [1, 0, 0], Pose(), cfg)["reason"]
        'out_of_reach'
    """
    from agentic_humanoids.motiongen.ik.reachable_set import button_reachability

    d = np.asarray(press_dir_world, dtype=np.float64)
    d = d / max(float(np.linalg.norm(d)), 1e-12)
    tw = np.asarray(face_world, dtype=np.float64).reshape(3) + cfg.press.penetration_m * d
    q = stance.inverse().apply(tw - cfg.reach.palm_to_patch_m * d)
    r = button_reachability(q, "robot_base", arm)
    return {"reachable": bool(r.reachable), "reason": str(r.reason), "margin_m": round(float(r.margin_m), 4), "arm": r.arm,
            "tip_robot_base": [round(float(x), 4) + 0.0 for x in q]}  # fmt: skip


def refit_plan(plan: ReachPlan, face_world, press_dir_world, pelvis: Pose, cfg: OrchestratorConfig) -> ReachPlan:
    """Re-fit the clip of an earlier plan at a new pelvis pose (late re-grounding): same source clip and radius, new
    pelvis-frame target -> press frame, arm IK to the pre-press point, stroke, clearance, contact gate. No source is
    queried (an API-1 clip is not regenerated). A plan without ``raw_motion`` returns an ``INVALID_REQUEST`` plan.

    Example:
        >>> import numpy as np
        >>> from agentic_humanoids.orchestrator.config import load_orchestrator_config
        >>> from agentic_humanoids.orchestrator.fakes import synthetic_press_clip
        >>> cfg = load_orchestrator_config()
        >>> p0 = plan_press_reach([0.50, -0.17, 0.97], [1, 0, 0], Pose([0, 0, 0.778]), ListSource([synthetic_press_clip()]), cfg)
        >>> p1 = refit_plan(p0, [0.50, -0.17, 0.97], [1, 0, 0], Pose([0.02, 0, 0.778]), cfg)    # pelvis 2 cm closer now
        >>> p0.ok, p1.ok, p1.source == p0.source, round(float(p1.target_pelvis[0] - p0.target_pelvis[0]), 3)
        (True, True, True, -0.02)
    """
    d_w = np.asarray(press_dir_world, dtype=np.float64)
    d_w = d_w / max(np.linalg.norm(d_w), 1e-12)
    tw = np.asarray(face_world, dtype=np.float64).reshape(3) + cfg.press.penetration_m * d_w
    t0 = time.time()
    if plan.raw_motion is None:
        out = ReachPlan(None, plan.side, pelvis, tw, to_pelvis(pelvis, tw), d_w, source=plan.source,
                        error=invalid_request("plan has no raw_motion to re-fit", stage="orchestrator", detail={"reason": "no_raw_motion"}))  # fmt: skip
        return out
    out = _fit_candidate(plan.raw_motion, plan.source, plan.side, pelvis, tw, d_w, cfg, plan.radius_m)
    out.tried = [{"source": plan.source, "radius_m": plan.radius_m, "pre_ik_error_mm": round(1000 * out.pre_ik_error_m, 1),
                  "predicted_error_mm": None if not np.isfinite(out.predicted_error_m) else round(1000 * out.predicted_error_m, 2),
                  "error": None if out.error is None else out.error.code.value, "reason": _reason(out), "refit": True}]  # fmt: skip
    out.candidate, out.plan_s = plan.candidate, time.time() - t0
    return out


PoseProvider = Callable[[], Pose]


class ReGrounder:
    """Pose-source switch + planner (C3 = ``gt``, C3p = ``perception``, C1b = ``nominal``; C4 = ``ik_postpass=False``).

    Args:
        cfg: orchestrator config (``regrounding.pose_source`` / ``ik_postpass`` select the condition).
        source: clip provider.
        gt_pose: callable returning the simulator pelvis pose; perception_pose: callable returning an estimate.

    Example:
        >>> from agentic_humanoids.orchestrator.config import load_orchestrator_config
        >>> rg = ReGrounder(load_orchestrator_config(["regrounding.pose_source=nominal"]), ListSource([]), gt_pose=lambda: Pose())
        >>> rg.pelvis_for_plan(Pose([1, 0, 0]), 0.778).pos.tolist()
        [1.0, 0.0, 0.778]
    """

    def __init__(self, cfg: OrchestratorConfig, source: MotionSource, gt_pose: PoseProvider,
                 perception_pose: PoseProvider | None = None) -> None:  # fmt: skip
        self.cfg, self.source, self.gt_pose, self.perception_pose = cfg, source, gt_pose, perception_pose

    def pelvis_for_plan(self, robot_base_at_request: Pose, clip_root_z: float = 0.778) -> Pose:
        """Pelvis pose per the configured source.

        Example:
            >>> callable(ReGrounder.pelvis_for_plan)
            True
        """
        src = self.cfg.regrounding.pose_source
        if src == "nominal":
            return nominal_pelvis(robot_base_at_request, clip_root_z)
        if src == "perception" and self.perception_pose is None:
            from agentic_humanoids.common.errors import AHError

            raise AHError(invalid_request("pose_source=perception needs a perception_pose provider", stage="request",
                                          detail={"reason": "no_perception_pose"}))  # fmt: skip
        p = self.gt_pose() if src == "gt" else self.perception_pose()  # type: ignore[misc]
        if self.cfg.regrounding.plan_frame == "yaw_only":  # SONIC follows the clip's upright pelvis during the reach
            p = Pose(p.pos, quat_from_yaw(float(quat_yaw(p.quat))))
        return p

    def plan(self, face_world, press_dir_world, robot_base_at_request: Pose, *, seed: int | None = None,
             fallbacks: dict[str, Any] | None = None, candidate: tuple[int, int] | None = None,
             side: str | None = None) -> ReachPlan:  # fmt: skip
        """Measure (per source) and plan (``fallbacks`` / ``candidate`` / ``side``: see :func:`plan_press_reach`).

        Example:
            >>> callable(ReGrounder.plan)
            True
        """
        return plan_press_reach(face_world, press_dir_world, self.pelvis_for_plan(robot_base_at_request), self.source,
                                self.cfg, seed=seed, fallbacks=fallbacks, candidate=candidate, side=side)  # fmt: skip

    def replan(self, plan: ReachPlan, face_world, press_dir_world, robot_base_at_request: Pose, *, seed: int | None = None,
               fallbacks: dict[str, Any] | None = None, candidate: tuple[int, int] | None = None) -> ReachPlan:  # fmt: skip
        """Late re-grounding: measure again and :func:`refit_plan` the same clip there; when that fails, plan from
        scratch at the new pelvis (:meth:`plan`). ``refit`` of the result says which happened; ``escalation`` stays the
        reach-escalation log (the first plan's when the re-fit succeeded).

        Example:
            >>> callable(ReGrounder.replan)
            True
        """
        pelvis = self.pelvis_for_plan(robot_base_at_request)
        p = refit_plan(plan, face_world, press_dir_world, pelvis, self.cfg)
        if p.ok:
            p.escalation, p.refit = list(plan.escalation), {"ok": True, "source": p.source}
            return p
        full = plan_press_reach(face_world, press_dir_world, pelvis, self.source, self.cfg, seed=seed, fallbacks=fallbacks,
                                candidate=candidate, side=plan.side)  # fmt: skip
        full.refit = {"ok": False, "reason": _reason(p), "predicted_error_mm": p.tried[0].get("predicted_error_mm") if p.tried else None}
        full.tried = p.tried + list(full.tried)
        return full


_ = robot_base_pose  # re-exported helper used by callers of this module
