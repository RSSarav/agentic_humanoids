"""Pick servo (S2-light for picks): during the settle hold above the pre-grasp point, re-measure the pelvis (drift) and
the arm (SONIC's joint tracking error, from proprioception) and re-solve the remaining grasp block so the palm lands on
the planned world waypoints: ``cmd <- cmd + gain * ((W_now - e) - cmd)`` with ``W_now`` the reach-end waypoint in the
pelvis frame measured now and ``e`` = palm(measured q) - palm(reference q) (pelvis frame); every waypoint moves by the
same offset; ``|cmd - W_now| <= max_offset_m``; when the shifted block has no IK solution, 60 % then 30 % of the shift is tried
(measured: SONIC's arm sagged 11 cm at the reach end and the full correction was out of reach). Same mechanism as the
press ``ArmServo`` (orchestrator.drift_warp).

Example (pure numpy, no tracking error -> no swap):
    >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
    >>> from agentic_humanoids.orchestrator.pick.reference import build_pick_reference
    >>> from agentic_humanoids.orchestrator.pick.grasp import GraspPlan
    >>> from agentic_humanoids.schemas import CanonicalMotion, Phase
    >>> cfg = load_pick_config()
    >>> m = CanonicalMotion.standing(60).copy(contact_frame=40, phases=[Phase("reach", 10, 40)], end_effector="right_rubber_hand")
    >>> m.q[:, 25] = 0.8; m.root_pos[:, 2] = 0.78
    >>> g = GraspPlan("right", "mug", np.array([0.35, -0.15, 0.91]), np.array([0.35, -0.09, 0.93]), np.array([0.23, -0.09, 0.93]),
    ...               np.array([0.23, -0.09, 1.01]), np.array([0.35, -0.09, 1.08]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), 0.86, 0.02)
    >>> ref, info = build_pick_reference(m, g, cfg)
    >>> sv = PickServo(cfg, ref, g, n_lead=0)
    >>> f = info["pre_grasp_frame"] + 12; k = int(np.ceil(f * 50 / 20))
    >>> st = {"q": ref.q[f].astype(float), "root_pos": np.array([0, 0, 0.78]), "root_quat": np.array([1.0, 0, 0, 0])}
    >>> sv(None, k, st) is None, sv.log[-1]["err_mm"]
    (True, [0.0, 0.0, 0.0])
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from agentic_humanoids.orchestrator.geometry import pelvis_pose
from agentic_humanoids.orchestrator.pick.grasp import GraspPlan
from agentic_humanoids.orchestrator.pick.reference import palm_pelvis, resolve_block
from agentic_humanoids.schemas import CanonicalMotion

__all__ = ["PickServo", "remaining_pick"]


def remaining_pick(m: CanonicalMotion, f: int) -> CanonicalMotion:
    """Frames ``[f, T)`` of a pick reference with phases, contact frame and the grasp window shifted.

    Example:
        >>> m = CanonicalMotion.standing(10).copy(provenance={"grasp_window": {"open_frame": 6, "release_frame": None}})
        >>> remaining_pick(m, 4).provenance["grasp_window"]["open_frame"]
        2
    """
    from agentic_humanoids.orchestrator.drift_warp import remaining_motion

    r = remaining_motion(m, f)
    w = dict((m.provenance or {}).get("grasp_window") or {})
    if w:
        sh = lambda x: None if x is None else max(0, int(x) - int(f))  # noqa: E731
        prov = dict(r.provenance)
        prov["grasp_window"] = {"open_frame": sh(w.get("open_frame")), "release_frame": sh(w.get("release_frame"))}
        r = r.copy(provenance=prov)
    return r


@dataclass
class PickServo:
    """``on_step`` callback (see module docstring). ``full`` = the pick reference (``pick_block`` provenance).

    Example:
        >>> PickServo.__name__
        'PickServo'
    """

    cfg: Any
    full: CanonicalMotion
    plan: GraspPlan
    n_lead: int = 25
    time_scale: float = 1.0
    swap_lead: int = 5
    log: list[dict[str, Any]] = field(default_factory=list)
    _base: int = 0
    _k0: int = 0
    _next: int = 0
    _updates: int = 0
    _off: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def __call__(self, runtime: Any, k: int, state: dict) -> CanonicalMotion | None:
        sc = self.cfg.servo
        if not sc.enabled or self._updates >= sc.max_updates or k < self._next:
            return None
        info = self.full.provenance.get("pick_block") or {}
        if not info:
            return None
        fps = float(self.full.fps)
        f = self._base + int(np.floor((k - self._k0 - self.n_lead) * fps * self.time_scale / 50.0))
        c = int(info["pre_grasp_frame"])
        settle_end = c + 1 + int(info["counts"]["settle"])
        if not (c + 1 + int(round(sc.wait_s * fps)) <= f < settle_end - 1):
            return None
        self._next = k + max(1, int(round(sc.period_s / 0.02)))
        side = self.plan.side
        e = palm_pelvis(side, np.asarray(state["q"], dtype=np.float64)) - palm_pelvis(side, np.asarray(self.full.q[f], dtype=np.float64))
        now = pelvis_pose(state["root_pos"], state["root_quat"])
        w_hi = np.asarray(info["waypoints_pelvis"]["hi"], dtype=np.float64)
        want_hi = now.inverse().apply(self.plan.hi_w)
        cur = w_hi + self._off
        cmd = cur + sc.gain * ((want_hi - e) - cur)
        d = cmd - want_hi
        if np.linalg.norm(d) > sc.max_offset_m:
            cmd = want_hi + d / np.linalg.norm(d) * sc.max_offset_m
        entry = {"step": int(k), "frame": int(f), "err_mm": np.round(1000 * e, 1).tolist(),
                 "drift_mm": np.round(1000 * (want_hi - w_hi), 1).tolist(), "cmd_shift_mm": round(1000 * float(np.linalg.norm(cmd - cur)), 1)}  # fmt: skip
        self.log.append(entry)
        if np.linalg.norm(cmd - cur) < sc.min_update_m:
            return None
        new = None
        for frac in (1.0, 0.6, 0.3):  # the full correction may leave the arm's IK reach: fall back to a partial one
            c_try = cur + frac * (cmd - cur)
            try:
                new = resolve_block(self.full, f, c_try - w_hi, self.cfg)
                cmd = c_try
                entry["fraction"] = frac
                break
            except Exception as exc:  # noqa: BLE001 - keep the current plan when no shifted block has an IK solution
                entry["refused"] = f"{type(exc).__name__}: {exc}"
        if new is None:
            return None
        entry.pop("refused", None)
        self.full = new
        self._off = cmd - w_hi
        self._updates += 1
        self._base, self._k0, self.n_lead = f, k + 1, int(self.swap_lead)
        entry["swapped"] = True
        return remaining_pick(self.full, f)
