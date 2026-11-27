"""Closed-loop grasp (``servo.mode: grasp``): re-measure the pelvis and the hand and re-plan the rest of the grasp until the
object is attached.

The settle-only :class:`~.servo.PickServo` (``servo.mode: settle``, the earlier behaviour) corrects the arm once the hand
hovers above the pre-grasp point; after that the descent, the stroke and the dwell run open loop, and the pelvis drifts
(SONIC does not track the root position) and the arm error changes with the pose. :class:`GraspServo` keeps correcting
through the settle hold, the descent, the stroke and the dwell, like the press path's S2 ``ArmServo`` does before a press:

* every ``servo.period_s`` (settle, at most ``servo.max_updates`` swaps, never lengthening the settle) /
  ``servo.track_period_s`` (descent, stroke, dwell, at most ``servo.max_track_updates`` swaps) it measures the pelvis and the
  palm from the simulator (``servo.measure: sim``: wrist body pose + palm offset; ``fk``: forward kinematics of the
  measured joints), expresses the planned WORLD waypoints (``hi``, ``pre``, ``grasp``, ``lift``) in the measured pelvis
  frame and re-solves the remaining frames so that ``command + tracking error`` lands on them:
  ``wp <- wp + gain * ((W_now - e) - wp)``, ``e`` = measured palm - commanded palm ``servo.lag_s`` earlier (SONIC's arm
  lags while it moves), ``|wp - W_now| <= max_offset_m``;
* at the stroke end, while nothing is attached and the palm is farther than ``servo.grasp_tol_m`` from the planned grasp
  point, the dwell is extended (``servo.extend_s`` per update, ``<= servo.max_extra_dwell_s``) so the hand can converge
  before the lift; the grasp window stays open the whole time (the attach itself is the simulator's 4 cm rule);
* it stops once the object is attached or the lift has started. A re-solve that has no IK solution within
  ``servo.max_ik_err_m``, or that would move an arm joint by more than ``servo.max_joint_jump_rad``, is retried with 60 %,
  35 % and 15 % of the update, else the current plan is kept.

:func:`replan_tail` is the pure re-planner (frames ``[f, T)`` of a pick reference for new pelvis-frame waypoints).

Example (pure numpy; a synthetic standing clip, the hand 3 cm lower than commanded):
    >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
    >>> from agentic_humanoids.orchestrator.pick.reference import build_pick_reference
    >>> from agentic_humanoids.orchestrator.pick.grasp import GraspPlan
    >>> from agentic_humanoids.schemas import CanonicalMotion, Phase
    >>> cfg = load_pick_config(["servo.mode=grasp"])
    >>> m = CanonicalMotion.standing(60).copy(contact_frame=40, phases=[Phase("reach", 10, 40)], end_effector="right_rubber_hand")
    >>> m.q[:, 25] = 0.8; m.root_pos[:, 2] = 0.78
    >>> g = GraspPlan("right", "mug", np.array([0.35, -0.15, 0.91]), np.array([0.35, -0.09, 0.93]), np.array([0.23, -0.09, 0.93]),
    ...               np.array([0.23, -0.09, 1.01]), np.array([0.35, -0.09, 1.08]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), 0.86, 0.02)
    >>> ref, info = build_pick_reference(m, g, cfg)
    >>> sv = GraspServo(cfg, ref, g, n_lead=0)
    >>> f = info["pre_grasp_frame"] + 12; k = int(np.ceil(f * 50 / 20))
    >>> st = {"q": ref.q[f].astype(float), "root_pos": np.array([0, 0, 0.75]), "root_quat": np.array([1.0, 0, 0, 0])}
    >>> new = sv(None, k, st)                               # pelvis 3 cm lower than planned -> the block is raised 3 cm
    >>> new is not None, sv.log[-1]["phase"], round(sv.log[-1]["want_shift_mm"][2])
    (True, 'settle', 30)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from agentic_humanoids.frames import Pose
from agentic_humanoids.orchestrator.geometry import pelvis_pose
from agentic_humanoids.orchestrator.pick.grasp import GraspPlan, solve_hand_pose, to_pelvis_dir
from agentic_humanoids.orchestrator.pick.reference import ARM_SLICE, _cos_path, min_jerk, palm_pelvis, plan_error
from agentic_humanoids.orchestrator.pick.servo import remaining_pick
from agentic_humanoids.schemas import CanonicalMotion, Phase

__all__ = ["GraspServo", "replan_tail", "block_layout", "phase_of", "make_pick_servo"]

_WP = ("hi", "pre", "grasp", "lift")


def block_layout(info: dict[str, Any]) -> dict[str, int]:
    """First frame of every block segment of a pick reference (``pick_block`` provenance).

    Example:
        >>> block_layout({"pre_grasp_frame": 9, "counts": {"settle": 2, "descent": 3, "stroke": 4, "dwell": 1, "lift": 2, "hold": 1}})
        {'settle': 10, 'descent': 12, 'stroke': 15, 'dwell': 19, 'lift': 20, 'hold': 22, 'tail': 23}
    """
    k = info["counts"]
    out, s = {}, int(info["pre_grasp_frame"]) + 1
    for name in ("settle", "descent", "stroke", "dwell", "lift", "hold"):
        out[name] = s
        s += int(k.get(name, 0))
    out["tail"] = s
    return out


def phase_of(info: dict[str, Any], f: int) -> str | None:
    """Block segment of frame ``f`` (None before the block or from the lift on).

    Example:
        >>> phase_of({"pre_grasp_frame": 9, "counts": {"settle": 2, "descent": 3, "stroke": 4, "dwell": 1, "lift": 2, "hold": 1}}, 16)
        'stroke'
    """
    L = block_layout(info)
    for name, nxt in (("settle", "descent"), ("descent", "stroke"), ("stroke", "dwell"), ("dwell", "lift")):
        if L[name] <= f < L[nxt]:
            return name
    return None


def _n(dist: float, speed: float, fps: float, lo: int = 2) -> int:
    return max(lo, int(np.ceil(dist / max(speed, 1e-3) * fps)))


def _solve_path(side: str, q0: np.ndarray, p0: np.ndarray, p1: np.ndarray, n: int, Rt: np.ndarray, cfg: Any,
                stride: int, q_end_init: np.ndarray | None = None) -> tuple[list[np.ndarray], float]:  # fmt: skip
    """IK along the straight palm path ``p0 -> p1`` (cosine timing, ``n`` frames). The end pose is solved first,
    warm-started from ``q_end_init`` (the current plan's pose there: keeps the arm on the planned IK branch) or ``q0``;
    every ``stride``-th frame is then solved warm-started from the joint interpolation between the two ends (or from the
    previous solved frame when that is closer), joint-space interpolation in between. Returns ``(frames, max position error)``."""
    ik, sc = cfg.grasp.ik, cfg.servo
    kw = {"w_finger": ik.w_finger, "w_palm": ik.w_palm, "margin": ik.joint_margin_rad, "stop_rel": sc.ik_stop_rel}
    q1, inf1 = solve_hand_pose(side, q0 if q_end_init is None else q_end_init, p1, Rt, iters=ik.iters, **kw)
    if q_end_init is not None:  # the planned branch cannot reach: try the warm start from the current pose too
        q1b, inf1b = solve_hand_pose(side, q0, p1, Rt, iters=ik.iters, **kw)
        if inf1b["pos_err_m"] + 1e-4 < inf1["pos_err_m"]:
            q1, inf1 = q1b, inf1b
    s = _cos_path(n)
    idx = sorted(set(range(stride - 1, n, max(1, stride))) | {n - 1})
    solved: dict[int, np.ndarray] = {}
    err, prev = float(inf1["pos_err_m"]), q0
    for i in idx:
        if i == n - 1:
            solved[i] = q1
            break
        tgt = p0 + s[i] * (p1 - p0)
        q, inf = solve_hand_pose(side, q0 + s[i] * (q1 - q0), tgt, Rt, iters=ik.path_iters, **kw)
        if inf["pos_err_m"] > ik.max_err_m:
            q2, inf2 = solve_hand_pose(side, prev, tgt, Rt, iters=ik.path_iters, **kw)
            if inf2["pos_err_m"] < inf["pos_err_m"]:
                q, inf = q2, inf2
        solved[i], prev = q.copy(), q
        err = max(err, float(inf["pos_err_m"]))
    out, prev_i, prev_q = [], -1, q0
    for i in idx:
        for j in range(prev_i + 1, i + 1):
            u = (j - prev_i) / (i - prev_i)
            out.append(prev_q + u * (solved[i] - prev_q))
        prev_i, prev_q = i, solved[i]
    return out, err


def replan_tail(m: CanonicalMotion, f: int, wps: dict[str, Any], Rt, cfg: Any, *, extra_dwell: int = 0,
                stride: int | None = None) -> CanonicalMotion:  # fmt: skip
    """Re-plan frames ``[f, T)`` of a pick reference for new pelvis-frame waypoints ``wps`` (``hi``, ``pre``, ``grasp``,
    ``lift``) and hand rotation ``Rt`` (pelvis frame); ``f`` must lie in the settle hold, the descent, the stroke or the
    dwell. The current segment continues from the commanded palm at ``f`` to its (new) end waypoint over its remaining
    frames (at least ``servo.corr_speed_mps``), the later segments keep their lengths; the dwell gets ``extra_dwell``
    more frames. Body (root, legs, other arm) frozen as before; a clip retract after the dwell (ground profile) is
    re-blended from the new dwell pose. ``pick_block`` (counts, frames, waypoints, rotation), the contact frame, the
    phases and the grasp window are updated. Raises ``plan_error`` when the IK misses by more than
    ``servo.max_ik_err_m`` or an arm joint would jump by more than ``servo.max_joint_jump_rad``.

    Example:
        >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
        >>> from agentic_humanoids.orchestrator.pick.reference import build_pick_reference
        >>> from agentic_humanoids.orchestrator.pick.grasp import GraspPlan
        >>> cfg = load_pick_config()
        >>> m = CanonicalMotion.standing(60).copy(contact_frame=40, phases=[Phase("reach", 10, 40)], end_effector="right_rubber_hand")
        >>> m.q[:, 25] = 0.8; m.root_pos[:, 2] = 0.78
        >>> g = GraspPlan("right", "m", np.array([0.35, -0.15, 0.91]), np.array([0.35, -0.09, 0.93]), np.array([0.23, -0.09, 0.93]),
        ...               np.array([0.23, -0.09, 1.01]), np.array([0.35, -0.09, 1.08]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), 0.86, 0.02)
        >>> ref, info = build_pick_reference(m, g, cfg)
        >>> L = block_layout(info); wp = {k: np.asarray(v) + [0.0, 0.0, 0.02] for k, v in info["waypoints_pelvis"].items()}
        >>> new = replan_tail(ref, L["stroke"] + 5, wp, info["rot_target_pelvis"], cfg, extra_dwell=10)
        >>> c = new.contact_frame; dz = palm_pelvis("right", new.q[c])[2] - info["waypoints_pelvis"]["grasp"][2]
        >>> round(dz, 3), new.provenance["pick_block"]["counts"]["dwell"] - info["counts"]["dwell"], new.provenance["grasp_window"]["open_frame"] == c
        (0.02, 10, True)
    """
    info = dict(m.provenance["pick_block"])
    side, arm, fps = info["side"], ARM_SLICE[info["side"]], float(m.fps)
    sc, rc = cfg.servo, cfg.reference
    stride = int(sc.ik_stride if stride is None else stride)
    L = block_layout(info)
    ph = phase_of(info, f)
    if ph is None:
        raise plan_error("servo_phase", f"frame {f} is not in the settle / descent / stroke / dwell of the pick block")
    k = dict(info["counts"])
    W = {kk: np.asarray(wps[kk], dtype=np.float64) for kk in _WP}
    Rt = np.asarray(Rt, dtype=np.float64)
    q_f = np.asarray(m.q[f], dtype=np.float64)
    p_f = palm_pelvis(side, q_f)
    order = ["settle", "descent", "stroke", "dwell", "lift", "hold"]
    end_wp = {"settle": "hi", "descent": "pre", "stroke": "grasp", "dwell": "grasp", "lift": "lift"}
    speed = {"descent": rc.descend_speed_mps, "stroke": rc.stroke_speed_mps, "lift": rc.lift_speed_mps}
    rows: list[np.ndarray] = []
    q, err, new_counts = q_f.copy(), 0.0, {}
    nxt = {"settle": "descent", "descent": "stroke", "stroke": "dwell", "dwell": "lift", "lift": "hold", "hold": "tail"}
    q_old = np.asarray(m.q, dtype=np.float64)
    q_end = {name: q_old[min(len(q_old) - 1, L[nxt[name]] - 1)] for name in ("settle", "descent", "stroke", "dwell", "lift")}
    for name in order[order.index(ph):]:
        cur = name == ph
        n_nom = int(k.get(name, 0)) + (extra_dwell if name == "dwell" else 0)
        n_rem = (L[nxt[name]] - f + (extra_dwell if name == "dwell" else 0)) if cur else n_nom
        e = 0.0
        if name in ("settle", "dwell") and cur:  # ramp from the current command to the corrected hold pose, then hold
            goal = W[end_wp[name]]
            n_r = _n(float(np.linalg.norm(goal - p_f)), sc.corr_speed_mps, fps)
            if name == "settle":  # a settle correction never lengthens the settle (repeated ramps would stall the pick there)
                n_r = min(n_r, max(2, n_rem))
            seg, e = _solve_path(side, q, p_f, goal, n_r, Rt, cfg, stride, q_end[name])
            seg = seg + [seg[-1]] * max(1 if name == "dwell" else 0, n_rem - n_r)
        elif name in ("dwell", "hold"):  # reached from the previous segment's end pose
            seg = [q] * max(0, n_nom)
        elif name == "lift" and n_nom == 0:  # clip_retract profile: the clip's own lift follows the dwell
            seg = []
        else:  # straight segment (descent / stroke / lift) to its end waypoint
            p0 = p_f if cur else palm_pelvis(side, q)
            goal = W[end_wp[name]]
            n_seg = max(n_rem, _n(float(np.linalg.norm(goal - p0)), max(sc.corr_speed_mps, speed[name]), fps)) if cur else n_nom
            seg, e = _solve_path(side, q, p0, goal, n_seg, Rt, cfg, stride, q_end[name])
        if seg:
            q = seg[-1]
        rows += seg
        err = max(err, e)
        new_counts[name] = len(seg) + ((f - L[name]) if cur else 0)
    tol = max(cfg.grasp.ik.max_err_m, sc.max_ik_err_m)
    if err > tol:
        raise plan_error("servo_ik", f"closed-loop re-plan IK residual {1000 * err:.1f} mm > {1000 * tol:.0f} mm", ik_err_m=err)
    A = np.asarray(rows)[:, arm]
    jumps = np.abs(np.diff(np.vstack([q_f[arm][None], A]), axis=0)).max(axis=1)
    if float(jumps.max()) > sc.max_joint_jump_rad:
        raise plan_error("servo_jump", f"closed-loop re-plan moves an arm joint by {float(jumps.max()):.2f} rad in one frame",
                         jump_rad=float(jumps.max()))  # fmt: skip
    nb = len(rows)
    body = np.repeat(q_f[None], nb, 0)
    body[:, arm] = A
    tail_q = np.asarray(m.q[L["tail"]:], dtype=np.float64).copy()
    if len(tail_q) and info.get("after_dwell") == "clip_retract":  # re-blend the clip's retract from the new dwell pose
        nbl = min(len(tail_q), max(2, int(round(rc.retract_blend_s * fps))))
        goal = tail_q[nbl - 1, arm].copy()
        tail_q[:nbl, arm] = body[-1][arm] + min_jerk(nbl + 1)[1:, None] * (goal - body[-1][arm])
    q_all = np.vstack([np.asarray(m.q[:f], dtype=np.float64), body, tail_q])
    rp = np.vstack([np.asarray(m.root_pos[:f]), np.repeat(np.asarray(m.root_pos[f : f + 1]), nb, 0), np.asarray(m.root_pos[L["tail"]:])])
    rq = np.vstack([np.asarray(m.root_quat[:f]), np.repeat(np.asarray(m.root_quat[f : f + 1]), nb, 0), np.asarray(m.root_quat[L["tail"]:])])
    k2 = dict(k)
    for name in order[: order.index(ph)]:
        k2[name] = int(k[name])
    k2.update(new_counts)
    info2 = info | {"counts": k2}
    L2 = block_layout(info2)
    contact, lift0 = L2["dwell"], L2["lift"]
    T = len(q_all)
    old_open = int((m.provenance.get("grasp_window") or {}).get("open_frame", info["contact_frame"]))
    if old_open <= f:  # already open (sticky): unchanged
        win = old_open
    else:  # opens at the same event of the re-planned block (stroke end, or stroke start)
        win = L2["stroke"] if info.get("window_mode", cfg.reference.window_open) == "stroke_start" else contact
    info2 |= {"contact_frame": contact, "lift_start": lift0, "stroke_start": L2["stroke"], "frames": T, "window_open_frame": win,
              "waypoints_pelvis": {kk: np.round(v, 5).tolist() for kk, v in W.items()}, "rot_target_pelvis": np.round(Rt, 5).tolist(),
              "block_frames": L2["tail"] - (int(info["pre_grasp_frame"]) + 1)}  # fmt: skip
    c = int(info["pre_grasp_frame"])
    phs = [p for p in m.phases if p.end <= c + 1 and p.name not in ("approach", "contact", "retract")]
    phs += [Phase("approach", c + 1, contact), Phase("contact", contact, lift0), Phase("retract", lift0, T)]
    prov = dict(m.provenance)
    prov["pick_block"] = info2
    prov["grasp_window"] = {"open_frame": int(win), "release_frame": None}
    return m.copy(q=q_all.astype(np.float32), root_pos=rp.astype(np.float32), root_quat=rq.astype(np.float32), contact_frame=contact,
                  phases=phs, provenance=prov)  # fmt: skip


@dataclass
class GraspServo:
    """``on_step`` callback of the closed-loop grasp (see module docstring). ``full`` = the current pick reference.

    Attributes:
        log: one entry per measurement (phase, frame, palm error / drift / commanded shift in mm, swap, refusal).
        stats(): summary (updates per phase, dwell extension, palm-to-grasp distance at the last measurement).

    Example:
        >>> GraspServo.__name__
        'GraspServo'
    """

    cfg: Any
    full: CanonicalMotion
    plan: GraspPlan
    n_lead: int = 25
    time_scale: float = 1.0
    swap_lead: int = 10
    log: list[dict[str, Any]] = field(default_factory=list)
    _base: int = 0
    _k0: int = 0
    _next: int = 0
    _updates: int = 0
    _extra_used: int = 0
    _done: bool = False

    def _frame(self, k: int) -> int:
        return self._base + int(np.floor((k - self._k0 - self.n_lead) * float(self.full.fps) * self.time_scale / 50.0))

    def _measured_palm(self, runtime: Any, state: dict, now: Pose) -> np.ndarray:
        side = self.plan.side
        if self.cfg.servo.measure == "sim" and runtime is not None and hasattr(runtime, "palm_pose"):
            return now.inverse().apply(np.asarray(runtime.palm_pose(side).pos, dtype=np.float64))
        return palm_pelvis(side, np.asarray(state["q"], dtype=np.float64))

    def __call__(self, runtime: Any, k: int, state: dict) -> CanonicalMotion | None:
        sc = self.cfg.servo
        if not sc.enabled or self._done or k < self._next:
            return None
        if runtime is not None and hasattr(runtime, "attached") and runtime.attached() is not None:
            self._done = True
            self.log.append({"step": int(k), "event": "attached"})
            return None
        info = self.full.provenance.get("pick_block") or {}
        if not info:
            return None
        fps = float(self.full.fps)
        f = self._frame(k)
        ph = phase_of(info, f)
        L = block_layout(info)
        if ph is None or f < L["settle"] + int(round(sc.wait_s * fps)) or f >= L["lift"] - 1:
            return None
        n_settle = sum(1 for e in self.log if e.get("swapped") and e.get("phase") == "settle")
        if ph == "settle" and (n_settle >= sc.max_updates or L["descent"] - f < 4):
            return None  # at most max_updates settle corrections; the rest of the budget is for descent / stroke / dwell
        if self._updates >= sc.max_updates + sc.max_track_updates:
            return None
        side, arm = self.plan.side, ARM_SLICE[self.plan.side]
        period = sc.period_s if ph == "settle" else sc.track_period_s
        self._next = k + max(1, int(round(period / 0.02)))
        now = pelvis_pose(state["root_pos"], state["root_quat"])
        meas = self._measured_palm(runtime, state, now)
        lag = 0 if ph in ("settle", "dwell") else int(round(sc.lag_s * fps))
        f_ref = max(L["settle"], f - lag)
        e = meas - palm_pelvis(side, np.asarray(self.full.q[f_ref], dtype=np.float64))
        cur = {kk: np.asarray(v, dtype=np.float64) for kk, v in info["waypoints_pelvis"].items()}
        want = {kk: now.inverse().apply(getattr(self.plan, f"{kk}_w")) for kk in _WP}
        gain = sc.gain if ph == "settle" else sc.track_gain
        cmd = {}
        for kk in _WP:
            c_k = cur[kk] + gain * ((want[kk] - e) - cur[kk])
            off = c_k - want[kk]
            if np.linalg.norm(off) > sc.max_offset_m:
                c_k = want[kk] + off / np.linalg.norm(off) * sc.max_offset_m
            cmd[kk] = c_k
        palm_w = now.apply(meas)
        d_grasp = float(np.linalg.norm(palm_w - self.plan.grasp_w))
        entry: dict[str, Any] = {"step": int(k), "frame": int(f), "phase": ph, "err_mm": np.round(1000 * e, 1).tolist(),
                                 "want_shift_mm": np.round(1000 * (want["hi"] - cur["hi"]), 1).tolist(),
                                 "cmd_shift_mm": round(1000 * float(np.linalg.norm(cmd["grasp"] - cur["grasp"])), 1),
                                 "palm_grasp_mm": round(1000 * d_grasp, 1)}  # fmt: skip
        self.log.append(entry)
        extra = 0
        if ph == "dwell" and d_grasp > sc.grasp_tol_m:
            budget = int(round(sc.max_extra_dwell_s * fps)) - self._extra_used
            extra = max(0, min(int(round(sc.extend_s * fps)), budget))
        if np.linalg.norm(cmd["grasp"] - cur["grasp"]) < sc.min_update_m and extra == 0:
            return None
        if sc.rot_measured:
            Rw = self.plan.rot_target_w()
            Rt = np.stack([to_pelvis_dir(now, col) for col in Rw.T], axis=1)
        else:
            Rt = np.asarray(info["rot_target_pelvis"], dtype=np.float64)
        new = None
        for frac in (1.0, 0.6, 0.35, 0.15):  # the full correction may leave the arm's reach: fall back to a partial one
            w_try = {kk: cur[kk] + frac * (cmd[kk] - cur[kk]) for kk in _WP}
            try:
                new = replan_tail(self.full, f, w_try, Rt, self.cfg, extra_dwell=extra)
                entry["fraction"] = frac
                break
            except Exception as exc:  # noqa: BLE001 - keep the current plan when no corrected tail has an IK solution
                entry["refused"] = f"{type(exc).__name__}: {exc}"
        if new is None:
            return None
        entry.pop("refused", None)
        jump = float(np.abs(np.asarray(new.q[f], dtype=np.float64)[arm] - np.asarray(self.full.q[f], dtype=np.float64)[arm]).max())
        entry |= {"swapped": True, "extra_dwell_frames": extra, "jump_rad": round(jump, 3)}
        self.full = new
        self._extra_used += extra
        self._updates += 1
        lead = float(sc.track_swap_lead_s)
        self._base, self._k0, self.n_lead = f, k + 1, int(round(lead * 50))
        out = remaining_pick(self.full, f)
        return out.copy(provenance=dict(out.provenance) | {"swap_lead_s": lead})  # the runtime uses this lead-in for the swap

    def stats(self) -> dict[str, Any]:
        """Updates per phase, dwell extension (s) and the last measured palm-to-grasp distance (mm).

        Example:
            >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
            >>> GraspServo(load_pick_config(), CanonicalMotion.standing(2), None).stats()["swaps"]
            0
        """
        sw = [e for e in self.log if e.get("swapped")]
        by: dict[str, int] = {}
        for e in sw:
            by[e["phase"]] = by.get(e["phase"], 0) + 1
        last = next((e["palm_grasp_mm"] for e in reversed(self.log) if "palm_grasp_mm" in e), None)
        return {"swaps": len(sw), "swaps_by_phase": by, "extra_dwell_s": round(self._extra_used / float(self.full.fps), 2),
                "last_palm_grasp_mm": last, "attached_seen": any(e.get("event") == "attached" for e in self.log)}  # fmt: skip


def make_pick_servo(cfg: Any, ref: CanonicalMotion, plan: GraspPlan, n_lead: int, swap_lead: int) -> Any:
    """The pick servo of ``servo.mode``: ``settle`` -> :class:`~.servo.PickServo` (settle hold only, the earlier
    behaviour), ``grasp`` -> :class:`GraspServo` (closed-loop grasp).

    Example:
        >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
        >>> type(make_pick_servo(load_pick_config(["servo.mode=settle"]), CanonicalMotion.standing(2), None, 0, 5)).__name__
        'PickServo'
    """
    if cfg.servo.mode == "grasp":
        return GraspServo(cfg, ref, plan, n_lead=n_lead, swap_lead=swap_lead)
    from agentic_humanoids.orchestrator.pick.servo import PickServo

    return PickServo(cfg, ref, plan, n_lead=n_lead, swap_lead=swap_lead)
