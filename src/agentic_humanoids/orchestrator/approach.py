"""Approach segment (issue 140): walk toward a standoff in front of the button, then re-ground (issue 139).

The walking prefix comes from a DreamControl walk-up press clip (bank ``runs/import_dc/Button_Press``): frames up to
the stop, then a short hold (:func:`~.motion_ops.truncate_for_approach`). The arms follow the clip only until its
arm-raise onset and then blend to the standing arm pose (``approach.arm_pose: walking``, the default; ``reach_freeze``
restores the pre-fix freeze at the stop frame, which held 86_n's raised right arm through settle and generation). The clip
(and its stop frame) is chosen so the pelvis displacement it commands, expressed in its own start frame, best matches
the displacement from the *measured* pelvis to the desired standoff pose; the tracker re-anchors it on the measured
pose. The loop repeats (measure -> walk) until the button is inside the reach box or ``max_iterations`` is hit, so a
short walk by SONIC is corrected by the next iteration. Residual error is absorbed by the re-grounded reach + arm IK.

Robustness (issue 140, failure modes seen in the M2E/M3D runs): the walk command is ``need / max(gain_min, gain)``
(at most 1.5x the need; a 2x command overshot or fell), and a walk whose best clip matches the need worse than
``max_match_cost_m`` is skipped (``reason: no_matching_walk``) instead of executed (the bank only walks forward, so an
overshoot cannot be undone). Optional ``aim_short_m`` (off by default) shortens later walks but never cancels a needed
one (with 0.47 m + 5 cm it left 3 of 10 API-3 seeds stopped out of reach).

Corrective step (reach lead-in fix, part d): when the reach plan misses the contact gate by at most
``approach.corrective.margin_m`` (bp_12: 32.4 mm against 30 mm after the first walk overshot),
:func:`corrective_step_decision` asks for a short step toward the standoff instead of a refusal, and
``plan_approach(..., force=True, min_frac=..., max_walk_m=...)`` picks it even inside the reach box (the stop may be an
early double-support frame of a walk-up clip, i.e. its first steps). Bounded by ``max_retries``; beyond the margin the
request is still refused.

Example (pure numpy):
    >>> from agentic_humanoids.orchestrator.config import load_orchestrator_config
    >>> cfg = load_orchestrator_config()
    >>> st = standoff_state(Pose([0, 0, 0.78]), [1.6, -0.2, 1.0], 0.0, cfg)
    >>> st.in_reach, [round(float(x), 2) + 0.0 for x in st.displacement[:2]]
    (False, [1.15, 0.0])
    >>> standoff_state(Pose([1.15, 0.0, 0.78]), [1.6, -0.2, 1.0], 0.0, cfg).in_reach
    True
"""

from __future__ import annotations

import inspect
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from agentic_humanoids.frames import Pose, quat_from_yaw, quat_yaw
from agentic_humanoids.orchestrator.config import OrchestratorConfig
from agentic_humanoids.orchestrator.geometry import robot_base_pose, to_pelvis
from agentic_humanoids.orchestrator.motion_ops import phase_range, truncate_for_approach
from agentic_humanoids.schemas import CanonicalMotion, load_npz

__all__ = ["StandoffState", "standoff_state", "WalkBank", "MirroredWalkBank", "walk_bank_for", "plan_approach",
           "corrective_step_decision", "feet_midpoint"]


def _wrap(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)


@dataclass
class StandoffState:
    """Where the button is relative to the robot and how far the robot must walk.

    Attributes:
        button_rb: (3,) button face in the current robot_base frame.
        displacement: (3,) desired (dx, dy, dyaw) of the robot_base, expressed in the current robot_base frame.
        yaw_err: heading error w.r.t. facing the wall (rad). in_reach: inside the reach box with a small yaw error.

    Example:
        >>> st = StandoffState(np.array([1.6, -0.2, 1.0]), np.array([1.17, 0.0, 0.0]), 0.0, False)
        >>> st.in_reach, float(np.linalg.norm(st.displacement[:2]))
        (False, 1.17)
    """

    button_rb: np.ndarray
    displacement: np.ndarray
    yaw_err: float
    in_reach: bool

    def to_dict(self) -> dict[str, Any]:
        """JSON view.

        Example:
            >>> StandoffState(np.zeros(3), np.zeros(3), 0.0, True).to_dict()["in_reach"]
            True
        """
        return {"button_rb": np.round(self.button_rb, 4).tolist(), "displacement": np.round(self.displacement, 4).tolist(),
                "yaw_err": round(self.yaw_err, 4), "in_reach": self.in_reach}  # fmt: skip


def standoff_state(pelvis: Pose, face_world, press_yaw: float, cfg: OrchestratorConfig, side: str = "right") -> StandoffState:
    """Button position in the robot_base frame + the displacement to the standoff pose (faces the wall).

    ``side`` = the pressing hand: ``left`` mirrors ``approach.standoff_xy`` and ``reach_box_y`` (button on the robot's
    left; pre-freeze round), ``right`` (default) = the configured geometry.

    Example:
        >>> from agentic_humanoids.orchestrator.config import load_orchestrator_config
        >>> standoff_state(Pose([0, 0, 0.78]), [0.43, -0.2, 1.0], 0.0, load_orchestrator_config()).in_reach
        True
        >>> standoff_state(Pose([0, 0, 0.78]), [0.43, 0.2, 1.0], 0.0, load_orchestrator_config(), side="left").in_reach
        True
    """
    from agentic_humanoids.orchestrator.left_hand import side_reach_box_y, side_standoff

    ac = cfg.approach
    rb = robot_base_pose(pelvis)
    b = to_pelvis(rb, face_world)
    yaw_now = float(quat_yaw(rb.quat))
    yaw_err = _wrap(press_yaw - yaw_now)
    des = Pose([0, 0, 0], quat_from_yaw(press_yaw))
    face = np.asarray(face_world, dtype=np.float64)
    sx, sy = side_standoff(cfg, side)
    by = side_reach_box_y(cfg, side)
    des_xy = face[:2] - des.apply(np.array([sx, sy, 0.0]))[:2]
    dxy = rb.inverse().apply(np.array([des_xy[0], des_xy[1], 0.0]))[:2]
    in_box = ac.reach_box_x[0] <= b[0] <= ac.reach_box_x[1] and by[0] <= b[1] <= by[1]
    return StandoffState(b, np.array([dxy[0], dxy[1], yaw_err]), yaw_err, bool(in_box and abs(yaw_err) <= ac.max_yaw_err_rad))


class WalkBank:
    """Walk-up clips indexed by the pelvis displacement (start robot_base frame) at every frame up to the stop.
    The index is cached in ``cache`` (version 2); a cached index without clips is rebuilt when the directory has clips
    (an index written before the bank was linked in would otherwise refuse every step as ``empty walk bank``).

    Example:
        >>> WalkBank.__name__
        'WalkBank'
    """

    def __init__(self, directory: str | Path, cache: str | Path | None = None) -> None:
        self.dir = Path(directory)
        self.cache = Path(cache) if cache else None
        data = None
        if self.cache and self.cache.exists():
            data = json.loads(self.cache.read_text())
        stale = data is not None and not data.get("clips") and any(self.dir.glob("*.npz"))  # empty index, clips on disk
        if data is None or data.get("version") != 2 or stale:
            data = self._build()
            if self.cache:
                self.cache.parent.mkdir(parents=True, exist_ok=True)
                self.cache.write_text(json.dumps(data))
        self.clips: list[dict[str, Any]] = data["clips"]

    def _build(self) -> dict[str, Any]:
        from agentic_humanoids.adapter.fk import foot_sole_height

        clips = []
        for f in sorted(self.dir.glob("*.npz")):
            try:
                m = load_npz(f)
            except Exception:  # noqa: BLE001
                continue
            r = phase_range(m, "approach")
            if m.contact_frame is None or r is None or m.contact_frame >= m.num_frames - 2:
                continue  # 60_n / 92_n: grab_idx == T-1 with a tag/FK mismatch (adapter known issue)
            base = robot_base_pose(Pose(m.root_pos[0], m.root_quat[0]))
            yaw0 = float(quat_yaw(base.quat))
            fr = np.arange(int(r[0]), int(m.contact_frame) + 1)
            h = foot_sole_height(m.q[fr], m.root_pos[fr], m.root_quat[fr])
            floor = min(float(h["left"].min()), float(h["right"].min()))
            ds = (h["left"] - floor < 0.02) & (h["right"] - floor < 0.02)  # both feet down: a safe place to stop
            disp = []
            for i, t in enumerate(fr):
                p = base.inverse().apply(np.asarray(m.root_pos[t], dtype=np.float64))
                disp.append([float(p[0]), float(p[1]), _wrap(float(quat_yaw(m.root_quat[t])) - yaw0), int(t), int(bool(ds[i]) or t == fr[-1])])
            clips.append({"file": f.name, "disp": disp})
        return {"version": 2, "clips": clips}

    def best(self, displacement, w_yaw: float = 0.3, min_frac: float = 0.5) -> tuple[str, int, float] | None:
        """``(file, stop_frame, cost)`` minimising ``|dxy| + w_yaw |dyaw|`` over clips and *double-support* stop frames
        (both feet down) beyond ``min_frac`` of the clip's walk (the final stop frame always qualifies).

        Example:
            >>> callable(WalkBank.best)
            True
        """
        d = np.asarray(displacement, dtype=np.float64)
        best = None
        for c in self.clips:
            a = np.asarray(c["disp"], dtype=np.float64)
            if len(a) == 0:
                continue
            total = np.linalg.norm(a[-1, :2])
            ok = (np.linalg.norm(a[:, :2], axis=1) >= min_frac * total) & (a[:, 4] > 0.5)
            ok[-1] = True
            cost = np.linalg.norm(a[:, :2] - d[:2], axis=1) + w_yaw * np.abs(np.vectorize(_wrap)(a[:, 2] - d[2]))
            cost = np.where(ok, cost, np.inf)
            i = int(np.argmin(cost))
            if best is None or cost[i] < best[2]:
                best = (c["file"], int(a[i, 3]), float(cost[i]))
        return best

    def feet_index(self) -> dict[str, list[list[float]]]:
        """Per clip, per double-support stop frame of its walk: ``[frame, foot_mid_dx, foot_mid_dy, left_move, right_move,
        feet_diff]`` (m, start robot_base frame; forward kinematics of the clip). ``foot_mid`` = midpoint of the two
        ankle-roll links, ``*_move`` = how far each foot moved since frame 0, ``feet_diff`` = |left move - right move|
        (vector; 0 = both feet moved alike, the stance is re-established). Cached in ``walk_index_feet.json`` next to
        the walk index (its own file: the walk index format is unchanged).

        Example:
            >>> callable(WalkBank.feet_index)
            True
        """
        if getattr(self, "_feet", None) is not None:
            return self._feet
        fc = None if self.cache is None else self.cache.with_name("walk_index_feet.json")
        data = None
        if fc is not None and fc.exists():
            data = json.loads(fc.read_text())
        if data is None or data.get("version") != 1 or data.get("n_clips") != len(self.clips):
            data = {"version": 1, "n_clips": len(self.clips), "clips": {c["file"]: _feet_rows(self.dir / c["file"], c["disp"]) for c in self.clips}}
            if fc is not None:
                fc.parent.mkdir(parents=True, exist_ok=True)
                fc.write_text(json.dumps(data))
        self._feet = data["clips"]
        return self._feet

    def best_feet(self, displacement, w_yaw: float = 0.3, min_foot_move_m: float = 0.05,
                  max_feet_diff_m: float = 0.08) -> tuple[str, int, float] | None:  # fmt: skip
        """Like :meth:`best`, but matched on the clip's FOOT displacement (ankle midpoint) and only at stops where both
        feet moved at least ``min_foot_move_m`` and alike (``feet_diff <= max_feet_diff_m``): a completed step, so the
        robot really ends that far ahead (corrective steps, pre-freeze round fix 4). Yaw as in :meth:`best`.

        Example:
            >>> callable(WalkBank.best_feet)
            True
        """
        d = np.asarray(displacement, dtype=np.float64)
        feet = self.feet_index()
        best = None
        for c in self.clips:
            rows = feet.get(c["file"]) or []
            yaw_at = {int(r[3]): float(r[2]) for r in c["disp"]}
            for fr, mx, my, lm, rm, diff in rows:
                if lm < min_foot_move_m or rm < min_foot_move_m or diff > max_feet_diff_m:
                    continue
                cost = float(np.hypot(mx - d[0], my - d[1])) + w_yaw * abs(_wrap(yaw_at.get(int(fr), 0.0) - float(d[2])))
                if best is None or cost < best[2]:
                    best = (c["file"], int(fr), cost)
        return best

    def motion(self, file: str, stop_frame: int, hold_s: float = 1.0, **arm: Any) -> CanonicalMotion:
        """Walking prefix of ``file`` up to ``stop_frame`` (+hold); ``arm`` = ``arm_pose`` / ``arm_rise_m`` /
        ``arm_blend_s`` of :func:`~.motion_ops.truncate_for_approach` (defaults: the approach-arm fix).

        Example:
            >>> callable(WalkBank.motion)
            True
        """
        return truncate_for_approach(load_npz(self.dir / file), stop_frame, hold_s, stand_blend_s=min(0.8, hold_s), **arm)


class MirroredWalkBank:
    """A walk bank seen through the robot's sagittal mirror (left-hand walk-ups, pre-freeze round).

    DreamControl's walk-up clips walk up to a RIGHT-hand press (they mostly drift left: final dy +0.15 m median), so an
    approach to the mirrored (left-hand) standoff overshoots to the left. This view mirrors every clip
    (``motiongen.ik.mirror.mirror_motion`` of the truncated walk) and its displacement index (``dy -> -dy``,
    ``dyaw -> -dyaw``): a left-hand walk-up is the mirror image of a right-hand one. Same interface as
    :class:`WalkBank` (``best`` / ``best_feet`` / ``feet_index`` / ``motion``).

    Example (walk bank test double):
        >>> from agentic_humanoids.orchestrator.fakes import StraightWalkBank
        >>> mb = MirroredWalkBank(StraightWalkBank()); f, sf, _ = mb.best([0.5, 0.2, 0.1])
        >>> m = mb.motion(f, sf); [round(float(x), 3) for x in m.root_pos[-1, :2] - m.root_pos[0, :2]]
        [0.5, 0.2]
    """

    def __init__(self, inner: Any) -> None:
        self.inner = inner

    @staticmethod
    def _m(d) -> np.ndarray:
        a = np.asarray(d, dtype=np.float64).copy()
        a[1] = -a[1]
        if a.shape[0] > 2:
            a[2] = -a[2]
        return a

    def best(self, displacement, w_yaw: float = 0.3, min_frac: float = 0.5) -> tuple[str, int, float] | None:
        """:meth:`WalkBank.best` of the mirrored need.

        Example:
            >>> from agentic_humanoids.orchestrator.fakes import StraightWalkBank
            >>> MirroredWalkBank(StraightWalkBank()).best([0.4, 0.1, 0.0])[0]
            'straight'
        """
        try:
            return self.inner.best(self._m(displacement), w_yaw=w_yaw, min_frac=min_frac)
        except TypeError:
            return self.inner.best(self._m(displacement))

    def best_feet(self, displacement, w_yaw: float = 0.3, min_foot_move_m: float = 0.05,
                  max_feet_diff_m: float = 0.08) -> tuple[str, int, float] | None:  # fmt: skip
        """:meth:`WalkBank.best_feet` of the mirrored need (None when the inner bank has no foot index).

        Example:
            >>> from agentic_humanoids.orchestrator.fakes import StraightWalkBank
            >>> MirroredWalkBank(StraightWalkBank()).best_feet([0.4, 0.1, 0.0]) is None
            True
        """
        if not hasattr(self.inner, "best_feet"):
            return None
        return self.inner.best_feet(self._m(displacement), w_yaw=w_yaw, min_foot_move_m=min_foot_move_m, max_feet_diff_m=max_feet_diff_m)

    def feet_index(self) -> dict[str, list[list[float]]]:
        """The inner foot index with the foot-midpoint y mirrored.

        Example:
            >>> MirroredWalkBank(object()).feet_index()
            {}
        """
        if not hasattr(self.inner, "feet_index"):
            return {}
        return {f: [[r[0], r[1], -r[2], r[3], r[4], r[5]] for r in rows] for f, rows in self.inner.feet_index().items()}

    def motion(self, file: str, stop_frame: int, hold_s: float = 1.0, **arm: Any) -> CanonicalMotion:
        """The inner clip's walking prefix, mirrored (``provenance["left_mirror"]``).

        Example:
            >>> from agentic_humanoids.orchestrator.fakes import StraightWalkBank
            >>> b = MirroredWalkBank(StraightWalkBank()); _ = b.best([0.3, 0.0, 0.0]); b.motion("straight", 0).provenance["left_mirror"]["by"]
            'orchestrator'
        """
        from agentic_humanoids.motiongen.ik.mirror import mirror_motion

        try:
            params = inspect.signature(self.inner.motion).parameters
            takes = "arm_pose" in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
        except (TypeError, ValueError):
            takes = False
        m = self.inner.motion(file, stop_frame, hold_s, **(arm if takes else {}))
        out = mirror_motion(m)
        return out.copy(provenance=dict(out.provenance) | {"left_mirror": {"by": "orchestrator", "what": "walk-up clip"}})


def walk_bank_for(bank: Any, side: str, cfg: OrchestratorConfig) -> Any:
    """The walk bank for a pressing hand: :class:`MirroredWalkBank` for the left hand when ``approach.left_walks`` is
    ``mirrored`` (default), else the bank as is.

    Example:
        >>> from agentic_humanoids.orchestrator.config import load_orchestrator_config
        >>> from agentic_humanoids.orchestrator.fakes import StraightWalkBank
        >>> type(walk_bank_for(StraightWalkBank(), "left", load_orchestrator_config())).__name__
        'MirroredWalkBank'
        >>> type(walk_bank_for(StraightWalkBank(), "right", load_orchestrator_config())).__name__
        'StraightWalkBank'
    """
    if bank is None or side != "left" or cfg.approach.left_walks != "mirrored" or isinstance(bank, MirroredWalkBank):
        return bank
    return MirroredWalkBank(bank)


def _feet_rows(path: Path, disp: list[list[float]]) -> list[list[float]]:
    """Feet rows of :meth:`WalkBank.feet_index` for one clip (double-support frames of ``disp`` only)."""
    from agentic_humanoids.adapter.fk import BODY_NAMES, fk_bodies

    try:
        m = load_npz(path)
    except Exception:  # noqa: BLE001
        return []
    frames = [int(r[3]) for r in disp if r[4] > 0.5]
    if not frames:
        return []
    idx = np.array([0] + frames)
    pos, _ = fk_bodies(np.asarray(m.q[idx], dtype=np.float64), np.asarray(m.root_pos[idx], dtype=np.float64),
                       np.asarray(m.root_quat[idx], dtype=np.float64))  # fmt: skip
    base = robot_base_pose(Pose(m.root_pos[0], m.root_quat[0])).inverse()
    la, ra = BODY_NAMES.index("left_ankle_roll_link"), BODY_NAMES.index("right_ankle_roll_link")
    L = np.array([base.apply(p) for p in pos[:, la]])
    R = np.array([base.apply(p) for p in pos[:, ra]])
    dL, dR = L[1:] - L[0], R[1:] - R[0]
    mid = 0.5 * (dL + dR)
    return [[int(f), round(float(mid[i, 0]), 4), round(float(mid[i, 1]), 4), round(float(np.linalg.norm(dL[i, :2])), 4),
             round(float(np.linalg.norm(dR[i, :2])), 4), round(float(np.linalg.norm((dL[i] - dR[i])[:2])), 4)]
            for i, f in enumerate(frames)]  # fmt: skip


def feet_midpoint(q, root_pos, root_quat) -> np.ndarray:
    """Ankle-roll midpoint (world, m) of a robot state, by forward kinematics (measured foot position).

    Example:
        >>> from agentic_humanoids.schemas import CanonicalMotion
        >>> m = CanonicalMotion.standing(1); p = feet_midpoint(m.q[0], m.root_pos[0], m.root_quat[0])
        >>> abs(float(p[1])) < 1e-6, float(p[2]) < 0.2
        (True, True)
    """
    from agentic_humanoids.adapter.fk import BODY_NAMES, fk_bodies

    pos, _ = fk_bodies(np.asarray(q, dtype=np.float64)[None], np.asarray(root_pos, dtype=np.float64)[None],
                       np.asarray(root_quat, dtype=np.float64)[None])  # fmt: skip
    return 0.5 * (pos[0, BODY_NAMES.index("left_ankle_roll_link")] + pos[0, BODY_NAMES.index("right_ankle_roll_link")])


def _arm_kwargs(bank: Any, cfg: OrchestratorConfig) -> dict[str, Any]:
    """Arm (and stand-tilt) settings for ``bank.motion`` when it takes them (test doubles / external banks may not).

    Example:
        >>> from agentic_humanoids.orchestrator.config import load_orchestrator_config
        >>> from agentic_humanoids.orchestrator.fakes import StraightWalkBank
        >>> _arm_kwargs(StraightWalkBank(), load_orchestrator_config())
        {}
    """
    try:
        params = inspect.signature(bank.motion).parameters
    except (TypeError, ValueError):
        return {}
    if "arm_pose" not in params and not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return {}
    ac = cfg.approach
    return {"arm_pose": ac.arm_pose, "arm_rise_m": ac.arm_rise_m, "arm_blend_s": ac.arm_blend_s, "stand_tilt": ac.stand_tilt}


def _best(bank: Any, cmd: np.ndarray, min_frac: float | None, stop_by: str = "pelvis",
          min_foot_move_m: float = 0.05) -> tuple[str, int, float] | None:  # fmt: skip
    """``bank.best(cmd)``, passing ``min_frac`` only when given and accepted (external banks may not take it);
    ``stop_by="feet"`` uses ``bank.best_feet`` when the bank has it (else the pelvis match)."""
    if stop_by == "feet" and hasattr(bank, "best_feet"):
        b = bank.best_feet(cmd, min_foot_move_m=float(min_foot_move_m))
        if b is not None:
            return b
    if min_frac is None:
        return bank.best(cmd)
    try:
        return bank.best(cmd, min_frac=float(min_frac))
    except TypeError:
        return bank.best(cmd)


def corrective_step_decision(plan: Any, attempts: int, cfg: OrchestratorConfig, *, walk_allowed: bool = True) -> dict[str, Any]:
    """Should a failed reach plan be answered with a short corrective step instead of a refusal?

    Yes only when the plan failed the contact gate (``reason: predicted_contact_error``) with a predicted error of at
    most ``regrounding.max_contact_error_m + approach.corrective.margin_m``, fewer than ``max_retries`` corrective steps
    were taken, walking is allowed (walk-up skill, closed loop, walk bank) and the switch is on. Returns
    ``{"step": bool, "reason": str, ...}`` (``reason`` = ``correctable`` | ``plan_ok`` | ``disabled`` | ``no_walk`` |
    ``not_contact_error`` | ``beyond_margin`` | ``retries_exhausted``).

    Example:
        >>> from types import SimpleNamespace
        >>> from agentic_humanoids.orchestrator.config import load_orchestrator_config
        >>> from agentic_humanoids.common.errors import target_unreachable
        >>> cfg = load_orchestrator_config()
        >>> err = target_unreachable("x", stage="orchestrator", detail={"reason": "predicted_contact_error"})
        >>> bp12 = SimpleNamespace(ok=False, error=err, predicted_error_m=0.0324)          # 32.4 mm > 30 mm gate
        >>> [corrective_step_decision(bp12, a, cfg)["reason"] for a in (0, 2)]
        ['correctable', 'retries_exhausted']
        >>> corrective_step_decision(SimpleNamespace(ok=False, error=err, predicted_error_m=0.075), 0, cfg)["reason"]
        'beyond_margin'
    """
    cc, lim = cfg.approach.corrective, float(cfg.regrounding.max_contact_error_m)
    err = getattr(plan, "error", None)
    reason = None if err is None else (err.detail or {}).get("reason", err.code.value)
    pe = float(getattr(plan, "predicted_error_m", float("inf")))
    out: dict[str, Any] = {"step": False, "attempts": int(attempts), "plan_reason": reason, "limit_mm": round(1000 * lim, 1),
                           "max_correctable_mm": round(1000 * (lim + cc.margin_m), 1),
                           "predicted_error_mm": round(1000 * pe, 2) if np.isfinite(pe) else None}  # fmt: skip
    if getattr(plan, "ok", False):
        return out | {"reason": "plan_ok"}
    if not cc.enabled:
        return out | {"reason": "disabled"}
    if not walk_allowed:
        return out | {"reason": "no_walk"}
    if reason != "predicted_contact_error":
        return out | {"reason": "not_contact_error"}
    if not np.isfinite(pe) or pe > lim + cc.margin_m:
        return out | {"reason": "beyond_margin"}
    if attempts >= cc.max_retries:
        return out | {"reason": "retries_exhausted"}
    return out | {"step": True, "reason": "correctable"}


def plan_approach(bank: WalkBank, state: StandoffState, cfg: OrchestratorConfig, gain: float = 1.0,
                  iteration: int = 0, *, force: bool = False, min_frac: float | None = None,
                  max_walk_m: float | None = None, stop_by: str = "pelvis") -> tuple[CanonicalMotion | None, dict[str, Any]]:  # fmt: skip
    """Choose the walking prefix for the displacement in ``state`` (None when no walk is needed or possible).

    ``gain`` = measured / commanded walking distance of the previous iteration (SONIC walks short); the commanded
    displacement is ``needed / gain`` with the gain clipped to ``[approach.gain_min, 1]`` (at most 1.5x the need).
    Iterations >= 1 aim ``approach.aim_short_m`` short along the walk direction (0 = off, the default), never below
    ``min_walk_m``: whether to walk is decided on the real need. A best clip matching the command worse than
    ``approach.max_match_cost_m`` is not executed (``reason: no_matching_walk``).

    Corrective step (keyword-only, defaults = the approach loop): ``force`` walks even inside the reach box (and below
    ``min_walk_m``), ``min_frac`` is passed to ``bank.best`` (0 = any double-support stop, e.g. after the first steps),
    ``max_walk_m`` clips the commanded distance, ``stop_by="feet"`` matches the clip's foot displacement at completed
    steps (:meth:`WalkBank.best_feet`; ``approach.corrective.stop_by``) instead of its pelvis displacement.

    Example (walk bank test double: every clip matches exactly):
        >>> from agentic_humanoids.orchestrator.config import load_orchestrator_config
        >>> from agentic_humanoids.orchestrator.fakes import StraightWalkBank
        >>> cfg = load_orchestrator_config()
        >>> st = standoff_state(Pose([0, 0, 0.78]), [1.6, -0.2, 1.0], 0.0, cfg)
        >>> m, info = plan_approach(StraightWalkBank(), st, cfg, gain=0.5, iteration=1)
        >>> info["gain_used"], info["aimed_m"], info["commanded_xy"]
        (0.67, 1.15, [1.7164, 0.0])
        >>> near = standoff_state(Pose([0, 0, 0.78]), [0.58, -0.2, 1.0], 0.0, cfg)            # in the box, 13 cm short
        >>> plan_approach(StraightWalkBank(), near, cfg)[0] is None, plan_approach(StraightWalkBank(), near, cfg, force=True)[1]["commanded_xy"]
        (True, [0.13, 0.0])
    """
    ac = cfg.approach
    dist = float(np.linalg.norm(state.displacement[:2]))
    g = float(np.clip(gain, ac.gain_min, 1.0))
    need = np.asarray(state.displacement, dtype=np.float64).copy()
    if iteration >= 1 and ac.aim_short_m > 0 and dist > 1e-9 and not force:  # an overshoot cannot be undone (forward walks only)
        need[:2] *= max(ac.min_walk_m, dist - ac.aim_short_m) / dist  # shortens the command, never cancels a needed walk
    if max_walk_m is not None and dist > max_walk_m > 0:
        need[:2] *= max_walk_m / dist
    aimed = float(np.linalg.norm(need[:2]))
    info: dict[str, Any] = {"needed": np.round(state.displacement, 4).tolist(), "distance_m": round(dist, 4), "gain_used": round(g, 3),
                            "aimed_m": round(aimed, 4)}  # fmt: skip
    if force:
        info["corrective"] = True
    if not force and (state.in_reach or dist < ac.min_walk_m):
        return None, info | {"walk": False}
    if dist < 1e-6:
        return None, info | {"walk": False, "reason": "no_displacement"}
    cmd = np.array([need[0] / g, need[1] / g, need[2]])
    b = _best(bank, cmd, min_frac, stop_by, cfg.approach.corrective.min_foot_move_m)
    if b is None:
        return None, info | {"walk": False, "reason": "empty walk bank"}
    f, sf, cost = b
    if cost > ac.max_match_cost_m:
        return None, info | {"walk": False, "reason": "no_matching_walk", "match_cost_m": round(cost, 4), "clip": f}
    m = bank.motion(f, sf, **_arm_kwargs(bank, cfg))
    end = robot_base_pose(Pose(m.root_pos[-1], m.root_quat[-1]))
    start = robot_base_pose(Pose(m.root_pos[0], m.root_quat[0]))
    cmd_xy = (start.inverse() @ end).pos[:2]
    out = info | {"walk": True, "clip": f, "stop_frame": sf, "match_cost_m": round(cost, 4), "commanded_xy": np.round(cmd_xy, 4).tolist()}
    if stop_by == "feet" and hasattr(bank, "feet_index"):
        row = next((r for r in (bank.feet_index().get(f) or []) if int(r[0]) == int(sf)), None)
        out |= {"stop_by": "feet" if row is not None and row[3] >= cfg.approach.corrective.min_foot_move_m else "pelvis_fallback",
                "commanded_feet_xy": None if row is None else [row[1], row[2]]}  # fmt: skip
    return m, out
