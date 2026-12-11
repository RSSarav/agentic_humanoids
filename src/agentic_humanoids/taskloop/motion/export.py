"""Generated motion -> SONIC reference folder that starts at the pose the controller HOLDS and ends holding its last
frame, with the hard checks (a failure is a refusal, never a warning).

Streamed motions (``stream_motion.py --manager`` into the WALK=1 controller) do not wrap to frame 0: the controller holds
the last frame until the next motion arrives. So a task-loop motion is exported as

    held pose --(min-jerk lead-in, feet planted, ``export.lead_in_s``)--> clip (slowed by ``export.slow_down_factor``,
    50 Hz) --> hold the last frame (``export.end_hold_s``)

and the reach stays where it ended (the hand at the object) instead of blending back like the old standing press. The
pose the controller holds is tracked by :class:`PoseTracker` (the executor moves it on after a completed stream, resets
it to the controller's standing pose after a soft stop or a planner walk). The arrays come from
``real.export.sonic_arrays`` (start pose ``motion``, whole-body tail: no blend back) and the checks from
``real.export.safety_check`` with ``configs/real/g1_real.yaml`` ``safety``: joint limits (adapter validation), joint
speed, and either the standing checks (legs and pelvis still during the clip; ``reach`` / ``retract`` / ``place``) or the
whole-body checks (root speed and travel, crouch depth, floor clearance, static balance; ``whole_body.kinds``). The
last-frame-equals-first check of the wrap mode does not apply. Every motion also gets the static-balance check with
the Inspire hands' extra wrist mass (``safety.whole_body.wrist_extra_mass_kg``): the hand mass is accounted for.

Files of one motion (``export.out_dir/<motion_id>/``): ``reference/<motion_id>/*.csv`` (what is copied to the robot),
``motion.npz`` (the CanonicalMotion that was exported, 50 Hz, lead-in included), ``reference_q.npz`` (the 50 Hz joint
reference the tracking monitor compares against), ``meta.json`` (spec, checks, start / final pose, folder digest).

Example (a standing clip from the controller's standing pose):
    >>> import tempfile
    >>> from agentic_humanoids.schemas import CanonicalMotion
    >>> from agentic_humanoids.taskloop.motion.config import load_motion_config
    >>> tr = PoseTracker.controller_default()
    >>> m = CanonicalMotion.standing(40, fps=20.0, pelvis_height_m=0.757)
    >>> m.q[:] = tr.held.q
    >>> ex = export_motion(m, tr.held, "posture", tempfile.mkdtemp(), "m0", load_motion_config(), writer="builtin")
    >>> ex.checks.ok, ex.checks.joint_limit_violations, sorted(p.name for p in ex.ref_dir.iterdir())[:3]
    (True, 0, ['body_ang_vel.csv', 'body_lin_vel.csv', 'body_pos.csv'])
    >>> ex.info["num_frames"], ex.meta["start_q_mj"] == [round(x, 6) for x in tr.held.q]
    (331, True)
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from agentic_humanoids.schemas import CanonicalMotion, save_npz
from agentic_humanoids.taskloop.interfaces import ExportChecks
from agentic_humanoids.taskloop.motion.config import MotionTrackConfig

__all__ = ["HeldPose", "PoseTracker", "strip_yaw", "Exported", "with_lead_in", "export_motion", "write_builtin", "folder_digest",
           "CSV_FILES"]  # fmt: skip

#: the CSVs of a reference folder (the deploy's ``convert_single_motion`` names; streaming reads the first three)
CSV_FILES = ("joint_pos", "joint_vel", "body_quat", "body_pos", "body_lin_vel", "body_ang_vel")


@dataclass
class HeldPose:
    """The pose the controller holds: 29 joints (MuJoCo order) and the pelvis orientation (wxyz) in ``robot_base``.

    Example:
        >>> HeldPose([0.0] * 29).root_quat
        (1.0, 0.0, 0.0, 0.0)
    """

    q: list[float]
    root_quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    source: str = "controller_default"


def strip_yaw(root_quat: Any) -> tuple[float, float, float, float]:
    """``wxyz`` quaternion with its yaw (about world z) removed: ``yaw_quat(q)^-1 * q`` (roll / pitch kept).

    Example:
        >>> import math; [round(x, 6) + 0.0 for x in strip_yaw((math.cos(0.5), 0.0, 0.0, math.sin(0.5)))]
        [1.0, 0.0, 0.0, 0.0]
    """
    import math

    w, x, y, z = (float(v) for v in root_quat)
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    c, s = math.cos(yaw / 2.0), math.sin(yaw / 2.0)  # yaw_quat^-1 = (c, 0, 0, -s); product (c,0,0,-s) * (w,x,y,z)
    out = (c * w + s * z, c * x + s * y, c * y - s * x, c * z - s * w)
    n = math.sqrt(sum(v * v for v in out)) or 1.0
    return tuple(round(v / n, 9) + 0.0 for v in out)  # type: ignore[return-value]


class PoseTracker:
    """Which pose the controller holds now (shared by the generator, which starts every motion there, and the
    executor, which refuses a motion that does not start there).

    Example:
        >>> t = PoseTracker.controller_default(); t.held.source, round(t.held.q[3], 3)
        ('controller_default', 0.669)
        >>> t.hold([0.1] * 29, (1.0, 0.0, 0.0, 0.0), "m3"); t.held.source
        'm3'
        >>> t.reset("soft stop"); t.held.source, t.history[-1]
        ('controller_default', 'reset: soft stop')
        >>> import math; t.hold([0.1] * 29, (math.cos(0.26), 0.0, 0.0, math.sin(0.26)), "turn"); t.held.root_quat  # 30 deg yaw dropped
        (1.0, 0.0, 0.0, 0.0)
    """

    def __init__(self, default_q: list[float]) -> None:
        self.default_q = [float(x) for x in default_q]
        self.held = HeldPose(list(self.default_q))
        self.history: list[str] = []

    @classmethod
    def controller_default(cls) -> PoseTracker:
        """Tracker at the deploy's standing pose (``configs/real/g1_real.yaml`` ``export.controller_default_q_mj``).

        Example: see the class docstring.
        """
        from agentic_humanoids.real.config import load_real_config

        return cls(load_real_config().export.controller_default_q_mj)

    def hold(self, q: list[float], root_quat: Any, source: str) -> None:
        """The controller now holds ``q`` (after a completed stream). The clip's final yaw is dropped from
        ``root_quat`` (only roll / pitch kept): ``robot_base`` re-anchors at the robot after every move, so a turn's
        yaw must not rotate the next feasibility check / IK correction (review fix).

        Example: see the class docstring.
        """
        self.held = HeldPose([float(x) for x in q], strip_yaw(root_quat), source)  # type: ignore[arg-type]
        self.history.append(f"hold: {source}")

    def reset(self, why: str) -> None:
        """Back to the controller's standing pose (soft stop + Init, or the planner's standing after a walk).

        Example: see the class docstring.
        """
        self.held = HeldPose(list(self.default_q))
        self.history.append(f"reset: {why}")


@dataclass
class Exported:
    """Result of :func:`export_motion`.

    Example: see the module docstring.
    """

    checks: ExportChecks
    motion_dir: Path
    ref_dir: Path
    npz_path: Path
    meta_path: Path
    info: dict[str, Any]
    meta: dict[str, Any] = field(default_factory=dict)


def _min_jerk(n: int) -> np.ndarray:
    s = np.linspace(0.0, 1.0, max(n, 2))
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def with_lead_in(m: CanonicalMotion, held: HeldPose, mc: MotionTrackConfig) -> tuple[CanonicalMotion, int]:
    """Slow ``m`` down, resample it to 50 Hz and put the min-jerk lead-in from ``held`` in front (feet planted, the
    pelvis placed from the feet as ``real.export`` does). Returns ``(motion, lead_in_frames)``.

    Example:
        >>> from agentic_humanoids.taskloop.motion.config import load_motion_config
        >>> m = CanonicalMotion.standing(20, fps=20.0); mm, n = with_lead_in(m, HeldPose([0.0] * 29), load_motion_config())
        >>> mm.fps, n, mm.num_frames
        (50.0, 75, 170)
    """
    from agentic_humanoids.adapter.resample import resample
    from agentic_humanoids.adapter.timescale import time_scale
    from agentic_humanoids.real.capture import pelvis_pose_from_state

    e = mc.export
    s = time_scale(m, float(e.slow_down_factor), method="cubic") if e.slow_down_factor > 1.0 else m
    m50 = resample(s, 50.0, method="cubic", clamp=True)
    q, rp, rq = (np.asarray(x, np.float64) for x in (m50.q, m50.root_pos, m50.root_quat))
    n = int(round(e.lead_in_s * 50.0))
    b = _min_jerk(n)[:, None]
    q0 = np.asarray(held.q, float)
    ql = q0 + b * (q[0] - q0)
    off = rp[0] - pelvis_pose_from_state(q[0], [1.0, 0.0, 0.0, 0.0])[0].pos
    rl = np.array([pelvis_pose_from_state(x, [1.0, 0.0, 0.0, 0.0])[0].pos for x in ql]) + off
    out = CanonicalMotion(q=np.concatenate([ql, q]), root_pos=np.concatenate([rl, rp]),
                          root_quat=np.concatenate([np.repeat(rq[:1], n, 0), rq]), fps=50.0,
                          contact_frame=None if m50.contact_frame is None else m50.contact_frame + n,
                          target=dict(m.target), provenance=dict(m.provenance))  # fmt: skip
    return out, n


def folder_digest(d: str | Path) -> str:
    """sha256 over the folder's files (names and bytes, sorted): what was checked is what is streamed.

    Example:
        >>> import tempfile; d = Path(tempfile.mkdtemp()); _ = (d / "a.csv").write_text("x")
        >>> folder_digest(d)[:12]
        '9373a85ea940'
    """
    h = hashlib.sha256()
    for p in sorted(Path(d).iterdir()):
        if p.is_file():
            h.update(p.name.encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


def write_builtin(arrays: dict[str, np.ndarray], ref_dir: Path) -> Path:
    """The six CSVs of the deploy's ``convert_single_motion`` (same names, headers, ``%.6f``), without its metadata
    text files (a streamed motion needs only the CSVs; ``stream_motion.py`` reads joint_pos / joint_vel / body_quat).

    Example: see the module docstring.
    """
    ref_dir.mkdir(parents=True, exist_ok=True)
    t = len(arrays["joint_pos"])
    hdr = {"joint_pos": lambda i: f"joint_{i}", "joint_vel": lambda i: f"joint_vel_{i}",
           "body_pos": lambda i: f"body_{i // 3}_{'xyz'[i % 3]}", "body_quat": lambda i: f"body_{i // 4}_{'wxyz'[i % 4]}",
           "body_lin_vel": lambda i: f"body_{i // 3}_vel_{'xyz'[i % 3]}",
           "body_ang_vel": lambda i: f"body_{i // 3}_angvel_{'xyz'[i % 3]}"}  # fmt: skip
    src = {"joint_pos": "joint_pos", "joint_vel": "joint_vel", "body_pos": "body_pos_w", "body_quat": "body_quat_w",
           "body_lin_vel": "body_lin_vel_w", "body_ang_vel": "body_ang_vel_w"}  # fmt: skip
    for name in CSV_FILES:
        a = np.asarray(arrays[src[name]], np.float64).reshape(t, -1)
        lines = [",".join(hdr[name](i) for i in range(a.shape[1]))] + [",".join(f"{v:.6f}" for v in row) for row in a]
        (ref_dir / f"{name}.csv").write_text("\n".join(lines) + "\n")
    return ref_dir


def _writer(kind: str, hosts: dict[str, str] | None) -> Any:
    """The deploy's writer (``deploy``, or ``auto`` when ``AH_SONIC_DEPLOY_DIR`` holds it on this computer), else None."""
    if kind == "builtin":
        return None
    from agentic_humanoids.real.export import load_writer

    d = (hosts or {}).get("AH_SONIC_DEPLOY_DIR")
    try:
        if not d:
            raise FileNotFoundError("AH_SONIC_DEPLOY_DIR not set")
        return load_writer(d)
    except FileNotFoundError:
        if kind == "deploy":
            raise
        return None


def export_motion(m: CanonicalMotion, held: HeldPose, kind: str, out_dir: str | Path, motion_id: str, mc: MotionTrackConfig,
                  *, hosts: dict[str, str] | None = None, writer: str | None = None, extra_meta: dict[str, Any] | None = None,
                  lead_in: bool = True) -> Exported:  # fmt: skip
    """Export ``m`` (robot_base frame) as a hold-at-end streamed reference starting at ``held`` and check it.

    ``kind`` (``DCMotionSpec.kind``) picks the standing or the whole-body checks; ``lead_in=False`` when ``m`` already
    starts at ``held`` at 50 Hz (the IK correction). Never raises for a failed check: see ``checks``.

    Example: see the module docstring.
    """
    from agentic_humanoids.real.balance import com_positions, support_margin
    from agentic_humanoids.real.config import ExportCfg, load_real_config
    from agentic_humanoids.real.export import safety_check, sonic_arrays, write_reference_folder

    rc = load_real_config()
    e = mc.export
    if lead_in:
        mm, n_lead = with_lead_in(m, held, mc)
    else:
        mm, n_lead = m, 0
    ecfg = ExportCfg(slow_down_factor=1.0, start_pose="motion", controller_default_q_mj=rc.export.controller_default_q_mj,
                     start_hold_s=e.start_hold_s, end_hold_s=e.end_hold_s, motion_name=motion_id)  # fmt: skip
    arrays, info = sonic_arrays(mm, ecfg, whole_body=True)  # start at the motion, no blend back, hold the last frame
    wb = kind in mc.whole_body.kinds
    a0 = int(round(e.start_hold_s * 50.0))
    info["whole_body"] = wb
    info["task_frames"] = [a0 + n_lead, a0 + mm.num_frames]  # the clip itself: the lead-in may move the legs (held pose)
    info["lead_in_frames"] = n_lead
    safety = rc.safety.model_copy(update={"start_end_match_rad": float("inf")})  # held at the end, never wrapped
    rep = safety_check(arrays, info, safety)
    fails, met = list(rep["failures"]), rep["metrics"]
    if not wb:  # the hand mass in the static balance of standing motions too (whole-body motions already have it)
        w = rc.safety.whole_body
        q, rp, rq = np.asarray(info["q_mj"]), np.asarray(info["root_pos"]), np.asarray(info["root_quat"])
        marg = support_margin(com_positions(q, rp, rq, w.wrist_extra_mass_kg), q, rp, rq)
        met["min_com_support_margin_m"] = float(marg.min())
        if marg.min() < w.min_com_support_margin_m:
            fails.append(f"min_com_support_margin_m {marg.min():.3f} < {w.min_com_support_margin_m} (hand mass "
                         f"{w.wrist_extra_mass_kg} kg per wrist)")
    start_dev = float(np.abs(np.asarray(info["q_mj"][0]) - np.asarray(held.q)).max())
    met["start_vs_held_rad"] = start_dev
    if start_dev > e.start_match_rad:
        fails.append(f"first frame is {start_dev:.3f} rad from the held pose (> {e.start_match_rad})")
    checks = ExportChecks(ok=not fails, joint_limit_violations=int(met.get("joint_limit_violations", 0)),
                          peak_joint_speed_rad_s=round(float(met["max_joint_speed_rad_s"]), 4),
                          max_joint_speed_rad_s=float(rc.safety.max_joint_speed_rad_s), messages=fails)  # fmt: skip
    md = Path(out_dir) / motion_id
    md.mkdir(parents=True, exist_ok=True)
    w = _writer(writer or e.writer, hosts)
    ref = md / "reference" / motion_id
    if w is None:
        write_builtin(arrays, ref)
    else:
        write_reference_folder(arrays, md / "reference", motion_id, w)
    npz = save_npz(mm, md / "motion.npz")
    np.savez_compressed(md / "reference_q.npz", q_mj=np.asarray(info["q_mj"], np.float32), fps=np.float32(50.0))
    qf, rqf = np.asarray(info["q_mj"][-1], float), np.asarray(info["root_quat"][-1], float)
    meta = {"motion_id": motion_id, "kind": kind, "whole_body": wb, "fps": 50.0, "num_frames": info["num_frames"],
            "duration_s": info["duration_s"], "lead_in_frames": n_lead, "task_frames": info["task_frames"],
            "checks": checks.model_dump(), "metrics": {k: (round(v, 5) if isinstance(v, float) else v) for k, v in met.items()},
            "start_q_mj": [round(float(x), 6) for x in info["q_mj"][0]], "held_source": held.source,
            "final_q_mj": [round(float(x), 6) for x in qf], "final_root_quat": [round(float(x), 6) for x in rqf],
            "reference_dir": str(ref), "reference_digest": folder_digest(ref),
            "writer": "builtin" if w is None else "deploy", **(extra_meta or {})}  # fmt: skip
    mp = md / "meta.json"
    mp.write_text(json.dumps(meta, indent=1, default=str))
    return Exported(checks, md, ref, Path(npz), mp, info, meta)
