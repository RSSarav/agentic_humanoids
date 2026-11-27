"""Telemetry loading for the eval module: four on-disk layouts -> one in-memory :class:`Telemetry`.

All metrics in :mod:`agentic_humanoids.eval.metrics` consume a :class:`Telemetry`, so a layout change only touches this file.
Supported layouts (auto-detected by :func:`load_telemetry`):

* ``sim``: written by the sim agent (``runs/sim/<run>/<clip>/telemetry.npz``): keys ``t, q_ref, q, root_pos, root_quat,
  bodies_pos (T,30,3), body_names, ref_bodies_pos (T,14,3), cmd_body_names, button_travel, valid, terminated, frame``.
* ``foundation``: ``schemas.telemetry.TELEMETRY_KEYS`` (``time_s, robot_q, ref_q, robot_root_pos, robot_body_pos (T,14,3)`` ...).
* ``api2``: API-2's per-run recorder (``<run>/orchestrator/telemetry.npz``, ``OrchestratorRuntime.save_telemetry``): keys
  ``step, time_s, segment, root_pos, root_quat, q, q_ref, q_tracker, hand_tip (T,2,3), wrist_pos, wrist_quat,
  button_travel, button_force, pressed, terminated, body_names, button_pos, button_yaw``. It stores joints but no body
  positions and no reference root, so bodies come from the numpy G1 FK (``adapter.fk``, 30 MJCF bodies; it reproduces
  the recorded wrist positions to < 0.1 mm) and the reference is posed at the robot's MEASURED pelvis pose (no reference
  root is recorded; SONIC does not track root position): ``meta["reference_root"] == "robot"``, so world-frame and
  drift quantities against the reference are zero by construction (:data:`REFERENCE_ROOT_DEGENERATE` in ``metrics``).
  The tracker's reference pelvis is at most re-grounded in xy / yaw when a segment starts (open-loop reaches are not) and
  keeps the motion's own tilt. So here ``mpjpe_l`` and its subsets (root-relative) leave out the robot-vs-reference pelvis
  orientation error, ``vel_dist`` / ``accel_dist`` (world-frame, no root subtraction) leave out the pelvis velocity /
  acceleration error and pick up the robot's own pelvis motion, and ``valid`` is every row before the first termination
  (no lead-in / end-hold split): not SONIC's definitions (API-2's own ``mpjpe_l_mm`` is SONIC's ``mpjpe_l``;
  ``metrics.telemetry_row``).
  ``frame`` is the recorder row index, the index API-2's ``contact_step`` uses.
* ``compat``: the batched SONIC eval recording ``traj.npz`` (``robot_q (S,N,29), ref_q, robot_body (S,N,14,3), ref_body,
  motion_ids, frame, terminated, motion_keys``); :func:`load_compat_traj` splits it into one :class:`Telemetry` per
  motion (first monotonic pass, frames before termination).

Positions are metres in the world frame, quaternions wxyz, joints in MuJoCo/SDK order (29), 50 Hz unless ``hz`` says otherwise.
Joint columns are re-ordered by name into MuJoCo order on load (the compat ``traj.npz`` is Isaac Lab order).
Optional fields are ``None`` when the layout does not provide them (the compat recording has no quaternions, so tilt and
pelvis-frame rotation are unavailable there; metrics fall back to world axes and say so in their output).

Example:
    >>> import numpy as np
    >>> tel = synthetic_telemetry(T=6)
    >>> tel.num_frames, tel.body_names[0], tel.pelvis().shape
    (6, 'pelvis', (6, 3))
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = [
    "SONIC_BODY_NAMES",
    "Telemetry",
    "load_telemetry",
    "load_compat_traj",
    "from_arrays",
    "synthetic_telemetry",
    "synthetic_api2_arrays",
    "is_api2_layout",
    "API2_KEYS",
]

#: The 14 tracked bodies in SONIC's command order (``sonic_release/config.yaml:406-420``); index 0 is the root for mpjpe_l.
SONIC_BODY_NAMES: tuple[str, ...] = (
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
)


@dataclass
class Telemetry:
    """One run's per-step recording (T steps) in a layout-independent form.

    Attributes:
        t: (T,) seconds. q, q_ref: (T,29) robot / reference joints. root_pos: (T,3) robot pelvis (world).
        ref_root_pos: (T,3) reference pelvis. body_pos: (T,B,3) robot bodies named ``body_names``;
        ref_body_pos: (T,14,3) reference bodies named ``ref_body_names``. ``*_quat``: wxyz or None.
        valid: (T,) bool, steps that count (first pass, not terminated). terminated: (T,) bool.
        frame: (T,) motion frame index (50 Hz) used to locate the contact frame (``api2``: recorder row index).
        button_travel / button_force: (T,) cap travel (m) / contact force (N) when recorded. hand_tip: (T,2,3) press-tip
        markers (left, right) when recorded (``api2``).

    Example:
        >>> tel = synthetic_telemetry(T=4); tel.hz, bool(tel.valid.all())
        (50.0, True)
    """

    t: np.ndarray
    q: np.ndarray
    q_ref: np.ndarray
    root_pos: np.ndarray
    ref_root_pos: np.ndarray
    body_names: list[str]
    body_pos: np.ndarray
    ref_body_names: list[str]
    ref_body_pos: np.ndarray
    valid: np.ndarray
    terminated: np.ndarray
    frame: np.ndarray
    root_quat: np.ndarray | None = None
    ref_root_quat: np.ndarray | None = None
    body_quat: np.ndarray | None = None
    ref_body_quat: np.ndarray | None = None
    joint_names: list[str] | None = None
    actions: np.ndarray | None = None
    button_travel: np.ndarray | None = None
    button_force: np.ndarray | None = None
    hand_tip: np.ndarray | None = None
    key: str = ""
    layout: str = "unknown"
    meta: dict = field(default_factory=dict)

    @property
    def num_frames(self) -> int:
        """Number of steps T.

        Example:
            >>> synthetic_telemetry(T=7).num_frames
            7
        """
        return int(self.q.shape[0])

    @property
    def hz(self) -> float:
        """Sample rate from the time axis (50.0 for all current layouts).

        Example:
            >>> synthetic_telemetry().hz
            50.0
        """
        if len(self.t) < 2:
            return 50.0
        return float(round(1.0 / float(np.median(np.diff(self.t))), 6))

    def body(self, name: str, ref: bool = False) -> np.ndarray:
        """(T,3) world position of a named body (robot or reference).

        Example:
            >>> tel = synthetic_telemetry(T=3); tel.body("right_wrist_yaw_link").shape
            (3, 3)
        """
        names, arr = (
            (self.ref_body_names, self.ref_body_pos) if ref else (self.body_names, self.body_pos)
        )
        return arr[:, names.index(name)]

    def body_q(self, name: str, ref: bool = False) -> np.ndarray | None:
        """(T,4) wxyz orientation of a named body, or None if this layout has no quaternions.

        Example:
            >>> synthetic_telemetry(T=3).body_q("pelvis").shape
            (3, 4)
        """
        names, arr = (
            (self.ref_body_names, self.ref_body_quat) if ref else (self.body_names, self.body_quat)
        )
        return None if arr is None else arr[:, names.index(name)]

    def pelvis(self, ref: bool = False) -> np.ndarray:
        """(T,3) pelvis position, robot or reference.

        Example:
            >>> synthetic_telemetry(T=3).pelvis(ref=True)[0].tolist()
            [0.0, 0.0, 0.8]
        """
        return self.ref_root_pos if ref else self.root_pos

    def tracked14(self) -> tuple[np.ndarray, np.ndarray]:
        """(robot, reference) positions of the 14 SONIC bodies in SONIC order, each (T,14,3).

        Example:
            >>> r, g = synthetic_telemetry(T=3).tracked14(); r.shape, g.shape
            ((3, 14, 3), (3, 14, 3))
        """
        ri = [self.body_names.index(n) for n in SONIC_BODY_NAMES]
        gi = [self.ref_body_names.index(n) for n in SONIC_BODY_NAMES]
        return self.body_pos[:, ri].astype(np.float64), self.ref_body_pos[:, gi].astype(np.float64)


def _mj_perm(names: list[str] | None) -> np.ndarray | None:
    """Gather index that reorders joint columns named ``names`` into MuJoCo/SDK order (None if already in that order).

    The compat ``traj.npz`` stores joints in Isaac Lab order (its ``joint_names`` say so); every metric here assumes MuJoCo order.

    Example:
        >>> from agentic_humanoids.schemas.g1 import G1_JOINT_NAMES, G1_JOINT_NAMES_IL
        >>> _mj_perm(list(G1_JOINT_NAMES)) is None, _mj_perm(list(G1_JOINT_NAMES_IL))[:3].tolist()
        (True, [0, 3, 6])
    """
    from agentic_humanoids.schemas.g1 import G1_JOINT_NAMES

    if names is None or list(names) == list(G1_JOINT_NAMES):
        return None
    if sorted(names) != sorted(G1_JOINT_NAMES):
        raise ValueError("telemetry joint_names are not the 29 G1 joints")
    return np.array([list(names).index(n) for n in G1_JOINT_NAMES])


def from_arrays(d: Mapping, key: str = "") -> Telemetry:
    """Build a :class:`Telemetry` from a mapping in the ``sim``, ``foundation`` or ``api2`` layout (auto-detected).

    Example:
        >>> tel = from_arrays(_as_sim_dict(synthetic_telemetry(T=5)))
        >>> tel.layout, tel.num_frames
        ('sim', 5)
        >>> from_arrays(synthetic_api2_arrays(T=8)).layout
        'api2'
    """
    d = {k: d[k] for k in d.keys()}
    if "bodies_pos" in d:
        return _from_sim(d, key)
    if "robot_q" in d and "time_s" in d:
        return _from_foundation(d, key)
    if is_api2_layout(d):
        return _from_api2(d, key)
    raise ValueError(f"unrecognised telemetry layout, keys={sorted(d)[:12]}")


def _opt(d, k):
    return None if k not in d else np.asarray(d[k])


def _from_sim(d: dict, key: str) -> Telemetry:
    T = len(d["q"])
    valid = np.asarray(d["valid"], bool) if "valid" in d else np.ones(T, bool)
    jn = [str(n) for n in d["joint_names"]] if "joint_names" in d else None
    perm = _mj_perm(jn)
    if perm is not None:
        d = dict(
            d,
            q=np.asarray(d["q"])[:, perm],
            q_ref=np.asarray(d["q_ref"])[:, perm],
            joint_names=np.array([jn[i] for i in perm]),
        )
    return Telemetry(
        t=np.asarray(d["t"], np.float64),
        q=np.asarray(d["q"], np.float64),
        q_ref=np.asarray(d["q_ref"], np.float64),
        root_pos=np.asarray(d["root_pos"], np.float64),
        ref_root_pos=np.asarray(d["ref_bodies_pos"], np.float64)[
            :, [str(n) for n in d["cmd_body_names"]].index("pelvis")
        ],
        body_names=[str(n) for n in d["body_names"]],
        body_pos=np.asarray(d["bodies_pos"], np.float64),
        ref_body_names=[str(n) for n in d["cmd_body_names"]],
        ref_body_pos=np.asarray(d["ref_bodies_pos"], np.float64),
        valid=valid,
        terminated=np.asarray(d["terminated"], bool) if "terminated" in d else np.zeros(T, bool),
        frame=np.asarray(d["frame"]) if "frame" in d else np.arange(1, T + 1),
        root_quat=_opt(d, "root_quat"),
        ref_root_quat=None
        if "ref_bodies_quat" not in d
        else np.asarray(d["ref_bodies_quat"])[
            :, [str(n) for n in d["cmd_body_names"]].index("pelvis")
        ],
        body_quat=_opt(d, "bodies_quat"),
        ref_body_quat=_opt(d, "ref_bodies_quat"),
        joint_names=[str(n) for n in d["joint_names"]] if "joint_names" in d else None,
        actions=_opt(d, "actions"),
        button_travel=_opt(d, "button_travel"),
        key=key or (str(d["motion_key"]) if "motion_key" in d else ""),
        layout="sim",
    )


def _from_foundation(d: dict, key: str) -> Telemetry:
    T = len(d["robot_q"])
    names = list(SONIC_BODY_NAMES)
    if "robot_body_pos" not in d or "ref_body_pos" not in d:
        raise ValueError(
            "foundation telemetry without robot_body_pos/ref_body_pos cannot be used for body metrics"
        )
    term = np.asarray(d["terminated"], bool) if "terminated" in d else np.zeros(T, bool)
    valid = ~np.maximum.accumulate(term)  # steps before the first termination
    return Telemetry(
        t=np.asarray(d["time_s"], np.float64),
        q=np.asarray(d["robot_q"], np.float64),
        q_ref=np.asarray(d["ref_q"], np.float64),
        root_pos=np.asarray(d["robot_root_pos"], np.float64),
        ref_root_pos=np.asarray(d["ref_root_pos"], np.float64),
        body_names=names,
        body_pos=np.asarray(d["robot_body_pos"], np.float64),
        ref_body_names=names,
        ref_body_pos=np.asarray(d["ref_body_pos"], np.float64),
        valid=valid,
        terminated=term,
        frame=np.arange(1, T + 1),
        root_quat=_opt(d, "robot_root_quat"),
        ref_root_quat=_opt(d, "ref_root_quat"),
        body_quat=_opt(d, "robot_body_quat"),
        ref_body_quat=_opt(d, "ref_body_quat"),
        actions=_opt(d, "actions"),
        key=key,
        layout="foundation",
    )


#: Keys that identify API-2's recorder layout (``OrchestratorRuntime.save_telemetry``).
API2_KEYS = ("step", "time_s", "root_pos", "root_quat", "q", "hand_tip")


def is_api2_layout(d: Mapping) -> bool:
    """True for API-2's ``<run>/orchestrator/telemetry.npz`` keys (no ``bodies_pos``, has ``hand_tip`` and the joint record).

    Example:
        >>> is_api2_layout(synthetic_api2_arrays(T=3)), is_api2_layout(_as_sim_dict(synthetic_telemetry(T=3)))
        (True, False)
    """
    return all(k in d for k in API2_KEYS) and "bodies_pos" not in d


def _from_api2(d: dict, key: str) -> Telemetry:
    from agentic_humanoids.adapter.fk import BODY_NAMES, fk_bodies

    if "q_ref" not in d:
        raise ValueError("API-2 telemetry without q_ref (tracker reference not saved): tracking metrics need it")
    T = len(d["q"])
    q, qr = np.asarray(d["q"], np.float64), np.asarray(d["q_ref"], np.float64)
    rp, rq = np.asarray(d["root_pos"], np.float64), np.asarray(d["root_quat"], np.float64)
    if qr.shape != q.shape:
        raise ValueError(f"API-2 telemetry q_ref {qr.shape} does not match q {q.shape}")
    pos, _ = fk_bodies(q, rp, rq)
    rpos, _ = fk_bodies(qr, rp, rq)  # reference posed at the measured pelvis (no reference root is recorded)
    term = np.asarray(d["terminated"], bool) if "terminated" in d else np.zeros(T, bool)
    meta: dict = {"reference_root": "robot", "src_layout": "api2"}
    for k in ("button_pos", "button_yaw"):
        if k in d:
            meta[k] = np.asarray(d[k], np.float64).tolist()
    for k in ("segment", "pressed"):
        if k in d:
            meta[k] = np.asarray(d[k])
    names = list(BODY_NAMES)
    return Telemetry(
        t=np.asarray(d["time_s"], np.float64), q=q, q_ref=qr, root_pos=rp, ref_root_pos=rp.copy(), body_names=names,
        body_pos=pos, ref_body_names=names, ref_body_pos=rpos, valid=~np.maximum.accumulate(term), terminated=term,
        frame=np.arange(T), root_quat=rq, ref_root_quat=rq.copy(),
        button_travel=_opt(d, "button_travel"), button_force=_opt(d, "button_force"),
        hand_tip=None if "hand_tip" not in d else np.asarray(d["hand_tip"], np.float64),
        key=key, layout="api2", meta=meta,
    )  # fmt: skip


def load_telemetry(path: str | Path, key: str = "") -> Telemetry:
    """Load one ``telemetry.npz`` (sim, foundation or API-2 layout). The default key is the run directory's name (for
    API-2's ``<run>/orchestrator/telemetry.npz`` the ``<run>`` part).

    Example:
        >>> tel = load_telemetry("runs/sim/open_loop_v1/bp_0/telemetry.npz")   # doctest: +SKIP
        >>> tel.layout, tel.num_frames                                       # doctest: +SKIP
        ('sim', 535)
        >>> import tempfile; f = Path(tempfile.mkdtemp()) / "r1" / "orchestrator" / "telemetry.npz"; f.parent.mkdir(parents=True)
        >>> np.savez(f, **synthetic_api2_arrays(T=8)); t = load_telemetry(f); t.layout, t.key, t.body_pos.shape
        ('api2', 'r1', (8, 30, 3))
    """
    p = Path(path)
    with np.load(p, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    default = p.parent.parent.name if p.parent.name == "orchestrator" else p.parent.name
    return from_arrays(d, key=key or default)


def load_compat_traj(
    path: str | Path, keys: list[str] | None = None, dt: float = 0.02
) -> dict[str, Telemetry]:
    """Split a batched SONIC eval recording (``traj.npz``) into one :class:`Telemetry` per motion.

    Matches ``analyze_compat_runs.py``: for env ``e`` take rows where ``motion_ids == motion_ids[0, e]``, drop
    terminated rows, and keep only the first monotonic pass of ``frame``. ``t = frame * dt`` (the recording has no clock).
    Quaternions are absent (``root_quat is None``); the pelvis body provides ``root_pos``.

    Args:
        path: ``traj.npz``. keys: optional subset of ``motion_keys`` to load. dt: step (0.02 s).

    Returns:
        ``{motion_key: Telemetry}`` in file order (motions with fewer than 3 valid frames are skipped).

    Example:
        >>> tels = load_compat_traj("runs/compat_investigation/experiment/run2_unlocked/traj.npz")  # doctest: +SKIP
        >>> len(tels), tels["F29__dc_Pick_10_n"].num_frames                                        # doctest: +SKIP
        (54, 534)
    """
    z = np.load(path, allow_pickle=False)
    bn = [str(x) for x in z["body_names"]]
    jn = [str(x) for x in z["joint_names"]]
    mk = [str(x) for x in z["motion_keys"]]
    perm = _mj_perm(jn)
    if perm is not None:
        jn = [jn[i] for i in perm]
    n_env = z["motion_ids"].shape[1]
    out: dict[str, Telemetry] = {}
    for e in range(n_env):
        mid = int(z["motion_ids"][0, e])
        key = mk[mid]
        if keys is not None and key not in keys:
            continue
        frames = z["frame"][:, e]
        sel = z["motion_ids"][:, e] == mid
        stop = np.nonzero(np.diff(frames) < 0)[0]
        if len(stop):
            sel[stop[0] + 1 :] = False
        term_hist = z["terminated"][:, e]
        sel &= ~np.maximum.accumulate(term_hist & sel)
        idx = np.nonzero(sel)[0]
        if len(idx) < 3:
            continue
        rb = z["robot_body"][idx, e].astype(np.float64)
        gb = z["ref_body"][idx, e].astype(np.float64)
        T = len(idx)
        out[key] = Telemetry(
            t=frames[idx].astype(np.float64) * dt,
            q=z["robot_q"][idx, e].astype(np.float64)[:, perm if perm is not None else slice(None)],
            q_ref=z["ref_q"][idx, e].astype(np.float64)[
                :, perm if perm is not None else slice(None)
            ],
            root_pos=rb[:, bn.index("pelvis")],
            ref_root_pos=gb[:, bn.index("pelvis")],
            body_names=bn,
            body_pos=rb,
            ref_body_names=bn,
            ref_body_pos=gb,
            valid=np.ones(T, bool),
            terminated=np.zeros(T, bool),
            frame=frames[idx].astype(np.int64),
            joint_names=jn,
            key=key,
            layout="compat",
            meta={"src": str(path), "env": e},
        )
    return out


def synthetic_telemetry(T: int = 10, hz: float = 50.0) -> Telemetry:
    """A standing robot that tracks its reference perfectly (for doctests and unit tests).

    Example:
        >>> tel = synthetic_telemetry(T=3); tel.q.shape, tel.body_pos.shape, tel.root_pos[0].tolist()
        ((3, 29), (3, 14, 3), [0.0, 0.0, 0.8])
    """
    names = list(SONIC_BODY_NAMES)
    base = np.array(
        [
            [0, 0, 0.8], [0, 0.1, 0.6], [0, 0.1, 0.35], [0, 0.1, 0.04],
            [0, -0.1, 0.6], [0, -0.1, 0.35], [0, -0.1, 0.04],
            [0, 0, 1.0], [0, 0.2, 1.1], [0.1, 0.25, 0.95], [0.25, 0.25, 0.9],
            [0, -0.2, 1.1], [0.1, -0.25, 0.95], [0.25, -0.25, 0.9],
        ]
    )  # fmt: skip
    pos = np.tile(base, (T, 1, 1))
    quat = np.tile(np.array([1.0, 0, 0, 0]), (T, 14, 1))
    return Telemetry(
        t=np.arange(T) / hz,
        q=np.zeros((T, 29)),
        q_ref=np.zeros((T, 29)),
        root_pos=pos[:, 0].copy(),
        ref_root_pos=pos[:, 0].copy(),
        body_names=names,
        body_pos=pos.copy(),
        ref_body_names=names,
        ref_body_pos=pos.copy(),
        valid=np.ones(T, bool),
        terminated=np.zeros(T, bool),
        frame=np.arange(1, T + 1),
        root_quat=np.tile(np.array([1.0, 0, 0, 0]), (T, 1)),
        ref_root_quat=np.tile(np.array([1.0, 0, 0, 0]), (T, 1)),
        body_quat=quat.copy(),
        ref_body_quat=quat.copy(),
        key="synthetic",
        layout="synthetic",
    )


def synthetic_api2_arrays(T: int = 50, hz: float = 50.0) -> dict:
    """Arrays in API-2's recorder layout: a standing robot (pelvis 0.78 m) tracking its reference exactly, right press tip
    0.45 m ahead, the cap pushed 8 mm for the middle fifth of the run with 2 N (for tests and doctests).

    Example:
        >>> a = synthetic_api2_arrays(T=10); a["q"].shape, a["hand_tip"].shape, float(a["button_travel"].max())
        ((10, 29), (10, 2, 3), 0.008)
    """
    t = np.arange(1, T + 1) / hz
    press = (np.arange(T) >= 2 * T // 5) & (np.arange(T) < 3 * T // 5)
    tip = np.tile(np.array([[0.30, 0.25, 0.60], [0.45, -0.20, 1.00]]), (T, 1, 1))
    names = np.array(["pelvis"] + [f"body_{i}" for i in range(29)])
    return {"step": np.arange(1, T + 1), "time_s": t, "segment": np.zeros(T, np.int64), "root_pos": np.tile([0.0, 0.0, 0.78], (T, 1)),
            "root_quat": np.tile([1.0, 0.0, 0.0, 0.0], (T, 1)), "q": np.zeros((T, 29)), "q_ref": np.zeros((T, 29), np.float32),
            "q_tracker": np.zeros((T, 29), np.float32), "hand_tip": tip, "wrist_pos": tip - 0.1, "wrist_quat": np.tile([1.0, 0, 0, 0], (T, 2, 1)),
            "button_travel": np.where(press, 0.008, 0.0), "button_force": np.where(press, 2.0, 0.0), "pressed": np.cumsum(press) > 0,
            "terminated": np.zeros(T, bool), "body_names": names, "button_pos": np.array([0.4545, -0.2, 1.0]), "button_yaw": np.array(0.0)}  # fmt: skip


def _as_sim_dict(tel: Telemetry) -> dict:
    """Inverse of the sim loader for round-trip tests (positions of the 14 bodies stand in for the 30)."""
    return {
        "t": tel.t, "q": tel.q, "q_ref": tel.q_ref, "root_pos": tel.root_pos,
        "root_quat": tel.root_quat, "bodies_pos": tel.body_pos, "bodies_quat": tel.body_quat,
        "body_names": np.array(tel.body_names), "ref_bodies_pos": tel.ref_body_pos,
        "ref_bodies_quat": tel.ref_body_quat, "cmd_body_names": np.array(tel.ref_body_names),
        "valid": tel.valid, "terminated": tel.terminated, "frame": tel.frame,
    }  # fmt: skip
