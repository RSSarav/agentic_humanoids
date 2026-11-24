"""Telemetry recorder and metrics for closed-loop tracking runs (issue 056).

Pure numpy; no Isaac / torch import.  The tracker pushes one row per control step (50 Hz);
:meth:`Telemetry.arrays` returns stacked arrays and :meth:`Telemetry.save` writes a compressed ``.npz``
(no pickles) plus a ``<name>.meta.json`` sidecar.  Key names follow foundation's
``agentic_humanoids.schemas.telemetry`` (``telemetry/1``) so ``eval.telemetry.load_telemetry`` reads the
file directly; tracking adds a few extra keys.

Recorded per step (MuJoCo joint order, world z-up with the env origin removed, wxyz, m, rad)
-----------------------------------------------------------------------------------------
``time_s`` sim time since reset | ``ref_time_s`` time inside the current segment's reference |
``segment_id`` | ``ref_idx`` frame index inside the segment | ``ref_q`` / ``robot_q`` / ``robot_qd`` (29) |
``ref_root_pos`` / ``robot_root_pos`` (3) | ``ref_root_quat`` / ``robot_root_quat`` (4) |
``robot_root_linvel`` / ``robot_root_angvel`` (3, world) | ``ref_body_pos`` / ``robot_body_pos`` (14, 3) |
``ref_body_quat`` / ``robot_body_quat`` (14, 4) | ``actions`` (29) | ``terminated`` | ``ref_done`` |
``guard_code`` (0 none, see ``guards.GUARD_CODES``) |
``right_hand_pos`` / ``left_hand_pos`` (3, robot ``rubber_hand`` palm point = wrist_yaw_link + :data:`RUBBER_HAND_OFFSET`) |
``ref_right_hand_pos`` / ``ref_left_hand_pos`` (3, same point on the reference) |
``foot_contact`` / ``hand_contact`` (2 bool, [left, right]: net contact force on the ankle_roll / wrist_yaw body above
``contact_force_threshold_n``; the sensor is unfiltered, so a hand flag means contact with anything, i.e. the wall,
cap or a prop in task scenes) | ``foot_contact_force_n`` / ``hand_contact_force_n`` (2, N) |
optional (scene runs): ``button_travel`` (m), ``button_vel`` (m/s), ``button_pose`` (7: env-local xyz + wxyz of the
rest-face centre), ``prop_pose`` (P, 7; names in ``prop_names``); with the cap contact sensor (``sim.cap_contact``):
``cap_hand_force_n`` (2, hand push on the cap along the press axis, [left, right] N), ``cap_total_force_n`` (net contact
force on the cap from any body, N), ``cap_non_hand_force_n`` / ``cap_non_hand_push_n`` (net minus hand: norm / press
axis, N), ``cap_link_force_n`` (18, normal force per Dex3 link, columns ``sim.dex3_hulls.HAND_LINKS``).
File-level: ``body_names``, ``segments_json``, ``schema_version`` (+ ``prop_names``).

Example:
    >>> import numpy as np
    >>> tel = Telemetry(body_names=["pelvis", "head"], segments=[])
    >>> tel.append(empty_row(n_bodies=2, time_s=0.02)); len(tel), tel.arrays()["robot_q"].shape
    (1, (1, 29))
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SCHEMA_VERSION = "telemetry/1"

#: always-present per-step keys
ROW_KEYS = (
    "time_s", "ref_time_s", "segment_id", "ref_idx", "ref_q", "robot_q", "robot_qd",
    "ref_root_pos", "robot_root_pos", "ref_root_quat", "robot_root_quat", "robot_root_linvel",
    "robot_root_angvel", "ref_body_pos", "robot_body_pos", "ref_body_quat", "robot_body_quat",
    "actions", "terminated", "ref_done", "guard_code",
    "right_hand_pos", "left_hand_pos", "ref_right_hand_pos", "ref_left_hand_pos",
    "foot_contact", "hand_contact", "foot_contact_force_n", "hand_contact_force_n",
)
#: optional per-step keys (recorded when the row has them)
OPTIONAL_KEYS = ("button_travel", "button_vel", "button_pose", "prop_pose",
                 # cap contact sensor (sim.cap_contact; columns of cap_link_force_n = sim.dex3_hulls.HAND_LINKS)
                 "cap_hand_force_n", "cap_total_force_n", "cap_non_hand_force_n", "cap_non_hand_push_n", "cap_link_force_n")
_BOOL = ("terminated", "ref_done", "foot_contact", "hand_contact")
_INT = ("segment_id", "ref_idx", "guard_code")
_F64 = ("time_s", "ref_time_s")
#: legacy key names written by the first slice (another host) -> current names
LEGACY = {"t": "time_s", "seg": "segment_id", "action": "actions"}
#: palm (DreamControl ``rubber_hand``) point in the wrist_yaw_link frame, m (MJCF ``g1_29dof.xml`` rubber_hand geom pos;
#: same values as ``adapter.fk.RUBBER_HAND_OFFSET``)
RUBBER_HAND_OFFSET = {"left": np.array([0.0415, 0.003, 0.0]), "right": np.array([0.0415, -0.003, 0.0])}


def quat_rotate(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vector(s) ``v`` (..., 3) by unit quaternion(s) ``q_wxyz`` (..., 4).

    Example:
        >>> import numpy as np
        >>> q = np.array([np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)])       # +90 deg about z
        >>> quat_rotate(q, np.array([1.0, 0, 0])).round(6).tolist()
        [0.0, 1.0, 0.0]
    """
    q = np.asarray(q_wxyz, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    w, u = q[..., :1], q[..., 1:]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def hand_points(body_pos: np.ndarray, body_quat: np.ndarray, body_names: list[str]) -> dict:
    """``rubber_hand`` palm points of both hands from the wrist_yaw_link poses: ``{"right": (3,), "left": (3,)}``.

    Example:
        >>> import numpy as np
        >>> names = ["left_wrist_yaw_link", "right_wrist_yaw_link"]
        >>> pos = np.array([[0.0, 0.2, 1.0], [0.0, -0.2, 1.0]]); quat = np.tile([1.0, 0, 0, 0], (2, 1))
        >>> {k: v.round(4).tolist() for k, v in hand_points(pos, quat, names).items()}
        {'right': [0.0415, -0.203, 1.0], 'left': [0.0415, 0.203, 1.0]}
    """
    out = {}
    for side in ("right", "left"):
        i = body_names.index(f"{side}_wrist_yaw_link")
        out[side] = np.asarray(body_pos[i], np.float64) + quat_rotate(body_quat[i], RUBBER_HAND_OFFSET[side])
    return out


def empty_row(n_bodies: int = 14, **kv) -> dict:
    """A zero row with every :data:`ROW_KEYS` entry (identity quaternions); ``kv`` overrides fields.

    Example:
        >>> r = empty_row(n_bodies=3, time_s=0.5); r["robot_body_pos"].shape, r["time_s"], r["robot_root_quat"].tolist()
        ((3, 3), 0.5, [1.0, 0.0, 0.0, 0.0])
    """
    qb = np.zeros((n_bodies, 4))
    qb[:, 0] = 1.0
    row = dict(
        time_s=0.0, ref_time_s=0.0, segment_id=0, ref_idx=0, ref_q=np.zeros(29), robot_q=np.zeros(29),
        robot_qd=np.zeros(29), ref_root_pos=np.zeros(3), robot_root_pos=np.zeros(3),
        ref_root_quat=np.array([1.0, 0, 0, 0]), robot_root_quat=np.array([1.0, 0, 0, 0]),
        robot_root_linvel=np.zeros(3), robot_root_angvel=np.zeros(3),
        ref_body_pos=np.zeros((n_bodies, 3)), robot_body_pos=np.zeros((n_bodies, 3)),
        ref_body_quat=qb.copy(), robot_body_quat=qb.copy(), actions=np.zeros(29),
        terminated=False, ref_done=False, guard_code=0,
        right_hand_pos=np.zeros(3), left_hand_pos=np.zeros(3), ref_right_hand_pos=np.zeros(3),
        ref_left_hand_pos=np.zeros(3), foot_contact=np.zeros(2, bool), hand_contact=np.zeros(2, bool),
        foot_contact_force_n=np.zeros(2), hand_contact_force_n=np.zeros(2),
    )
    row.update(kv)
    return row


@dataclass
class Telemetry:
    """Append-only per-step recorder.

    Attributes:
        body_names: names of the tracked bodies (index 0 is the pelvis / anchor).
        segments: list of dicts ``{name, segment_id, start_step, n_lead_in, n_motion, n_frames, ...}``
            appended by the tracker at every ``set_reference``/``reset``.
        prop_names: names of the props whose poses ``prop_pose`` records (scene runs).

    Example:
        >>> t = Telemetry(body_names=["pelvis"], segments=[{"name": "stand"}])
        >>> t.append(empty_row(1)); t.append(empty_row(1, time_s=0.04)); t.arrays()["time_s"].tolist()
        [0.0, 0.04]
    """

    body_names: list[str]
    segments: list[dict] = field(default_factory=list)
    prop_names: list[str] = field(default_factory=list)
    _rows: dict = field(default_factory=lambda: {k: [] for k in ROW_KEYS + OPTIONAL_KEYS})

    def __len__(self) -> int:
        """Number of recorded steps.

        Example:
            >>> len(Telemetry(body_names=[], segments=[]))
            0
        """
        return len(self._rows["time_s"])

    def append(self, row: dict) -> None:
        """Add one step.  ``row`` must contain every key in :data:`ROW_KEYS` (optional keys may be absent).

        Example:
            >>> t = Telemetry(body_names=["a"]); t.append(empty_row(1, button_travel=0.004)); len(t)
            1
        """
        for k in ROW_KEYS:
            self._rows[k].append(row[k])
        for k in OPTIONAL_KEYS:
            if k in row:
                self._rows[k].append(row[k])

    def replace_last(self, **kv) -> None:
        """Overwrite fields of the most recent row (e.g. flag the terminating step).

        Example:
            >>> t = Telemetry(body_names=["a"]); t.append(empty_row(1)); t.replace_last(terminated=True)
            >>> t.arrays()["terminated"].tolist()
            [True]
        """
        for k, v in kv.items():
            self._rows[k][-1] = v

    def arrays(self) -> dict:
        """Stack the rows into numpy arrays (float32; ``time_s``/``ref_time_s`` float64; ids int32; flags bool).

        Example:
            >>> Telemetry(body_names=[], segments=[]).arrays()["time_s"].shape
            (0,)
        """
        out = {}
        n = len(self)
        for k in ROW_KEYS + OPTIONAL_KEYS:
            v = self._rows[k]
            if k in OPTIONAL_KEYS and len(v) != n:
                continue
            if k in _BOOL:
                out[k] = np.asarray(v, dtype=bool)
            elif k in _INT:
                out[k] = np.asarray(v, dtype=np.int32)
            elif k in _F64:
                out[k] = np.asarray(v, dtype=np.float64)
            else:
                out[k] = np.asarray(v, dtype=np.float32)
        return out

    def save(self, path: str, meta: dict | None = None) -> str:
        """Write a compressed ``.npz`` (all arrays, ``body_names``, ``segments_json``, ``schema_version``)
        and ``<path without .npz>.meta.json`` (``meta`` + segments + schema version).

        Example:
            >>> import tempfile, os
            >>> p = os.path.join(tempfile.mkdtemp(), "t.npz")
            >>> _ = Telemetry(body_names=["pelvis"], segments=[]).save(p, meta={"seed": 0})
            >>> os.path.exists(p), json.load(open(p[:-4] + ".meta.json"))["seed"]
            (True, 0)
        """
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        arrs = self.arrays()
        arrs["body_names"] = np.asarray(self.body_names)
        arrs["segments_json"] = np.asarray(json.dumps(self.segments, default=_jsonable))
        arrs["schema_version"] = np.asarray(SCHEMA_VERSION)
        if self.prop_names:
            arrs["prop_names"] = np.asarray(self.prop_names)
        np.savez_compressed(path, **arrs)
        m = dict(meta or {})
        m.update(schema_version=SCHEMA_VERSION, num_steps=len(self), segments=self.segments,
                 body_names=list(self.body_names), keys=sorted(arrs))
        stem = path[:-4] if path.endswith(".npz") else path
        Path(stem + ".meta.json").write_text(json.dumps(m, indent=1, default=_jsonable))
        return path


def _jsonable(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def load_telemetry(path: str) -> dict:
    """Load a telemetry ``.npz`` into a dict of arrays (+ ``segments`` list); legacy key names are mapped.

    Example:
        >>> import tempfile, os
        >>> p = Telemetry(body_names=["pelvis"], segments=[{"name": "a"}]).save(
        ...     os.path.join(tempfile.mkdtemp(), "t.npz"))
        >>> d = load_telemetry(p); d["segments"], str(d["schema_version"])
        ([{'name': 'a'}], 'telemetry/1')
    """
    z = np.load(path, allow_pickle=False)
    out = {LEGACY.get(k, k): z[k] for k in z.files if k != "segments_json"}
    out["segments"] = json.loads(str(z["segments_json"])) if "segments_json" in z.files else []
    return out


def validate_file(path: str) -> dict:
    """Check a saved telemetry file: foundation ``schemas.telemetry.validate_telemetry`` (required keys, shapes,
    equal lengths), strictly increasing ``time_s``, no NaN/Inf in any float channel, readable segment table.

    Returns:
        ``{"valid": bool, "num_steps": int, "errors": [str], "last_guard_code": int, "terminated_rows": int}``.

    Example:
        >>> import tempfile, os
        >>> t = Telemetry(body_names=[f"b{i}" for i in range(14)]); t.append(empty_row()); t.append(empty_row(time_s=0.02))
        >>> r = validate_file(t.save(os.path.join(tempfile.mkdtemp(), "t.npz"))); r["valid"], r["num_steps"]
        (True, 2)
    """
    from agentic_humanoids.common.errors import AHError
    from agentic_humanoids.schemas.telemetry import validate_telemetry

    errors: list[str] = []
    n = 0
    try:
        d = load_telemetry(path)
    except Exception as e:  # noqa: BLE001 - report, do not raise
        return {"valid": False, "num_steps": 0, "errors": [f"unreadable: {e!r}"], "last_guard_code": 0,
                "terminated_rows": 0}
    try:
        n = validate_telemetry({k: v for k, v in d.items() if isinstance(v, np.ndarray) and v.ndim >= 1})
    except AHError as e:
        errors.append(str(e))
    t = np.asarray(d.get("time_s", []), np.float64)
    if len(t) > 1 and not np.all(np.diff(t) > 0):
        errors.append("time_s not strictly increasing")
    for k, v in d.items():
        if isinstance(v, np.ndarray) and v.dtype.kind == "f" and not np.all(np.isfinite(v)):
            errors.append(f"non-finite values in {k}")
    gc = np.asarray(d.get("guard_code", np.zeros(0)))
    return {"valid": not errors, "num_steps": int(n or len(t)), "errors": errors,
            "last_guard_code": int(gc[-1]) if len(gc) else 0,
            "terminated_rows": int(np.asarray(d.get("terminated", np.zeros(0)), bool).sum())}


def _keep_mask(tel: dict, seg: int | None, skip_lead_in: bool) -> np.ndarray:
    sid_arr = tel["segment_id"] if "segment_id" in tel else tel["seg"]
    n = len(sid_arr)
    keep = np.zeros(n, dtype=bool)
    for i, sg in enumerate(tel.get("segments", [])):
        sid = sg.get("segment_id", i)
        if seg is not None and sid != seg:
            continue
        lo = sg.get("n_lead_in", 0) if skip_lead_in else 0
        hi = sg.get("n_motion", 1 << 30)
        keep |= (sid_arr == sid) & (tel["ref_idx"] >= lo) & (tel["ref_idx"] < hi)
    keep &= ~np.asarray(tel["terminated"], dtype=bool)
    return keep


def mpjpe_l(tel: dict, seg: int | None = None, skip_lead_in: bool = True) -> float:
    """Root-relative mean per-joint position error (mm) over the tracked bodies.

    Same definition as SONIC's ``eval/all/mpjpe_l`` (``smpl_sim.compute_metrics_lite``: subtract the
    anchor body (index 0) world position from every body, then the mean L2 error over frames and
    bodies).  Terminated frames and the end-hold pad are excluded, and (default) so are the synthetic
    lead-in frames of a chained segment.

    Args:
        tel: dict from :meth:`Telemetry.arrays` / :func:`load_telemetry` (needs ``segments``).
        seg: restrict to one segment id (``None`` = all).
        skip_lead_in: drop the lead-in blend frames of each segment.

    Returns:
        mpjpe_l in millimetres (``nan`` if no frame qualifies).

    Example:
        >>> import numpy as np
        >>> T = 10
        >>> tel = dict(segment_id=np.zeros(T, int), ref_idx=np.arange(T), terminated=np.zeros(T, bool),
        ...            ref_body_pos=np.zeros((T, 3, 3)), robot_body_pos=np.zeros((T, 3, 3)),
        ...            segments=[dict(segment_id=0, n_lead_in=0, n_motion=10)])
        >>> tel["robot_body_pos"][:, 1, 0] = 0.02          # 2 cm error on one of 3 bodies
        >>> round(mpjpe_l(tel), 2)                         # (0 + 20 + 0) / 3 mm
        6.67
    """
    keep = _keep_mask(tel, seg, skip_lead_in)
    if not keep.any():
        return float("nan")
    ref = tel["ref_body_pos"][keep]
    rob = tel["robot_body_pos"][keep]
    ref = ref - ref[:, :1]
    rob = rob - rob[:, :1]
    return float(np.linalg.norm(ref - rob, axis=-1).mean() * 1000.0)


def mpjpe_g(tel: dict, seg: int | None = None, skip_lead_in: bool = True) -> float:
    """Global (world-frame) mean per-joint position error in mm; same masking as :func:`mpjpe_l`.

    Example:
        >>> import numpy as np
        >>> T = 4
        >>> tel = dict(segment_id=np.zeros(T, int), ref_idx=np.arange(T), terminated=np.zeros(T, bool),
        ...            ref_body_pos=np.zeros((T, 2, 3)), robot_body_pos=np.zeros((T, 2, 3)),
        ...            segments=[dict(n_lead_in=0, n_motion=4)])
        >>> tel["robot_body_pos"][:, :, 2] = 0.01
        >>> round(mpjpe_g(tel), 2)
        10.0
    """
    keep = _keep_mask(tel, seg, skip_lead_in)
    if not keep.any():
        return float("nan")
    return float(np.linalg.norm(tel["ref_body_pos"][keep] - tel["robot_body_pos"][keep], axis=-1).mean() * 1000.0)


def compare_runs(a: dict, b: dict, keys: tuple[str, ...] = ("robot_q", "robot_qd", "robot_root_pos",
                                                              "robot_root_quat", "robot_body_pos", "actions")) -> dict:
    """Max abs difference per channel between two telemetry dicts (determinism report, issue 138).

    Lengths are compared on the common prefix; ``len_a``/``len_b`` are reported.

    Example:
        >>> import numpy as np
        >>> a = {"robot_q": np.zeros((3, 29))}; b = {"robot_q": np.full((3, 29), 1e-3)}
        >>> r = compare_runs(a, b, keys=("robot_q",)); r["robot_q"], r["bitwise_equal"]
        (0.001, False)
    """
    out: dict = {}
    eq = True
    for k in keys:
        if k not in a or k not in b:
            continue
        n = min(len(a[k]), len(b[k]))
        d = float(np.abs(np.asarray(a[k][:n], np.float64) - np.asarray(b[k][:n], np.float64)).max()) if n else 0.0
        out[k] = round(d, 9)
        eq &= bool(np.array_equal(a[k], b[k]))
    first = next(iter(k for k in keys if k in a), None)
    out["len_a"] = int(len(a[first])) if first else 0
    out["len_b"] = int(len(b[first])) if first else 0
    out["bitwise_equal"] = bool(eq)
    return out
