"""SONIC motion-lib PKL exporter (issue 132): CanonicalMotion(s) -> joblib dict usable by SONIC's loader.

Entry schema (adapted from ``gear_sonic/data_process/convert_soma_csv_to_motion_lib.py:250-303``; the converter
is not modified, ``DOF_AXIS`` is copied here and checked against it in the sonic-env test):

====================  =========  ==============================================================
key                   shape      content
====================  =========  ==============================================================
``root_trans_offset`` (T, 3)     ``root_pos`` (metres, z-up)
``root_rot``          (T, 4)     root quaternion **xyzw** (the only place xyzw appears)
``pose_aa``           (T, 30, 3) body 0 = root rotation vector (scipy ``as_rotvec``), bodies 1..29 =
                                 ``DOF_AXIS[mj] * q[mj]``
``dof``               (T, 29)    joint angles, MuJoCo order (the loader ignores it; it re-derives
                                 ``dof_pos = pose_aa.sum(-1)`` after FK)
``smpl_joints``       (T, 24, 3) zeros
``fps``               int/float  the native fps (20 for DC; SONIC resamples to 50 Hz itself: 215 -> 535)
====================  =========  ==============================================================

**Single height-fix rule:** the exporter never shifts heights. The adapter already grounded the motion (042:
foot sole at z = 0, +0.035 m over DC's ankle-origin convention); SONIC must load with ``fix_height = no_fix`` (its
default, ``motion_lib_base.py:242``). ``extra_height_m`` exists only for callers that deliberately want a different
convention and is recorded in the sidecar. A sidecar ``<path>.meta.json`` records names, fps, T, the SONIC commit,
per-motion provenance (source, grounding), the strict mapping report and the exporter version.

**Strict 27+zeros gate (binding user decision):** :func:`export_motionlib` passes every motion through
:func:`~agentic_humanoids.adapter.strict.enforce_strict`. A motion with non-zero waist roll/pitch (MuJoCo idx 13, 14) is
refused with :class:`~agentic_humanoids.adapter.strict.WaistNonZeroError` (``detail.motion`` names it) unless
``strict.waist_policy=arm_reik`` (config or the ``policy`` argument), which exports the arm re-IK projection instead.
:func:`motion_to_entry` is the raw, unchecked conversion.

Example:
    >>> import tempfile, os, joblib
    >>> from agentic_humanoids.schemas import CanonicalMotion
    >>> p = os.path.join(tempfile.mkdtemp(), "m.pkl")
    >>> _ = export_motionlib({"stand": CanonicalMotion.standing(20)}, p)
    >>> e = joblib.load(p)["stand"]
    >>> e["pose_aa"].shape, e["root_rot"][0].tolist(), e["fps"]
    ((20, 30, 3), [0.0, 0.0, 0.0, 1.0], 20)
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import joblib
import numpy as np
from scipy.spatial.transform import Rotation

from agentic_humanoids.adapter.config import AdapterConfig, load_adapter_config
from agentic_humanoids.adapter.strict import WaistNonZeroError, enforce_strict
from agentic_humanoids.common.errors import AHError, ErrorCode, make_error
from agentic_humanoids.frames import quat_wxyz_to_xyzw
from agentic_humanoids.schemas import CanonicalMotion

__all__ = ["DOF_AXIS", "export_motionlib", "motion_to_entry", "ExportError", "EXPORTER_VERSION"]

EXPORTER_VERSION = "1"
_REPO = Path(__file__).resolve().parents[3]

#: Per-joint rotation axis, MuJoCo order; copied from ``convert_soma_csv_to_motion_lib.py:94-116``
#: (equality with SONIC's constant is asserted in ``tests/sim/test_adapter_sonic_roundtrip.py``).
DOF_AXIS = np.array(
    [[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 0], [1, 0, 0]] * 2
    + [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    + [[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, 1, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]] * 2,
    dtype=np.float32,
)  # fmt: skip
_NAME_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")


class ExportError(AHError):
    """Bad motion name / empty input (``INVALID_REQUEST``).

    Example:
        >>> try: export_motionlib({"bad name!": CanonicalMotion.standing(3)}, "/tmp/x.pkl")
        ... except ExportError as e: e.code.value
        'INVALID_REQUEST'
    """

    def __init__(self, message: str, **detail):
        super().__init__(
            make_error(
                ErrorCode.INVALID_REQUEST, message, stage="adapter.export_sonic", detail=detail
            )
        )


def motion_to_entry(motion: CanonicalMotion, extra_height_m: float = 0.0) -> dict:
    """One SONIC motion-lib entry (see the module table). Raw conversion: no strict check (use :func:`export_motionlib`).

    Example:
        >>> e = motion_to_entry(CanonicalMotion.standing(5))
        >>> sorted(e), e["dof"].dtype
        (['dof', 'fps', 'pose_aa', 'root_rot', 'root_trans_offset', 'smpl_joints'], dtype('float32'))
    """
    t = motion.num_frames
    q = motion.q.astype(np.float32)
    quat_xyzw = quat_wxyz_to_xyzw(motion.root_quat.astype(np.float64))
    pos = motion.root_pos.astype(np.float32).copy()
    pos[:, 2] += np.float32(extra_height_m)
    pose_aa = np.zeros((t, 30, 3), dtype=np.float32)
    pose_aa[:, 1:, :] = DOF_AXIS[None] * q[:, :, None]
    pose_aa[:, 0, :] = Rotation.from_quat(quat_xyzw).as_rotvec()
    fps = int(motion.fps) if float(motion.fps).is_integer() else float(motion.fps)
    return {
        "root_trans_offset": pos,
        "pose_aa": pose_aa,
        "dof": q,
        "root_rot": quat_xyzw.astype(np.float32),
        "smpl_joints": np.zeros((t, 24, 3), dtype=np.float32),
        "fps": fps,
    }


def _sonic_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(_REPO / "submodules/GR00T-WholeBodyControl"), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip() or None  # fmt: skip
    except Exception:
        return None


def export_motionlib(
    motions: dict[str, CanonicalMotion], path: str | Path, extra_height_m: float = 0.0, compress: bool = True,
    cfg: AdapterConfig | None = None, policy: str | None = None,
) -> Path:  # fmt: skip
    """Write ``{name: entry}`` with ``joblib.dump`` (single file) plus ``<path>.meta.json``; returns ``path``.

    Names must be unique, filesystem-safe (``[A-Za-z0-9_.-]``) and non-empty. Every motion passes the strict gate
    (:func:`~agentic_humanoids.adapter.strict.enforce_strict`, ``policy`` default ``strict.waist_policy``) before
    anything is written; the sidecar records each motion's mapping report.

    Raises:
        ExportError: bad name / empty input. WaistNonZeroError: a motion uses waist roll/pitch (policy ``reject``).

    Example:
        >>> import tempfile, os, json
        >>> d = tempfile.mkdtemp(); p = export_motionlib({"a": CanonicalMotion.standing(4)}, os.path.join(d, "o.pkl"))
        >>> meta = json.load(open(str(p) + ".meta.json")); meta["motions"]["a"]["frames"], meta["motions"]["a"]["mapping"]["waist_policy"]
        (4, 'zero')
        >>> m = CanonicalMotion.standing(4); q = m.q.copy(); q[:, 13] = 0.3
        >>> try: export_motionlib({"waisty": m.copy(q=q)}, os.path.join(d, "w.pkl"))
        ... except WaistNonZeroError as e: e.info.detail["reason"], e.info.detail["motion"], os.path.exists(os.path.join(d, "w.pkl"))
        ('waist_nonzero', 'waisty', False)
    """
    if not motions:
        raise ExportError("no motions to export")
    for n in motions:
        if not _NAME_RE.match(n):
            raise ExportError(f"unsafe motion name {n!r}", name=n)
    cfg = cfg or load_adapter_config()
    checked: dict[str, CanonicalMotion] = {}
    mapping: dict[str, dict] = {}
    for n, m in motions.items():
        try:
            checked[n], mapping[n] = enforce_strict(m, cfg, policy)
        except WaistNonZeroError as e:
            e.info.detail["motion"] = n
            raise
    motions = checked
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    entries = {n: motion_to_entry(m, extra_height_m) for n, m in motions.items()}
    joblib.dump(entries, path, compress=compress)
    meta = {
        "exporter_version": EXPORTER_VERSION,
        "sonic_commit": _sonic_commit(),
        "fix_height": "no_fix",
        "extra_height_m": extra_height_m,
        "strict": {"waist_policy": policy or cfg.strict.waist_policy, "waist_tol_rad": cfg.strict.waist_tol_rad},
        "motions": {
            n: {
                "frames": m.num_frames, "fps": m.fps, "contact_frame": m.contact_frame,
                "end_effector": m.end_effector, "target_world": m.target.get("world"),
                "grounded": m.provenance.get("grounded"), "source_path": m.provenance.get("source_path"),
                "phases": [p.to_json() for p in m.phases], "mapping": mapping[n],
            }
            for n, m in motions.items()
        },
    }  # fmt: skip
    Path(str(path) + ".meta.json").write_text(json.dumps(meta, indent=1))
    return path
