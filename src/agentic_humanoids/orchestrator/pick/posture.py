"""Pre-pick posture: the static pose the pick runtimes hold before any motion has executed (``execution.settle_pose``).

Why (Isaac telemetry, wave4 sort runs, 18 episodes / 28 picks): the holds before the first pick (``object_settle``,
``generation_hold``) used to track ``CanonicalMotion.standing`` (all joints zero). SONIC does not reach it (hip pitch
-0.23, knee +0.23, ankle -0.08 rad error; pelvis 1.2-1.6 cm behind the feet). Every pick-bank clip starts from (and keeps)
the same leg posture (hip pitch -0.20, knee 0.42, ankle -0.23 rad), so the first clip's 0.5 s lead-in moved the pelvis
+3.2 cm forward over the planted feet (19/19 first picks): pick 1 was planned from a posture it did not run in. With
``settle_pose: bank_frame0`` the holds track frame 0 of a pick-bank clip instead (legs, waist and arms of that frame), so
the robot already stands in the pick posture when the first pick is planned; the first clip's lead-in is then a no-op
in joints and root height (and in pelvis pitch unless a forward walk step preceded it; pick/README.md).

* ``bank_frame0``: frame 0 of the first ``pick_side_table`` entry (by id) of the pick bank
  (``configs/motiongen/pick.yaml`` ``bank``: ``runs/motiongen/bank_pick/v1``) whose variant is
  ``motion_source.variant``; every bank clip has the same frame 0 (measured: max spread 0 rad over the 30 entries of
  bank v1), the spread over the matching entries is recorded. No bank on this host -> ``standing`` with a warning
  (the provenance ``source`` says so).
* ``standing``: ``CanonicalMotion.standing(2)`` (the earlier behaviour).

The result is a 2-frame static :class:`~agentic_humanoids.schemas.CanonicalMotion` (root at the bank frame's height and
orientation; the tracker aligns xy / yaw on the robot) with ``provenance = {"source", "settle_pose", "entry",
"frame0_spread_rad"}``. Users: ``PickRuntimeBase.settle_motion`` (the holds of ``IsaacPickRuntime`` /
``KinematicPickRuntime`` before any motion) and ``orchestrator.executors.ready`` (``return_to_ready`` without a reference).

Example:
    >>> import tempfile
    >>> from agentic_humanoids.motiongen.cache import MotionBank
    >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
    >>> from agentic_humanoids.schemas import CanonicalMotion
    >>> b = MotionBank(tempfile.mkdtemp()); clip = CanonicalMotion.standing(5)
    >>> clip.q[:, 3] = 0.42; clip.q[:, 9] = 0.42                       # knees bent in every frame
    >>> _ = b.add(clip, "pick_side_table:side_stand", "stand", [0.3, -0.2, 0.9]); _ = b.save()
    >>> m = settle_reference(load_pick_config(), bank=b)
    >>> m.num_frames, round(float(m.q[0, 3]), 2), m.provenance["settle_pose"], m.provenance["frame0_spread_rad"]
    (2, 0.42, 'bank_frame0', 0.0)
    >>> settle_reference(load_pick_config(["execution.settle_pose=standing"])).provenance["source"]
    'CanonicalMotion.standing'
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from agentic_humanoids.schemas import CanonicalMotion

__all__ = ["settle_reference", "static_motion", "bank_frame0_entries"]

SIDE_SKILL = "pick_side_table"


def static_motion(q, root_pos, root_quat, fps: float, n: int = 2, provenance: dict | None = None) -> CanonicalMotion:
    """``n`` identical frames of one pose.

    Example:
        >>> m = static_motion(np.zeros(29), [0.0, 0.0, 0.78], [1, 0, 0, 0], 20.0); m.num_frames, float(m.root_pos[1, 2])
        (2, 0.7799999713897705)
    """
    q = np.asarray(q, dtype=np.float32).reshape(1, 29)
    rp = np.asarray(root_pos, dtype=np.float32).reshape(1, 3)
    rq = np.asarray(root_quat, dtype=np.float32).reshape(1, 4)
    return CanonicalMotion(q=np.repeat(q, n, 0), root_pos=np.repeat(rp, n, 0), root_quat=np.repeat(rq, n, 0), fps=float(fps),
                           provenance=dict(provenance or {}))  # fmt: skip


def bank_frame0_entries(bank: Any, variant: str) -> list[dict[str, Any]]:
    """Pick-bank index entries of ``pick_side_table`` with ``variant`` (sorted by id); all side-table entries when none
    has that variant.

    Example:
        >>> class B:
        ...     index = {"entries": [{"id": "pick_side_table:side_stand_2", "skill_id": "pick_side_table:side_stand", "variant": "stand"},
        ...                          {"id": "pick_side_table:side_stand_1", "skill_id": "pick_side_table:side_stand", "variant": "stand"},
        ...                          {"id": "pick_ground:g", "skill_id": "pick_ground:ground", "variant": "approach"}]}
        >>> [e["id"] for e in bank_frame0_entries(B(), "stand")]
        ['pick_side_table:side_stand_1', 'pick_side_table:side_stand_2']
    """
    side = [e for e in bank.index.get("entries", []) if str(e.get("skill_id", "")).split(":")[0] == SIDE_SKILL]
    match = [e for e in side if e.get("variant") == variant]
    return sorted(match or side, key=lambda e: e["id"])


def settle_reference(pcfg: Any, bank: Any = None) -> CanonicalMotion:
    """The pre-pick hold pose of ``pcfg.execution.settle_pose`` (module docstring); ``bank`` overrides the configured
    pick bank (``motiongen.pick.api.bank_for``).

    Example:
        >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
        >>> class NoBank:
        ...     index = {"entries": []}
        ...     root = "nowhere"
        >>> import warnings
        >>> with warnings.catch_warnings():
        ...     warnings.simplefilter("ignore")
        ...     m = settle_reference(load_pick_config(), bank=NoBank())
        >>> m.provenance["source"], m.provenance["settle_pose"]
        ('CanonicalMotion.standing (no pick_side_table entry in the pick bank at nowhere)', 'standing')
    """
    mode = str(getattr(getattr(pcfg, "execution", None), "settle_pose", "standing"))
    if mode == "bank_frame0":
        if bank is None:
            from agentic_humanoids.motiongen.pick.api import bank_for

            bank = bank_for()
        variant = str(getattr(getattr(pcfg, "motion_source", None), "variant", "stand"))
        entries = bank_frame0_entries(bank, variant)
        if entries:
            clips = [bank.load(e) for e in entries]
            q0 = np.stack([np.asarray(c.q[0], dtype=np.float64) for c in clips])
            spread = float(np.abs(q0 - q0[:1]).max())
            c = clips[0]
            prov = {"source": f"pick bank frame 0 ({entries[0]['id']})", "settle_pose": "bank_frame0", "entry": entries[0]["id"],
                    "n_entries": len(entries), "frame0_spread_rad": round(spread, 4)}  # fmt: skip
            return static_motion(c.q[0], c.root_pos[0], c.root_quat[0], c.fps, provenance=prov)
        why = f"no {SIDE_SKILL} entry in the pick bank at {getattr(bank, 'root', '?')}"
        warnings.warn(f"execution.settle_pose=bank_frame0: {why}; holding CanonicalMotion.standing", stacklevel=2)
        src = f"CanonicalMotion.standing ({why})"
    elif mode == "standing":
        src = "CanonicalMotion.standing"
    else:
        raise ValueError(f"execution.settle_pose must be bank_frame0 | standing, got {mode!r}")
    s = CanonicalMotion.standing(2)
    return static_motion(s.q[0], s.root_pos[0], s.root_quat[0], s.fps, provenance={"source": src, "settle_pose": "standing"})
