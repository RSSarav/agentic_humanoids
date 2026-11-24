"""Directory of pre-generated ``CanonicalMotion`` press clips + a contact index (orchestrator-side reader).

The orchestrator re-plans a reach in the *measured* pelvis frame. When the generation service (API-1) is not used,
it picks the bank clip whose hand contact patch at the contact frame is nearest to the target (pelvis frame) and the
target-correcting arm IK (issue 130) removes the rest. Every result records ``motion_source = "bank:<clip>"``.

Index (``index.json`` next to the clips; rebuilt when missing or outdated): per clip ``name, file, side, contact_frame,
press_frame, root_z, tip_rubber_pelvis (3), patch_pelvis (3, press along +x), patch_tip_local (3)`` (at the press frame).

Example:
    >>> import tempfile
    >>> from agentic_humanoids.schemas import CanonicalMotion, save_npz
    >>> d = tempfile.mkdtemp()
    >>> m = CanonicalMotion.standing(10).copy(contact_frame=5, end_effector="right_rubber_hand")
    >>> _ = save_npz(m, f"{d}/a.npz")
    >>> bank = MotionBank(d)
    >>> e = bank.nearest([0.25, -0.2, 0.1], k=1)[0]
    >>> e["name"], e["side"], len(bank)
    ('a', 'right', 1)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from agentic_humanoids.schemas import CanonicalMotion, load_npz

__all__ = ["MotionBank", "index_entry"]

INDEX_VERSION = 2


def _side(m: CanonicalMotion) -> str:
    ee = m.end_effector or "right_rubber_hand"
    return "left" if ee.startswith("left") else "right"


def index_entry(m: CanonicalMotion, name: str, file: str) -> dict[str, Any]:
    """Contact descriptors of one clip (pelvis frame at its press frame, see ``press_clip``; press direction +x).

    Example:
        >>> from agentic_humanoids.schemas import CanonicalMotion
        >>> e = index_entry(CanonicalMotion.standing(4).copy(contact_frame=2), "s", "s.npz")
        >>> e["side"], len(e["patch_pelvis"])
        ('right', 3)
    """
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
    from agentic_humanoids.orchestrator.geometry import contact_patch, load_hand_vertices_cached

    from agentic_humanoids.orchestrator.press_clip import press_frame

    side = _side(m)
    c = press_frame(m, side, [1.0, 0.0, 0.0])
    q = np.asarray(m.q[c : c + 1], dtype=np.float64)
    tip_rubber = ArmChain(side, "rubber_hand").tip_pos(q)[0]
    wp, wr = ArmChain(side, (0.0, 0.0, 0.0)).tip_pos_rot(q)
    cp = contact_patch(wp[0], wr[0], [1.0, 0.0, 0.0], load_hand_vertices_cached(side))
    return {
        "name": name, "file": file, "side": side, "contact_frame": m.contact_frame, "press_frame": c, "num_frames": m.num_frames, "fps": m.fps,
        "root_z": float(m.root_pos[c, 2]), "tip_rubber_pelvis": tip_rubber.tolist(),
        "patch_pelvis": cp.centroid.tolist(), "patch_tip_local": cp.tip_local.tolist(),
    }


class MotionBank:
    """Read-only bank of press clips.

    Args:
        directory: folder with ``*.npz`` CanonicalMotion files (+ ``index.json``).
        rebuild: recompute the index even if ``index.json`` exists.

    Example:
        >>> MotionBank.__name__
        'MotionBank'
    """

    def __init__(self, directory: str | Path, rebuild: bool = False) -> None:
        self.dir = Path(directory)
        idx = self.dir / "index.json"
        data = None
        if idx.exists() and not rebuild:
            data = json.loads(idx.read_text())
            if data.get("version") != INDEX_VERSION:
                data = None
        if data is None:
            data = self.build_index()
            try:
                idx.write_text(json.dumps(data))
            except OSError:
                pass
        self.entries: list[dict[str, Any]] = data["entries"]
        self._patch = np.array([e["patch_pelvis"] for e in self.entries], dtype=np.float64).reshape(-1, 3)
        self._cache: dict[str, CanonicalMotion] = {}

    def __len__(self) -> int:
        return len(self.entries)

    def build_index(self) -> dict[str, Any]:
        """Scan ``*.npz`` and compute :func:`index_entry` for each (seconds for ~500 clips).

        Example:
            >>> callable(MotionBank.build_index)
            True
        """
        entries = []
        for f in sorted(self.dir.glob("*.npz")):
            try:
                m = load_npz(f)
            except Exception:  # noqa: BLE001 - unreadable clips are skipped (reported by count)
                continue
            if m.contact_frame is None:
                continue
            entries.append(index_entry(m, f.stem, f.name))
        return {"version": INDEX_VERSION, "entries": entries}

    def nearest(self, target_pelvis, k: int = 3, side: str | None = "right") -> list[dict[str, Any]]:
        """The ``k`` entries whose contact patch (press +x) is nearest to ``target_pelvis``.

        Example:
            >>> callable(MotionBank.nearest)
            True
        """
        if not self.entries:
            return []
        t = np.asarray(target_pelvis, dtype=np.float64).reshape(3)
        d = np.linalg.norm(self._patch - t, axis=1)
        if side is not None:
            d = np.where([e["side"] == side for e in self.entries], d, np.inf)
        order = np.argsort(d)[: max(1, k)]
        return [dict(self.entries[i], distance_m=float(d[i])) for i in order if np.isfinite(d[i])]

    def load(self, entry: dict[str, Any]) -> CanonicalMotion:
        """Load (cached) the clip of an index entry.

        Example:
            >>> callable(MotionBank.load)
            True
        """
        f = entry["file"]
        if f not in self._cache:
            self._cache[f] = load_npz(self.dir / f)
        return self._cache[f]
