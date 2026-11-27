"""SONIC example clips as a catalogue and as :class:`~agentic_humanoids.schemas.motion.CanonicalMotion` (issue 155).

The 13 clips under ``gear_sonic_deploy/reference/example`` (dances, lunges, kicks, a squat, one-leg jumps, a turning
walk; ``_M`` = mirrored) are the motions behind the planned ``play_motion(name)`` skill. Each folder holds CSVs with a
header row: ``joint_pos.csv`` (T, 29) in **Isaac Lab** joint order, ``body_pos.csv`` / ``body_quat.csv`` (T, 14x3 /
14x4, world, quaternion wxyz, body 0 = pelvis). :func:`load_example_clip` reorders joints to MuJoCo/SDK order and takes
the root from body 0. Checked against SONIC's own motion-lib conversion of the same clips
(``runs/tracking/motions/deploy_examples.pkl``): joints equal after reordering, root position and quaternion equal to
3e-8. No ground-height fix is applied (that fix belongs to DreamControl output only). Pure numpy + pyyaml, any env.

Example:
    >>> names = list_example_clips()
    >>> len(names), names[0]
    (13, 'dance_in_da_party_001__A464')
    >>> m = load_example_clip("squat_001__A359")
    >>> m.q.shape, m.fps, m.provenance["source"]
    ((424, 29), 50.0, 'sonic_example_clip')
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = ["ClipInfo", "clip_config", "list_example_clips", "clip_info", "load_example_clip"]


def _repo_root() -> Path:
    env = os.environ.get("AH_ROOT")
    return Path(env).resolve() if env else Path(__file__).resolve().parents[3]


def clip_config() -> dict:
    """``configs/tracking/example_clips.yaml`` as a dict with ``clip_dir`` resolved against the repo root.

    Example:
        >>> c = clip_config(); c["fps"], c["mirror_suffix"], c["clip_dir"].name
        (50.0, '_M', 'example')
    """
    import yaml

    raw = yaml.safe_load((_repo_root() / "configs" / "tracking" / "example_clips.yaml").read_text())
    return {"clip_dir": _repo_root() / raw["clip_dir"], "fps": float(raw["fps"]),
            "mirror_suffix": str(raw["mirror_suffix"])}


@dataclass(frozen=True)
class ClipInfo:
    """One catalogue row: clip ``name``, ``base`` name (mirror suffix removed), ``mirrored``, ``frames``, ``duration_s``.

    Example:
        >>> ClipInfo("a_M", "a", True, 100, 2.0).base
        'a'
    """

    name: str
    base: str
    mirrored: bool
    frames: int
    duration_s: float


def list_example_clips(clip_dir: str | Path | None = None) -> list[str]:
    """Sorted clip names (folders that contain ``joint_pos.csv``).

    Example:
        >>> "squat_001__A359" in list_example_clips()
        True
    """
    d = Path(clip_dir) if clip_dir is not None else clip_config()["clip_dir"]
    return sorted(p.name for p in d.iterdir() if (p / "joint_pos.csv").is_file()) if d.is_dir() else []


def _rows(path: Path) -> int:
    with open(path) as f:
        return sum(1 for _ in f) - 1  # minus the header row


def clip_info(name: str, clip_dir: str | Path | None = None) -> ClipInfo:
    """Catalogue row for one clip (counts CSV rows; does not parse the numbers).

    Example:
        >>> i = clip_info("macarena_001__A545_M"); i.base, i.mirrored
        ('macarena_001__A545', True)
        >>> clip_info("squat_001__A359").frames, clip_info("squat_001__A359").duration_s
        (424, 8.48)
    """
    cfg = clip_config()
    d = Path(clip_dir) if clip_dir is not None else cfg["clip_dir"]
    frames = _rows(d / name / "joint_pos.csv")
    suf = cfg["mirror_suffix"]
    mirrored = name.endswith(suf)
    return ClipInfo(name, name[: -len(suf)] if mirrored else name, mirrored, frames, round(frames / cfg["fps"], 3))


def load_example_clip(name: str, clip_dir: str | Path | None = None):
    """Load one clip as a ``CanonicalMotion`` (MuJoCo joint order, root = pelvis body, wxyz, ``fps`` from config).

    Raises ``KeyError`` for an unknown clip name.

    Example:
        >>> m = load_example_clip("squat_001__A359")
        >>> round(float(m.root_pos[0, 2]), 3), m.root_quat.shape, m.provenance["clip"]
        (0.793, (424, 4), 'squat_001__A359')
    """
    from agentic_humanoids.schemas.g1 import il_to_mj
    from agentic_humanoids.schemas.motion import CanonicalMotion

    cfg = clip_config()
    d = Path(clip_dir) if clip_dir is not None else cfg["clip_dir"]
    if name not in list_example_clips(d):
        raise KeyError(f"unknown example clip {name!r}; known: {list_example_clips(d)}")
    load = lambda f: np.loadtxt(d / name / f, delimiter=",", skiprows=1, dtype=np.float64, ndmin=2)  # noqa: E731
    q_il = load("joint_pos.csv")
    root_pos, root_quat = load("body_pos.csv")[:, :3], load("body_quat.csv")[:, :4]
    return CanonicalMotion(q=il_to_mj(q_il), root_pos=root_pos, root_quat=root_quat, fps=cfg["fps"],
                           provenance={"source": "sonic_example_clip", "clip": name,
                                       "path": str((d / name).relative_to(_repo_root()))
                                       if (d / name).is_relative_to(_repo_root()) else str(d / name)})
