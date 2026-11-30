"""Clip catalogue for ``play_motion`` (ticket 155): which clip names the agent may emit in ``Subgoal.motion``.

The names and one-line descriptions live in ``configs/agent/motions.yaml`` (a test checks them against
``tracking.example_clips.list_example_clips()`` when the clips are on disk), so the tool schema does not depend on the
host having the SONIC clips. The model only ever names a clip; it never emits coordinates.

Example:
    >>> from agentic_humanoids.agent.motions import clip_names, describe_clips
    >>> len(clip_names()), clip_names()[0]
    (13, 'dance_in_da_party_001__A464')
    >>> describe_clips().splitlines()[2]
    'macarena_001__A545: the Macarena dance'
"""

from __future__ import annotations

from functools import lru_cache

import yaml

from agentic_humanoids.agent.config import repo_root

__all__ = ["motion_catalogue", "clip_names", "describe_clips"]


@lru_cache(maxsize=1)
def motion_catalogue() -> dict[str, str]:
    """``{clip_name: description}`` from ``configs/agent/motions.yaml`` (file order).

    Example:
        >>> motion_catalogue()["squat_001__A359"]
        'squat down and stand back up'
    """
    raw = yaml.safe_load((repo_root() / "configs" / "agent" / "motions.yaml").read_text())
    return {str(k): str(v) for k, v in raw["clips"].items()}


def clip_names() -> list[str]:
    """Clip names the agent may use, in catalogue order.

    Example:
        >>> "squat_001__A359" in clip_names(), "moonwalk" in clip_names()
        (True, False)
    """
    return list(motion_catalogue())


def describe_clips() -> str:
    """One ``name: description`` line per clip (goes into the ``motion`` field description of the tool schema).

    Example:
        >>> describe_clips().splitlines()[0]
        "dance_in_da_party_001__A464: freestyle party dance (the default for 'dance')"
    """
    return "\n".join(f"{k}: {v}" for k, v in motion_catalogue().items())
