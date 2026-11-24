"""Shared helpers for the eval unit tests: stored API-1 candidate sets in the ``eval.candidate_cache`` layout."""

from __future__ import annotations

import json
from pathlib import Path


def store_candidate_set(root: Path, cell: str, seed: int, *, skill: str = "press_button_stand", k: int = 8, clip=None,
                        target=(0.3, -0.2, 1.0)) -> Path:  # fmt: skip
    """Write one stored set (``k`` copies of ``clip``, default a standing clip) with per-candidate scores; return its dir."""
    from agentic_humanoids.eval.candidate_cache import entry_dir
    from agentic_humanoids.schemas import CanonicalMotion
    from agentic_humanoids.schemas.api import MotionResult
    from agentic_humanoids.schemas.motion import save_npz

    clip = clip if clip is not None else CanonicalMotion.standing(3)
    e = entry_dir(root, cell, seed, skill)
    d = e / "req"
    d.mkdir(parents=True)
    for i in range(k):
        save_npz(clip, d / f"cand_{i}.npz")
    save_npz(clip, d / "motion.npz")
    cands = [{"index": i, "valid": True, "score": 0.1 * i, "metrics": {"score_s1": -0.1 * i, "score_s2": -0.01, "cand_feasible": True}}
             for i in range(k)]  # fmt: skip
    res = MotionResult(request_id="req", state="SUCCEEDED", motion_path=str(d / "motion.npz"), candidates=cands, selected_index=0)
    (e / "result.json").write_text(res.model_dump_json())
    (e / "entry.json").write_text(json.dumps({"skill": skill, "request": {"target": {"position": list(target)}}}))
    return e


def store_fake_sets(root: Path, specs, arms) -> Path:
    """A stored set of the orchestrator fake's synthetic press clip for every (cell, seed, skill) the specs' arms replay."""
    from agentic_humanoids.eval.motion_provenance import candidate_skill
    from agentic_humanoids.orchestrator.fakes import synthetic_press_clip

    clip = synthetic_press_clip()
    done = set()
    for s in specs:
        key = (s.cell, s.generation_seed, candidate_skill(arms[s.arm]))
        if key not in done:
            store_candidate_set(root, key[0], key[1], skill=key[2], clip=clip)
            done.add(key)
    return root
