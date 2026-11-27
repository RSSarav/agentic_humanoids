"""Shared helpers for the eval unit tests: stored API-1 candidate sets in the ``eval.candidate_cache`` layout."""

from __future__ import annotations

import json
from pathlib import Path

#: ``config_hash`` value of :func:`store_candidate_set` meaning "the hash API-1 would record for the request now"
CURRENT = "current"


def store_candidate_set(root: Path, cell: str, seed: int, *, skill: str = "press_button_stand", k: int = 8, clip=None,
                        request: dict | None = None, config_hash: str | None = CURRENT) -> Path:  # fmt: skip
    """Write one stored set (``k`` copies of ``clip``, default a standing clip) with per-candidate scores; return its dir.

    The entry is current (replayable) by default: ``entry.json`` holds the unit's nominal request (as CAND writes it, with
    ``options.out_dir``) and ``result.json`` / ``entry.json`` the config hash API-1 records for it now. ``request``
    replaces the stored request; ``config_hash`` = another string stores that hash, ``None`` stores none (a set made
    before config tracking, so also no ``hint_files_sha16``; otherwise the current digest is stored).
    """
    from agentic_humanoids.eval.candidate_cache import entry_dir, nominal_request_for
    from agentic_humanoids.motiongen.api import expected_config_hash, hint_files_sha16
    from agentic_humanoids.schemas import CanonicalMotion
    from agentic_humanoids.schemas.api import MotionResult
    from agentic_humanoids.schemas.motion import save_npz

    clip = clip if clip is not None else CanonicalMotion.standing(3)
    e = entry_dir(root, cell, seed, skill)
    req = request if request is not None else nominal_request_for(cell, seed, k=k, skill=skill)
    if isinstance(req.get("options"), dict):
        req = {**req, "options": {**req["options"], "out_dir": str(e)}}
    h = expected_config_hash(req) if config_hash == CURRENT else config_hash
    d = e / "req"
    d.mkdir(parents=True)
    for i in range(k):
        save_npz(clip, d / f"cand_{i}.npz")
    save_npz(clip, d / "motion.npz")
    cands = [{"index": i, "valid": True, "score": 0.1 * i, "metrics": {"score_s1": -0.1 * i, "score_s2": -0.01, "cand_feasible": True}}
             for i in range(k)]  # fmt: skip
    res = MotionResult(request_id="req", state="SUCCEEDED", motion_path=str(d / "motion.npz"), candidates=cands, selected_index=0,
                       provenance={"config_hash": h})  # fmt: skip
    (e / "result.json").write_text(res.model_dump_json())
    ent = {"skill": skill, "request": req, "config_hash": h}
    if config_hash is not None:  # a set made with config tracking also records the hint-file digest (current one)
        ent["hint_files_sha16"] = hint_files_sha16(req)
    (e / "entry.json").write_text(json.dumps(ent))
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
