"""A run that stops before asking API-1 records no stored candidate set: ``CachedApi1Client.select`` resets ``last_info``,
so the analysis' "served by more than one stored candidate set" warning only counts sets that actually served a run.
Before the reset, a run that stopped early (e.g. ``PERCEPTION_FAILED``) inherited the previous run's set from the same
worker process (the ABL D runs). CPU only."""

from __future__ import annotations

from _eval_helpers import store_candidate_set

from agentic_humanoids.eval.analysis import candidate_set_conflicts
from agentic_humanoids.eval.candidate_cache import CachedApi1Client

CELL = "z1.00_y-0.20_d0.30"
SKILL = "press_button_stand"
ASK = {"target": {"position": [0.3, -0.2, 1.0]}}


def _row(seed: int, info: dict) -> dict:
    return {"cell": CELL, "generation_seed": seed, "cand_set_skill": SKILL, "cand_set_sha16": info.get("sha16")}


def test_select_resets_last_info_so_a_run_without_a_request_records_no_set(tmp_path):
    store_candidate_set(tmp_path, CELL, 0)
    store_candidate_set(tmp_path, CELL, 1)
    worker = CachedApi1Client(tmp_path)  # one client per worker process, as in the execute-skill backend
    worker.select(CELL, 0)
    assert worker.generate_motion(ASK).state.value == "SUCCEEDED"
    first = dict(worker.last_info)
    assert first["sha16"] and first["reason"] != "not_requested"
    worker.select(CELL, 1)  # the next run stops before API-1 is asked
    stopped = dict(worker.last_info)
    assert stopped == {"cell": CELL, "generation_seed": 1, "skill": SKILL, "reason": "not_requested"}
    other = CachedApi1Client(tmp_path)  # another arm's run of the same unit is served its own set
    other.select(CELL, 1)
    assert other.generate_motion(ASK).state.value == "SUCCEEDED"
    served = dict(other.last_info)
    assert served["sha16"] and served["generation_seed"] == 1
    assert candidate_set_conflicts([_row(1, stopped), _row(1, served)]) == []
    # before the reset the stopped run kept the previous unit's entry; the helper stores identical clips per seed (same
    # content hash), so a distinct hash stands in for that other unit's set here
    stale = {**first, "sha16": "0123456789abcdef"}
    assert stale["generation_seed"] == 0 and candidate_set_conflicts([_row(1, stale), _row(1, served)]) == [f"{CELL}__g1__{SKILL}"]
