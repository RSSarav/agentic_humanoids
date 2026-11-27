"""Stored API-1 candidate sets are only replayed for the request and the config they were made with: API-1's
``expected_config_hash`` (the hash ``generate_motion`` records), ``entry_status`` state ``stale`` (CAND regenerates it, the
sweep preflight and the replay client refuse it), and CAND recording ``config_hash`` / ``code_snapshot`` in ``entry.json``.
CPU only: the API-1 fake engine stands in for diffusion + retarget."""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from _eval_helpers import store_candidate_set

from agentic_humanoids.common.errors import AHError
from agentic_humanoids.eval.candidate_cache import (
    CachedApi1Client,
    entry_dir,
    entry_status,
    nominal_request_for,
)
from agentic_humanoids.motiongen import api
from agentic_humanoids.motiongen.api import config_hash, expected_config_hash, load_config
from agentic_humanoids.schemas.api import MotionResult

ROOT = Path(__file__).resolve().parents[2]
CELL = "z1.00_y-0.20_d0.30"
RB0 = {"pos": [0.0, 0.0, 0.0]}
OLD = "0123456789abcdef"
#: requests the 037 gate answers TARGET_UNREACHABLE before any model (button stand, button walk-up, pick)
GATED = [("press_button_stand", (0.3, -0.15, 1.5)), ("press_button", (1.6, 0.0, 2.5)), ("pick_ground", (0.7, -0.15, 0.05))]


def _req(skill: str = "press_button_stand", pos=(0.3, -0.2, 0.8), **kw) -> dict:
    return {"request_id": "h1", "skill_id": skill, "seed": 0, "num_candidates": 2,
            "target": {"position": list(pos), "frame": "robot_base", "frame_pose_world": RB0}, **kw}  # fmt: skip


@pytest.fixture(scope="module")
def fake_models():
    """API-1's warm models with the CPU fake engine (the library post-processing is the real code)."""
    from agentic_humanoids.motiongen.service.fake import FakeBackend

    be = FakeBackend()
    be.load()
    return be.models


# ---------------------------------------------------------------- 1. expected_config_hash == what API-1 records -----------
def test_expected_hash_is_the_hash_of_a_generated_result(fake_models, tmp_path):
    req = _req(options={"out_dir": str(tmp_path)})
    res = api.generate_motion(req, models=fake_models)
    assert res.state.value == "SUCCEEDED" and res.provenance.extra["source"] == "live"
    assert res.provenance.config_hash == expected_config_hash(req) == config_hash(load_config())
    assert json.loads((tmp_path / "h1" / "result.json").read_text())["provenance"]["config_hash"] == expected_config_hash(req)


@pytest.mark.parametrize("skill, pos", GATED, ids=[g[0] for g in GATED])
def test_expected_hash_is_the_hash_of_a_gated_result_with_and_without_overrides(skill, pos):
    if api.request_reachability(api.MotionRequest.model_validate(_req(skill, pos))).get("reason") == "skipped":
        pytest.skip("workspace map unavailable: the gate would not answer before generation")
    over = {"sampler": {"cfg_scale": 3.0}}
    for cfg in (None, over):
        res = api.generate_motion(_req(skill, pos), cfg=cfg)
        assert res.error.code.value == "TARGET_UNREACHABLE"
        assert res.provenance.config_hash == expected_config_hash(_req(skill, pos), cfg)
    assert expected_config_hash(_req(skill, pos), over) != expected_config_hash(_req(skill, pos))


def test_pick_and_button_hashes_differ_and_unit_requests_hash_as_buttons():
    assert expected_config_hash(_req("pick_ground")) != expected_config_hash(_req())
    for skill in ("press_button_stand", "press_button"):                 # walk-up units use the stand generator too
        r = nominal_request_for(CELL, 2, skill=skill)
        assert r["skill_id"] == "press_button_stand" and expected_config_hash(r) == config_hash(load_config())


def test_expected_hash_needs_no_model_stack():
    """The sweep preflight (sonic env) computes it: no jax / torch import, no model load."""
    code = ("import sys; from agentic_humanoids.motiongen.api import expected_config_hash as h; "
            "r = {'skill_id': 'press_button_stand', 'target': {'position': [0.3, -0.2, 1.0]}}; "
            "print(len(h(r)), len(h({**r, 'skill_id': 'pick_ground'})), 'jax' in sys.modules, 'torch' in sys.modules)")  # fmt: skip
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, cwd=ROOT)
    assert out.stdout.split() == ["16", "16", "False", "False"], out.stderr[-500:]


@pytest.mark.parametrize("bad, code", [({"target": {"position": [0.3, 0.0, 1.0]}}, "INVALID_REQUEST"),
                                       (_req("fly"), "UNKNOWN_SKILL"), (_req("kick"), "INVALID_REQUEST")])
def test_expected_hash_refuses_requests_api1_answers_without_a_hash(bad, code):
    assert api.generate_motion(bad).provenance.config_hash is None
    with pytest.raises(AHError) as e:
        expected_config_hash(bad)
    assert e.value.info.code.value == code


# ---------------------------------------------------------------- 2. entry_status: stale sets ------------------------------
def test_current_set_is_replayable_and_reports_its_hash(tmp_path):
    store_candidate_set(tmp_path, CELL, 0)                   # entry.json request carries CAND's out_dir: not compared
    st = entry_status(tmp_path, CELL, 0)
    assert (st["ok"], st["state"], st["reason"]) == (True, "succeeded", "ok")
    assert st["config_hash"] == expected_config_hash(nominal_request_for(CELL, 0))


@pytest.mark.parametrize("stored, words", [(OLD, f"config_hash {OLD} != current"), (None, "no config_hash recorded")])
def test_set_made_with_another_or_an_unknown_config_is_stale(tmp_path, stored, words):
    store_candidate_set(tmp_path, CELL, 0, config_hash=stored)
    st = entry_status(tmp_path, CELL, 0)
    assert (st["ok"], st["state"], st["config_hash"], st["n_candidates"]) == (False, "stale", stored, 8)
    assert st["reason"].startswith("stale: ") and words in st["reason"]


def test_set_made_for_another_request_is_stale_and_names_the_fields(tmp_path):
    want = nominal_request_for(CELL, 0)
    moved = {**want, "num_candidates": 4, "target": {**want["target"], "position": [0.31, -0.2, 1.0]}}
    store_candidate_set(tmp_path, CELL, 0, request=moved)
    st = entry_status(tmp_path, CELL, 0)
    assert st["state"] == "stale" and not st["ok"]
    assert "differs from the nominal request in num_candidates, target.position" in st["reason"]
    assert entry_status(tmp_path, CELL, 0, k=4)["reason"].endswith("in target.position")   # k is part of the request


def test_legacy_entries_are_stale(tmp_path):
    e = store_candidate_set(tmp_path, CELL, 0, request={"target": {"position": [0.3, -0.2, 1.0]}}, config_hash=None)
    st = entry_status(tmp_path, CELL, 0)
    assert st["state"] == "stale" and "no config_hash recorded" in st["reason"] and "differs from the nominal" in st["reason"]
    (e / "entry.json").unlink()
    assert "no readable entry.json" in entry_status(tmp_path, CELL, 0)["reason"]


def _store_failed(root: Path, code: str, result_hash: str | None, entry_hash: str | None) -> None:
    e = entry_dir(root, CELL, 0)
    e.mkdir(parents=True)
    req = nominal_request_for(CELL, 0)
    res = MotionResult(request_id=req["request_id"], state="FAILED", error={"code": code, "message": "x", "stage": "generate"},
                       provenance={"config_hash": result_hash})  # fmt: skip
    (e / "result.json").write_text(res.model_dump_json())
    ent = {"request": req, "config_hash": entry_hash}
    if entry_hash is not None:  # CAND records the hint-file digest next to the hash (store_candidate_set's rule)
        from agentic_humanoids.motiongen.api import hint_files_sha16

        ent["hint_files_sha16"] = hint_files_sha16(req)
    (e / "entry.json").write_text(json.dumps(ent))


def test_stored_api1_failures_are_checked_too(tmp_path):
    cur = expected_config_hash(nominal_request_for(CELL, 0))
    cases = [("NO_FEASIBLE_CANDIDATE", cur, cur, "failed_result"), ("NO_FEASIBLE_CANDIDATE", OLD, OLD, "stale"),
             ("GENERATION_FAILED", None, cur, "failed_result"),     # no provenance hash: CAND's entry.json one
             ("GENERATION_FAILED", None, None, "stale"), ("INTERNAL", OLD, None, "incomplete")]  # fmt: skip
    for i, (code, rh, eh, state) in enumerate(cases):
        _store_failed(tmp_path / str(i), code, rh, eh)
        assert entry_status(tmp_path / str(i), CELL, 0)["state"] == state, (code, rh, eh)


def test_a_snapshot_with_another_config_does_not_replay_old_sets(tmp_path, monkeypatch):
    """runs/ is shared by every code snapshot: a set made before a ranking re-tune is stale in the new snapshot."""
    store_candidate_set(tmp_path / "cand", CELL, 0)
    assert entry_status(tmp_path / "cand", CELL, 0)["ok"]
    snap = tmp_path / "snap"
    shutil.copytree(ROOT / "configs", snap / "configs")
    rk = snap / "configs" / "motiongen" / "ranking.yaml"
    rk.write_text(rk.read_text() + "\n# re-tuned\n")
    monkeypatch.setenv("AH_ROOT", str(snap))
    st = entry_status(tmp_path / "cand", CELL, 0)
    assert st["state"] == "stale" and "!= current" in st["reason"]
    store_candidate_set(tmp_path / "cand2", CELL, 0)            # regenerated in the new snapshot: current there
    assert entry_status(tmp_path / "cand2", CELL, 0)["ok"]


def test_replay_client_and_sweep_preflight_refuse_stale_sets(tmp_path):
    from agentic_humanoids.eval.arms import load_arms
    from agentic_humanoids.eval.backends.execute_skill_backend import ExecuteSkillBackend
    from agentic_humanoids.eval.expand import ALL_PRESENT, expand

    store_candidate_set(tmp_path, CELL, 0)
    store_candidate_set(tmp_path, CELL, 1, config_hash=OLD)
    c = CachedApi1Client(tmp_path)
    c.select(CELL, 0)
    assert c.generate_motion({"target": {"position": [0.3, -0.2, 1.0]}}).state.value == "SUCCEEDED"
    assert c.last_info["config_hash"] == expected_config_hash(nominal_request_for(CELL, 0)) and c.last_info["state"] == "succeeded"
    c.select(CELL, 1)
    r = c.generate_motion({"target": {"position": [0.3, -0.2, 1.0]}})
    assert r.error.code.value == "SERVICE_UNAVAILABLE" and "stale: config_hash" in r.error.message
    assert (c.last_info["state"], c.last_info["config_hash"]) == ("stale", OLD)
    spec = next(s for s in expand("E1", "m4a3", features=ALL_PRESENT).runs if s.arm == "B" and s.hand == "right")
    store_candidate_set(tmp_path / "p", spec.cell, spec.generation_seed, config_hash=OLD)
    msg = ExecuteSkillBackend({"adapter": "orchestrator", "candidate_cache": str(tmp_path / "p")}).preflight(spec, load_arms()["B"])
    assert msg and "stale: config_hash" in msg


# ---------------------------------------------------------------- 3. CAND (scripts/eval/precompute_candidates.py) ----------
def _cand_script():
    spec = importlib.util.spec_from_file_location("_precompute_candidates", ROOT / "scripts" / "eval" / "precompute_candidates.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cand_records_hash_and_snapshot_and_regenerates_stale_sets(tmp_path, monkeypatch, capsys, fake_models):
    mod = _cand_script()
    unit = {"cell": CELL, "seed": 0, "skill": "press_button_stand", "depth": 0.3, "y": -0.2, "z": 1.0, "hand": "right", "k": 2,
            "used_by": ["E1:B"]}  # fmt: skip
    monkeypatch.setattr(mod, "units", lambda a: {"units": [unit], "unservable": []})
    monkeypatch.setattr(api, "load_models", lambda *a, **kw: fake_models)
    monkeypatch.setenv("AH_CODE_SNAPSHOT", "m4_0123456789ab")
    a = argparse.Namespace(cmd="run", root=str(tmp_path / "cand"), shard="0/1", exp=None, profile=None, variant="right", seeds=5,
                           shards=None)  # fmt: skip
    assert mod.cmd_run(a) == 0
    d = entry_dir(a.root, CELL, 0)
    ent, res = (json.loads((d / f).read_text()) for f in ("entry.json", "result.json"))
    assert (ent["code_snapshot"], ent["state"], ent["n_candidates"]) == ("m4_0123456789ab", "SUCCEEDED", 2)
    assert ent["config_hash"] == res["provenance"]["config_hash"] == expected_config_hash(ent["request"])
    assert entry_status(a.root, CELL, 0, 2)["state"] == "succeeded"
    assert mod.cmd_run(a) == 0 and "0 unit(s) to generate" in capsys.readouterr().out       # current: nothing to do
    real = api.load_config                                                               # a motiongen config change
    monkeypatch.setattr(api, "load_config", lambda over=None: real({"sampler": {"cfg_scale": 3.0}, **(over or {})}))
    assert entry_status(a.root, CELL, 0, 2)["state"] == "stale"
    a.cmd = "plan"
    mod.cmd_plan(a)
    out = capsys.readouterr().out
    assert "1 units (1 press_button_stand), stored 0 (succeeded 0, failed_result 0), to generate 1;" in out
    assert "note: 1 stored set(s) are stale" in out
    a.cmd = "run"
    (d / f"cand_{CELL}__g0" / "cand_7.npz").write_bytes(b"left over from an older K = 8 set")
    assert mod.cmd_run(a) == 0
    assert entry_status(a.root, CELL, 0, 2)["state"] == "succeeded"
    assert sorted(p.name for p in d.glob("*/cand_*.npz")) == ["cand_0.npz", "cand_1.npz"]      # nothing old mixed in
    assert (d.parent / f"{d.name}.prev" / f"cand_{CELL}__g0" / "cand_7.npz").exists()          # previous attempt kept aside


def test_units_for_refuses_arms_that_share_a_set_with_different_k(monkeypatch):
    """A stored set has one K: two arms that share a (cell, seed, skill) unit with different num_candidates must fail at
    planning time, not as 'stale' at the smaller-K arm's preflight."""
    from agentic_humanoids.eval import arms as arms_mod
    from agentic_humanoids.eval.candidate_cache import units_for

    real = arms_mod.load_arms()
    shared = units_for([("E1", "m4r3", ["Ab", "B"])])["units"]          # Ab and B share the stand units, both K = 8: fine
    assert shared and all(u["used_by"] == ["E1:Ab", "E1:B"] and u["k"] == 8 for u in shared)
    patched = {k: (v.model_copy(update={"num_candidates": 4}) if k == "B" else v) for k, v in real.items()}
    monkeypatch.setattr(arms_mod, "load_arms", lambda *a, **kw: patched)
    with pytest.raises(ValueError, match="same num_candidates"):
        units_for([("E1", "m4r3", ["Ab", "B"])])


def test_hint_file_bytes_change_marks_a_set_stale(tmp_path):
    """config_hash only names the calibration files; a re-fit in place must still make the stored set stale."""
    import json as _json

    from agentic_humanoids.eval.candidate_cache import entry_status
    from agentic_humanoids.motiongen.api import hint_files_sha16

    cell = "z1.00_y-0.20_d0.30"
    e = store_candidate_set(tmp_path, cell, 0, skill="press_button")
    assert entry_status(tmp_path, cell, 0, 8, "press_button")["ok"]
    ent = _json.loads((e / "entry.json").read_text())
    assert ent["hint_files_sha16"] == hint_files_sha16(ent["request"]) and len(ent["hint_files_sha16"]) == 16
    ent["hint_files_sha16"] = "0" * 16                                  # as if the set file had other bytes then
    (e / "entry.json").write_text(_json.dumps(ent))
    st = entry_status(tmp_path, cell, 0, 8, "press_button")
    assert st["state"] == "stale" and not st["ok"] and "hint calibration files changed" in st["reason"]
    del ent["hint_files_sha16"]                                          # made before hint-file tracking
    (e / "entry.json").write_text(_json.dumps(ent))
    st = entry_status(tmp_path, cell, 0, 8, "press_button")
    assert st["state"] == "stale" and "no hint_files_sha16" in st["reason"]


def test_hint_files_sha16_follows_the_file_bytes(tmp_path):
    """The digest changes with the calibration file's bytes (same path), and is None for maps that read no file."""
    import shutil

    from agentic_humanoids.motiongen.api import config_hash, hint_files_sha16
    from agentic_humanoids.motiongen.config import load_config

    req = {"skill_id": "press_button", "target": {"position": [1.6, -0.15, 1.0]}}
    f = tmp_path / "set.yaml"
    shutil.copy(ROOT / "configs" / "motiongen" / "hint_calibration.yaml", f)
    over = {"hint_frame": {"per_skill": {"press_button": {"profile": "file", "calibration_file": str(f),
                                                          "calibration_key": "press_button"}}}}
    h1, c1 = hint_files_sha16(req, over), config_hash(load_config(over))
    f.write_text(f.read_text() + "\n# re-fit\n")
    assert hint_files_sha16(req, over) != h1 and config_hash(load_config(over)) == c1   # the hash alone misses it
    assert hint_files_sha16(req, {"hint_frame": {"per_skill": {"press_button": {"profile": "identity"}}}}) is None
    assert len(hint_files_sha16({"skill_id": "pick_ground", "target": {"position": [0.75, -0.15, 0.35]}})) == 16
