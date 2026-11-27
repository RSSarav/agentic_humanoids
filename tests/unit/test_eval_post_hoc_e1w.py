"""Post hoc experiment E1W (issue 146): closed-loop re-grounding after a walk-up (arms Bw = C3, BSw = C3+S2). CPU only.

E1W was designed after the E1 results were seen, so it lives outside the pre-registration (``configs/experiments/post_hoc/``,
``eval.post_hoc``). Pinned here:
  * the post hoc files are outside the protocol bundle: ``protocol_files`` lists none of them and editing them changes neither
    the bundle hash nor the amendment hash (so no pre-registered plan, reuse key or analysis changes);
  * the registry is validated (POST HOC label, paths inside post_hoc/, no pre-registered id, ``after`` pre-registered) and
    ``load_arms()`` adds the post hoc arms, refusing an arm id defined twice;
  * E1W's ``m4hr`` expansion is 350 runs (70 per arm, DR on only); its A / B / BS runs are E1 ``m4r5``'s DR-on runs (run ids,
    reuse keys, protocol hash) and its Bw / BSw units are A's;
  * Bw / BSw differ from A only in the loop fields and from B / BS only in the request; ``build_request`` sends A's walk-up
    request closed loop with condition C3 / C3+S2 and A's true target;
  * stub sweep: ``--reuse-from`` + ``--reuse-required A,B,BS`` copies A / B / BS and executes only Bw / BSw; the analysis is
    descriptive, labelled post hoc and has the 5 pairs; ``--reuse-required`` refuses (exit 2) with nothing executed; a
    pre-registered analysis has no ``post_hoc`` key;
  * execute_skill backend + the orchestrator's kinematic fake (walk_gain 0.5, straight-walk bank): A runs C1 with one walk,
    Bw / BSw run C3 / C3+S2 with at least two measured walks, on the same stored candidate set, spawn and button.

Run (CPU, about a minute):
    .envs/sonic/bin/python -m pytest -q tests/unit/test_eval_post_hoc_e1w.py
"""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import pytest
import yaml

from agentic_humanoids.common.config import ConfigError, config_root
from agentic_humanoids.eval.analysis import analyze
from agentic_humanoids.eval.arms import ARMS_DIR, load_arms
from agentic_humanoids.eval.backends.execute_skill_backend import ExecuteSkillBackend, build_request, request_mapping
from agentic_humanoids.eval.config import StatsCfg
from agentic_humanoids.eval.expand import ALL_PRESENT, expand
from agentic_humanoids.eval.motion_provenance import candidate_skill
from agentic_humanoids.eval.post_hoc import load_post_hoc, post_hoc_entry, post_hoc_files, post_hoc_files_hash
from agentic_humanoids.eval.protocol import amendment_files_hash, bundle_hash, load_experiment_cfg, load_protocol, protocol_files
from agentic_humanoids.eval.rundir import read_json
from agentic_humanoids.eval.sweep import _REUSE_KEYS, main, run_sweep
from agentic_humanoids.eval.worker import execute_one

P = load_protocol()
ARMS = load_arms()
CELL = "z0.90_y-0.20_d0.30"
PAIRS = [["A", "Bw"], ["A", "BSw"], ["B", "Bw"], ["BS", "BSw"], ["Bw", "BSw"]]
FAST = StatsCfg(bootstrap_resamples=200)


def _copy_experiments(tmp_path: Path) -> Path:
    """A config root holding a copy of ``configs/experiments`` (bundle + post hoc files)."""
    root = tmp_path / "configs"
    shutil.copytree(config_root() / "experiments", root / "experiments", ignore=shutil.ignore_patterns("__pycache__"))
    return root


# ---------------------------------------------------------------- 1. outside the bundle -----------------------------------
def test_post_hoc_files_are_outside_the_bundle_and_leave_its_hashes_unchanged(tmp_path):
    rels = [f.relative_to(config_root()).as_posix() for f in protocol_files(P)]
    assert not [r for r in rels if r.startswith("experiments/post_hoc/")]
    assert {f.name for f in post_hoc_files()} == {"registry.yaml", "E1W.yaml", "Bw_reground_gt_walkup.yaml", "BSw_reground_gt_servo_walkup.yaml"}
    h0, a0 = bundle_hash(), amendment_files_hash()
    root = _copy_experiments(tmp_path)
    assert bundle_hash(protocol_files(P, root), root) == h0 and post_hoc_files_hash(root) == post_hoc_files_hash()
    ph0 = post_hoc_files_hash(root)
    for f in post_hoc_files(root):                                   # edit every post hoc file and add one
        f.write_text(f.read_text() + "\n# edited\n")
    (root / "experiments" / "post_hoc" / "arms" / "Zz_extra.yaml").write_text("# not an arm yet\n")
    assert bundle_hash(protocol_files(P, root), root) == h0 and amendment_files_hash(P, root) == a0
    assert post_hoc_files_hash(root) != ph0
    (root / "experiments" / "ablations" / "Zz_extra.yaml").write_text("# inside the bundle\n")   # control: the hash is sensitive
    assert bundle_hash(protocol_files(P, root), root) != h0


def test_e1w_is_a_labelled_post_hoc_experiment_after_e1():
    assert "E1W" not in P.experiments
    ec, e1 = load_experiment_cfg("E1W"), load_experiment_cfg("E1")
    assert (ec.id, ec.issue, ec.hypothesis, ec.analysis.verdict, ec.unit, ec.backend) == ("E1W", "146", "none", "none", "cell", "execute_skill")
    assert ec.title.startswith("POST HOC") and P.hypotheses.get(ec.hypothesis) is None        # no verdict rule
    assert ec.arms_required == ["A", "B", "BS", "Bw", "BSw"] and ec.arms_optional == [] and ec.analysis.pairs == PAIRS
    assert all(ec.metrics[k] == e1.metrics[k] for k in ("primary", "secondary", "guard"))
    assert ec.metrics["report"] == e1.metrics["report"] + ["approach_residual_m", "cand_request_offset_mm"]
    ent = post_hoc_entry("E1W")
    assert ent.after == "E1" and ent.label.startswith("POST HOC") and "not pre-registered" in ent.label
    assert load_post_hoc().arms_dirs == ["experiments/post_hoc/arms"]


@pytest.mark.parametrize("edit, err, match", [
    ({"label": "exploratory: no POST HOC prefix"}, ConfigError, "POST HOC"),
    ({"file": "experiments/E1.yaml"}, ConfigError, "inside experiments/post_hoc"),
    ({"after": "E9"}, ValueError, "'after' must name a pre-registered"),
    ({"id": "E1"}, ValueError, "pre-registered ids"),
    ({"arms_dirs": ["experiments/ablations"]}, ConfigError, "inside experiments/post_hoc"),
])  # fmt: skip
def test_registry_is_validated(tmp_path, edit, err, match):
    root = _copy_experiments(tmp_path)
    f = root / "experiments" / "post_hoc" / "registry.yaml"
    reg = yaml.safe_load(f.read_text())
    ent = reg["experiments"].pop("E1W")
    if "arms_dirs" in edit:
        reg["arms_dirs"] = edit["arms_dirs"]
    ent.update({k: v for k, v in edit.items() if k in ("label", "file", "after")})
    reg["experiments"][edit.get("id", "E1W")] = ent
    f.write_text(yaml.safe_dump(reg))
    with pytest.raises(err, match=match):
        load_post_hoc(root, P)


def test_load_arms_adds_the_post_hoc_arms_and_refuses_an_id_defined_twice(tmp_path, monkeypatch):
    abl = load_arms(config_root() / ARMS_DIR)
    assert set(ARMS) - set(abl) == {"Bw", "BSw"}
    root = _copy_experiments(tmp_path)
    monkeypatch.setenv("AH_CONFIG_DIR", str(root))
    assert set(load_arms()) == set(ARMS)
    shutil.copy(root / ARMS_DIR / "B_reground_gt.yaml", root / "experiments" / "post_hoc" / "arms" / "B_again.yaml")
    with pytest.raises(ValueError, match="duplicate arm id B in B_again.yaml"):
        load_arms()
    shutil.rmtree(root / "experiments" / "post_hoc")                  # no registry: the ablation arms only, no E1W
    assert set(load_arms()) == set(abl) and load_post_hoc().experiments == {}
    with pytest.raises(KeyError, match="unknown experiment 'E1W'"):
        load_experiment_cfg("E1W")


# ---------------------------------------------------------------- 2. pairing with E1 m4r5 ---------------------------------
def test_e1w_m4hr_expansion_pairs_with_e1_m4r5_dr_on():
    w = expand("E1W", "m4hr", features=ALL_PRESENT)
    c = w.counts
    assert (c["total"], c["required"], c["expected_required"], c["by_dr"], c["claim_n_min"]) == (350, 350, 350, {"on": 350}, 70)
    assert c["by_arm"] == {a: 70 for a in ("A", "B", "BS", "BSw", "Bw")} and not w.blocked_required
    e1 = {r.run_id: r for r in expand("E1", "m4r5", features=ALL_PRESENT).runs if r.dr == "on"}
    old = [r for r in w.runs if r.arm in ("A", "B", "BS")]
    assert len(old) == 210 and all(r.run_id in e1 for r in old)
    assert all(r.model_dump()[k] == e1[r.run_id].model_dump()[k] for r in old for k in _REUSE_KEYS)   # what --reuse-from matches
    assert {r.protocol_hash for r in w.runs} == {bundle_hash()} == {r.protocol_hash for r in e1.values()}

    def units(arm: str) -> list[tuple]:
        return sorted((r.cell, r.generation_seed, r.sim_seed, r.dr, r.depth, r.y, r.z, r.hand) for r in w.runs if r.arm == arm)

    assert units("Bw") == units("BSw") == units("A") and len(units("A")) == 70
    assert sorted(r.run_id.replace("Bw__", "A__", 1) for r in w.runs if r.arm == "Bw") == sorted(r.run_id for r in w.runs if r.arm == "A")


def test_walkup_arms_differ_from_a_in_the_loop_and_from_b_bs_in_the_request():
    def diff(a: str, b: str) -> set[str]:
        da, db = ARMS[a].model_dump(), ARMS[b].model_dump()
        return {k for k in da if da[k] != db[k]}

    labels = {"arm_id", "hypothesis", "description", "requires"}
    loop = {"condition", "execution_mode", "pose_source", "requires_features"}      # open -> closed loop (+ its feature probe)
    assert diff("A", "Bw") == diff("A", "BSw") == loop | labels
    assert diff("B", "Bw") == diff("BS", "BSw") == {"skill_id", "variant"} | labels
    assert diff("Bw", "BSw") == {"arm_id", "condition", "description"}
    assert (ARMS["Bw"].condition, ARMS["BSw"].condition, ARMS["Bw"].closed_loop, ARMS["BSw"].closed_loop) == ("C3", "C3+S2", True, True)
    assert candidate_skill(ARMS["Bw"]) == candidate_skill(ARMS["BSw"]) == candidate_skill(ARMS["A"]) == "press_button"
    assert ARMS["Bw"].hypothesis is None and ARMS["Bw"].description.startswith("POST HOC") and "140" in ARMS["Bw"].requires


def test_build_request_sends_a_s_walkup_request_closed_loop():
    mp = request_mapping(P.fixed_settings)
    runs = {r.arm: r for r in expand("E1W", "m4hr", features=ALL_PRESENT).runs if r.cell == CELL and r.generation_seed == 1}
    out = {a: build_request(runs[a], ARMS[a], mapping=mp) for a in ("A", "Bw", "BSw", "B")}
    ra, pa = out["A"]
    for a, closed, cond in (("A", False, "C1"), ("Bw", True, "C3"), ("BSw", True, "C3+S2")):
        req, prov = out[a]
        assert (req.skill_id, req.closed_loop, req.options["condition"], req.options["variant"]) == ("press_button", closed, cond, "walk_up")
        assert prov["true_target_robot_base"] == pa["true_target_robot_base"] and req.target.position == ra.target.position
        assert (req.seed, req.options["sim_seed"], req.options["motion_source"], prov["motion"]["skill"]) == (1, 1001, "api1", "press_button")
    assert pa["true_target_robot_base"] == pytest.approx([0.30 + mp["face_offset_m"] + mp["walkup_extra_m"], -0.20, 0.90])
    assert out["B"][1]["true_target_robot_base"] == pytest.approx([0.30 + mp["face_offset_m"], -0.20, 0.90])   # B presses in place


# ---------------------------------------------------------------- 3. sweep: reuse, guard, analysis ------------------------
def test_stub_sweep_copies_a_b_bs_executes_only_bw_bsw_and_labels_the_analysis(tmp_path):
    src, dst, trace = tmp_path / "E1_tiny", tmp_path / "E1W_tiny", tmp_path / "trace.txt"
    run_sweep("E1", "tiny", backend="stub", launcher="inline", exp_dir=src, quiet=True, only_arms=["A", "B", "BS"])
    st = run_sweep("E1W", "tiny", backend="stub", launcher="inline", exp_dir=dst, quiet=True, reuse_from=[src],
                   reuse_required=["A", "B", "BS"], sweep_overrides=[f"backends.stub.trace_file={trace}"])  # fmt: skip
    assert st["counts"] == {"ok": 40, "pending": 0} and st["n_runs"] == 40 and st["n_pending_at_start"] == 16
    executed = [line.split()[0] for line in trace.read_text().splitlines()]
    assert len(executed) == 16 and {r.split("__")[0] for r in executed} == {"Bw", "BSw"}
    for d in sorted(dst.glob("*__*")):
        man = read_json(d / "manifest.json")
        assert ("reused_from" in man) == (d.name.split("__")[0] in ("A", "B", "BS")), d.name
    analyze(dst, cfg=FAST)
    v = read_json(dst / "_analysis" / "verdict.json")
    assert (v["verdict"], v["hypothesis"], v["synthetic"], v["protocol_hash"]) == ("descriptive", "none", True, bundle_hash())
    ph = v["post_hoc"]
    assert ph["after"] == "E1" and ph["label"] == post_hoc_entry("E1W").label and ph["files_hash"] == post_hoc_files_hash()
    rep = (dst / "_analysis" / "report.md").read_text()
    assert "> **POST HOC (exploratory)" in rep and "## Verdict (post hoc: no pre-registered rule)" in rep
    assert "Pre-registered verdict" not in rep
    with open(dst / "_analysis" / "dr_on" / "paired.csv") as f:
        pairs = [p for p in csv.DictReader(f) if p["metric"] == "ee_err_world_at_contact_mm"]
    assert [[p["arm_a"], p["arm_b"]] for p in pairs] == PAIRS and {p["n_pairs"] for p in pairs} == {"4"}


def test_reuse_required_refuses_before_anything_runs(tmp_path):
    d, trace = tmp_path / "E1W_tiny", tmp_path / "trace.txt"
    with pytest.raises(SystemExit) as e:                       # no source at all
        run_sweep("E1W", "tiny", backend="stub", launcher="inline", exp_dir=d, quiet=True, reuse_required=["A", "B", "BS"],
                  sweep_overrides=[f"backends.stub.trace_file={trace}"])  # fmt: skip
    st = read_json(d / "status.json")
    assert e.value.code == 2 and st["state"] == "refused" and st["n_missing_reuse"] == 24
    assert not list(d.glob("*__*")) and not trace.exists() and not list((d / "_jobs").glob("*.json"))
    src = tmp_path / "E1_tiny"                                  # a source without BS: A and B are copied, still refused
    run_sweep("E1", "tiny", backend="stub", launcher="inline", exp_dir=src, quiet=True, only_arms=["A", "B"])
    rc = main(["run", "E1W", "--profile", "tiny", "--backend", "stub", "--launcher", "inline", "--exp-dir", str(d), "--quiet",
               "--reuse-from", str(src), "--reuse-required", "A,B,BS", "--set", f"backends.stub.trace_file={trace}"])  # fmt: skip
    st = read_json(d / "status.json")
    assert rc == 2 and st["state"] == "refused" and st["n_missing_reuse"] == 8 and all(r.startswith("BS__") for r in st["missing_reuse"])
    assert {p.name.split("__")[0] for p in d.glob("*__*")} == {"A", "B"} and not trace.exists()
    with pytest.raises(SystemExit) as e:                       # an arm the sweep does not plan cannot be "required"
        run_sweep("E1W", "tiny", backend="stub", launcher="inline", exp_dir=tmp_path / "x", quiet=True, only_arms=["Bw"],
                  reuse_required=["A"])  # fmt: skip
    assert e.value.code == 2 and "no planned run" in read_json(tmp_path / "x" / "status.json")["reason"]


def test_pre_registered_analysis_has_no_post_hoc_label(tmp_path):
    run_sweep("E3", "tiny", backend="stub", launcher="inline", exp_dir=tmp_path, quiet=True)
    analyze(tmp_path, cfg=FAST)
    v = json.loads((tmp_path / "_analysis" / "verdict.json").read_text())
    rep = (tmp_path / "_analysis" / "report.md").read_text()
    assert "post_hoc" not in v and v["hypothesis"] == "H3"
    assert "## Pre-registered verdict (117 rule, headline DR)" in rep and "POST HOC" not in rep


# ---------------------------------------------------------------- 4. API-2 path (kinematic fake) --------------------------
def test_e1w_fake_runtime_walkup_arms_close_the_loop_on_a_s_request(tmp_path):
    pytest.importorskip("agentic_humanoids.orchestrator.fakes")
    from _eval_helpers import store_fake_sets

    from agentic_humanoids.orchestrator.fakes import StraightWalkBank

    specs = {r.arm: r for r in expand("E1W", "m4hr", features=ALL_PRESENT).runs
             if r.cell == CELL and r.generation_seed == 1 and r.arm in ("A", "Bw", "BSw")}  # fmt: skip
    cache = store_fake_sets(tmp_path / "cand", specs.values(), ARMS)
    b = ExecuteSkillBackend({"entry": "agentic_humanoids.orchestrator.execute_skill:execute_skill",
                             "runtime_factory": "agentic_humanoids.eval.backends.orchestrator_adapter:make_orchestrator_runtime",
                             "adapter": "orchestrator", "runtime": {"fake": True, "fake_kwargs": {"walk_gain": 0.5}}, "enrich": False,
                             "candidate_cache": str(cache)}, {"fixed_settings": P.fixed_settings})  # fmt: skip
    b.setup(("on",))
    b.runtime.walk_bank = StraightWalkBank()   # SONIC walks short (gain 0.5): an open-loop walk stops short of the standoff
    (tmp_path / "exp").mkdir()
    got = {}
    try:
        for a, spec in specs.items():
            r = execute_one(spec, ARMS[a], b, tmp_path / "exp", P.exclusion_rule)
            assert r["status"] == "ok", (a, r)
            res = read_json(tmp_path / "exp" / spec.run_id / "result.json")
            m = read_json(tmp_path / "exp" / spec.run_id / "metrics.json")
            got[a] = {"closed": b.last_request.closed_loop, "skill": b.last_request.skill_id, "cond": m.get("api2_condition"),
                      "walks": int(((res.get("provenance") or {}).get("extra") or {}).get("approach_iterations") or 0),
                      "sha": m.get("cand_set_sha16"), "set": m.get("cand_set_skill"),
                      "spawn": (m.get("spawn_dx_m"), m.get("spawn_dy_m"), m.get("spawn_dyaw_rad")),
                      "button": res["eval_provenance"]["button"]["button_face_world"]}  # fmt: skip
    finally:
        b.close()
    assert (got["A"]["closed"], got["A"]["cond"], got["A"]["walks"]) == (False, "C1", 1)
    assert (got["Bw"]["closed"], got["Bw"]["cond"]) == (True, "C3") and got["Bw"]["walks"] >= 2
    assert (got["BSw"]["closed"], got["BSw"]["cond"]) == (True, "C3+S2") and got["BSw"]["walks"] >= 2
    for k in ("skill", "sha", "set", "spawn", "button"):
        assert got["A"][k] == got["Bw"][k] == got["BSw"][k], k
    assert got["A"]["skill"] == got["A"]["set"] == "press_button" and got["A"]["sha"] and got["A"]["spawn"][0] is not None
