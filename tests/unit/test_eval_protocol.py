"""Issues 084 / 117 / 097: protocol, pre-registration, cells, arms and expansion counts (CPU only, no GPU)."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import pytest
import yaml

from agentic_humanoids.common.config import config_root
from agentic_humanoids.eval.arms import ARMS_DIR, blocked_reason, load_arms
from agentic_humanoids.eval.expand import ALL_PRESENT, expand, make_run_id, shard
from agentic_humanoids.eval.protocol import bundle_hash, load_cells, load_experiment_cfg, load_protocol, protocol_files

ROOT = Path(__file__).resolve().parents[2]
P = load_protocol()
ARMS = load_arms()
EXPS = sorted(P.experiments)


def test_yaml_files_parse_and_required_keys_present():
    raw = yaml.safe_load((config_root() / "experiments" / "protocol_v1.yaml").read_text())
    for k in ("protocol_version", "profiles", "grid", "experiments", "fixed_settings", "success", "exclusion_rule", "reporting",
              "stopping_rules", "hypotheses", "statistics", "dr"):
        assert k in raw, k
    assert raw["profiles"]["full"]["generation_seeds"] == 5 and raw["profiles"]["smoke"]["generation_seeds"] == 2


def test_hypotheses_h1_to_h4_confirmatory_with_rules_h5_h6_exploratory():
    for h in ("H1", "H2", "H3", "H4"):
        hy = P.hypotheses[h]
        assert hy.status == "confirmatory" and hy.support and hy.reject and hy.sample and hy.test and hy.comparison
        assert hy.thresholds, h
    for h in ("H5", "H6"):
        assert P.hypotheses[h].status == "exploratory"
        assert "no pass/fail" in P.hypotheses[h].support
    text = (config_root() / "experiments" / "protocol_v1.yaml").read_text()
    assert text.count("exploratory") >= 2
    assert "60 instructions" in P.hypotheses["H5"].sample or ">= 60" in P.hypotheses["H5"].claim


def test_dr_on_is_headline_and_full_profile_reports_both():
    assert P.dr.headline == "on"
    assert P.profiles["full"].dr == ["on", "off"]


def test_condition_to_arm_mapping_matches_research_plan():
    want = {"A": "C1", "Ab": "C1b", "B": "C3", "C": "C2", "D": "C3p", "I": "C4", "G": "C5"}
    assert {a: ARMS[a].condition for a in want} == want
    # B - A isolates re-grounding: open-loop arms use the same IK post-pass setting as B (097 decision)
    assert ARMS["A"].ik_postpass == ARMS["Ab"].ik_postpass == ARMS["B"].ik_postpass
    assert not ARMS["A"].closed_loop and not ARMS["Ab"].closed_loop and ARMS["B"].closed_loop
    assert ARMS["B"].pose_source == "gt" and ARMS["D"].pose_source == "perception"
    assert ARMS["I"].ik_postpass == "off"


def test_target_source_ablation_arms_differ_from_b_only_in_target_source():
    keys = ("execution_mode", "pose_source", "ik_postpass", "variant", "selector", "num_candidates", "motion_source")
    for a, src in (("K", "manual"), ("L", "perception"), ("M", "agent")):
        assert ARMS[a].target_source == src
        assert all(getattr(ARMS[a], k) == getattr(ARMS["B"], k) for k in keys), a
    assert ARMS["B"].target_source == "gt"


@pytest.mark.parametrize("arm_dir, readme", [(ARMS_DIR, f"{ARMS_DIR}/README.md"),                    # pre-registered arms
                                             ("experiments/post_hoc/arms", "experiments/post_hoc/README.md")])   # post hoc (E1W)
def test_ablation_readme_table_matches_yaml(arm_dir, readme):
    arms = load_arms(config_root() / arm_dir)                  # load_arms() alone returns both sets
    text = (config_root() / readme).read_text()
    rows = re.findall(r"^\| `?([A-Za-z0-9]+)`? \| ([^|]*) \|", text, flags=re.M)
    table = {a.strip(): c.strip() for a, c in rows if a.strip() in ARMS}
    assert arms and set(table) == set(arms)
    for a, cond in table.items():
        assert cond == (arms[a].condition or "-"), a


def test_arm_requires_ids_exist_in_backlog_index():
    backlog = (ROOT / "internal" / "Plans" / "Simulation_GitHub_Backlog.md").read_text()
    for a in ARMS.values():
        for issue in a.requires:
            assert re.search(rf"^\| {re.escape(issue)} \|", backlog, flags=re.M) or f"### {issue} " in backlog, (a.arm_id, issue)


def test_cells_explicit_reachable_and_out_of_workspace_separate():
    cf = load_cells(P)
    assert cf.counts["total"] == len(cf.cells) == 70
    reach = [c for c in cf.cells if c.reachable]
    assert len(reach) == cf.counts["reachable"] == len(cf.selections["reachable"])
    assert len(cf.out_of_workspace()) == 70 - len(reach)
    assert all(c.z < 1.45 for c in reach)  # 1.4-1.5 m is out of reach (037)
    for c in cf.cells:
        assert c.hand == ("right" if c.y <= 0 else "left")  # mirror rule


@pytest.mark.parametrize("exp", EXPS)
@pytest.mark.parametrize("profile", ["smoke", "full"])
def test_expansion_reproduces_stated_run_counts(exp, profile):
    plan = expand(exp, profile, features=ALL_PRESENT)
    assert plan.counts["required"] == load_experiment_cfg(exp).expected_runs[profile]


def test_e1_smoke_is_80_and_specific_counts():
    # 146: 10 targets x 2 seeds x (A, Ab, B) = 60, + arm BS (C3+S2, amendment 1) = 80
    assert expand("E1", "smoke", features=ALL_PRESENT, include_optional=False).counts["total"] == 80
    assert expand("E2", "smoke", features=ALL_PRESENT).counts["total"] == 80
    assert expand("E4", "smoke", features=ALL_PRESENT, include_optional=False).counts["total"] == 120


@pytest.mark.parametrize("exp", ["E1", "E2", "E3", "E4"])
def test_confirmatory_experiments_reach_n50_per_arm_and_dr_in_full(exp):
    assert expand(exp, "full", features=ALL_PRESENT).counts["claim_n_min"] >= P.statistics.min_n_task_claim


def test_unreachable_cells_never_expanded_but_listed():
    plan = expand("E1", "full", features=ALL_PRESENT)
    oow = {c["id"] for c in plan.out_of_workspace}
    assert oow and not ({r.cell for r in plan.runs} & oow)
    assert len(oow) == load_cells(P).counts["out_of_workspace"]


def test_run_ids_unique_deterministic_and_paired_seeds():
    a = expand("E4", "full", features=ALL_PRESENT)
    b = expand("E4", "full", features=ALL_PRESENT)
    ids = [r.run_id for r in a.runs]
    assert ids == [r.run_id for r in b.runs] and len(set(ids)) == len(ids)
    by = {}
    for r in a.runs:
        by.setdefault((r.cell, r.generation_seed, r.dr, r.factors.get("sigma_cm")), set()).add(r.sim_seed)
    assert all(len(v) == 1 for v in by.values())  # same sim/DR seed in every arm for a pairing unit
    assert make_run_id("A", "c", 0, "on", {}) == "A__c__g0__dron"


def test_shards_partition_runs():
    rs = expand("E1", "full", features=ALL_PRESENT).runs
    parts = [shard(rs, i, 3) for i in range(3)]
    ids = [r.run_id for p in parts for r in p]
    assert sorted(ids) == sorted(r.run_id for r in rs) and len(set(ids)) == len(ids)
    with pytest.raises(ValueError):
        shard(rs, 3, 3)


def test_blocked_required_arm_is_reported_and_optional_marked_not_run():
    plan = expand("E1", "smoke", features={})
    assert {b["arm"] for b in plan.blocked_required} == {"A", "Ab", "B", "BS"} and not plan.runnable()
    assert {b["arm"] for b in plan.not_run} == {"C", "D", "I"}
    assert all(b["reason"].startswith("not run: arm") for b in plan.not_run)
    assert "060.2" in blocked_reason(ARMS["B"], {})


def test_stub_override_unblocks_everything():
    assert expand("E1", "tiny", features={}, backend_override="stub").runnable()


def test_bundle_hash_covers_every_protocol_file_and_changes_on_edit(tmp_path):
    files = protocol_files(P)
    names = {f.name for f in files}
    assert {"protocol_v1.yaml", "cells_button_v1.yaml", "E1.yaml", "target_iso.yaml", "B_reground_gt.yaml"} <= names
    root = config_root()
    h0 = bundle_hash(files, root)
    assert h0 == bundle_hash(files, root)
    copies = []
    for f in files:
        dst = tmp_path / f.relative_to(root)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(f, dst)
        copies.append(dst)
    assert bundle_hash(copies, tmp_path) == h0
    (tmp_path / "experiments" / "E1.yaml").write_text((tmp_path / "experiments" / "E1.yaml").read_text() + "\n# amendment\n")
    assert bundle_hash(copies, tmp_path) != h0


def test_cells_file_is_up_to_date_with_037_model():
    pytest.importorskip("scipy")
    import subprocess
    import sys

    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "eval" / "build_protocol_cells.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


# ---- fix pass: statistics from the hashed protocol, feature probes, E4 noise-axis series ----------------------------
def test_analysis_statistics_come_from_the_protocol_and_agree_with_eval_gates():
    from agentic_humanoids.eval.config import load_eval_config

    p = load_protocol()
    c, g = p.statistics.stats_cfg(), load_eval_config().stats
    assert (c.bootstrap_resamples, c.seed, c.min_n_task_claim, c.confidence) == (
        p.statistics.bootstrap_resamples, p.statistics.bootstrap_seed, p.statistics.min_n_task_claim, 0.95)
    # configs/eval_gates.yaml is not in the bundle hash; it must not disagree with the pre-registered numbers
    assert (g.bootstrap_resamples, g.seed, g.min_n_task_claim, g.confidence) == (c.bootstrap_resamples, c.seed, c.min_n_task_claim, c.confidence)


def test_analysis_uses_protocol_statistics_when_no_cfg_given(tmp_path, monkeypatch):
    from agentic_humanoids.eval import analysis as an
    from agentic_humanoids.eval.sweep import run_sweep

    run_sweep("E3", "tiny", backend="stub", launcher="inline", exp_dir=tmp_path, quiet=True)
    p = load_protocol()
    p.statistics.bootstrap_resamples, p.statistics.min_n_task_claim = 123, 7
    res = an.analyze(tmp_path, protocol=p)
    assert res["stats"]["bootstrap_resamples"] == 123 and res["stats"]["min_n_task_claim"] == 7


def test_feature_probes_name_existing_modules_for_built_issues():
    from agentic_humanoids.eval.arms import module_exists
    from agentic_humanoids.eval.sweep_config import load_sweep_config

    f = load_sweep_config().features
    assert f["rank"] == "agentic_humanoids.motiongen.ranking" and module_exists(f["rank"])          # 131
    assert f["motion_bank"] == "agentic_humanoids.motiongen.cache" and module_exists(f["motion_bank"])  # 135
    arms = load_arms()
    assert "missing: rank" not in (blocked_reason(arms["H"], f) or "") and "missing: motion_bank" not in (blocked_reason(arms["J"], f) or "")


def test_e4_has_iso_and_depth_series_with_a_shared_sigma0_baseline():
    full = expand("E4", "full", features=ALL_PRESENT)
    combos = {(r.factors["sigma_cm"], r.factors["noise_axis"]) for r in full.runs}
    assert (0, "depth") not in combos and {(s, "iso") for s in (0, 1, 2, 4, 8)} | {(s, "depth") for s in (1, 2, 4, 8)} == combos
    assert full.counts["required"] == 1800 and full.counts["expected_required"] == 1800
    smoke = expand("E4", "smoke", features=ALL_PRESENT)
    assert smoke.counts["required"] == 120 and {r.factors["noise_axis"] for r in smoke.runs} == {"iso"}   # 096 smallest experiment
    ec = load_experiment_cfg("E4")
    assert ec.analysis.verdict_filter == {"noise_axis": "iso"} and ec.analysis.monotonic["baseline_level"] == 0
