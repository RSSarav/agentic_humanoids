"""Issues 098 (analysis on sweep output), 099 (figures) and 100 (regression report) -- CPU only, stub data."""

from __future__ import annotations

import csv
import hashlib
import subprocess
import sys

import pytest

from agentic_humanoids.eval.analysis import analyze, dr_order
from agentic_humanoids.eval.config import StatsCfg
from agentic_humanoids.eval.figures import make_all
from agentic_humanoids.eval.regression import run_checks, write_report
from agentic_humanoids.eval.sweep import run_sweep

CFG = StatsCfg(bootstrap_resamples=300)


@pytest.fixture(scope="module")
def e4(tmp_path_factory):
    d = tmp_path_factory.mktemp("e4")
    run_sweep("E4", "tiny", backend="stub", launcher="inline", exp_dir=d, quiet=True)
    return d


def _rows(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def test_analysis_keeps_every_run_and_reports_both_dr_headline_first(e4):
    res = analyze(e4, cfg=CFG)
    a = e4 / "_analysis"
    assert res["counts"]["runs"] == len(_rows(a / "runs.csv")) == 72   # 3 arms x 2 cells x 2 seeds x 2 DR x (0/iso, 2/iso, 2/depth)
    assert (a / "dr_on" / "summary.csv").exists() and (a / "dr_off" / "summary.csv").exists()
    assert len(_rows(a / "out_of_workspace.csv")) == 35
    report = (a / "report.md").read_text()
    assert report.index("## DR on (headline)") < report.index("## DR off")
    assert "SYNTHETIC DATA" in report and res["verdict"]["hypothesis"] == "H4" and res["verdict"]["synthetic"] is True
    pairs = _rows(a / "dr_on" / "paired.csv")
    assert {(p["noise_axis"], p["sigma_cm"]) for p in pairs} == {("iso", "0"), ("iso", "2"), ("depth", "2")}
    assert {(p["arm_a"], p["arm_b"]) for p in pairs} == {("A", "B")}
    assert res["verdict"]["verdict_rows"] == {"noise_axis": "iso"} and res["verdict"]["sigmas"] == [0, 2]
    mono = _rows(a / "monotonicity.csv")
    assert {(m["arm"], m["noise_axis"]) for m in mono if m["dr"] == "on"} == {(x, y) for x in ("A", "Ab", "B") for y in ("iso", "depth")}
    assert all(m["levels"] == "0;2" for m in mono)                                       # sigma 0 shared by both series
    bnd = _rows(a / "boundary_037.csv")
    assert {b["cell"] for b in bnd} == {"z0.90_y-0.20_d0.30", "z1.30_y+0.20_d0.30"} and all(b["near_boundary"] == "True" for b in bnd)
    assert "## Monotonicity in sigma_cm" in report and "## Empirical vs 037 reachability boundary" in report
    assert res["stats"]["bootstrap_resamples"] == 300


def test_analysis_is_byte_deterministic(e4, tmp_path):
    analyze(e4, out_dir=tmp_path / "a1", cfg=CFG)
    analyze(e4, out_dir=tmp_path / "a2", cfg=CFG)
    for f in ("runs.csv", "dr_on/summary.csv", "dr_on/paired.csv", "report.md", "verdict.json"):
        assert (tmp_path / "a1" / f).read_bytes() == (tmp_path / "a2" / f).read_bytes(), f


def test_crash_rate_stop_rule_and_exclusion_listing(tmp_path):
    over = ["backends.stub.fail={'g0__dron': 'SIM_ERROR', 'g1__droff': 'INTERNAL'}"]
    run_sweep("E3", "tiny", backend="stub", launcher="inline", exp_dir=tmp_path, sweep_overrides=over, quiet=True)
    res = analyze(tmp_path, cfg=CFG)
    assert res["counts"]["excluded"] == 4 and res["counts"]["error"] == 4
    assert res["verdict"]["verdict"].startswith("STOP: infrastructure crash rate")
    assert len(_rows(tmp_path / "_analysis" / "excluded.csv")) == 4


def test_selection_outputs_for_e2(tmp_path):
    run_sweep("E2", "tiny", backend="stub", launcher="inline", exp_dir=tmp_path, quiet=True)
    res = analyze(tmp_path, cfg=CFG)
    sel = _rows(tmp_path / "_analysis" / "selection_summary.csv")
    assert {r["selector"] for r in sel} == {"S0", "S1", "S2"} and res["verdict"]["hypothesis"] == "H2"


def test_dr_order():
    assert dr_order([{"dr": "off"}], "on") == ["off"]


def test_figures_written_reproducible_and_without_isaac(e4, tmp_path):
    analyze(e4, cfg=CFG)
    r1 = make_all(e4 / "_analysis", tmp_path / "f1")
    r2 = make_all(e4 / "_analysis", tmp_path / "f2")
    made = [k for k, v in r1.items() if isinstance(v, list)]
    assert {"success_heatmap", "ee_error_cdf", "latency_stacked", "success_vs_noise", "results_table"} <= set(made)
    assert r1["tracking_example"].startswith("skipped")
    for k in made:
        for p1, p2 in zip(r1[k], r2[k]):
            assert p1.stat().st_size > 0
            assert hashlib.sha256(p1.read_bytes()).hexdigest() == hashlib.sha256(p2.read_bytes()).hexdigest(), p1.name
    assert "isaaclab" not in sys.modules
    assert "Wilson 95% CI" in (tmp_path / "f1" / "results_table.md").read_text()


def test_figures_tolerate_missing_columns(tmp_path):
    a = tmp_path / "_analysis"
    (a / "dr_on").mkdir(parents=True)
    (a / "runs.csv").write_text("arm,run_status,dr,success\nA,ok,on,True\n")
    (a / "dr_on" / "summary.csv").write_text("arm,n,n_scored,successes,success_rate,success_lo,success_hi\nA,1,1,1,1.0,0.2,1.0\n")
    res = make_all(a, tmp_path / "f")
    assert res["ee_error_cdf"].startswith("skipped") and res["success_vs_noise"].startswith("skipped")
    assert isinstance(res["results_table"], list)


def test_figures_cli_runs_in_a_fresh_process_without_isaac(e4):
    code = ("import sys; from agentic_humanoids.eval.figures.__main__ import main; main([sys.argv[1]]); "
            "assert 'isaaclab' not in sys.modules and 'isaacsim' not in sys.modules; print('NOISAAC')")  # fmt: skip
    r = subprocess.run([sys.executable, "-c", code, str(e4)], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and "NOISAAC" in r.stdout, r.stderr[-2000:]


def test_regression_report_marks_skips_and_never_greens_them(tmp_path):
    res = run_checks(["wilson_vs_scipy", "protocol_counts", "runtime_button"], mutate="not_a_mutation")
    st = {c["check"]: c["status"] for c in res["checks"]}
    assert st["wilson_vs_scipy"] == st["protocol_counts"] == "pass"
    assert st["runtime_button"] == "skipped" and st["mutation:not_a_mutation"] == "skipped"
    assert res["n_skipped"] == 2 and res["n_pass"] == 2
    paths = write_report(res, tmp_path)
    assert "skipped" in paths[1].read_text() and '"status": "pass"' in paths[0].read_text()
