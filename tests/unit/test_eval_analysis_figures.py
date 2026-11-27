"""Issues 098 (analysis on sweep output), 099 (figures: per-DR outputs, per-level heatmaps, layout) and 100 (regression
report) -- CPU only, stub data."""

from __future__ import annotations

import csv
import hashlib
import subprocess
import sys

import numpy as np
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
    assert "Wilson 95% CI" in (tmp_path / "f1" / "results_table_dron.md").read_text()


def test_figures_tolerate_missing_columns(tmp_path):
    a = tmp_path / "_analysis"
    (a / "dr_on").mkdir(parents=True)
    (a / "runs.csv").write_text("arm,run_status,dr,success\nA,ok,on,True\n")
    (a / "dr_on" / "summary.csv").write_text("arm,n,n_scored,successes,success_rate,success_lo,success_hi\nA,1,1,1,1.0,0.2,1.0\n")
    res = make_all(a, tmp_path / "f")
    assert res["ee_error_cdf"].startswith("skipped") and res["success_vs_noise"].startswith("skipped")
    assert isinstance(res["results_table"], list)


def _analysis_dir(root, arms, factors=False):
    """Minimal DR-on ``_analysis`` of a cell experiment: per arm, sigma 0 / 2 x 2 seeds at one reachable cell; seed 0
    presses at both levels, seed 1 only at sigma 0 (per arm k/n: 2/2 at sigma 0, 1/2 at sigma 2, 3/4 pooled).
    ``summary.csv`` groups by ``sigma_cm`` only with ``factors``; ``candidate_index`` always varies, as in E2's runs.csv."""
    a = root / "_analysis"
    (a / "dr_on").mkdir(parents=True)
    runs = ["arm,run_status,dr,cell,success,sigma_cm,candidate_index"]
    runs += [f"{arm},ok,on,z0.90_y-0.20_d0.30,{g == 0 or s == 0},{s},{g}" for arm in arms for s in (0, 2) for g in (0, 1)]
    (a / "runs.csv").write_text("\n".join(runs) + "\n")
    cols = "n,n_scored,successes,success_rate,success_lo,success_hi"
    per_level = {0: "2,2,2,1.0,0.34,1.0", 2: "2,2,1,0.5,0.09,0.91"}                # Wilson 95% bounds
    if factors:
        summ = [f"arm,sigma_cm,{cols}"] + [f"{arm},{s},{per_level[s]}" for arm in arms for s in (0, 2)]
    else:
        summ = [f"arm,{cols}"] + [f"{arm},4,4,3,0.75,0.3,0.95" for arm in arms]
    (a / "dr_on" / "summary.csv").write_text("\n".join(summ) + "\n")
    return a


def _heatmap_texts(monkeypatch):
    """Spy on the heatmaps' ``savefig``: file stem -> (footer text, {arm: its panels' cell texts "k/n"}) of the drawn figure."""
    import agentic_humanoids.eval.figures.plots as plots

    seen, real = {}, plots.savefig

    def spy(fig, stem):
        if stem.name.startswith("success_heatmap"):
            arms = [ax.get_title().removeprefix("arm ") for ax in fig.axes if ax.get_title().startswith("arm ")]
            panels = fig.axes[:-1]                                  # (depth, arm) panels, row-major; the last axes is the colour bar
            cells = {arm: sorted(t.get_text() for ax in panels[j :: len(arms)] for t in ax.texts) for j, arm in enumerate(arms)}
            seen[stem.name] = (fig.texts[-1].get_text(), cells)
        return real(fig, stem)

    monkeypatch.setattr(plots, "savefig", spy)
    return seen


def test_heatmap_one_figure_per_factor_level_never_pooled(e4, tmp_path, monkeypatch):
    from agentic_humanoids.eval.figures.plots import fig_success_heatmap

    analyze(e4, cfg=CFG)
    seen = _heatmap_texts(monkeypatch)
    res = make_all(e4 / "_analysis", tmp_path / "f")
    levels = ("axdepth_sig2", "axiso_sig0", "axiso_sig2")    # E4 tiny: sigma 0 runs once (iso) and is shared by both series
    assert sorted(p.name for p in res["success_heatmap"]) == sorted(f"success_heatmap_dron_{lv}.{x}" for lv in levels for x in ("png", "pdf"))
    assert not (tmp_path / "f" / "success_heatmap_dron.png").exists()
    for lv in levels:               # only the level's runs: 3 arms x 2 cells x 2 seeds, k/2 per cell (pooled: 36 runs, k/6)
        foot, cells = seen[f"success_heatmap_dron_{lv}"]
        assert "n = 12 runs" in foot and sorted(cells) == ["A", "Ab", "B"], (lv, foot)
        assert all(len(ts) == 2 and all(t.endswith("/2") for t in ts) for ts in cells.values()), (lv, cells)
    pooled = fig_success_heatmap(_analysis_dir(tmp_path / "e2like", ["H"]), tmp_path / "g")    # no grouping factor in summary.csv
    assert [p.name for p in pooled] == ["success_heatmap_dron.png", "success_heatmap_dron.pdf"]
    assert "n = 4 runs" in seen["success_heatmap_dron"][0] and seen["success_heatmap_dron"][1] == {"H": ["3/4"]}
    split = fig_success_heatmap(_analysis_dir(tmp_path / "e4like", ["A", "B"], factors=True), tmp_path / "h")
    assert [p.name for p in split if p.suffix == ".png"] == ["success_heatmap_dron_sig0.png", "success_heatmap_dron_sig2.png"]
    for lv, kn in (("sig0", "2/2"), ("sig2", "1/2")):          # each file shows its own level (pooled: n = 8, every arm 3/4)
        foot, cells = seen[f"success_heatmap_dron_{lv}"]
        assert "n = 4 runs" in foot and cells == {"A": [kn], "B": [kn]}, (lv, foot, cells)


def test_every_group_factor_has_a_run_id_token():
    """The heatmap splits only by factors registered in ``expand.FACTOR_ABBREV`` (``plots._group_factors``); an
    unregistered group factor would be pooled."""
    from agentic_humanoids.eval.expand import FACTOR_ABBREV
    from agentic_humanoids.eval.protocol import load_experiment_cfg, load_protocol

    p = load_protocol()
    grouped = {e: load_experiment_cfg(e, p).analysis.group_factors for e in sorted(p.experiments)}
    assert any(grouped.values())
    assert not {(e, f) for e, fs in grouped.items() for f in fs if f not in FACTOR_ABBREV}


@pytest.mark.parametrize("arms", [["B"], ["A", "B"], ["A", "Ab", "B", "BS"]])
def test_heatmap_title_axes_and_footer_inside_the_figure_without_overlap(tmp_path, monkeypatch, arms):
    import agentic_humanoids.eval.figures.plots as plots
    from agentic_humanoids.eval.figures.style import apply_style

    apply_style()
    seen, real = [], plots.savefig

    def spy(fig, stem):
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        seen.append((fig.bbox, fig._suptitle.get_window_extent(r), fig.texts[-1].get_window_extent(r), [ax.get_tightbbox(r) for ax in fig.axes]))
        return real(fig, stem)

    monkeypatch.setattr(plots, "savefig", spy)
    plots.fig_success_heatmap(_analysis_dir(tmp_path, arms, factors=True), tmp_path / "f")    # longest title: with a level
    assert seen
    for fb, title, foot, boxes in seen:
        assert fb.x0 <= title.x0 and title.x1 <= fb.x1 and title.y1 <= fb.y1      # title not clipped
        assert fb.x0 <= foot.x0 and foot.x1 <= fb.x1 and fb.y0 <= foot.y0
        for b in boxes:                                       # every panel (titles, ticks, labels) and the colour bar
            assert fb.x0 <= b.x0 and b.x1 <= fb.x1 and foot.y1 < b.y0 and b.y1 < title.y0


def test_dr_all_keeps_each_dr_conditions_table(e4, tmp_path):
    from agentic_humanoids.eval.figures.__main__ import main

    analyze(e4, cfg=CFG)
    assert main([str(e4), "--dr", "all", "--out", str(tmp_path / "f")]) == 0
    for dr in ("on", "off"):
        assert (tmp_path / "f" / f"results_table_dr{dr}.md").read_text().startswith(f"Simulation; DR {dr}.")
        assert "\\toprule" in (tmp_path / "f" / f"results_table_dr{dr}.tex").read_text()
        assert (tmp_path / "f" / f"success_heatmap_dr{dr}_axiso_sig0.png").exists()
    assert not (tmp_path / "f" / "results_table.md").exists()


def _telemetry(run_dir):
    (run_dir / "orchestrator").mkdir(parents=True)
    t = np.linspace(0, 2, 51)
    np.savez(run_dir / "orchestrator" / "telemetry.npz", time_s=t, root_pos=np.c_[0.01 * t, 0 * t, 0.78 + 0 * t])


def test_tracking_example_per_dr_prefers_b_after_factor_tokens(tmp_path):
    from agentic_humanoids.eval.figures.plots import _tracking_run, fig_tracking_example

    exp = tmp_path / "E4_x"
    for run in ("A__z0.90_y-0.20_d0.30__g0__dron__axiso__sig0", "B__z0.90_y-0.20_d0.30__g0__dron__axiso__sig0",
                "B__z0.90_y-0.20_d0.30__g0__droff__axiso__sig0"):  # fmt: skip
        _telemetry(exp / run)
    for dr in ("on", "off"):
        assert _tracking_run(exp, dr)[0].parent.parent.name == f"B__z0.90_y-0.20_d0.30__g0__dr{dr}__axiso__sig0"
        got = fig_tracking_example(exp / "_analysis", tmp_path / "f", dr)
        assert [p.name for p in got] == [f"tracking_example_dr{dr}.png", f"tracking_example_dr{dr}.pdf"]
    _telemetry(tmp_path / "E1_x" / "B__z0.90_y-0.20_d0.30__g0__dron")          # a DR-off pass never shows a DR-on run
    assert fig_tracking_example(tmp_path / "E1_x" / "_analysis", tmp_path / "g", "off").startswith("skipped: no DR off run")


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
