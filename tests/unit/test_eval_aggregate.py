"""Unit tests for aggregation (098), latency (092) and report rendering."""

import json
import math

import numpy as np
import pytest

from agentic_humanoids.eval import aggregate as A
from agentic_humanoids.eval import latency as L
from agentic_humanoids.eval import report as R
from agentic_humanoids.eval.config import StatsCfg

CFG = StatsCfg(bootstrap_resamples=1000)


def _make_exp(tmp_path, n=12):
    exp = tmp_path / "exp1"
    for i in range(n):
        d = exp / f"run_{i:03d}"
        d.mkdir(parents=True)
        arm = "A" if i % 2 == 0 else "B"
        cell = i // 2
        (d / "manifest.json").write_text(
            json.dumps(
                {
                    "seeds": {"generation": 7, "sim": i},
                    "config": {"arm": arm, "cell": cell, "condition": "dr_on"},
                }
            )
        )
        (d / "result.json").write_text(
            json.dumps(
                {
                    "status": "SUCCEEDED" if (arm == "B" or cell < 2) else "TASK_FAILED",
                    "error": None if arm == "B" else {"code": "ROBOT_FELL"} if cell == 5 else None,
                }
            )
        )
        (d / "metrics.json").write_text(
            json.dumps(
                {
                    "success": arm == "B" or cell < 2,
                    "mpjpe_l_mm": 20.0 + cell + (3 if arm == "B" else 0),
                    "nested": {"x": 1.5},
                }
            )
        )
    return exp


def test_load_experiment_rows_and_no_drops(tmp_path):
    exp = _make_exp(tmp_path)
    (exp / "run_099").mkdir()  # an empty run dir must still be a row
    (exp / "run_000" / "result.json").unlink()  # and so must a partially written one
    rows = A.load_experiment(exp)
    assert len(rows) == 13
    inc = [r for r in rows if r["status"] == "incomplete"]
    assert {r["run_id"] for r in inc} == {"run_000", "run_099"}
    r1 = next(r for r in rows if r["run_id"] == "run_001")
    assert (r1["arm"], r1["condition"], r1["cell"], r1["generation_seed"], r1["sim_seed"]) == (
        "B",
        "dr_on",
        0,
        7,
        1,
    )
    assert r1["nested_x"] == 1.5 and r1["success"] is True
    assert A.load_experiment(tmp_path / "nope") == []


def test_summarize_counts_incomplete_and_wilson():
    rows = [{"arm": "A", "success": i < 8, "status": "ok", "m": float(i)} for i in range(10)] + [
        {"arm": "A", "success": None, "status": "incomplete"}
    ]
    s = A.summarize_rows(rows, ["arm"], ["m"], CFG)[0]
    from agentic_humanoids.eval.stats import wilson_interval

    assert s["n"] == 11 and s["n_scored"] == 10 and s["n_incomplete"] == 1 and s["successes"] == 8
    assert (s["success_lo"], s["success_hi"]) == wilson_interval(8, 10) and s["claim_ok"] is False
    assert s["m_n"] == 10 and s["m_median"] == 4.5


def test_paired_table_pairs_and_unpaired_counts():
    rows = [
        {"arm": "A", "cell": c, "generation_seed": 0, "m": 10.0 + c, "success": False}
        for c in range(6)
    ]
    rows += [
        {"arm": "B", "cell": c, "generation_seed": 0, "m": 13.0 + c, "success": True}
        for c in range(1, 7)
    ]  # B lacks cell 0, has extra cell 6
    t = A.paired_table(rows, "A", "B", ["m"], CFG)
    m = t[0]
    assert m["n_pairs"] == 5 and m["unpaired_a"] == 1 and m["unpaired_b"] == 1
    assert (
        m["mean_diff"] == pytest.approx(3.0)
        and m["mean_ci"] == (3.0, 3.0)
        and m["mean_ci_excludes_zero"] is True
    )
    assert t[1]["metric"] == "success" and t[1]["diff"] == 1.0


def test_failure_histogram():
    h = A.failure_histogram(
        [
            {"arm": "A", "error_code": "ROBOT_FELL"},
            {"arm": "A", "error_code": None},
            {"arm": "A", "error_code": "ROBOT_FELL"},
        ]
    )
    assert {(x["error_code"], x["count"]) for x in h} == {("ROBOT_FELL", 2), ("NONE", 1)}


def test_outputs_are_byte_identical_and_row_conserving(tmp_path):
    exp = _make_exp(tmp_path)
    rows = A.load_experiment(exp)
    p1 = A.write_outputs(exp, rows, ["mpjpe_l_mm"], ["arm", "condition"], ("A", "B"), CFG)
    first = {k: v.read_bytes() for k, v in p1.items()}
    p2 = A.write_outputs(
        exp, A.load_experiment(exp), ["mpjpe_l_mm"], ["arm", "condition"], ("A", "B"), CFG
    )
    assert first == {k: v.read_bytes() for k, v in p2.items()}
    summ = A.summarize_rows(rows, ["arm", "condition"], [], CFG)
    assert sum(s["n"] for s in summ) == len(rows) == 12
    assert set(first) == {"summary.csv", "summary.md", "failures.csv", "paired.csv"}
    assert b"Wilson" in first["summary.md"]


def test_cli(tmp_path, capsys):
    exp = _make_exp(tmp_path, 4)
    assert A.main([str(exp), "--metrics", "mpjpe_l_mm", "--pair", "A,B"]) == 0
    assert (exp / "paired.csv").exists() and "4 runs" in capsys.readouterr().out


# ---- latency -------------------------------------------------------------------------------------------------------------
def test_latency_percentiles_exact_and_cache_split():
    rng = np.random.default_rng(0)
    tot = rng.uniform(5, 100, 100)
    res = [
        {
            "timings": {"total_s": float(t), "generation_s": float(t) * 0.5},
            "cache_hit": bool(i % 2),
            "arm": "A",
        }
        for i, t in enumerate(tot)
    ]
    rows = L.latency_rows(res)
    summ = L.latency_summary(rows)
    assert len(summ) == 2 and {s["cache_hit"] for s in summ} == {False, True}  # never pooled
    unc = next(s for s in summ if s["cache_hit"] is False)
    sel = tot[0::2]
    assert (
        unc["total_s_median"] == np.percentile(sel, 50)
        and unc["total_s_p90"] == np.percentile(sel, 90)
        and unc["total_s_max"] == sel.max()
    )
    pooled = L.latency_summary(rows, by=("arm",))[0]
    assert pooled["total_s_median"] == np.percentile(tot, 50) and pooled[
        "total_s_p90"
    ] == np.percentile(tot, 90)


def test_latency_nan_not_zero_and_residual_flag():
    r = L.latency_rows(
        [
            {
                "timings": {
                    "perception_s": 1.0,
                    "llm_s": 2.0,
                    "generation_s": 10.0,
                    "execution_s": 5.0,
                    "total_s": 20.0,
                },
                "exec_sim_s": 10.0,
            }
        ]
    )[0]
    assert math.isnan(r["adapt_s"]) and math.isnan(r["gen_ik_s"])  # missing stages are NaN
    assert (
        r["stage_sum_s"] == 18.0 and r["residual_s"] == 2.0 and r["residual_flag"] is True
    )  # 10 % > 5 %
    assert r["real_time_factor"] == 2.0
    ok = L.latency_rows([{"timings": {"generation_s": 10.0, "total_s": 10.2}}])[0]
    assert ok["residual_flag"] is False
    s = L.latency_summary([r])[0]
    assert s["n_adapt_s"] == 0 and math.isnan(s["adapt_s_median"]) and s["n_residual_flagged"] == 1


def test_latency_generation_substages_used_when_generation_missing():
    r = L.latency_rows(
        [
            {
                "timings": {"total_s": 10.0},
                "motion_timings": {
                    "sample_s": 3.0,
                    "retarget_s": 2.0,
                    "refine_s": 1.0,
                    "ik_s": 1.0,
                },
            }
        ]
    )[0]
    assert r["stage_sum_s"] == 7.0 and r["gen_retarget_s"] == 2.0


# ---- report ---------------------------------------------------------------------------------------------------------------
def test_report_helpers():
    assert (
        R.fmt(21.5966, 1) == "21.6"
        and R.fmt(None) == ""
        and R.fmt(2.0) == "2"
        and R.fmt(True) == "yes"
    )
    t = R.md_table(["a"], [[1.5]])
    assert t.splitlines()[1] == "|---|" and t.splitlines()[2] == "| 1.5 |"
    out = R.regression_md(
        [{"name": "x", "reference": 10.0, "ours": 10.2, "unit": "mm", "tolerance": 0.1}]
    )
    assert "| no |" in out
