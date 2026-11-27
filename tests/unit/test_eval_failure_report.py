"""Failure-mode taxonomy v2 and the pooled report (issue 119): one synthetic run per category, rule priority, v1 vs v2,
histogram sums, threshold sensitivity, the blind-review packet (no labels in the reviewer folder) and its scoring."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from agentic_humanoids.common.runs import repo_root
from agentic_humanoids.eval.failure_modes import classify, failure_table, label_rows, load_failure_rules
from agentic_humanoids.eval.failure_report import (
    named_share,
    read_runs_csv,
    review_sample,
    score_review,
    spec_rule_agreement,
    threshold_sensitivity,
)

V1 = load_failure_rules("experiments/failure_modes_v1")
V2 = load_failure_rules()

CASES = {  # label -> one synthetic run row
    "success": {"success": True},
    "unverified_press": {"success": False, "success_detector": True},
    "infrastructure": {"success": False, "run_status": "error", "error_code": "INTERNAL"},
    "out_of_workspace": {"success": False, "error_code": "TARGET_UNREACHABLE", "error_reason": "out_of_workspace"},
    "perception": {"success": False, "error_code": "PERCEPTION_FAILED"},
    "fall": {"success": False, "fell": True},
    "timeout": {"success": False, "error_code": "TIMEOUT"},
    "approach": {"success": False, "approach_in_reach": False, "api2_condition": "C3"},
    "generation": {"success": False, "error_code": "NO_FEASIBLE_CANDIDATE"},
    "ik": {"success": False, "error_code": "TARGET_UNREACHABLE", "error_reason": "out_of_reach"},
    "drift": {"success": False, "drift_mm": 400.0, "tracking_err_mm": 40.0, "ee_err_world_at_contact_mm": 380.0},
    "tracking": {"success": False, "drift_mm": 20.0, "tracking_err_mm": 90.0, "ee_err_world_at_contact_mm": 95.0},
    "contact": {"success": False, "drift_mm": 10.0, "tracking_err_mm": 10.0, "ee_err_world_at_contact_mm": 12.0},
    "other": {"success": False, "error_code": "SIM_ERROR"},
}


@pytest.mark.parametrize("label", sorted(CASES))
def test_one_synthetic_run_per_category(label: str) -> None:
    assert classify({"run_status": "ok", **CASES[label]}, V2)["label"] == label


def test_v2_categories_cover_every_case_and_v1_differs_only_on_the_revision() -> None:
    assert set(CASES) <= set(V2.categories)
    for label, row in CASES.items():
        a, b = classify(row, V1)["label"], classify(row, V2)["label"]
        assert (a == b) == (label not in ("perception", "ik")), label
    assert classify(CASES["perception"], V1)["label"] == "other"
    assert classify(CASES["ik"], V1)["label"] == "other"
    assert V1.thresholds == V2.thresholds


def test_rule_priority() -> None:
    both = {"success": False, "error_code": "PERCEPTION_FAILED", "fell": True}
    assert classify(both, V2)["label"] == "perception"  # perception (nothing moved) before fall
    assert classify({"success": False, "fell": True, "drift_mm": 500.0}, V2)["label"] == "fall"
    assert classify({"success": False, "approach_in_reach": False, "api2_condition": "C1", "drift_mm": 400.0}, V2)["label"] == "drift"


def test_histogram_sums_equal_failure_count() -> None:
    rows = label_rows([{"run_status": "ok", "exp": "E", **r} for r in CASES.values()], V2)
    t = failure_table(rows, group=("exp",), rules=V2)[0]
    assert t["n"] == len(CASES)
    assert sum(t[c] for c in V2.categories if c != "success") == t["failures"]
    s = named_share(rows, group=("exp",))[0]
    assert s["failures"] == len(CASES) - 2  # success and out_of_workspace are not failures
    assert s["named"] == s["failures"] - 1 and s["unclassified_rules"] == {"code:SIM_ERROR": 1}


def test_threshold_sensitivity_counts_only_failures() -> None:
    rows = [CASES["success"], {"success": False, "drift_mm": 120.0, "tracking_err_mm": 40.0, "ee_err_world_at_contact_mm": 35.0}]
    by = {(s["threshold"], s["scale"]): s for s in threshold_sensitivity(rows, V2)}
    assert by[("contact_mm", 1.25)]["transitions"] == {"drift->contact": 1}
    assert by[("drift_mm", 1.25)]["label_changes"] == 0 and by[("drift_mm", 1.25)]["rule_changes"] == 1  # 120 < 125: _small


def test_spec_rule_agreement_on_open_loop_drift() -> None:
    row = {"success": False, "drift_mm": 400.0, "tracking_err_mm": 140.0, "ee_err_pelvis_at_contact_mm": 140.0,
           "ee_err_world_at_contact_mm": 300.0}  # fmt: skip
    a = spec_rule_agreement([row], V2)
    assert a["confusion"] == {"drift": {"tracking": 1}} and a["agreement_pct"] == 0.0


def test_review_sample_is_seeded_and_failures_only() -> None:
    rows = label_rows([{"run_status": "ok", "run_id": f"r{i}", **CASES[k]} for i, k in enumerate(sorted(CASES) * 3)], V2)
    a, b = review_sample(rows, n=10, seed=3), review_sample(rows, n=10, seed=3)
    assert [x["run_id"] for x in a] == [x["run_id"] for x in b]
    assert all(x["failure_mode"] not in ("success", "out_of_workspace") for x in a)
    assert [x["review_id"] for x in a][:2] == ["R01", "R02"]


def test_score_review_lists_missing() -> None:
    r = score_review([{"review_id": "R01", "label": "drift"}, {"review_id": "R02", "label": "ik"}],
                     [{"review_id": "R01", "label": "drift"}])  # fmt: skip
    assert (r["n"], r["agree"], r["missing"]) == (1, 1, ["R02"])


def _script():
    spec = importlib.util.spec_from_file_location("failure_report_script", repo_root() / "scripts/eval/failure_report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def _write_runs_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _telemetry(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    T = 20
    np.savez(path, time_s=np.linspace(0, 1, T), segment=np.repeat([0, 1], T // 2), root_pos=np.zeros((T, 3)),
             hand_tip=np.ones((T, 2, 3)), q=np.zeros((T, 29)), q_ref=np.zeros((T, 29)), button_travel=np.zeros(T),
             pressed=np.zeros(T, bool), button_pos=np.array([0.5, 0.0, 1.0]))  # fmt: skip


def test_script_build_and_score_end_to_end(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    rows = []
    for i, (label, row) in enumerate(sorted(CASES.items())):
        r = {"run_status": "error" if label == "infrastructure" else "ok", "run_id": f"X__{i}",
             "arm": "B", "dr": "on", "cell": "c", **row}  # fmt: skip
        r["failure_mode"] = classify(r, V1)["label"]
        r["failure_rule"] = classify(r, V1)["rule"]
        rows.append(r)
        if label in ("drift", "tracking"):
            _telemetry(runs / "EX" / f"X__{i}" / "orchestrator" / "telemetry.npz")
    _write_runs_csv(runs / "EX" / "_analysis" / "runs.csv", rows)
    # a copy of one run in a second experiment: in that experiment's rows, not twice in the pooled rows
    _write_runs_csv(runs / "EY" / "_analysis" / "runs.csv", [dict(rows[0], run_id="X__0")])
    (runs / "EY" / "X__0").mkdir(parents=True)
    (runs / "EY" / "X__0" / "manifest.json").write_text(json.dumps({"reused_from": {"exp_dir": "runs/EX", "run_id": "X__0"}}))
    out = tmp_path / "fa"
    mod = _script()
    assert mod.main(["build", "--runs", str(runs), "--exps", "EX", "EY", "--out", str(out), "--review-n", "5"]) == 0
    labels = read_runs_csv(out / "labels.csv")
    assert len(labels) == len(CASES) + 1
    assert sum(1 for r in labels if r["reused_from"]) == 1
    share = {(r["rules"], r["scope"]): r for r in read_runs_csv(out / "named_share.csv")}
    assert share[("v2", "pooled_unique")]["failures"] == len(CASES) - 2
    assert share[("v1", "pooled_unique")]["named"] == share[("v2", "pooled_unique")]["named"] - 2
    packet = (out / "review" / "packet.csv").read_text()
    assert "label" not in packet.splitlines()[0] and "rule" not in packet.splitlines()[0]
    assert not (out / "review" / "review_key.csv").exists() and (out / "review_key.csv").is_file()
    key = list(csv.DictReader((out / "review_key.csv").open()))
    (out / "review" / "answers.csv").write_text("review_id,label\n" + "".join(f"{k['review_id']},{k['label']}\n" for k in key))
    assert mod.main(["score", "--answers", str(out / "review" / "answers.csv"), "--out", str(out)]) == 0
    assert json.loads((out / "review_score.json").read_text())["agreement_pct"] == 100.0
