"""Benchmark regression suite (issue 100): a fixed, cheap set of checks with a pass / fail / skipped report.

Checks (``configs/eval_regression.yaml``): (a) ``offline_baseline_14`` -- a METRIC-CODE regression: eval metrics recomputed
from the stored 14-clip SONIC recording must match the measured mean mpjpe_l (+-3 mm) with 0 falls (it reads the recording
that defined its expected value, so it cannot detect adapter or tracking regressions); (a') ``sim_baseline_14`` -- the same
14 clips RE-TRACKED in Isaac by ``scripts/eval/regression_sim.py`` (launched through ``run_job.sh`` with ``--launch-sim GPU``;
skipped until its output exists): mean mpjpe_l vs the 054 validation value (+-3 mm), 0 falls; (b) ``runtime_button`` -- 3 fixed button runs through
the sweep's execute_skill backend vs stored results (skipped with the missing dependency named until 060.2 and its fixture
exist); (c) ``agent_golden`` -- the replayed golden set (145) through the agent pipeline; (d) ``protocol_counts`` -- every
experiment's expansion equals its stated run count; (e) ``wilson_vs_scipy``; (f) ``sweep_stub_e2e`` -- a tiny stub sweep +
analysis. A skipped check is reported as ``skipped`` (never green); the overall status is ``fail`` if any check fails.

``--mutate no_height_fix`` (100 step 5): ``sim_baseline_14`` is evaluated on the sim re-run WITHOUT the +0.035 m ground fix
(``runs/regression/sim/no_height_fix.json``); the suite must then FAIL (``mutation_detected: true`` in the report). Without
that file the mutation check is reported as skipped.

CLI: ``python -m agentic_humanoids.eval.regression [--quick] [--only a,b] [--mutate no_height_fix] [--out DIR]`` (exit 0
pass / 1 fail); ``--launch-sim GPU`` starts the sim re-run (both modes) through ``run_job.sh`` and returns at once;
wrapper ``scripts/eval/run_regression.sh``.

Example:
    >>> r = run_checks(["wilson_vs_scipy", "runtime_button"]); [(c["check"], c["status"]) for c in r["checks"]]
    [('wilson_vs_scipy', 'pass'), ('runtime_button', 'skipped')]
    >>> r["status"]
    'pass'
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agentic_humanoids.common.config import ConfigModel, load_config
from agentic_humanoids.common.runs import repo_root

__all__ = ["RegressionConfig", "load_regression_config", "run_checks", "write_report", "main", "CHECKS", "QUICK"]


class RegressionConfig(ConfigModel):
    """``configs/eval_regression.yaml``.

    Example:
        >>> load_regression_config().checks["offline_baseline_14"]["tol_mm"]
        3.0
    """

    out_root: str = "runs/regression"
    checks: dict[str, dict[str, Any]]


def load_regression_config() -> RegressionConfig:
    """Load the regression config.

    Example:
        >>> sorted(load_regression_config().checks)[:2]
        ['agent_golden', 'offline_baseline_14']
    """
    return load_config("eval_regression", model=RegressionConfig)  # type: ignore[return-value]


def _res(check: str, status: str, value: Any = None, expected: Any = None, tolerance: Any = None, reason: str = "") -> dict[str, Any]:
    return {"check": check, "status": status, "value": value, "expected": expected, "tolerance": tolerance, "reason": reason}


def check_offline_baseline_14(c: dict[str, Any]) -> dict[str, Any]:
    """(a) mean mpjpe_l and falls over the 14 baseline clips vs the measured value.

    Example:
        >>> check_offline_baseline_14({"source": "runs/none.npz"})["status"]
        'skipped'
    """
    src = repo_root() / c["source"]
    if not src.exists():
        return _res("offline_baseline_14", "skipped", reason=f"recording {c['source']} not present")
    import numpy as np

    from .metrics import stability_metrics, tracking_metrics
    from .telemetry import load_compat_traj

    tels = {k: v for k, v in load_compat_traj(src).items() if k.startswith(c.get("prefix", "F29__"))}
    mp = float(np.mean([tracking_metrics(t)["mpjpe_l_mm"] for t in tels.values()]))
    falls = int(sum(bool(stability_metrics(t)["fell"]) for t in tels.values()))
    ok = len(tels) == c["expected_n"] and abs(mp - c["expected_mean_mpjpe_l_mm"]) <= c["tol_mm"] and falls <= c["expected_falls"]
    return _res("offline_baseline_14", "pass" if ok else "fail", {"n": len(tels), "mean_mpjpe_l_mm": round(mp, 3), "falls": falls},
                {"n": c["expected_n"], "mean_mpjpe_l_mm": c["expected_mean_mpjpe_l_mm"], "falls": c["expected_falls"]}, f"+-{c['tol_mm']} mm",
                "metric-code regression only (stored recording); tracking/adapter regressions: sim_baseline_14")  # fmt: skip


def check_sim_baseline_14(c: dict[str, Any], result_path: str | None = None) -> dict[str, Any]:
    """(a') sim re-run of the 14 clips (``scripts/eval/regression_sim.py``): mean mpjpe_l and falls vs the 054 value.

    Example:
        >>> check_sim_baseline_14({"result": "runs/none.json", "script": "scripts/eval/regression_sim.py"})["status"]
        'skipped'
    """
    rel = result_path or c["result"]
    src = repo_root() / rel
    if not src.exists():
        return _res("sim_baseline_14", "skipped", reason=f"{rel} not produced yet: python -m agentic_humanoids.eval.regression --launch-sim <gpu>")
    d = json.loads(src.read_text())
    mp, falls, n = d.get("mean_mpjpe_l_mm"), int(d.get("falls", -1)), int(d.get("n", 0))
    ok = n == c["expected_n"] and mp is not None and abs(float(mp) - c["expected_mean_mpjpe_l_mm"]) <= c["tol_mm"] and falls <= c["expected_falls"]
    return _res("sim_baseline_14", "pass" if ok else "fail", {"n": n, "mean_mpjpe_l_mm": mp, "falls": falls, "source": rel},
                {"n": c["expected_n"], "mean_mpjpe_l_mm": c["expected_mean_mpjpe_l_mm"], "falls": c["expected_falls"]}, f"+-{c['tol_mm']} mm")  # fmt: skip


def launch_sim(gpu: int, mode: str = "both", log: str = "logs/eval_regression_sim.log") -> int:
    """Start ``scripts/eval/regression_sim.py`` on ``gpu`` through ``run_job.sh`` (returns at once; 3 = GPU busy).

    Example:
        >>> launch_sim(8, mode="nonsense")
        2
    """
    import subprocess

    if mode not in ("baseline", "no_height_fix", "both"):
        return 2
    from .sweep_config import load_sweep_config

    sc = load_sweep_config()
    cmd = ["bash", str(sc.abs_path(sc.run_job)), str(gpu), log, sc.python, load_regression_config().checks["sim_baseline_14"]["script"], "--mode", mode]
    r = subprocess.run(cmd, cwd=str(repo_root()), capture_output=True, text=True, timeout=120)
    print((r.stdout or r.stderr).strip().splitlines()[0] if (r.stdout or r.stderr).strip() else f"run_job exit {r.returncode}")
    return r.returncode


def check_runtime_button(c: dict[str, Any]) -> dict[str, Any]:
    """(b) skipped (dependency named) until the execute_skill backend and the stored fixture exist.

    Example:
        >>> check_runtime_button({"fixture": "tests/fixtures/none.json", "needs_feature": "execute_skill"})["status"]
        'skipped'
    """
    from .arms import module_exists
    from .sweep_config import load_sweep_config

    mod = load_sweep_config().features.get(c.get("needs_feature", "execute_skill"), "")
    if not module_exists(mod):
        return _res("runtime_button", "skipped", reason=f"skipped: dependency not merged ({mod}, issue 060.2)")
    if not (repo_root() / c["fixture"]).exists():
        return _res("runtime_button", "skipped", reason=f"skipped: fixture {c['fixture']} not recorded yet (needs 3 stored runs on a GPU)")
    return _res("runtime_button", "skipped", reason="skipped: GPU part runs only in the sim suite (tests marked sim)")


def check_agent_golden(c: dict[str, Any]) -> dict[str, Any]:
    """(c) number of golden cases whose replayed pipeline output matches the stored expectation.

    Example:
        >>> check_agent_golden({"max_drop": 1})["status"] in ("pass", "skipped")
        True
    """
    try:
        from agentic_humanoids.agent.fixtures import GoldenSet
        from agentic_humanoids.agent.pipeline import check_case, run_case
    except ImportError as e:
        return _res("agent_golden", "skipped", reason=f"agent package unavailable: {e}")
    gs = GoldenSet.load()
    ids = sorted(gs.cases)
    good = sum(1 for cid in ids if not check_case(gs.get(cid), run_case(gs.get(cid), gs)))
    ok = good >= len(ids) - int(c.get("max_drop", 1))
    return _res("agent_golden", "pass" if ok else "fail", good, len(ids), f"drop <= {c.get('max_drop', 1)}")


def check_protocol_counts(c: dict[str, Any]) -> dict[str, Any]:
    """(d) every experiment x {smoke, full}: expanded required-arm count == stated count.

    Example:
        >>> check_protocol_counts({})["status"]
        'pass'
    """
    from .expand import ALL_PRESENT, expand
    from .protocol import bundle_hash, load_protocol

    p = load_protocol()
    ph = bundle_hash()
    bad, n = [], 0
    for e in sorted(p.experiments):
        for prof in ("smoke", "full"):
            plan = expand(e, prof, protocol=p, features=ALL_PRESENT, phash=ph)
            n += 1
            if plan.counts["expected_required"] is not None and plan.counts["expected_required"] != plan.counts["required"]:
                bad.append(f"{e}/{prof}: {plan.counts['required']} != {plan.counts['expected_required']}")
    return _res("protocol_counts", "fail" if bad else "pass", f"{n - len(bad)}/{n} match", f"{n}/{n}", "exact", "; ".join(bad))


def check_wilson_vs_scipy(c: dict[str, Any]) -> dict[str, Any]:
    """(e) our Wilson interval equals scipy's on fixed cases.

    Example:
        >>> check_wilson_vs_scipy({"cases": [[3, 10]], "tol": 1e-9})["status"]
        'pass'
    """
    try:
        from scipy.stats import binomtest
    except ImportError:
        return _res("wilson_vs_scipy", "skipped", reason="scipy missing")
    from .stats import wilson_interval

    worst = 0.0
    for k, n in c.get("cases", [[3, 10]]):
        ci = binomtest(int(k), int(n)).proportion_ci(method="wilson")
        ours = wilson_interval(int(k), int(n))
        worst = max(worst, abs(ours[0] - ci.low), abs(ours[1] - ci.high))
    tol = float(c.get("tol", 1e-9))
    return _res("wilson_vs_scipy", "pass" if worst <= tol else "fail", worst, 0.0, tol)


def check_sweep_stub_e2e(c: dict[str, Any]) -> dict[str, Any]:
    """(f) tiny stub sweep + analysis: all runs ok, a verdict is produced.

    Example:
        >>> check_sweep_stub_e2e({"exp": "E3", "profile": "tiny"})["status"]
        'pass'
    """
    from .analysis import analyze
    from .config import StatsCfg
    from .sweep import run_sweep

    with tempfile.TemporaryDirectory() as d:
        st = run_sweep(c.get("exp", "E1"), c.get("profile", "tiny"), backend="stub", launcher="inline", exp_dir=d, quiet=True)
        res = analyze(d, cfg=StatsCfg(bootstrap_resamples=200))
    ok = st["counts"].get("error", 0) == 0 and st["counts"].get("pending", 0) == 0 and "verdict" in res["verdict"]
    return _res("sweep_stub_e2e", "pass" if ok else "fail", st["counts"], {"error": 0, "pending": 0}, "exact")


CHECKS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "offline_baseline_14": check_offline_baseline_14,
    "sim_baseline_14": check_sim_baseline_14,
    "runtime_button": check_runtime_button,
    "agent_golden": check_agent_golden,
    "protocol_counts": check_protocol_counts,
    "wilson_vs_scipy": check_wilson_vs_scipy,
    "sweep_stub_e2e": check_sweep_stub_e2e,
}
QUICK = ["sim_baseline_14", "runtime_button", "agent_golden", "protocol_counts", "wilson_vs_scipy", "sweep_stub_e2e"]


def run_checks(names: list[str] | None = None, mutate: str | None = None) -> dict[str, Any]:
    """Run the named checks (default: all). Overall ``fail`` if any fails; skipped checks never count as passes.

    Example:
        >>> run_checks(["wilson_vs_scipy"], mutate="unknown_mutation")["checks"][-1]["status"]
        'skipped'
    """
    cfg = load_regression_config()
    out = []
    for name in names or list(CHECKS):
        t0 = time.monotonic()
        try:
            r = CHECKS[name](cfg.checks.get(name, {}))
        except Exception as e:  # noqa: BLE001 - a crashing check is a failing check
            r = _res(name, "fail", reason=f"{type(e).__name__}: {e}"[:300])
        r["seconds"] = round(time.monotonic() - t0, 2)
        out.append(r)
    detected = None
    if mutate:
        mc = cfg.checks.get("sim_baseline_14", {})
        mpath = (mc.get("mutation_results") or {}).get(mutate)
        if mpath is None:
            out.append(_res(f"mutation:{mutate}", "skipped", reason=f"unknown mutation {mutate!r}"))
        else:
            r = check_sim_baseline_14(mc, mpath)
            r["check"] = f"mutation:{mutate}"
            if r["status"] == "skipped":
                r["reason"] = f"{mpath} not produced yet: python -m agentic_humanoids.eval.regression --launch-sim <gpu>"
            else:
                detected = r["status"] == "fail"
                r["reason"] = ("suite FAILS on the mutated sim run, as required (mutation detected)" if detected
                               else "suite PASSES on the mutated sim run: the mutation is NOT detected")  # fmt: skip
            out.append(r)
    status = "fail" if any(c["status"] == "fail" for c in out) else "pass"
    return {"status": status, "n_pass": sum(c["status"] == "pass" for c in out), "n_fail": sum(c["status"] == "fail" for c in out),
            "n_skipped": sum(c["status"] == "skipped" for c in out), "mutation": mutate, "mutation_detected": detected, "checks": out}  # fmt: skip


def write_report(res: dict[str, Any], out_dir: str | Path) -> list[Path]:
    """``report.json`` + ``report.md``.

    Example:
        >>> import tempfile; [p.name for p in write_report(run_checks(["wilson_vs_scipy"]), tempfile.mkdtemp())]
        ['report.json', 'report.md']
    """
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    (d / "report.json").write_text(json.dumps(res, indent=1, sort_keys=True, default=str))
    lines = [f"# Regression report: **{res['status']}** ({res['n_pass']} pass, {res['n_fail']} fail, {res['n_skipped']} skipped)", "",
             "| check | status | value | expected | tolerance | seconds | reason |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    for c in res["checks"]:
        lines.append(f"| {c['check']} | {c['status']} | {c['value']} | {c['expected']} | {c['tolerance']} | {c.get('seconds', '')} | {c['reason']} |")
    (d / "report.md").write_text("\n".join(lines) + "\n")
    return [d / "report.json", d / "report.md"]


def main(argv: list[str] | None = None) -> int:
    """CLI; exit 0 on pass, 1 on fail.

    Example:
        >>> import tempfile; main(["--only", "wilson_vs_scipy", "--out", tempfile.mkdtemp()])  # doctest: +ELLIPSIS
        regression: pass ...
        0
    """
    ap = argparse.ArgumentParser(description="issue 100 regression suite")
    ap.add_argument("--quick", action="store_true", help="CPU-only subset without the 30 s offline recording check")
    ap.add_argument("--only", default=None, help="comma list of checks")
    ap.add_argument("--mutate", default=None, help="no_height_fix: evaluate the sim check on the run without the ground fix (must fail)")
    ap.add_argument("--launch-sim", type=int, default=None, metavar="GPU", help="start the Isaac re-run through run_job.sh and return")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.launch_sim is not None:
        return launch_sim(a.launch_sim)
    names = a.only.split(",") if a.only else (QUICK if a.quick else None)
    res = run_checks(names, a.mutate)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(a.out) if a.out else repo_root() / load_regression_config().out_root / stamp
    write_report(res, out)
    try:
        shown = out.relative_to(repo_root())
    except ValueError:
        shown = out
    print(f"regression: {res['status']} ({res['n_pass']} pass, {res['n_fail']} fail, {res['n_skipped']} skipped) -> {shown}/report.md")
    return 0 if res["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
