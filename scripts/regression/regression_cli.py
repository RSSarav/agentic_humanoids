#!/usr/bin/env python3
"""CPU post-processing of ``run_sonic_baseline.py`` runs (no Isaac): freeze the 129 fixture, check a fresh run against it
(100 part a), and tabulate the 059 time-scale study.  Run from the repo root with any project env, e.g.:

    .envs/sonic/bin/python scripts/regression/regression_cli.py freeze --run runs/regression/baseline_14/freeze_v1
    .envs/sonic/bin/python scripts/regression/regression_cli.py check  --run runs/regression/baseline_14/pytest_fresh
    .envs/sonic/bin/python scripts/regression/regression_cli.py timescale --run runs/regression/baseline_14/freeze_v1

``freeze`` writes ``tests/fixtures/baseline_14/metrics.json`` (metrics only) and ``<run>/diff.md`` (per-motion diff against
the investigation numbers).  ``check`` writes ``<run>/check.json`` + ``check.md`` and exits 1 on failure.  ``timescale``
writes ``<run>/timescale_tables.md``.

Example (``check`` on the freeze run itself, seed 0 rows only):

    $ python scripts/regression/regression_cli.py check --run runs/regression/baseline_14/freeze_v1 --seed 0
    check PASS (15 checks, 0 failed) -> runs/regression/baseline_14/freeze_v1/check.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(os.environ.get("AH_ROOT") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(Path(__file__).resolve().parent))
import baseline_lib as bl  # noqa: E402

FIXTURE = REPO / "tests/fixtures/baseline_14/metrics.json"


def freeze(run: Path, fixture: Path = FIXTURE) -> dict:
    """Build and write the fixture from ``run`` (needs ``baseline14`` rows; ``negative`` rows are optional).

    Example (needs a finished run directory)::

        fx = freeze(REPO / "runs/regression/baseline_14/freeze_v1")
        fx["overall"]["success"], fx["overall"]["mpjpe_l_mm"]["mean"]      # ('42/42', 21.2...)
    """
    eps = bl.load_episodes(run / "episodes.jsonl")
    meta = json.loads((run / "run_meta.json").read_text()) if (run / "run_meta.json").exists() else {}
    prov = {k: meta.get(k) for k in ("dc_pkl", "dc_pkl_sha256", "tracking_src_hash", "tracking_cfg_hash",
                                     "domain_randomization", "use_encoder", "num_envs", "argv")}  # fmt: skip
    neg = [e for e in eps if e.get("job") == "negative"]
    fx = bl.build_fixture(eps, source_run=str(run.relative_to(REPO)), provenance=prov, negative=neg or None)
    fixture.parent.mkdir(parents=True, exist_ok=True)
    fixture.write_text(json.dumps(fx, indent=1) + "\n")
    (run / "diff.md").write_text("# 129 per-motion diff vs the investigation (R2 F29)\n\n" + bl.diff_vs_investigation(fx) + "\n")
    return fx


def check(run: Path, fixture: Path = FIXTURE, seed: int | None = None, job: str = "baseline14") -> dict:
    """Compare the ``job`` rows of ``run`` (optionally one seed) with the fixture; writes ``check.json``/``check.md``.

    Example (needs a finished run directory)::

        check(REPO / "runs/regression/baseline_14/pytest_fresh")["pass"]      # True
    """
    fx = json.loads(fixture.read_text())
    eps = [e for e in bl.load_episodes(run / "episodes.jsonl") if e.get("job") == job and (seed is None or e["seed"] == seed)]
    res = bl.check_run(eps, fx)
    res.update(run=str(run.relative_to(REPO)), job=job, seed=seed, fixture=str(fixture.relative_to(REPO)))
    (run / "check.json").write_text(json.dumps(res, indent=1) + "\n")
    rows = ["| check | ok | value (mm) | band lo | band hi | reason |", "|---|---|---|---|---|---|"]
    rows += [f"| {c['name']} | {c['ok']} | {c['value']} | {c['lo']} | {c['hi']} | {c['reason']} |" for c in res["checks"]]
    (run / "check.md").write_text(f"# baseline_14 check: {'PASS' if res['pass'] else 'FAIL'}\n\n" + "\n".join(rows) + "\n")
    return res


def timescale(run: Path) -> str:
    """Write ``<run>/timescale_tables.md`` (059 per-factor and per-clip tables) and return its text.

    Example (needs a finished run directory)::

        print(timescale(REPO / "runs/regression/baseline_14/freeze_v1").splitlines()[0])   # '# 059 time-scaled tracking'
    """
    a, b = bl.timescale_table(bl.load_episodes(run / "episodes.jsonl"))
    txt = f"# 059 time-scaled tracking\n\n{a}\n\n{b}\n"
    (run / "timescale_tables.md").write_text(txt)
    return txt


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["freeze", "check", "timescale"])
    ap.add_argument("--run", required=True, help="run directory (relative to the repo root)")
    ap.add_argument("--seed", type=int, default=None, help="check: only this seed")
    ap.add_argument("--job", default="baseline14", help="check: which job's rows (negative = mutation run)")
    a = ap.parse_args()
    run = (REPO / a.run).resolve()
    if a.cmd == "freeze":
        fx = freeze(run)
        o = fx["overall"]
        print(f"froze {FIXTURE.relative_to(REPO)}: success {o['success']}, mean mpjpe_l {o['mpjpe_l_mm']}")
        return 0
    if a.cmd == "check":
        r = check(run, seed=a.seed, job=a.job)
        bad = [c for c in r["checks"] if not c["ok"]]
        print(f"check {'PASS' if r['pass'] else 'FAIL'} ({len(r['checks'])} checks, {len(bad)} failed) -> "
              f"{(run / 'check.json').relative_to(REPO)}")  # fmt: skip
        return 0 if r["pass"] else 1
    print(timescale(run))
    return 0


if __name__ == "__main__":
    sys.exit(main())
