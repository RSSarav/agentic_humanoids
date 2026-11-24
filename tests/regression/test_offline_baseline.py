"""Issue 100 part (a) / 129: a FRESH SONIC run of the 14 DreamControl baseline clips must match the frozen fixture
``tests/fixtures/baseline_14/metrics.json`` (every clip survives and lies in its mpjpe_l band, mean in the overall band),
and the ``no_height_fix`` mutation (raw DreamControl heights, ``ground_fix_m = 0``) must FAIL the same check.

Markers ``sim``, ``gpu``, ``slow`` (one Isaac launch, 28 episodes, about 12-15 min).  Run on one idle GPU through the
wrapper, from the repo root:

    scripts/remote/clifford/run_job.sh 2 logs/regression_pytest_offline.log .envs/sonic/bin/python -m pytest \
        tests/regression/test_offline_baseline.py -m sim -q

With ``AH_REUSE_REGRESSION=1`` an existing ``runs/regression/baseline_14/pytest_fresh/episodes.jsonl`` is re-checked
instead of re-running Isaac (CPU only).
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(os.environ.get("AH_ROOT") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(REPO / "scripts/regression"))
import baseline_lib as bl  # noqa: E402

pytestmark = [pytest.mark.sim, pytest.mark.gpu, pytest.mark.slow]
FIXTURE = REPO / "tests/fixtures/baseline_14/metrics.json"
RUN = REPO / "runs/regression/baseline_14/pytest_fresh"


@pytest.fixture(scope="module")
def episodes() -> list[dict]:
    if not FIXTURE.exists():
        pytest.skip("fixture not frozen (scripts/regression/regression_cli.py freeze)")
    epf = RUN / "episodes.jsonl"
    if not (os.environ.get("AH_REUSE_REGRESSION") == "1" and epf.exists()):
        log = REPO / "logs/regression_offline_baseline_fresh.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(REPO / "scripts/regression/run_sonic_baseline.py"), "--jobs", "baseline14,negative",
               "--seeds", "0", "--out", str(RUN.relative_to(REPO))]  # fmt: skip
        with open(log, "w") as f:
            r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=5400, cwd=str(REPO))
        assert r.returncode == 0 and epf.exists(), f"fresh run failed; see {log} (rc={r.returncode})"
    return bl.load_episodes(epf)


@pytest.fixture(scope="module")
def fixture() -> dict:
    return json.loads(FIXTURE.read_text())


def test_fresh_run_matches_fixture(episodes, fixture):
    base = [e for e in episodes if e["job"] == "baseline14"]
    assert len(base) == 14, "fresh run incomplete"
    res = bl.check_run(base, fixture)
    bad = [c for c in res["checks"] if not c["ok"]]
    assert res["pass"], f"regression: {bad}"


def test_fresh_seed0_reproduces_frozen_seed0(episodes, fixture):
    """Same seed, fresh process -> same mpjpe_l as the frozen seed-0 row (DR off, deterministic physics; 138)."""
    for e in (e for e in episodes if e["job"] == "baseline14"):
        frozen = fixture["motions"][e["clip"]]["seeds"]["0"]["mpjpe_l_mm"]
        assert abs(e["mpjpe_l_mm"] - frozen) <= 0.5, (e["clip"], e["mpjpe_l_mm"], frozen)


def test_no_height_fix_mutation_fails(episodes, fixture):
    neg = [e for e in episodes if e["job"] == "negative"]
    assert len(neg) == 14
    res = bl.check_run(neg, fixture)
    assert not res["pass"], "mutation (no +0.035 m height fix) was NOT detected"
    assert sum(bool(e["fell"]) for e in neg) == 14, "expected every raw-height clip to fall (0/14 survive)"
