"""Isaac RTX tabletop capture during a SONIC stand + 071 localization with the oracle backend (2 seeds, ~2 min).

Must run inside the one-GPU bwrap namespace (RTX on this host):
  AH_ISOLATE=bwrap scripts/remote/clifford/run_job.sh <gpu> logs/perception/test_tabletop_rtx.log \
      .envs/sonic/bin/python -m pytest tests/sim/test_perception_tabletop_rtx.py -m sim -q
"""

from __future__ import annotations

import glob
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.sim,
    pytest.mark.skipif(os.environ.get("AH_ISOLATE") != "bwrap",
                       reason="RTX capture must run inside run_job.sh with AH_ISOLATE=bwrap (one pinned GPU)"),
]
REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def frames(tmp_path_factory):
    out = tmp_path_factory.mktemp("tabletop")
    cmd = [sys.executable, str(REPO / "scripts/perception/capture_tabletop_frames.py"), "--out", str(out), "--n", "2"]
    log = out / "capture.log"
    with open(log, "w") as fh:
        rc = subprocess.run(cmd, cwd=REPO, stdout=fh, stderr=subprocess.STDOUT, env=os.environ.copy(), timeout=900).returncode
    assert rc == 0, f"capture failed, see {log}"
    from agentic_humanoids.perception.types import PerceptionFrame

    return [PerceptionFrame.load(p) for p in sorted(glob.glob(str(out / "frames" / "*.npz")))]


def test_tabletop_frames_have_table_objects_and_sim_gt(frames):
    assert [f.frame_id for f in frames] == ["t000", "t001"]
    for f in frames:
        assert f.extra["sim_gt"]["schema_version"] == "sim_gt/1" and f.extra["extrinsics_dev"]["ok"]
        for oid in ("table", "mug_red", "box_blue", "ball_green"):
            assert (f.obs.instance_ids == f.label_index(oid)).sum() > 300, (f.frame_id, oid)


def test_oracle_tabletop_meets_071(frames):
    from agentic_humanoids.perception.config import load_perception_config
    from agentic_humanoids.perception.localize_tabletop import aggregate_tabletop, localize_tabletop, tabletop_errors

    cfg = load_perception_config()
    rows = [r for f in frames for r in tabletop_errors(localize_tabletop(f, cfg, "oracle"), f, cfg)]
    a = aggregate_tabletop(rows)
    assert a["detection_rate"] == 1.0 and a["grasp_err_mm"]["max"] <= 15.0 and a["table_err_mm"]["max"] <= 5.0, a
