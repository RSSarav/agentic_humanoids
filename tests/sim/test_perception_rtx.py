"""Isaac RTX torso-camera capture during a SONIC stand: the 5 capture cases (~3 min).

Covers 018.1 (RGB + depth + normals + ids), 068 (per-frame FK-vs-Isaac guard), 069 (visible / half out of view /
out of view / half occluded) and 154 (gt vs oracle on a 3-object scene).

Must run inside the one-GPU bwrap namespace (RTX on this host):
  AH_ISOLATE=bwrap scripts/remote/clifford/run_job.sh <gpu> logs/perception/test_rtx.log \
      .envs/sonic/bin/python -m pytest tests/sim/test_perception_rtx.py -m sim -q
"""

from __future__ import annotations

import glob
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = [
    pytest.mark.sim,
    pytest.mark.skipif(os.environ.get("AH_ISOLATE") != "bwrap",
                       reason="RTX capture must run inside run_job.sh with AH_ISOLATE=bwrap (one pinned GPU)"),
]
REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def frames(tmp_path_factory):
    out = tmp_path_factory.mktemp("rtx")
    cmd = [sys.executable, str(REPO / "scripts/perception/capture_rtx_frames.py"), "--out", str(out), "--sets", "cases"]
    log = out / "capture.log"
    with open(log, "w") as fh:
        rc = subprocess.run(cmd, cwd=REPO, stdout=fh, stderr=subprocess.STDOUT, env=os.environ.copy(), timeout=900).returncode
    assert rc == 0, f"capture failed, see {log}"
    from agentic_humanoids.perception.types import PerceptionFrame

    return {PerceptionFrame.load(p).frame_id: PerceptionFrame.load(p)
            for p in sorted(glob.glob(str(out / "frames" / "*.npz")))}


@pytest.fixture(scope="module")
def oracle():
    from agentic_humanoids.perception.backends import make_backend
    from agentic_humanoids.perception.config import load_perception_config

    return make_backend(load_perception_config(), "oracle")


def test_frames_have_rgb_depth_normals_ids(frames):
    from agentic_humanoids.perception.calibration import normals_check

    assert sorted(frames) == ["c_half_out_of_view", "c_occluded_half", "c_out_of_view", "c_three_objects", "c_visible"]
    for f in frames.values():
        assert f.obs.rgb.shape == (480, 640, 3) and f.obs.rgb.std() > 3.0
        assert (f.obs.depth > 0).mean() > 0.5 and f.obs.normals is not None  # sky beyond a shifted wall = 0
    n = normals_check(frames["c_visible"])
    assert n["n"] > 1000 and n["median_deg"] < 2.0, n


def test_per_frame_extrinsics_guard(frames):
    for f in frames.values():
        d = f.extra["extrinsics_dev"]
        assert d["ok"] and d["pos_mm"] < 1.0 and d["rot_deg"] < 0.05, (f.frame_id, d)


def test_visible_button(frames, oracle):
    from agentic_humanoids.perception.evaluate import object_errors

    f = frames["c_visible"]
    r = oracle.observe_detailed(f)
    row = object_errors(r, f)[0]
    assert row["detected"] and row["err_mm"] < 5.0 and r.errors == []
    assert r.scene_graph.get("button_1").visible_fraction > 0.8


def test_half_out_of_view_is_flagged(frames, oracle):
    r = oracle.observe_detailed(frames["c_half_out_of_view"])
    o = r.objects["button_1"]
    assert o["truncated"] and o["visible_fraction"] < 0.7
    assert any(e.detail.get("kind") == "partial_visibility" for e in r.errors)


def test_out_of_view_empty_then_perception_failed(frames, oracle):
    from agentic_humanoids.common.errors import AHError
    from agentic_humanoids.perception.scene_graph import require_object

    g = oracle.observe(frames["c_out_of_view"])
    assert "button_1" not in g.ids()
    with pytest.raises(AHError) as ei:
        require_object(g, "button_1")
    assert ei.value.code.value == "PERCEPTION_FAILED"


def test_half_occluded_is_flagged(frames, oracle):
    r = oracle.observe_detailed(frames["c_occluded_half"])
    assert sorted(r.scene_graph.ids()) == ["block_1", "button_1"]
    assert r.objects["button_1"]["visible_fraction"] < 0.7
    assert any(e.detail.get("object_id") == "button_1" for e in r.errors)


def test_gt_vs_oracle_three_objects(frames, oracle):
    from agentic_humanoids.perception.backends import make_backend
    from agentic_humanoids.perception.config import load_perception_config

    f = frames["c_three_objects"]
    g = make_backend(load_perception_config(), "gt").observe(f)
    o = oracle.observe(f)
    assert g.ids() == o.ids() == ["block_1", "block_2", "button_1"]
    for oid in g.ids():
        err = 1000.0 * np.linalg.norm(np.subtract(g.get(oid).centroid, o.get(oid).centroid))
        assert err < 5.0, (oid, err)
        depth = load_perception_config().objects[oid].extents[0]
        assert np.all(np.abs(np.subtract(g.get(oid).extents, o.get(oid).extents)) <= depth + 0.01), oid
