"""GPU-free tests of the pluggable backends (issue 154): registry, config switch, schema, gt-vs-oracle, contract,
typed failure of the learned backend without models, batch runner, evaluation and calibration."""

from __future__ import annotations

import json

import numpy as np
import pytest

from agentic_humanoids.common.errors import AHError
from agentic_humanoids.perception.backends import PerceptionBackend, available_backends, make_backend
from agentic_humanoids.perception.calibration import calibration_report
from agentic_humanoids.perception.config import load_perception_config
from agentic_humanoids.perception.evaluate import aggregate, object_errors
from agentic_humanoids.perception.runner import compare_backends, run_backend
from agentic_humanoids.perception.scene_graph import require_object
from agentic_humanoids.perception.types import PerceptionFrame
from agentic_humanoids.schemas.scene import SceneGraph

BASE = ["localize.min_pixels=10"]


def _frame(**kw) -> PerceptionFrame:
    return PerceptionFrame.synthetic_example(**kw)


def test_registry_has_all_four():
    assert available_backends() == ["gt", "hybrid", "learned", "oracle"]
    with pytest.raises(AHError) as ei:
        make_backend(load_perception_config(), "nope")
    assert ei.value.code.value == "INVALID_REQUEST"


@pytest.mark.parametrize("name", ["gt", "oracle", "learned", "hybrid"])
def test_config_switch_selects_backend(name):
    b = make_backend(load_perception_config([f"backend={name}"]))
    assert isinstance(b, PerceptionBackend) and b.name == name


def test_gt_and_oracle_agree_within_quantisation():
    cfg = load_perception_config(BASE)
    f = _frame(width=320, height=240)
    g = make_backend(cfg, "gt").observe(f)
    o = make_backend(cfg, "oracle").observe(f)
    assert isinstance(o, SceneGraph) and o.ids() == g.ids() == ["button_1"]
    err = np.linalg.norm(np.subtract(o.get("button_1").centroid, g.get("button_1").centroid))
    assert err < 2e-3  # pixel quantisation at 1 m and 320 px is ~3 mm per pixel
    assert o.get("button_1").class_name == "button" and o.get("button_1").color_name == "red"


def test_query_filters_classes():
    cfg = load_perception_config(BASE)
    assert make_backend(cfg, "oracle").observe(_frame(), query="mug").ids() == []
    assert make_backend(cfg, "gt").observe(_frame(), query="button").ids() == ["button_1"]


def test_out_of_view_is_empty_graph_then_typed_failure_downstream():
    cfg = load_perception_config(BASE)
    f = _frame()
    f.obs.instance_ids[:] = 2  # button not visible
    r = make_backend(cfg, "oracle").observe_detailed(f)
    assert r.scene_graph.ids() == []
    with pytest.raises(AHError) as ei:
        require_object(r.scene_graph, "button_1")
    assert ei.value.code.value == "PERCEPTION_FAILED"


def _downstream(graph: SceneGraph) -> list[float]:
    """What a consumer (orchestrator) does: pick the object by id and read robot_base numbers."""
    o = require_object(graph, "button_1")
    return [round(v, 2) for v in o.centroid]


def test_contract_downstream_is_backend_agnostic():
    cfg = load_perception_config(BASE)
    f = _frame(width=320, height=240)
    outs = {n: _downstream(make_backend(cfg, n).observe(f)) for n in ("gt", "oracle")}
    assert outs["gt"] == outs["oracle"]
    # every backend returns the same schema type
    for n in ("gt", "oracle"):
        assert type(make_backend(cfg, n).observe(f)) is SceneGraph


def test_learned_without_models_fails_typed(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HOME", str(tmp_path))  # empty cache + offline -> model load fails
    cfg = load_perception_config([*BASE, "learned.owlv2_model=nonexistent-org/no-such-model", "learned.device=cpu"])
    for name in ("learned", "hybrid"):
        with pytest.raises(AHError) as ei:
            make_backend(cfg, name).observe(_frame())
        assert ei.value.code.value == "PERCEPTION_FAILED"


def test_learned_without_rgb_fails_typed():
    cfg = load_perception_config(BASE)
    f = _frame()
    f.obs.rgb = None
    with pytest.raises(AHError) as ei:
        make_backend(cfg, "learned").observe(f)
    assert ei.value.code.value == "PERCEPTION_FAILED"


def test_runner_file_in_file_out_and_typed_failure_rows(tmp_path, monkeypatch):
    p = tmp_path / "syn000.npz"
    _frame().save(p)
    s = run_backend([str(p)], "oracle", load_perception_config(BASE), str(tmp_path / "out"))
    assert s["summary"]["detection_rate"] == 1.0
    res = json.loads((tmp_path / "out" / "syn000.json").read_text())
    assert res["backend"] == "oracle" and res["scene_graph"]["objects"][0]["class"] == "button"
    monkeypatch.setenv("HF_HOME", str(tmp_path / "empty"))
    cfg = load_perception_config([*BASE, "learned.owlv2_model=nonexistent-org/x", "learned.device=cpu"])
    s2 = run_backend([str(p)], "learned", cfg, str(tmp_path / "out2"))
    assert s2["summary"]["detection_rate"] == 0.0
    r2 = json.loads((tmp_path / "out2" / "syn000.json").read_text())
    assert r2["errors"][0]["code"] == "PERCEPTION_FAILED"


def test_compare_harness_and_aggregate(tmp_path):
    p = tmp_path / "s.npz"
    _frame().save(p)
    rep = compare_backends([str(p)], str(tmp_path / "cmp"), {"gt": ("gt", []), "oracle": ("oracle", [])}, BASE)
    assert rep["gt"]["summary"]["err_mm"]["max"] < 0.01
    assert (tmp_path / "cmp" / "report.json").exists()
    rows = object_errors(make_backend(load_perception_config(BASE), "oracle").observe_detailed(_frame()), _frame())
    agg = aggregate(rows)
    assert agg["detection_rate"] == 1.0 and agg["normal_err_deg"]["max"] < 1.0


def test_calibration_report_on_synthetic():
    rep = calibration_report([_frame()], protrusion_m=0.01, radius_m=0.08)
    assert rep["wall_plane_abs_p95_mm_max"] < 0.01 and rep["extrinsics_rot_deg_max"] is None


def test_backend_perceiver_matches_orchestrator_protocol(tmp_path):
    from agentic_humanoids.perception.perceiver import BackendPerceiver, frames_from_dir

    _frame().save(tmp_path / "f000.npz")
    p = BackendPerceiver.from_config(load_perception_config([*BASE, "backend=gt"]), frames_from_dir(str(tmp_path)))
    g = p.perceive()
    assert isinstance(p.tier, str) and p.tier.startswith("gt") and g.ids() == ["button_1"]
    assert p.last_result is not None and "position_w" in p.last_result.objects["button_1"]
