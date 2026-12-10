"""Skill library (library/*.yaml + agentic_humanoids.library): schema, registry, tool derivation, locate retry knobs."""

from __future__ import annotations

import pytest
import yaml

from agentic_humanoids.library import call_entry, default_library, derive_tools, ensure_loaded, get_backend, is_tool, load_library
from agentic_humanoids.library.paths import CATEGORY_FILES, library_root
from agentic_humanoids.library.registry import REGISTRY, resolve_params
from agentic_humanoids.library.schema import STATUSES, LibraryEntry, ParamSpec
from agentic_humanoids.library.tools import ask_tool_specs
from agentic_humanoids.real.ask import Primitives, grounder_for, load_tool_specs, synthetic_rgbd


def test_every_library_file_loads_and_validates():
    lib = load_library()
    for cat, fname in CATEGORY_FILES.items():
        assert (library_root() / fname).is_file()
        assert lib.by_category(cat), cat
        assert lib.versions[cat] >= 1
    perception = yaml.safe_load((library_root() / "perception.yaml").read_text())["entries"]
    want = {"capture_frame", "camera_extrinsics", "detect", "segment", "colour_mask", "colour_of", "depth", "deproject",
            "fit_plane", "estimate_pose", "reach_check", "locate", "inspect"}  # fmt: skip
    assert want <= set(perception)
    for e in lib.entries.values():
        assert e.status in STATUSES and e.description


def test_every_agent_parameter_is_a_declared_parameter():
    for e in default_library().entries.values():
        assert set(e.agent_parameters) <= set(e.parameters), e.id
        assert set(e.required) <= set(e.agent_parameters), e.id
    with pytest.raises(ValueError, match="not in parameters"):
        LibraryEntry(id="x", category="perception", description="d", agent_parameters=["ghost"])


def test_every_enabled_entry_has_a_registered_backend_for_its_mode():
    ensure_loaded()
    lib = default_library()
    n_enabled = 0
    for e in lib.entries.values():
        for b in ("sim", "real"):
            decl = e.backend(b)
            if e.status != "new" and decl.available:
                n_enabled += 1
                fn = get_backend(e.id, b)
                assert fn is not None, f"{e.id} declares a {b} backend {decl.impl} but none is registered"
                assert f"{fn.__module__}.{fn.__name__}" == decl.impl, (e.id, b)
    assert n_enabled >= 15
    # entries without a built backend are status new and never tools
    for k in ("camera_extrinsics", "colour_mask", "depth", "fit_plane", "estimate_pose", "reach_check", "inspect"):
        assert lib.entries[k].status == "new" and not is_tool(lib.entries[k], "real") and not is_tool(lib.entries[k], "sim")


def test_derive_tools_uses_description_and_agent_parameters_only():
    lib = default_library()
    tools = {t.name: t for t in derive_tools(lib, "real")}
    assert {"detect", "segment", "deproject", "colour_of", "locate", "capture_frame", "read_imu", "read_joint_encoders"} <= set(tools)
    assert "inspect" not in tools and "read_lidar" not in tools and "speaker" not in tools  # status / backend new
    d = tools["detect"].parameters
    assert set(d["properties"]) == {"phrase", "max_n"} and d["required"] == ["phrase"]  # min_score: config-fixed
    assert tools["detect"].description == lib.entries["detect"].description
    sim = {t.name for t in derive_tools(lib, "sim")}
    assert "read_lidar" in sim and "speaker" in sim and "locate" not in sim  # sim: lidar twin + recorded speaker
    assert [t.name for t in derive_tools(lib, "real", ["locate", "detect"])] == ["locate", "detect"]  # enabled orders


def test_ask_specs_replace_the_old_perception_tools_yaml():
    s = load_tool_specs()
    assert s == ask_tool_specs()
    assert list(s["tools"]) == ["detect", "segment", "deproject", "colour_of", "locate"] and s["max_steps"] == 8
    assert s["defaults"] == {"max_n": 3, "min_score": 0.1, "min_mask_box_frac": 0.2, "mad_k": 3.0, "min_points": 5,
                             "method": "auto", "depth_source": "sensor"}  # fmt: skip
    assert s["tools"]["detect"]["description"].startswith("Open-vocabulary 2D detection on the current head-camera frame")


def test_locate_method_and_depth_source_retry_arguments():
    p = Primitives(synthetic_rgbd(), grounder_for("hsv"), load_tool_specs()["defaults"])
    r = p.call("locate", {"phrase": "red box"})
    assert r["n"] == 1 and r["method"] == "auto (hsv)" and r["depth_source"] == "sensor" and r["detections"][0]["distance_m"] == 0.7
    r = p.call("locate", {"phrase": "red box", "method": "colour"})
    assert r["method"] == "colour" and r["detections"][0]["colour"] == "red"
    assert "open-vocabulary detector" in p.call("locate", {"phrase": "red box", "method": "detect_segment"})["error"]
    assert "not one of" in p.call("locate", {"phrase": "red box", "method": "sonar"})["error"]
    assert "not one of" in p.call("locate", {"phrase": "red box", "depth_source": "lidar"})["error"]
    assert p.g.name == "hsv" and p.rgbd["depth_m"][60, 80] == pytest.approx(0.7)  # restored after the call


def test_locate_mono_depth_is_used_and_restored(monkeypatch):
    import numpy as np

    from agentic_humanoids.real import library_backends as lb

    p = Primitives(synthetic_rgbd(), grounder_for("hsv"), load_tool_specs()["defaults"])
    monkeypatch.setattr(lb, "_mono_depth", lambda ctx: np.full(ctx.rgb.shape[:2], 1.5, np.float32))
    r = p.call("locate", {"phrase": "red box", "depth_source": "mono"})
    assert r["depth_source"] == "mono" and r["detections"][0]["distance_m"] == 1.5
    assert p.rgbd["depth_m"][60, 80] == pytest.approx(0.7)


def test_provenance_is_stamped_and_hidden_from_claude(tmp_path):
    import json

    from agentic_humanoids.common.events import EventEmitter
    from agentic_humanoids.real.ask import KeywordAsker, LocalPerception, answer_question

    p = Primitives(synthetic_rgbd(), grounder_for("hsv"), load_tool_specs()["defaults"])
    prov = p.call("detect", {"phrase": "red box"})["_provenance"]
    assert prov["entry_id"] == "detect" and prov["backend"] == "real" and prov["library_version"] == 1 and prov["model"] == "hsv"
    a = p.call("detect", {"phrase": "red box", "max_n": 1})["_provenance"]["params_hash"]
    assert a != prov["params_hash"]
    em = EventEmitter.for_run(tmp_path, "ask")
    r = answer_question("can you see the red box?", LocalPerception(lambda: synthetic_rgbd(), grounder_for("hsv")), KeywordAsker(), em, tmp_path)
    assert "_provenance" not in r["calls"][0]["result"] and r["calls"][0]["provenance"]["entry_id"] == "locate"
    evs = [json.loads(x) for x in (tmp_path / "events.jsonl").read_text().splitlines()]
    res = [e for e in evs if e["kind"] == "tool_call_result" and e["skill"] == "locate"]
    assert res and res[0]["data"]["provenance"]["entry_id"] == "locate"
    assert r["answer"] == "Yes, I see the red box about 0.7 m from the camera (score 1.0)."


def test_threshold_overrides_stay_within_declared_bounds():
    e = default_library().entries["detect"]
    assert resolve_params(e, {"phrase": "cup"}, {"min_score": 0.5})[0]["min_score"] == 0.5
    assert resolve_params(e, {"phrase": "cup"}, {"min_score": -0.1})[1] == ["min_score=-0.1 is below its minimum 0.0"]
    assert "cannot be overridden" in resolve_params(e, {"phrase": "cup"}, {"phrase": "x"})[1][0]
    assert resolve_params(e, {"phrase": "cup", "max_n": 11})[1] == ["max_n=11 is above its maximum 10.0"]
    with pytest.raises(ValueError, match="minimum"):
        ParamSpec(type="number", minimum=2.0, maximum=1.0)


def test_registry_and_errors_never_raise():
    p = Primitives(synthetic_rgbd(), grounder_for("hsv"), {})
    assert p.call("fly", {})["error"].startswith("unknown tool 'fly'; tools: ")
    assert p.call("inspect", {"object_id": "x", "question": "q"})["error"].startswith("unknown tool")  # status new
    assert p.call("detect", {})["error"] == "missing required argument phrase"
    assert call_entry("detect", "sim", p, {"phrase": "x"})["error"].startswith("unknown tool")
    assert sorted(REGISTRY["imu"]) == ["real", "sim"]  # sensor readers register into the library too


def test_sensors_moved_into_the_library():
    from agentic_humanoids.perception.sensors.config import load_sensors_config

    cfg = load_sensors_config()
    assert cfg.category == "sensor" and cfg.sensors["lidar"].backend_status == {"real": "new"}
    assert cfg.sensors["hand_force"].calibration_status["counts_per_n"] == "guess"
    assert not (library_root().parent / "configs/sensors.yaml").exists()
    assert not (library_root().parent / "configs/real/perception_tools.yaml").exists()
