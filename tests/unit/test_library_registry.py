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
            "fit_plane", "estimate_pose", "reach_check", "locate", "inspect", "inside", "query_scene"}  # fmt: skip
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
    for k in ("camera_extrinsics", "colour_mask", "depth", "fit_plane", "estimate_pose", "reach_check", "inspect", "inside", "query_scene"):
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
    assert s["defaults"] == {"max_n": 3, "min_score": 0.1, "model": "owlv2", "nms_iou": 0.5, "max_instances": 6, "min_mask_box_frac": 0.2,
                             "multimask": False, "mad_k": 3.0, "min_points": 5, "method": "auto", "depth_source": "sensor"}  # fmt: skip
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


# ------------------------------------------------------------------------------------- review fixes (wave7 skill library)
def test_threshold_overrides_reach_the_primitive_and_change_the_result():
    import numpy as np

    class Sam:
        def segment(self, rgb, box, multimask=False):  # a mask covering 30 % of the box
            m = np.zeros(rgb.shape[:2], bool)
            m[48:72, 64:74] = True
            return m, 0.9

    class G:
        name, threshold, prompts, use_sam, sam_model, model_id = "owlv2+sam", 0.1, {}, True, "sam", "owl"

        def _detector(self):
            return type("D", (), {"detect": staticmethod(lambda rgb, prompts, thr: [
                type("X", (), {"box": [64.0, 48.0, 96.0, 72.0], "score": 0.5, "prompt": "box"})()] if thr <= 0.5 else [])})()

        def _segmenter(self):
            return Sam()

    p = Primitives(synthetic_rgbd(), G(), load_tool_specs()["defaults"])
    assert p.call("detect", {"phrase": "box"})["n"] == 1 and p.call("detect", {"phrase": "box"}, {"min_score": 0.9})["n"] == 0
    assert p.call("segment", {"det_id": "d1"})["method"] == "SAM 2.1"                                   # 0.3 >= 0.2 (default)
    assert p.call("segment", {"det_id": "d1"}, {"min_mask_box_frac": 0.5})["method"].startswith("inner box")
    a, b = p.call("detect", {"phrase": "box"}), p.call("detect", {"phrase": "box"}, {"min_score": 0.3})
    assert a["_provenance"]["params_hash"] != b["_provenance"]["params_hash"]
    assert "above its maximum" in p.call("detect", {"phrase": "box"}, {"min_score": 1.5})["error"]


def test_detect_min_score_is_the_one_score_threshold(monkeypatch):
    seen = []

    class Det:
        def detect(self, rgb, prompts, thr):
            seen.append(thr)
            return []

    class G:
        name, threshold, prompts = "owlv2", 0.10, {}

        def _detector(self):
            return Det()

    p = Primitives(synthetic_rgbd(), G(), load_tool_specs()["defaults"])
    p.call("detect", {"phrase": "cup"})
    p.call("detect", {"phrase": "cup"}, {"min_score": 0.05})
    assert seen == [0.1, 0.05]  # the detector gets min_score itself; no second threshold stacked on top


def test_an_override_the_backend_cannot_take_is_refused_not_dropped():
    @__import__("agentic_humanoids.library.registry", fromlist=["register"]).register("_t_fixed", backend="real")
    def _fixed(ctx, n=1):
        return {"n": n}

    e = LibraryEntry(id="_t_fixed", category="perception", description="d", backends={"real": {"impl": "x._fixed"}},
                     parameters={"n": ParamSpec(type="integer", default=1), "k": ParamSpec(type="number", default=1.0, minimum=0.0, maximum=2.0)})
    from agentic_humanoids.library.schema import Library

    r = call_entry("_t_fixed", "real", None, {}, library=Library(entries={"_t_fixed": e}), overrides={"k": 1.5})
    assert "does not take k" in r["error"]


def test_a_model_failure_is_a_tool_error_not_a_crash(tmp_path):
    from agentic_humanoids.common.errors import AHError, ErrorCode, make_error
    from agentic_humanoids.common.events import EventEmitter
    from agentic_humanoids.real.ask import KeywordAsker, LocalPerception, answer_question

    class Broken:
        name, threshold, prompts = "owlv2", 0.1, {}

        def _detector(self):
            raise AHError(make_error(ErrorCode.PERCEPTION_FAILED, "weights missing"))

    p = Primitives(synthetic_rgbd(), Broken(), {})
    assert p.call("detect", {"phrase": "cup"})["error"].startswith("detect failed: AHError")
    r = answer_question("can you see a cup?", LocalPerception(lambda: synthetic_rgbd(), Broken()), KeywordAsker(),
                        EventEmitter.for_run(tmp_path, "ask"), tmp_path)
    assert r["calls"][0]["result"]["error"].startswith("locate failed")


def test_locate_provenance_names_the_models_that_ran(monkeypatch):
    import numpy as np

    from agentic_humanoids.real import library_backends as lb

    p = Primitives(synthetic_rgbd(), grounder_for("hsv"), load_tool_specs()["defaults"])
    monkeypatch.setattr(lb, "_mono_depth", lambda ctx: np.full(ctx.rgb.shape[:2], 1.5, np.float32))
    prov = p.call("locate", {"phrase": "red box", "depth_source": "mono"})["_provenance"]
    assert prov["model"] == ["hsv", lb._mono_depth_model()] and "_models" not in p.call("locate", {"phrase": "red box"})


def test_colour_retry_uses_the_real_robot_thresholds():
    class OpenVocab:
        name, threshold, prompts = "owlv2", 0.1, {}

        def _detector(self):  # never reached: the retry swaps in the colour grounder
            raise AssertionError

    from agentic_humanoids.real.ask import real_colour_grounder

    g = real_colour_grounder()
    assert g.min_sat == 0.40 and g.min_area_px == 200  # configs/real/g1_real.yaml interop_overrides
    p = Primitives(synthetic_rgbd(), OpenVocab(), load_tool_specs()["defaults"])
    r = p.call("locate", {"phrase": "red box", "method": "colour"})
    assert r["n"] == 1 and p.colour_g.min_sat == 0.40 and p.g.name == "owlv2"


def test_library_defaults_come_from_one_source():
    from agentic_humanoids.perception.color import HUE_BINS
    from agentic_humanoids.perception.config import load_perception_config
    from agentic_humanoids.perception.interop.config import load_interop_config

    lib, lc, h = default_library(), load_perception_config().learned, load_interop_config().hsv
    assert lib.entries["detect"].parameters["min_score"].default == lc.score_threshold
    assert lib.entries["segment"].parameters["min_mask_box_frac"].default == lc.min_mask_box_frac
    cm = lib.entries["colour_mask"].parameters
    assert (cm["min_sat"].default, cm["min_val"].default, cm["min_area_px"].default) == (h.min_sat, h.min_val, h.min_area_px)
    assert cm["colour"].enum == list(dict.fromkeys(n for _, n in HUE_BINS))
    with pytest.raises(ValueError, match="differs from default_from"):
        ParamSpec(type="number", default=0.3, default_from="perception:learned.score_threshold")


def test_sensor_entries_run_through_call_entry_by_tool_name():
    from agentic_humanoids.perception.sensors import SensorContext

    tools = {t.name for t in derive_tools(backend="real")}
    assert "read_imu" in tools
    r = call_entry("read_imu", "real", SensorContext(mode="real"))
    assert r["status"] == "failed" and r["error"].startswith("SENSOR_NOT_CONNECTED") and r["_provenance"]["entry_id"] == "imu"
    assert "is mode 'sim'" in call_entry("read_imu", "real", SensorContext(mode="sim"))["error"]


def test_real_planner_offers_only_sensors_with_a_real_bridge():
    from agentic_humanoids.perception.sensors import SensorContext, SensorSuite, load_sensors_config
    from agentic_humanoids.real.capture import synthetic_capture
    from agentic_humanoids.real.claude_agent import ClaudeCodeProvider, attach_sensors

    p = ClaudeCodeProvider(command="no-such-claude")
    attach_sensors(p, synthetic_capture(), None)
    assert p.sensor_tools == ["camera", "imu", "joint_encoders", "odometry"]  # no lidar / battery (real new), no hands (connect_hands false)
    assert load_sensors_config(["agent_real.connect_hands=true"]).real_agent_sensors()[4:] == ["hand_force", "hand_angles"]
    real = SensorSuite(SensorContext(mode="real")).names()
    assert not {"lidar", "battery", "speaker"} & set(real) and "lidar" in SensorSuite(SensorContext()).names()


def test_sensor_parity_sim_vs_real_on_one_capture(tmp_path):
    """Migration-step parity: imu, joint_encoders, camera and odometry through both backends (call_entry) on one synthetic
    capture; the diff is written to parity.json and may hold only the fields the sim declares simulated."""
    import json

    import numpy as np

    from agentic_humanoids.perception.sensors import SensorContext
    from agentic_humanoids.perception.sensors.real import real_sensor_context
    from agentic_humanoids.real.capture import frame_from_capture, synthetic_capture
    from agentic_humanoids.real.config import load_real_config

    cap, rc = synthetic_capture(), load_real_config()
    frame = frame_from_capture(cap, rc)

    class Twin:  # the simulator in the capture's state
        def robot_state(self):
            return {"q": np.asarray(cap.q29, float), "root_pos": np.array([0.0, 0.0, 0.793]), "root_quat": np.asarray(cap.imu_quat_wxyz, float)}

    sim = SensorContext(mode="sim", sim=Twin(), perceiver=type("P", (), {"fresh_frame": staticmethod(lambda: frame)})())
    real = real_sensor_context(cap, cfg=rc)

    def flat(d, pre=""):
        out = {}
        for k, v in (d or {}).items():
            out |= flat(v, f"{pre}{k}.") if isinstance(v, dict) else {f"{pre}{k}": v}
        return out

    diff = {}
    for tool in ("read_imu", "read_joint_encoders", "read_camera", "read_odometry"):
        a, b = call_entry(tool, "sim", sim), call_entry(tool, "real", real)
        assert "error" not in a and "error" not in b, (tool, a.get("error"), b.get("error"))
        fa, fb = flat(a["data"]), flat(b["data"])
        diff[tool] = {k: [fa.get(k), fb.get(k)] for k in sorted(set(fa) | set(fb)) if fa.get(k) != fb.get(k)}
    (tmp_path / "parity.json").write_text(json.dumps(diff, indent=1, default=str))
    assert diff["read_imu"] == {} and diff["read_camera"] == {} and diff["read_odometry"] == {}
    assert {k.rsplit(".", 1)[-1] for k in diff["read_joint_encoders"]} <= {"temp_c", "max_temp_c"}  # sim: nominal temperature
