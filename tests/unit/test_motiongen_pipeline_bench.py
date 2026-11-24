"""Generation benchmark harness (issue 049) smoke test: 2-point grid, K=2, stub generator (CPU)."""
import numpy as np

from agentic_humanoids.motiongen.api import LoadedModels, generate_motion
from agentic_humanoids.motiongen.bench import (ROW_FIELDS, BenchCell, build_cells, load_bench_config, rebuild_row,
                                               result_row, summarize, summary_markdown)
from test_motiongen_pipeline_api import StubEngine, _hand


def test_grid_layout_matches_spec():
    cells = build_cells(load_bench_config())
    main = [c for c in cells if c.group == "main"]
    assert len(main) == 35 and len([c for c in cells if c.group == "depth"]) == 3
    ys = [c.target[1] for c in main]
    assert ys.index(0.2) > ys.index(-0.2)          # y < 0 cells come before their mirror images


def test_two_point_grid_k2(tmp_path):
    ck = tmp_path / "ck"
    ck.write_bytes(b"x")
    cfg = {"generation": {"out_dir": str(tmp_path / "req")}, "cache": {"dir": str(tmp_path / "c")},
           "paths": {"checkpoint": str(ck)}}
    h = _hand(1)
    cells = [BenchCell("a", "main", "press_button_stand", tuple(h + [0.01, 0, 0])),
             BenchCell("far", "main", "press_button_stand", (0.3, 0.0, 1.45))]
    eng = StubEngine()
    rows = []
    for c in cells:
        r = generate_motion({"skill_id": c.skill_id, "seed": 0, "num_candidates": 2, "options": {"mode": "cache_first"},
                             "target": {"position": list(c.target), "frame": "robot_base",
                                        "frame_pose_world": {"pos": [0, 0, 0]}}}, models=LoadedModels(engine=eng), cfg=cfg)
        rows.append(result_row(c, 0, r, 0.1, 2))
    assert set(rows[0]) == set(ROW_FIELDS)
    assert rows[0]["state"] == "SUCCEEDED" and rows[0]["n_valid"] == 2 and float(rows[0]["err_post_ik_sel_m"]) < 0.005
    assert rows[1]["error_code"] == "TARGET_UNREACHABLE" and rows[1]["reachable"] is False
    s = summarize(rows)
    assert s["out_of_workspace_cells"] == ["far"] and s["n_reachable_requests"] == 1 and s["success_rate_2cm"] == 1.0
    assert s["latency"]["total_s"]["n"] == 1 and np.isfinite(s["err_pre_ik_best_of_k_m"]["median"])
    assert rows[1]["source"] == "none" and rows[1]["respacing"] == ""


def test_latency_split_by_skill_and_effective_respacing():
    live = [{"cell_id": f"s{i}", "seed": 0, "state": "SUCCEEDED", "source": "live", "skill_id": "press_button_stand",
             "refine_s": 60.0, "total_s": 130.0} for i in range(3)]
    live += [{"cell_id": f"w{i}", "seed": 0, "state": "SUCCEEDED", "source": "live", "skill_id": "press_button",
              "refine_s": 0.1, "total_s": 75.0} for i in range(2)]
    s = summarize(live)
    assert s["latency_by_skill"]["press_button_stand"]["refine_s"]["median"] == 60.0
    assert s["latency_by_skill"]["press_button"]["total_s"]["median"] == 75.0
    assert s["latency"]["total_s"]["n"] == 5                       # pooled stays available, labelled 'all live'
    md = summary_markdown(s, "t", "runs/x")
    assert "press_button_stand" in md and "all live" in md


def test_rows_record_effective_respacing_and_rebuild(tmp_path):
    ck = tmp_path / "ck"
    ck.write_bytes(b"x")
    run = tmp_path / "run"
    cfg = {"generation": {"out_dir": str(run / "requests")}, "cache": {"dir": str(run / "cache")},
           "paths": {"checkpoint": str(ck)}}
    c = BenchCell("a", "main", "press_button_stand", tuple(_hand(1) + [0.01, 0, 0]))
    r = generate_motion({"request_id": "a_s0", "skill_id": c.skill_id, "seed": 0, "num_candidates": 2,
                         "options": {"sampling": {"respacing": "ddim100"}},
                         "target": {"position": list(c.target), "frame": "robot_base",
                                    "frame_pose_world": {"pos": [0, 0, 0]}}}, models=LoadedModels(engine=StubEngine()),
                        cfg=cfg)
    r.provenance.extra["sampling"] = {"respacing": "ddim100"}      # the stub engine does not echo sampling params
    row = result_row(c, 0, r, 0.1, 2, respacing=None)
    assert row["respacing"] == "ddim100"
    (run / "requests" / "a_s0" / "result.json").write_text(r.model_dump_json())
    row2, act = rebuild_row({**row, "respacing": "none"}, run)
    assert act == "rebuilt" and row2["respacing"] == "ddim100" and row2["err_post_ik_sel_m"] == row["err_post_ik_sel_m"]
