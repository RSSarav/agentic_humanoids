"""Runs the DATA-dependent docstring examples of the sim package with their ``+SKIP`` removed. GPU-free (sonic env).

These examples are marked ``+SKIP`` in the source so ``pytest --doctest-modules src/agentic_humanoids/sim`` does not
depend on generated files under ``runs/``; here each one runs for real whenever its input files exist (otherwise the
case is skipped and the reason names the missing files). Inputs: ``runs/import_dc`` (DreamControl imports, MuJoCo FK),
``runs/sim/scenes_m3a`` (``scripts/sim/run_m3a_smoke.sh``), ``runs/sim/open_loop_v1`` + ``runs/sim/clips_v1`` (060.1).
The remaining skipped sim doctests need a live Isaac app (scene_builder, scene_handle, grasp_isaac, scene_runner,
sonic_runner) or the trajgen env (motion_prep's SonicFK / DreamControl pickles, hand_geometry.build_hand_vertices).

Run: .envs/sonic/bin/python -m pytest tests/unit/test_sim_doctest_data.py -q
"""
import doctest
import importlib

import pytest

from agentic_humanoids.sim.paths import repo_root

S = "agentic_humanoids.sim."
KICK, SIT = "runs/import_dc/Kick/11_n.npz", "runs/import_dc/Sit/0_n.npz"
CASES = [
    (S + "kinematics", "load_canonical_npz", [KICK]),
    (S + "scenes.kick", "kick_placement_from_motion", [KICK]),
    (S + "scenes.sit", "sit_placement_from_motion", [SIT]),
    (S + "scene_analysis", "analyze_env", ["runs/sim/scenes_m3a/tabletop/env0/telemetry.npz"]),
    (S + "scene_analysis", "demo_numbers", ["runs/sim/scenes_m3a/kick_demo/env0/telemetry.npz", KICK]),
    (S + "scene_analysis", "analyze_probe_env", ["runs/sim/scenes_m3a/button_main/stand_env0/telemetry.npz"]),
    (S + "analysis", "analyze_dir", ["runs/sim/open_loop_v1/bp_0/telemetry.npz", "runs/sim/clips_v1/targets.json"]),
]


#: examples that run MuJoCo forward kinematics (sim.kinematics.G1Kinematics; the sonic env has mujoco, trajgen does not)
NEEDS_MUJOCO = {"kick_placement_from_motion", "sit_placement_from_motion"}


@pytest.mark.parametrize("module,func,needs", CASES, ids=[c[1] for c in CASES])
def test_data_doctest_runs(module, func, needs):
    missing = [p for p in needs if not (repo_root() / p).exists()]
    if missing:
        pytest.skip(f"data missing: {missing}")
    if func in NEEDS_MUJOCO:
        pytest.importorskip("mujoco")
    mod = importlib.import_module(module)
    found = [t for t in doctest.DocTestFinder().find(mod, module=mod) if t.name == f"{module}.{func}"]
    assert len(found) == 1, func
    test = found[0]
    assert any(ex.options.get(doctest.SKIP) for ex in test.examples), "example is not marked +SKIP any more"
    for ex in test.examples:
        ex.options.pop(doctest.SKIP, None)
    runner = doctest.DocTestRunner(optionflags=doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE)
    report: list[str] = []
    runner.run(test, out=report.append)
    assert runner.failures == 0, "".join(report)
    assert runner.tries == len(test.examples)
