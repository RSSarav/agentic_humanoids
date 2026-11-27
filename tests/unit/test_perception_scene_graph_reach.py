"""Issue 143: the scene graph's `reachable` matches issue 037 (button reachability after the forward approach)."""
import itertools

import numpy as np
import pytest

from agentic_humanoids.frames import Pose
from agentic_humanoids.perception.localize import TargetEstimate
from agentic_humanoids.perception.scene_graph import build_scene_graph

ik = pytest.importorskip("agentic_humanoids.motiongen.ik.reachable_set")
from agentic_humanoids.motiongen.ik.config import default_config  # noqa: E402


def _button(i, y, z, x=1.5):
    return TargetEstimate(f"button_{i}", "button", np.array([x, y, z]), np.array([-1.0, 0, 0]), "red",
                          extents=np.array([0.0, 0.08, 0.08]))


def test_reachable_matches_037_on_the_benchmark_grid():
    b = default_config().benchmark
    cells = list(itertools.product(b.lateral_m, b.heights_m))
    ests = [_button(i, y, z) for i, (y, z) in enumerate(cells)]
    g = build_scene_graph(ests, Pose([0.0, 0.0, 0.778]), 0.0)
    by_id = {o.object_id: o for o in g.objects}
    n_true = 0
    for i, (y, z) in enumerate(cells):
        want = bool(ik.button_reachability([b.standoff_m, y, z], "robot_base", "auto").reachable)
        assert by_id[f"button_{i}"].reachable is want, (y, z)
        n_true += want
    assert 0 < n_true < len(cells)   # the grid has both reachable and out-of-workspace cells


def test_non_buttons_and_disabled_lookup_stay_unknown():
    mug = TargetEstimate("mug_1", "mug", np.array([0.5, 0.0, 0.8]), None, "green", extents=np.array([0.08, 0.08, 0.1]))
    g = build_scene_graph([mug, _button(0, -0.2, 1.0)], Pose([0.0, 0.0, 0.778]), 0.0)
    assert {o.object_id: o.reachable for o in g.objects} == {"button_0": True, "mug_1": None}
    g2 = build_scene_graph([_button(0, -0.2, 1.0)], Pose([0.0, 0.0, 0.778]), 0.0, reachability=False)
    assert g2.objects[0].reachable is None
