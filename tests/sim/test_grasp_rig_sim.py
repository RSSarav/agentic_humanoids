"""Grasp rig physics (sim.grasp_rig): the planned side pinch of the demo box holds; the refused top grasp does not.

Needs MuJoCo, the SONIC checkout and the fetched Inspire URDF (``scripts/setup/fetch_inspire_hand.sh``); headless
(``MUJOCO_GL=egl``). ~10 s on CPU.
"""

from __future__ import annotations

import math

import pytest

pytestmark = pytest.mark.sim


@pytest.fixture(scope="module")
def setup():
    pytest.importorskip("mujoco")
    from agentic_humanoids.sim.grasp_rig import RigConfig
    from agentic_humanoids.taskloop.grasp_plan import GraspPlanConfig, hand_model

    return RigConfig.from_yaml(), hand_model(), GraspPlanConfig.from_yaml()


def _target(sc):
    from agentic_humanoids.sim.sim_robot_scene import box_rest_z
    from agentic_humanoids.taskloop.grasp_plan import BoxTarget

    s = sc.box_size[0]
    return BoxTarget(center_rb=(0.0, 0.0, box_rest_z(sc) - 0.001), extents_m=(s, s, s), yaw_rad=math.radians(15))


def test_planned_side_pinch_holds(setup):
    from agentic_humanoids.sim.grasp_rig import run_trial
    from agentic_humanoids.sim.sim_robot_scene import SceneConfig
    from agentic_humanoids.taskloop.grasp_plan import plan_grasp

    rc, hm, cfg = setup
    sc = SceneConfig(cone="elliptic", impratio=10.0)
    plan = plan_grasp(_target(sc), hm, cfg)
    assert plan.feasible and plan.approach == "side"
    r = run_trial(sc, plan, rc)
    assert r["held"], r
    assert r["penetration_hand_floor_m"] < 0.002
    forces = r["min_force_hold_n"]
    assert forces[4] > 1.5 and max(forces[:4]) > 1.5  # thumb + one finger loaded through the hold (C4 / C5 rule)


def test_refused_top_grasp_does_not_lift(setup):
    from agentic_humanoids.sim.grasp_rig import run_trial
    from agentic_humanoids.sim.sim_robot_scene import SceneConfig
    from agentic_humanoids.taskloop.grasp_plan import plan_grasp_forced

    rc, hm, cfg = setup
    sc = SceneConfig(cone="elliptic", impratio=10.0)
    plan = plan_grasp_forced(_target(sc), hm, cfg, "top")
    assert not plan.feasible
    assert run_trial(sc, plan, rc)["rise_m"] < 0.01
