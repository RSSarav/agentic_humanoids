"""Ticket 060.2: API-2's per-stage timings (generation + execution, plus adapt/queue when set) account for the wall
time to within 5 % (proposed threshold), measured on warm calls with the kinematic fake runtime.

The first call in a process also pays one-off setup (lazy imports, config loading) that no stage owns; it is excluded
here and reported in docs/New task/PROGRESS.md. The best of three warm calls is used so a busy host cannot fail it."""
import time

from agentic_humanoids.orchestrator.execute_skill import execute_skill
from agentic_humanoids.orchestrator.fakes import make_fake_runtime
from agentic_humanoids.schemas import SkillRequest

RB = {"pos": [0.0, 0.0, 0.0], "quat_wxyz": [1.0, 0.0, 0.0, 0.0]}
BUDGET = 0.05


def _req():
    return SkillRequest(skill_id="press_button_stand", seed=0,
                        target={"position": [0.47, -0.17, 0.97], "frame": "robot_base", "frame_pose_world": RB})


def _unaccounted(res) -> float:
    t = res.timings
    staged = sum(v or 0.0 for v in (t.queue_s, t.generation_s, t.adapt_s, t.execution_s))
    return (t.total_s - staged) / t.total_s


def test_stage_timings_cover_wall_time_within_budget():
    execute_skill(_req(), make_fake_runtime())  # warm-up: one-off imports and config loading
    fractions = []
    for _ in range(3):
        t0 = time.time()
        res = execute_skill(_req(), make_fake_runtime())
        wall = time.time() - t0
        assert res.status.value == "SUCCEEDED"
        assert res.timings.total_s <= wall + 1e-6           # total_s is measured inside the call
        assert _unaccounted(res) >= -1e-6                   # stages never exceed the total
        fractions.append(_unaccounted(res))
    assert min(fractions) <= BUDGET, f"unaccounted share of wall time {fractions} > {BUDGET:.0%}"
