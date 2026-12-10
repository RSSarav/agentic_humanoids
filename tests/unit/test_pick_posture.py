"""Wave4 posture fix (CPU): the pre-pick hold tracks frame 0 of a pick-bank clip (orchestrator.pick.posture), in the
Isaac runtime's static hold, the kinematic fake and return_to_ready without a reference; the sort standoff
(sort.standoff_back_m) moves only the spawn. A temporary pick bank keeps the tests host-independent."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from agentic_humanoids.common.config import ConfigError
from agentic_humanoids.motiongen.cache import MotionBank
from agentic_humanoids.orchestrator.pick.config import TaskCfg, load_pick_config
from agentic_humanoids.orchestrator.pick.fakes import KinematicPickRuntime
from agentic_humanoids.orchestrator.pick.posture import settle_reference
from agentic_humanoids.orchestrator.pick.scenes import sort_scene, sort_spawn_xy_yaw, task_scene, task_spawn_xy_yaw
from agentic_humanoids.schemas import CanonicalMotion, SkillRequest

BANK_LEGS = [-0.20, 0.0, 0.0, 0.42, -0.23, 0.0]  # hip pitch / roll / yaw, knee, ankle pitch / roll (pick bank v1, every clip)
BANK_ARM = [0.35, 0.16, 0.0, 0.87, 0.0, 0.0, 0.0]


def _clip(n: int = 6, knee_end: float = 0.42, z: float = 0.7779) -> CanonicalMotion:
    m = CanonicalMotion.standing(n, pelvis_height_m=z)
    q = np.array(m.q)
    q[:, 0:6] = BANK_LEGS
    q[:, 6:12] = BANK_LEGS
    q[:, 15:22] = BANK_ARM
    q[:, 22:29] = np.array(BANK_ARM) * [1, -1, 1, 1, 1, 1, 1]
    q[-1, 3] = knee_end  # later frames move (the arm reaches); frame 0 is what counts
    q[-1, 22] = -0.6
    return m.copy(q=q.astype(np.float32))


@pytest.fixture()
def bank(tmp_path):
    b = MotionBank(tmp_path / "bank")
    b.add(_clip(knee_end=0.5), "pick_side_table:side_stand", "stand", [0.30, -0.15, 0.92])
    b.add(_clip(knee_end=0.3), "pick_side_table:side_stand", "stand", [0.28, -0.25, 0.90])
    g = _clip()
    g.q[0, 3] = 1.2  # a ground clip with another frame 0 must not be chosen
    b.add(g, "pick_ground:ground", "approach", [0.5, -0.15, 0.3])
    b.save()
    return b


def test_settle_reference_is_bank_frame0(bank):
    m = settle_reference(load_pick_config(), bank=bank)
    assert m.num_frames == 2 and np.allclose(m.q[0], m.q[1])
    assert np.allclose(m.q[0], _clip().q[0]) and abs(float(m.root_pos[0, 2]) - 0.7779) < 1e-6
    p = m.provenance
    assert p["settle_pose"] == "bank_frame0" and p["entry"] == "pick_side_table:side_stand_280_-250_900"  # first by id
    assert p["n_entries"] == 2 and p["frame0_spread_rad"] == 0.0


def test_settle_reference_standing_and_missing_bank(tmp_path):
    m = settle_reference(load_pick_config(["execution.settle_pose=standing"]))
    assert m.provenance["source"] == "CanonicalMotion.standing" and float(np.abs(m.q).max()) == 0.0
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m = settle_reference(load_pick_config(), bank=MotionBank(tmp_path / "empty"))
    assert m.provenance["settle_pose"] == "standing" and "no pick_side_table entry" in m.provenance["source"] and w


def test_config_defaults():
    c = load_pick_config()
    assert c.execution.settle_pose == "bank_frame0" and c.sort.standoff_back_m == 0.0  # Isaac A/B: 0 sorted 3/3 (pick/README.md)
    from agentic_humanoids.orchestrator.pick.config import ExecCfg, SortCfg

    assert ExecCfg().settle_pose == "standing" and SortCfg().standoff_back_m == 0.0  # model defaults = before the fix
    assert c.execution.fake_settle_lean_m == pytest.approx(0.024) and ExecCfg().fake_settle_lean_m == 0.0
    with pytest.raises(ConfigError):
        load_pick_config(["execution.settle_pose=crouch"])


def test_isaac_static_hold_tracks_settle_pose_until_a_motion_ran(bank):
    from agentic_humanoids.orchestrator.pick.runtime import IsaacPickRuntime

    rt = IsaacPickRuntime.__new__(IsaacPickRuntime)  # no SONIC: only the static-hold reference is built
    rt.pcfg, rt._last_motion = load_pick_config(), None
    rt._settle = settle_reference(rt.pcfg, bank=bank)
    st = rt._static(1.0)
    assert st.num_frames == 21 and np.allclose(st.q, _clip().q[0]) and np.allclose(st.root_pos[:, 2], 0.7779)
    rt._last_motion = _clip(knee_end=0.5)
    assert np.allclose(rt._static(0.5).q[:, 3], 0.5)  # after a motion: its last frame


def test_fake_hold_tracks_settle_pose_and_leans_once(bank):
    pc = load_pick_config()
    rt = KinematicPickRuntime(pc, task_scene(pc, "t200_sort"), settle_lean_m=0.032)
    rt._settle = settle_reference(pc, bank=bank)
    rt.reset(0, (0.235, 0.0, 0.0))
    rt.hold(0.6, name="object_settle")
    assert np.allclose(rt.q, _clip().q[0]) and rt.pelvis_pose().pos[0] == pytest.approx(0.267)
    rt.hold(1.0, name="generation_hold")
    assert rt.pelvis_pose().pos[0] == pytest.approx(0.267)  # the lean happens once per reset
    rt.execute(_clip(knee_end=0.5), name="pick", lead_in_s=0.0, extra_hold_s=0.0)
    rt.hold(0.2)
    assert rt.q[3] == pytest.approx(0.5)  # after a motion the hold keeps its last frame
    rt.reset(0, (0.235, 0.0, 0.0))
    rt.hold(0.2)
    assert rt.pelvis_pose().pos[0] == pytest.approx(0.267) and np.allclose(rt.q, _clip().q[0])


def test_fake_lean_defaults_to_the_config(bank):
    pc = load_pick_config()
    rt = KinematicPickRuntime(pc, task_scene(pc, "t200_sort"))  # no settle_lean_m: execution.fake_settle_lean_m (0.024)
    assert rt.settle_lean_m == pytest.approx(0.024)
    rt._settle = settle_reference(pc, bank=bank)
    rt.reset(0, (0.235, 0.0, 0.0))
    rt.hold(0.6, name="object_settle")
    assert rt.pelvis_pose().pos[0] == pytest.approx(0.235 + 0.024)
    assert KinematicPickRuntime(load_pick_config(["execution.fake_settle_lean_m=0.01"]), task_scene(pc, "t061")).settle_lean_m == 0.01
    assert KinematicPickRuntime(pc, task_scene(pc, "t061"), settle_lean_m=0.0).settle_lean_m == 0.0  # the argument overrides


def test_fake_standing_pose_does_not_lean(tmp_path):
    pc = load_pick_config(["execution.settle_pose=standing"])
    rt = KinematicPickRuntime(pc, task_scene(pc, "t200_sort"), settle_lean_m=0.032)
    rt.reset(0, (0.235, 0.0, 0.0))
    rt.hold(0.6, name="object_settle")
    assert rt.pelvis_pose().pos[0] == pytest.approx(0.235) and float(np.abs(rt.q).max()) == 0.0
    pc = load_pick_config()  # bank_frame0 without a bank: the standing fallback, no lean either
    rt = KinematicPickRuntime(pc, task_scene(pc, "t200_sort"), settle_lean_m=0.032)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rt._settle = settle_reference(pc, bank=MotionBank(tmp_path / "empty"))
    rt.reset(0, (0.235, 0.0, 0.0))
    rt.hold(0.6, name="object_settle")
    assert rt.pelvis_pose().pos[0] == pytest.approx(0.235)


@pytest.mark.parametrize("pose", ["reference_start", "standing"])
def test_ready_without_reference_uses_settle_pose(bank, pose):
    from agentic_humanoids.orchestrator.executors import load_executors_config
    from agentic_humanoids.orchestrator.executors.ready import execute_return_to_ready
    from agentic_humanoids.orchestrator.pick.execute import PickRuntime

    pc = load_pick_config()
    rt = PickRuntime.from_config(KinematicPickRuntime(pc, task_scene(pc, "t061")), pcfg=pc, walk=False)
    rt.sim._settle = settle_reference(pc, bank=bank)
    rt.sim.q[22:29] = 0.5
    cfg = load_executors_config([f"ready.pose={pose}"])
    r = execute_return_to_ready(SkillRequest(skill_id="return_to_ready"), rt, cfg=cfg)
    assert r.status.value == "SUCCEEDED" and r.metrics["ready_arm_err_rad"] == 0.0
    s0 = _clip().q[0]
    assert np.allclose(rt.sim.q[:15], s0[:15])  # legs + waist: the pick posture, not the zeros
    arms = s0[15:29] if pose == "reference_start" else np.zeros(14)
    assert np.allclose(rt.sim.q[15:29], arms)
    assert "pre-pick posture (no reference)" in r.provenance.extra["ready_pose"]


def test_standoff_moves_only_the_spawn():
    c, c0 = load_pick_config(["sort.standoff_back_m=0.045"]), load_pick_config()  # default 0: spawn at the stance
    assert sort_spawn_xy_yaw(c) == (0.235, 0.0, 0.0) and sort_spawn_xy_yaw(c0) == (0.28, 0.0, 0.0)
    assert task_spawn_xy_yaw(c, "t200_sort") == (0.235, 0.0, 0.0) and task_spawn_xy_yaw(c, "t061") == (-0.5, 0.0, 0.0)
    assert task_spawn_xy_yaw(c0, "t200_sort") == (0.28, 0.0, 0.0)
    for L in range(6):
        s, s0 = sort_scene(c, L), sort_scene(c0, L)
        assert s.extras["containers"] == s0.extras["containers"]  # buckets stay with the table
        assert [o.pos for o in s.objects] == [o.pos for o in s0.objects]  # cubes, stands, table too
        assert s.extras["sort"]["spawn_xy_yaw"] == [0.235, 0.0, 0.0] and s.extras["sort"]["standoff_back_m"] == 0.045
        assert s0.extras["sort"]["spawn_xy_yaw"] == [0.28, 0.0, 0.0] and s0.extras["sort"]["standoff_back_m"] == 0.0
    with pytest.raises(ValueError):
        TaskCfg(scene="sort", spawn_xy_yaw=(0.28, 0.0, 0.0))
    with pytest.raises(ConfigError):
        load_pick_config(["tasks.t200_sort.spawn_xy_yaw=[0.28,0.0,0.0]"])


def test_sort_begin_settles_in_pick_posture_at_the_standoff_spawn(bank):
    from agentic_humanoids.orchestrator.pick.execute import PickRuntime
    from agentic_humanoids.orchestrator.pick.sort import _begin

    pc = load_pick_config(["sort.standoff_back_m=0.045"])  # a non-zero standoff (the default is 0)
    rt = PickRuntime.from_config(KinematicPickRuntime(pc, sort_scene(pc, 0), settle_lean_m=0.032), pcfg=pc, walk=False)
    rt.sim._settle = settle_reference(pc, bank=bank)
    sx, ws, p_start = _begin(rt, 0, sort_spawn_xy_yaw(pc), True)
    assert np.allclose(rt.sim.q, _clip().q[0]) and p_start.pos[0] == pytest.approx(0.235 + 0.032)
    cube = np.asarray(ws.objects[sx["order"][0]].pos)
    assert 0.32 < cube[0] - p_start.pos[0] < 0.37  # the first cube ahead of the settled pelvis (strip 0.595-0.625 m)
