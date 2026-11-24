"""Unit tests: attachment grasp state machine (141), scripted hand paths. GPU-free.

Run: .envs/sonic/bin/python -m pytest tests/unit/test_grasp_attach.py -q
"""
import numpy as np
import pytest

from agentic_humanoids.frames import Pose, quat_from_yaw
from agentic_humanoids.sim.grasp import AttachGrasp, GraspConfig, grasp_window_from_phases, surface_distance
from agentic_humanoids.sim.scripted import grasp_lift_script, pass_by_script

BOX = ("box", (0.06, 0.06, 0.10))
OBJ = Pose([0.8, 0.0, 0.91])


def simulate(script, obj0=OBJ, dt=0.02):
    """Kinematic replay of AttachGrasp against a scripted palm: the object follows while attached, else stays."""
    g = AttachGrasp(GraspConfig.from_yaml(), {"box": BOX})
    obj = obj0
    traj, errs = [], []
    for k in range(int(script.duration_s / dt) + 1):
        t = k * dt
        palm = Pose(script.pos(t))
        g.update(k, script.grasp_active(t), palm, script.vel(t), {"box": obj}, {"box": np.zeros(3)})
        if g.attached:
            obj = g.object_target(palm)
            errs.append(np.linalg.norm(obj.pos - (palm @ g.rel).pos))
        traj.append(obj.pos.copy())
    return g, np.array(traj), errs


def test_scripted_path_attaches_lifts_and_detaches_02kg_box():
    s = grasp_lift_script(OBJ.pos, top_z=0.96, lift_m=0.15)
    g, traj, errs = simulate(s)
    kinds = [e.kind for e in g.events]
    assert kinds == ["attach", "detach"] and all(e.grasp_mode == "attach" for e in g.events)
    assert traj[:, 2].max() == pytest.approx(0.91 + 0.15, abs=1e-6)       # lifted with the palm
    assert max(errs) < 0.005                                               # follows within 5 mm
    assert traj[-1] == pytest.approx(OBJ.pos, abs=1e-6)                    # put back and released


def test_no_attach_when_hand_passes_10cm_away():
    s = pass_by_script(OBJ.pos, top_z=0.96, offset_m=0.10, half_size=0.03)
    g, _, _ = simulate(s)
    assert g.events == []


def test_no_attach_outside_window_or_when_too_fast():
    g = AttachGrasp(GraspConfig(), {"box": BOX})
    palm = Pose([0.8, 0, 0.97])
    assert g.update(0, False, palm, np.zeros(3), {"box": OBJ}, {}) == []
    assert g.update(1, True, palm, np.array([1.0, 0, 0]), {"box": OBJ}, {"box": np.zeros(3)}) == []
    assert [e.kind for e in g.update(2, True, palm, np.zeros(3), {"box": OBJ}, {"box": np.zeros(3)})] == ["attach"]


def test_nearest_object_is_attached_and_rotation_is_kept():
    g = AttachGrasp(GraspConfig(), {"a": BOX, "b": ("sphere", (0.04, 0, 0))})
    pa, pb = Pose([0.8, 0, 0.91], quat_from_yaw(0.3)), Pose([0.8, 0.07, 0.93])
    ev = g.update(0, True, Pose([0.8, 0.0, 0.975]), np.zeros(3), {"a": pa, "b": pb}, {})
    assert ev[0].object_id == "a"
    tgt = g.object_target(Pose([0.9, 0.0, 1.075], quat_from_yaw(0.0)))
    assert tgt.pos == pytest.approx([0.9, 0.0, 1.01]) and tgt.quat == pytest.approx(pa.quat)


def test_surface_distance_shapes():
    assert surface_distance(np.array([0, 0, 0.0]), "box", (0.1, 0.1, 0.1), Pose()) == 0.0
    assert surface_distance(np.array([0.2, 0, 0]), "cylinder", (0.04, 0.1, 0), Pose()) == pytest.approx(0.16)
    assert surface_distance(np.array([0, 0, 0.15]), "cylinder", (0.04, 0.1, 0), Pose()) == pytest.approx(0.10)
    with pytest.raises(ValueError):
        surface_distance(np.zeros(3), "cone", (1, 1, 1), Pose())


def test_grasp_window_from_canonical_phases():
    ph = [["hold", 0, 10], ["reach", 20, 37], ["contact", 37, 38], ["retract", 38, 215]]
    assert grasp_window_from_phases(ph) == (37, 215)
    assert grasp_window_from_phases(ph, release_frame=150) == (37, 150)


def test_grasp_config_yaml():
    c = GraspConfig.from_yaml()
    assert c.grasp_mode == "attach" and c.epsilon_m == 0.04 and c.apply_weight
