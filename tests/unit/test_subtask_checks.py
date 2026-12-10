"""Subtask chain with automatic checks (orchestrator.subtasks, real.subtask_runner): fake sensors, CPU only."""

from __future__ import annotations

import numpy as np
import pytest

from agentic_humanoids.orchestrator.subtasks.chain import run_chain
from agentic_humanoids.orchestrator.subtasks.config import load_subtask_config
from agentic_humanoids.orchestrator.subtasks.guard import RetryGuard
from agentic_humanoids.orchestrator.subtasks.result import chain_execution_result
from agentic_humanoids.orchestrator.subtasks.sensors import FakeSensorSource
from agentic_humanoids.schemas import SkillRequest

CFG = load_subtask_config()
OBJ = np.array([0.5, -0.2, 0.9])


class World:
    """Fake robot: the palm goes where each subtask aims it, plus a configurable error; the hand closes on the object."""

    def __init__(self, palm_err=(0.0, 0.0, 0.0), contact_fingers=3, lift_follows=True, gt_offset=(0.0, 0.0, 0.0)):
        self.obj, self.palm = OBJ.copy(), OBJ + [-0.3, 0.0, 0.0]
        self.err, self.fingers, self.lift_follows = np.asarray(palm_err), contact_fingers, lift_follows
        self.held, self.gt_offset, self.runs = False, np.asarray(gt_offset), []

    def sensors(self, gt=False):
        off = self.gt_offset if gt else 0.0
        return FakeSensorSource({
            "camera": lambda object_id: {"pos": (self.obj + off).tolist(), "source": "gt" if gt else "camera"},
            "imu": {"tilt_deg": 1.0}, "odometry": {"pelvis_w": [0.0, 0.0, 0.78], "quat_wxyz": [1, 0, 0, 0]},
            "joint_encoders": lambda side: {"palm_w": self.palm.tolist()},
            "hand_force": lambda side: {"finger_forces_n": {f"f{i}": (2.0 if i < self.fingers else 0.0) for i in range(5)},
                                        "attached": "cube" if self.held else None},
            "container": lambda container_id: {"inner_aabb": [[0.2, -0.6, 0.0], [0.4, -0.4, 0.15]]}})

    # backend
    def prepare(self, skill_id, object_id, options, sensors):
        off = [float(options.get(k, 0.0)) / 100 for k in ("aim_dx_cm", "aim_dy_cm", "aim_dz_cm")]
        return {"object_id": object_id, "side": "right", "grasp_rel_w": off, "pre_grasp_rel_w": (np.asarray(off) - [0.08, 0, 0]).tolist(),
                "approach_w": [1, 0, 0], "reach_fn": lambda pel, pos: {"in_band": True, "reason": "ok", "object_rb": list(pos)}}

    def run(self, spec, ctx, options):
        self.runs.append(spec.name)
        obj = np.asarray(ctx["object_w"])
        if spec.name in ("approach",):
            self.palm = obj + np.asarray(ctx["pre_grasp_rel_w"]) - [0.02, 0, 0]
        elif spec.name == "pre_grasp":
            self.palm = obj + np.asarray(ctx["pre_grasp_rel_w"]) + self.err
        elif spec.name == "close":
            self.palm = obj + np.asarray(ctx["grasp_rel_w"])
            self.held = self.fingers >= 2
        elif spec.name == "lift":
            self.palm = self.palm + [0, 0, 0.06]
            if self.held and self.lift_follows:
                self.obj = self.obj + [0, 0, 0.06]
        return {"motion": spec.motion}


def _run(w, guard=None, gt=True, **opts):
    g = guard or RetryGuard(CFG.limits)
    return run_chain("pick_side_table", "cube", w, w.sensors(), CFG, guard=g, options=opts, gt_sensors=w.sensors(gt=True) if gt else None), g


def test_full_pick_chain_passes_and_is_graded():
    events = []
    w = World()
    out = run_chain("pick_side_table", "cube", w, w.sensors(), CFG, guard=RetryGuard(CFG.limits), gt_sensors=w.sensors(gt=True),
                    emit=lambda kind, **f: events.append((kind, f)))
    assert out["ok"] and out["failed"] is None
    assert [s["name"] for s in out["subtasks"]] == ["stance", "approach", "pre_grasp", "close", "lift"]
    acc = out["check_accuracy"]
    assert acc["graded"] == acc["agree"] == sum(len(s["checks"]) for s in out["subtasks"]) > 0
    kinds = [k for k, _ in events]
    assert kinds.count("detector_status") == acc["graded"]
    assert all(f["subtask"] for k, f in events)
    names = [f["name"] for k, f in events if k == "detector_status"]
    assert "check:pre_grasp" in names and "check:contact" in names


def test_pre_grasp_failure_stops_the_chain_with_numbers():
    w = World(palm_err=(-0.023, 0.041, 0.0))
    out, _ = _run(w)
    f = out["failed"]
    assert not out["ok"] and (f["subtask"], f["check"]) == ("pre_grasp", "pre_grasp")
    assert f["message"].startswith("palm 4.1 cm left, 2.3 cm short") and f["measured"]["error_cm"] == 4.7
    assert "close" not in w.runs  # nothing after the failed check moved
    r = chain_execution_result(SkillRequest(skill_id="pick_side_table", object_id="cube"), out, 0.0)
    assert r.status.value == "TASK_FAILED" and r.error.detail["failed_check"] == "pre_grasp" and r.error.detail["t_max_error_cm"] == 3.0
    assert r.provenance.extra["subtasks"]["subtasks"][-1]["ok"] is False


def test_contact_and_lift_failures():
    out, _ = _run(World(contact_fingers=1))
    assert out["failed"]["check"] == "contact" and out["failed"]["measured"]["fingers_in_contact"] == 1
    out, _ = _run(World(lift_follows=False))
    assert out["failed"]["check"] == "lift" and out["failed"]["measured"]["object_rise_cm"] == 0.0


def test_ground_truth_disagreement_is_recorded():
    out, _ = _run(World(gt_offset=(0.0, 0.05, 0.0)))  # the camera says the target did not move, ground truth says 5 cm
    c = out["subtasks"][0]["checks"][0]
    assert c["check_id"] == "target_fresh" and c["passed"] and c["gt_passed"] is False and c["agree"] is False
    assert out["check_accuracy"]["agree"] < out["check_accuracy"]["graded"]


def test_identical_retry_is_rejected_and_a_changed_one_runs():
    w = World(palm_err=(0.0, 0.05, 0.0))
    out, g = _run(w)
    assert out["failed"]["check"] == "pre_grasp"
    n = len(w.runs)
    out2, _ = _run(w, guard=g)
    assert out2["failed"]["error_code"] == "INVALID_REQUEST" and out2["failed"]["reason"] == "identical_retry"
    assert len(w.runs) == n  # nothing moved
    r = chain_execution_result(SkillRequest(skill_id="pick_side_table", object_id="cube"), out2, 0.0)
    assert r.status.value == "ERROR" and r.error.detail["reason"] == "identical_retry"
    out3, _ = _run(w, guard=g, aim_dy_cm=-5.0)  # aim offset changes the target: admitted
    assert out3["failed"] is None or out3["failed"].get("reason") != "identical_retry"


def test_replan_budget_and_escalation():
    w = World(palm_err=(0.0, 0.05, 0.0))
    g = RetryGuard(CFG.limits)
    escal = []
    for k in range(CFG.limits.max_replans_per_object + 1):
        out, _ = _run(w, guard=g, aim_dz_cm=float(k))  # each retry changes the aim (else it would be refused)
        escal.append(out["failed"]["escalate"])
    assert escal[:2] == [False, False] and escal[2] is True  # third identical (subtask, check) failure escalates
    out, _ = _run(w, guard=g, aim_dz_cm=99.0)
    assert out["failed"]["reason"] == "replan_budget_exhausted" and out["failed"]["escalate"] is True


def test_individual_subtask_and_unknown_subtask():
    w = World()
    out, _ = _run(w, subtask="pre_grasp")
    assert out["ok"] and [s["name"] for s in out["subtasks"]] == ["pre_grasp"] and w.runs == ["pre_grasp"]
    out, _ = _run(World(), subtask="dance")
    assert out["failed"]["reason"] == "unknown_subtask"


def test_backend_exception_never_raises():
    class Bad(World):
        def run(self, spec, ctx, options):
            raise RuntimeError("boom")

    out, _ = _run(Bad())
    assert out["failed"]["error_code"] == "INTERNAL" and "boom" in out["failed"]["message"]


def test_place_chain_checks():
    w = World()
    w.held, w.obj = True, np.array([0.3, -0.5, 0.4])

    class Place:
        def prepare(self, skill_id, object_id, options, sensors):
            return {"object_id": "cube", "perceive_id": "cube", "container_id": object_id, "side": "right", "approach_w": [1, 0, 0]}

        def run(self, spec, ctx, options):
            if spec.name == "lower":
                w.obj = np.array([0.3, -0.5, 0.2]); w.palm = w.obj + [0, 0.02, 0.03]
            elif spec.name == "transport":
                w.palm = w.obj + [0, 0.02, 0.03]
            elif spec.name == "release":
                w.held, w.obj = False, np.array([0.3, -0.5, 0.05])
            return {}

    out = run_chain("place", "bucket", Place(), w.sensors(), CFG, guard=RetryGuard(CFG.limits))
    assert out["ok"], out["failed"]
    assert [c["check_id"] for s in out["subtasks"] for c in s["checks"]] == ["in_hand", "in_hand", "placed"]


def test_real_sensor_source_reads_lowstate_fk_and_inspire_forces():
    from agentic_humanoids.real.capture import dc_stance_q29
    from agentic_humanoids.real.gripper import DEFAULTS, FakeModbus, InspireHand
    from agentic_humanoids.real.subtask_runner import RealSensorSource

    hand = InspireHand(FakeModbus(block={2: 300, 3: 300, 4: 440}), DEFAULTS)
    hand.set_width(0.0); hand.wait(0.0)
    s = RealSensorSource(lambda: {"q": dc_stance_q29(), "imu_quat_wxyz": [1, 0, 0, 0]},
                         lambda oid: {"pos": [0.32, -0.15, 0.95], "evidence": "f.png"}, {"right": hand})
    s.held_object = "box"
    h = s.read("hand_force", side="right")
    assert h["unit"] == "raw" and h["fingers_in_contact"] >= 2 and h["attached"] == "box"
    j = s.read("joint_encoders", side="right")
    assert len(j["palm_w"]) == 3 and 0.5 < j["palm_w"][2] < 1.3
    from agentic_humanoids.orchestrator.subtasks.checks import contact

    assert contact(s, {"object_id": "box", "side": "right"}, CFG.checks["contact"].params).passed


def test_real_backend_runs_ik_subtask_against_fake_robot():
    from agentic_humanoids.orchestrator.subtasks.config import SubtaskSpec
    from agentic_humanoids.real.capture import dc_stance_q29
    from agentic_humanoids.real.subtask_runner import RealSensorSource, RealSubtaskBackend

    q = {"q": dc_stance_q29()}
    played = []

    def execute(name, motion):
        q["q"] = np.asarray(motion.q[-1], float)  # the robot tracks the reference exactly
        played.append(name)
        return {"ok": True}

    s = RealSensorSource(lambda: {"q": q["q"], "imu_quat_wxyz": [1, 0, 0, 0]}, lambda oid: {"pos": None}, {})
    b = RealSubtaskBackend(s, CFG, generate=None, execute=execute)
    palm0 = np.asarray(s.read("joint_encoders", side="right")["palm_w"])
    ctx = {"side": "right", "object_w": palm0.tolist(), "approach_w": [1, 0, 0], "object_id": "box"}
    info = b.run(SubtaskSpec(name="lift", motion="ik", stage="track"), ctx, {})
    palm1 = np.asarray(s.read("joint_encoders", side="right")["palm_w"])
    assert played == ["lift"] and info["ik_err_mm"] < 20
    assert palm1[2] - palm0[2] == pytest.approx(CFG.motion.lift_m, abs=0.02)
    with pytest.raises(Exception):
        b.run(SubtaskSpec(name="approach", motion="dreamcontrol", stage="generate"), ctx, {})  # no generator -> AHError


def test_config_rejects_unknown_check():
    with pytest.raises(Exception):
        load_subtask_config(["skills.place=[{name: x, motion: ik, stage: track, checks: [nope]}]"])
