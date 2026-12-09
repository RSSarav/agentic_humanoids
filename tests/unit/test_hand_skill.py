"""Tests for the scripted hand skill (``scripts/real/robot/hand_skill.py``) against the fake hand
(``inspire_hand_sim.py``) over Modbus TCP on 127.0.0.1, with the grasp library exported from
``configs/real/hand_grasps.yaml``.

The fake hand runs on a virtual clock here (every register access advances it by ``DT``), so angles, forces and
verdicts do not depend on how fast the test machine is. Nothing outside 127.0.0.1 can be reached (``loopback_only``).

Run (CPU):
    python -m pytest tests/unit/test_hand_skill.py -q
"""

from __future__ import annotations

import importlib.util
import json
import socket
from pathlib import Path

import pytest

from agentic_humanoids.real.grasp_library import JOINTS, load_grasp_library, write_robot_json
from agentic_humanoids.real.hand_skill_plan import build_hand_step

ROBOT = Path(__file__).resolve().parents[2] / "scripts/real/robot"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROBOT / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


hs, sim = _load("hand_skill"), _load("inspire_hand_sim")
LIB = load_grasp_library()
CLOSING = ["power", "hook", "pinch", "tripod"]
DT = 0.01                              # virtual seconds per register access: a blocked joint gains 50 force per access
FULL_CLOSE_FORCE = sim.FORCE_MAX       # what the fake hand reaches when a blocked joint is left commanded closed
# no waiting on the wall clock: poll at once, no settle pause, no stall grace, and timeouts no test can reach
FAST = ["--set", "poll_s=0.001", "--set", "settle_s=0", "--set", "stall_grace_s=0", "--set", "stage_timeout_s=600",
        "--set", "reply_timeout_s=60"]


class SteppedHand(sim.FakeHand):
    """The fake hand on a virtual clock. ``squeeze`` ({joint index: force}): the hand is a paddle that something
    presses on, ``squeeze_after`` register accesses after it came to rest with its fingers off fully open."""

    def __init__(self, squeeze=None, squeeze_after=20, **kw):
        super().__init__(**kw)
        self.squeeze, self.squeeze_after, self.rested = squeeze or {}, squeeze_after, 0

    def step(self, dt=None):
        super().step(DT if dt is None else dt)
        at_rest = self.f["angle_act"] == self.f["angle_set"] and max(self.f["angle_set"][:4]) < 1000
        self.rested = self.rested + 1 if at_rest else 0
        if self.squeeze and self.rested >= self.squeeze_after:
            for i, force in self.squeeze.items():
                self.f["force_act"][i] = force


@pytest.fixture(autouse=True)
def loopback_only(monkeypatch):
    """Every connection a test opens must go to 127.0.0.1; yields the list of addresses connected to."""
    real, seen = socket.create_connection, []

    def guarded(address, *args, **kwargs):
        assert address[0] == "127.0.0.1", f"a test tried to reach {address}"
        seen.append(address)
        return real(address, *args, **kwargs)

    monkeypatch.setattr(socket, "create_connection", guarded)
    return seen


@pytest.fixture(scope="module")
def grasps(tmp_path_factory) -> str:
    return str(write_robot_json(tmp_path_factory.mktemp("lib") / "hand_grasps.json"))


@pytest.fixture()
def skill(grasps, tmp_path):
    """``skill(cmd, {name: fake hand}, *args) -> (exit code, result JSON)``: serves the hands and runs the script."""
    stops = []

    def call(cmd, hands, *args, yes=True, specs=True):
        argv = [cmd, "--grasps", grasps, "--result", str(tmp_path / "result.json"), *args]
        for name, hand in hands.items():
            port, stop = sim.serve_tcp(hand)
            stops.append(stop)
            hand.port = port
            argv += ["--hand", f"{name}=tcp:127.0.0.1:{port}"] if specs else []
        code = hs.main(argv + (FAST if cmd != "list" else []) + (["--yes"] if yes and cmd != "list" else []))
        assert not list(tmp_path.glob("*.tmp"))             # the result is renamed into place, never left half-written
        return code, json.loads((tmp_path / "result.json").read_text())

    yield call
    for stop in stops:
        stop()


def _mid_blocks(grasp_type: str) -> dict[int, int]:
    """An object under every joint the grasp's held rule names: each stops halfway between pre-shape and goal."""
    g = LIB.grasps[grasp_type]
    goal = {j: a for st in g.stages for j, a in st.goals.items()}
    return {JOINTS.index(j): (g.preshape[j] + goal[j]) // 2 for rule in g.held_when for j in rule.joints}


# ---------------------------------------------------------------- closing grasps
@pytest.mark.parametrize("grasp_type", CLOSING)
def test_grasp_stops_each_joint_at_contact_with_bounded_force(skill, grasp_type):
    g, blocks = LIB.grasps[grasp_type], _mid_blocks(grasp_type)
    hand = SteppedHand(block=blocks)
    code, res = skill("grasp", {"right": hand}, "--type", grasp_type)
    r = res["hands"]["right"]
    assert code == 0 and res["ok"] and res["error"] is None and r["verdict"] == "HELD" and r["reason"] is None
    assert (res["format"], res["cmd"], res["grasp_type"]) == ("hand_result/1", "grasp", grasp_type)
    assert r["contact"] == [j for i, j in enumerate(JOINTS) if i in blocks]
    goal = {j: a for st in g.stages for j, a in st.goals.items()}
    for i, name in enumerate(JOINTS):
        j = r["joints"][name]
        if i in blocks:      # frozen where the object is: commanded to the contact angle, not to the goal
            assert (j["stop"], j["contact"], j["contact_angle"], j["angle"], j["command"]) == ("contact", True, blocks[i], blocks[i], blocks[i])
            assert hand.f["angle_set"][i] == blocks[i] and j["goal"] == goal[name]
            assert LIB.defaults.contact_force <= j["peak_force"] < 500
        else:                # free joints rest at their goal (a stage's, else the pre-shape's)
            assert (j["stop"], j["contact"], j["contact_angle"], j["peak_force"]) == ("goal", False, None, 0)
            assert j["angle"] == j["goal"] == goal.get(name, g.preshape[name])
    assert LIB.defaults.contact_force <= r["peak_force"] < 500 < FULL_CLOSE_FORCE
    assert max(hand.f["force_act"]) == r["peak_force"]      # the force stopped rising when the joint was frozen
    assert [s["name"] for s in r["stages"]][-len(g.stages):] == [s.name for s in g.stages]
    assert hand.f["speed_set"] == [LIB.defaults.speed] * 6 and hand.f["force_set"] == [LIB.defaults.force_limit] * 6


@pytest.mark.parametrize("grasp_type", CLOSING)
def test_grasp_on_an_empty_hand_is_not_held(skill, grasp_type):
    g, hand = LIB.grasps[grasp_type], SteppedHand()
    code, res = skill("grasp", {"right": hand}, "--type", grasp_type)
    r = res["hands"]["right"]
    assert code == 1 and res["ok"] is False and res["error"] is None and r["verdict"] == "NOT_HELD"
    assert r["contact"] == [] and r["peak_force"] == 0
    final = dict(g.preshape)
    for st in g.stages:
        final.update(st.goals)
    assert hand.f["angle_act"] == [final[j] for j in JOINTS]          # every joint went to its goal
    assert all(j["stop"] == "goal" for j in r["joints"].values())


def test_power_grasp_as_measured_on_the_handle(skill, capsys):
    # the right-hand T-handle run of docs/inspire_hands.md: ring 119, middle 100, index 36, the pinky closes past the
    # handle, the thumb rotates fully and its bend stops at 770
    hand = SteppedHand(block={1: 119, 2: 100, 3: 36, 4: 770})
    code, res = skill("grasp", {"right": hand}, "--type", "power")
    r = res["hands"]["right"]
    assert code == 0 and r["verdict"] == "HELD" and r["contact"] == ["ring", "middle", "index", "thumb_bend"]
    assert r["joints"]["pinky"]["stop"] == "goal" and r["joints"]["thumb_rot"]["angle"] == 0
    assert hand.f["angle_set"] == [0, 119, 100, 36, 770, 0]
    assert [s["name"] for s in r["stages"]] == ["fingers", "thumb_rotation", "thumb_bend"]   # already open: no open step
    out = capsys.readouterr().out
    assert "GRASP HELD right (power): contact on ['ring', 'middle', 'index', 'thumb_bend']" in out


def test_contact_within_tol_of_the_goal_does_not_count(skill):
    # fingers that stop on something only 20 short of fully closed: frozen there, but not evidence of an object
    hand = SteppedHand(block={0: 20, 1: 20, 2: 20, 3: 20, 4: 770})
    code, res = skill("grasp", {"right": hand}, "--type", "power")
    r = res["hands"]["right"]
    assert code == 1 and r["verdict"] == "NOT_HELD" and r["contact"] == ["thumb_bend"]
    assert all(r["joints"][j]["contact"] is False and r["joints"][j]["stop"] in ("goal", "contact") for j in JOINTS[:4])
    # ... and no longer commanded past it: left commanded to 0, the fake hand's force climbs to FULL_CLOSE_FORCE
    assert hand.f["angle_set"][:4] == [20] * 4 and max(hand.f["force_act"]) < 500


def test_a_joint_that_stops_without_force_is_frozen_and_is_not_a_contact(skill):
    hand = SteppedHand(stuck=["index"], block={4: 700})
    code, res = skill("grasp", {"right": hand}, "--type", "pinch")
    r = res["hands"]["right"]
    assert code == 1 and r["verdict"] == "NOT_HELD" and r["contact"] == ["thumb_bend"]
    j = r["joints"]["index"]
    assert (j["stop"], j["contact"], j["angle"], j["command"], j["goal"]) == ("blocked", False, 1000, 1000, 400)
    assert hand.f["angle_set"][3] == 1000                   # no longer commanded into whatever blocks it


def test_idle_force_refuses_to_close(skill):
    hand = SteppedHand(force=(0, 0, 0, 300, 0, 0))          # an index force sensor that reads 300 with nothing on it
    code, res = skill("grasp", {"right": hand}, "--type", "pinch")
    r = res["hands"]["right"]
    assert code == 1 and r["verdict"] == "NOT_HELD" and "index 300" in r["reason"] and "calibrate" in r["reason"]
    assert hand.f["angle_set"] == [1000, 1000, 1000, 1000, 1000, 0]   # pre-shaped, never closed
    assert r["joints"]["index"]["stage"] == "preshape"


def test_preshape_then_grasp_skips_the_open_step(skill):
    hand = SteppedHand(block={3: 600, 4: 650})
    code, res = skill("preshape", {"right": hand}, "--type", "pinch")
    assert code == 0 and res["hands"]["right"]["verdict"] == "PRESHAPED"
    assert hand.f["angle_act"] == [1000, 1000, 1000, 1000, 1000, 0]
    assert [s["name"] for s in res["hands"]["right"]["stages"]] == ["open", "preshape"]
    code, res = skill("grasp", {"right": hand}, "--type", "pinch")
    assert code == 0 and [s["name"] for s in res["hands"]["right"]["stages"]] == ["pinch"]
    assert hand.f["angle_set"] == [1000, 1000, 1000, 600, 650, 0]


def test_something_in_the_way_of_the_preshape_stops_the_grasp(skill):
    hand = SteppedHand(block={5: 500})                      # the thumb meets something while rotating across the palm
    code, res = skill("grasp", {"right": hand}, "--type", "pinch")
    r = res["hands"]["right"]
    assert code == 1 and r["verdict"] == "NOT_HELD" and r["reason"] == "preshape not reached: thumb_rot contact at 500"
    assert hand.f["angle_set"] == [1000, 1000, 1000, 1000, 1000, 500] and max(hand.f["force_act"]) < 500
    code, res = skill("preshape", {"right": hand}, "--type", "pinch")
    assert code == 1 and res["hands"]["right"]["verdict"] == "NOT_PRESHAPED"


def test_a_failure_mid_close_freezes_the_hand(skill, monkeypatch):
    hand, real = SteppedHand(), hs.drive

    def link_dies(h, target, goals, p, peak, contact_stop):
        if goals == {3: 400, 4: 400}:                       # the pinch stage: command it, then lose the hand
            for _ in range(10):
                h.write("angle_set", [1000, 1000, 1000, 400, 400, 0])
            raise hs.ih.HandError("link lost")
        return real(h, target, goals, p, peak, contact_stop)

    monkeypatch.setattr(hs, "drive", link_dies)
    code, res = skill("grasp", {"right": hand}, "--type", "pinch")
    assert code == 2 and res["ok"] is False and res["error"] == {"code": "HAND_ERROR", "message": "link lost"}
    hand.step(1.0)                                          # a second later it rests where it was caught, part-way
    assert 400 < hand.f["angle_act"][3] < 1000 and hand.f["angle_set"][3] == hand.f["angle_act"][3]


# ---------------------------------------------------------------- two-hand clamp
def test_clamp_holds_paddles_still_and_reports_held_when_both_hands_feel_the_object(skill, capsys):
    press = {0: 300, 1: 300, 2: 300, 3: 300}
    left, right = SteppedHand(squeeze=press), SteppedHand(squeeze={2: 260, 3: 420})
    code, res = skill("grasp", {"left": left, "right": right}, "--type", "clamp")
    paddle = [LIB.grasps["clamp"].preshape[j] for j in JOINTS]
    assert code == 0 and res["ok"] and {h: r["verdict"] for h, r in res["hands"].items()} == {"left": "HELD", "right": "HELD"}
    assert left.f["angle_set"] == right.f["angle_set"] == paddle      # the fingers never close: the arms squeeze
    assert res["hands"]["left"]["contact"] == ["pinky", "ring", "middle", "index"]
    assert res["hands"]["right"]["contact"] == ["middle", "index"] and res["hands"]["right"]["peak_force"] == 420
    assert "waiting up to 10 s for contact on both" in capsys.readouterr().out


def test_clamp_needs_contact_on_both_hands(skill):
    # the squeeze shows after 20 register accesses of a hand at rest and the wait is on the wall clock: 2 s leaves the
    # tool 0.1 s per reading of both hands (0.3 s left it 15 ms, which a loaded machine did not always manage)
    left, right = SteppedHand(squeeze={0: 300, 1: 300, 2: 300, 3: 300}), SteppedHand()
    code, res = skill("grasp", {"left": left, "right": right}, "--type", "clamp", "--wait", "2")
    assert code == 1 and {h: r["verdict"] for h, r in res["hands"].items()} == {"left": "NOT_HELD", "right": "NOT_HELD"}
    assert res["hands"]["right"]["reason"] == "no contact within 2 s" and res["hands"]["right"]["contact"] == []
    assert res["hands"]["left"]["reason"] == "the other hand has no contact" and len(res["hands"]["left"]["contact"]) == 4
    one = SteppedHand(squeeze={3: 300})                     # one finger is not enough of a paddle
    code, res = skill("grasp", {"left": one, "right": SteppedHand(squeeze={2: 300, 3: 300})}, "--type", "clamp", "--wait", "2")
    assert code == 1 and res["hands"]["left"]["contact"] == ["index"] and res["hands"]["left"]["verdict"] == "NOT_HELD"


def test_clamp_refuses_one_hand(skill, loopback_only):
    hand = SteppedHand()
    code, res = skill("grasp", {"right": hand}, "--type", "clamp")
    assert code == 2 and res["error"]["code"] == "BAD_REQUEST" and "two-hand grasp" in res["error"]["message"]
    assert loopback_only == [] and hand.f["angle_set"] == [1000] * 6


# ---------------------------------------------------------------- release
def test_release_opens_a_closed_hand(skill, capsys):
    hand = SteppedHand(block={1: 119, 2: 100, 3: 36, 4: 770})
    assert skill("grasp", {"right": hand}, "--type", "power")[0] == 0 and max(hand.f["force_act"]) >= 150
    code, res = skill("release", {"right": hand})
    r = res["hands"]["right"]
    assert code == 0 and res["ok"] and (res["cmd"], res["grasp_type"]) == ("release", None) and r["verdict"] == "OPEN"
    assert hand.f["angle_act"] == [1000] * 6 and hand.f["force_act"] == [0] * 6
    assert "RELEASE OPEN right: angles [1000, 1000, 1000, 1000, 1000, 1000]" in capsys.readouterr().out
    code, res = skill("release", {"left": SteppedHand(angles=(0, 90, 100, 86, 770, 0)), "right": hand})
    assert code == 0 and {h: r["verdict"] for h, r in res["hands"].items()} == {"left": "OPEN", "right": "OPEN"}


def test_release_reports_a_hand_that_did_not_open(skill):
    hand = SteppedHand(angles=(0, 400, 0, 0, 500, 0), stuck=["ring"])
    code, res = skill("release", {"right": hand})
    r = res["hands"]["right"]
    assert code == 1 and res["ok"] is False and r["verdict"] == "NOT_OPEN" and r["reason"] == "open not reached: ring blocked at 400"
    assert hand.f["angle_act"] == [1000, 400, 1000, 1000, 1000, 1000] and r["joints"]["ring"]["stop"] == "blocked"


# ---------------------------------------------------------------- refusals
def test_unknown_grasp_type_is_refused_before_anything_is_contacted(skill, loopback_only, capsys):
    hand = SteppedHand()
    for cmd in ("grasp", "preshape"):
        code, res = skill(cmd, {"right": hand}, "--type", "suction")
        assert code == 2 and res["ok"] is False and res["hands"] == {}
        assert res["error"]["code"] == "UNKNOWN_GRASP" and res["error"]["known"] == sorted(LIB.grasps)
    code, res = skill("grasp", {"right": hand}, "--type", "open")     # the release pose is not a grasp type
    assert code == 2 and res["error"]["code"] == "UNKNOWN_GRASP"
    assert loopback_only == [] and hand.f["angle_set"] == [1000] * 6 and hand.clears == 0
    assert "ERROR UNKNOWN_GRASP" in capsys.readouterr().err


def test_moving_commands_ask_first(skill, loopback_only, monkeypatch):
    hand = SteppedHand(angles=(500,) * 6)
    monkeypatch.setattr("sys.stdin", open("/dev/null"))     # no terminal to confirm on
    for cmd, args in (("grasp", ["--type", "power"]), ("release", []), ("preshape", ["--type", "pinch"])):
        code, res = skill(cmd, {"right": hand}, *args, yes=False)
        assert code == 2 and res["error"]["code"] == "NOT_CONFIRMED"
    assert loopback_only == [] and hand.f["angle_set"] == [500] * 6


def test_bad_requests_are_structured_errors(skill, grasps, tmp_path, loopback_only):
    code, res = skill("grasp", {}, "--type", "pinch")
    assert code == 2 and res["error"]["code"] == "BAD_REQUEST" and "no hand given" in res["error"]["message"]
    for args, says in ((["--hand", "tcp:127.0.0.1:1"], "name the hand"), (["--hand", "right=usb:1"], "bad hand"),
                       (["--hand", "right=tcp:127.0.0.1:1", "--set", "speed=fast"], "--set speed=fast"),
                       (["--hand", "right=tcp:127.0.0.1:1", "--set", "grip=1"], "--set grip=1"),
                       (["--hand", "right=tcp:127.0.0.1:1", "--set", "contact_force=50"], "idle_force_max")):
        code, res = skill("grasp", {}, "--type", "pinch", *args)
        assert code == 2 and says in res["error"]["message"], res["error"]
    assert loopback_only == []
    code, res = skill("grasp", {}, "--type", "pinch", "--hand", "right=tcp:127.0.0.1:1")   # nothing listens there
    assert code == 2 and res["error"]["code"] == "HAND_ERROR"
    bad = tmp_path / "old.json"
    bad.write_text(json.dumps(dict(json.loads(Path(grasps).read_text()), format="hand_grasps/0")))
    assert hs.main(["release", "--grasps", str(bad), "--hand", "right=tcp:127.0.0.1:1", "--yes", "--result", str(tmp_path / "e.json")]) == 2
    assert json.loads((tmp_path / "e.json").read_text())["error"]["code"] == "LIBRARY_INVALID"


def test_list_names_every_grasp_type_and_moves_nothing(skill, loopback_only, capsys):
    code, res = skill("list", {})
    out = capsys.readouterr().out
    assert code == 0 and res["ok"] and sorted(res["grasps"]) == sorted(LIB.grasps) and loopback_only == []
    for name, g in LIB.grasps.items():
        assert any(line.startswith(name) and g.status in line and g.use_for in line for line in out.splitlines())
    assert "never tried on a real hand" in out


# ---------------------------------------------------------------- hand addresses and the planned command
def test_hands_from_gripper_json(skill, tmp_path, loopback_only):
    hand = SteppedHand(block=_mid_blocks("tripod"))
    port, stop = sim.serve_tcp(hand)
    cfg = tmp_path / "gripper.json"
    cfg.write_text(json.dumps({"hands": {"right": {"ip": "127.0.0.1", "port": port, "unit": 1}}, "open": [1000] * 6}))
    code, res = skill("grasp", {}, "--type", "tripod", "--hand", "right", "--config", str(cfg))
    assert code == 0 and res["hands"]["right"]["verdict"] == "HELD" and res["hands"]["right"]["spec"] == f"tcp:127.0.0.1:{port}"
    code, res = skill("grasp", {}, "--type", "tripod", "--hand", "both", "--config", str(cfg))
    assert code == 2 and res["error"]["code"] == "BAD_REQUEST" and "no address for the left hand" in res["error"]["message"]
    assert loopback_only == [("127.0.0.1", port)]
    stop()


@pytest.mark.parametrize(("class_name", "extents", "grasp_type"), [("cube", [0.025] * 3, "pinch"), ("tray", [0.40, 0.30, 0.03], "clamp")])
def test_the_planned_command_runs_as_written(skill, grasps, tmp_path, class_name, extents, grasp_type):
    step = build_hand_step("close_hand", object_class=class_name, extents_m=extents)     # when = now
    assert step.status == "READY" and step.grasp_type == grasp_type and step.argv[:2] == ["python3", "ah_tools/hand_skill.py"]
    if grasp_type == "clamp":
        hands = {"left": SteppedHand(squeeze={2: 300, 3: 300}), "right": SteppedHand(squeeze={2: 300, 3: 300})}
    else:
        hands = {"right": SteppedHand(block=_mid_blocks(grasp_type))}
    stops, addresses = [], {}
    for name, hand in hands.items():
        port, stop = sim.serve_tcp(hand)
        stops.append(stop)
        addresses[name] = {"ip": "127.0.0.1", "port": port, "unit": 1}
    (tmp_path / "gripper.json").write_text(json.dumps({"hands": addresses}))
    here = {"ah_tools/hand_grasps.json": grasps, "ah_tools/gripper.json": str(tmp_path / "gripper.json"),
            "ah_tools/hand_result.json": str(tmp_path / "planned.json")}
    argv = [here.get(a, a) for a in step.argv[2:]]          # the robot's tool folder -> this test's files; nothing else
    assert hs.main([*argv, "--yes", *FAST]) == 0
    res = json.loads((tmp_path / "planned.json").read_text())
    assert sorted(res["hands"]) == step.hands and all(r["verdict"] == "HELD" for r in res["hands"].values())
    release = build_hand_step("open_hand", hand=step.hand)
    assert hs.main([*[here.get(a, a) for a in release.argv[2:]], "--yes", *FAST]) == 0
    assert all(h.f["angle_act"] == [1000] * 6 for h in hands.values())
    for stop in stops:
        stop()
