"""The DreamControl hand interface on our Inspire driver (``scripts/real/robot/dc_hand_adapter.py``) against the fake
hand (``inspire_hand_sim.py``).

Run (CPU, standard library only):
    python -m pytest tests/unit/test_dc_hand_adapter.py -q
"""
from __future__ import annotations

import importlib.util
import inspect
import sys
import time
from pathlib import Path

import pytest

ROBOT = Path(__file__).resolve().parents[2] / "scripts/real/robot"
sys.path.insert(0, str(ROBOT))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROBOT / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ih, sim, dha = _load("inspire_hand"), _load("inspire_hand_sim"), _load("dc_hand_adapter")
FAST = {"speed": 1000, "timeout": 3.0}
OBJECT = {1: 400, 2: 400, 3: 400, 4: 600}      # ring, middle, index and the thumb bend stop on an object


@pytest.fixture
def rig():
    made = []

    def make(block=None, sides=("right",), **kw):
        fake = sim.FakeHand(block=block)
        port, stop = sim.serve_tcp(fake)
        kw.setdefault("settings", FAST)
        hands = dha.InspireHandAdapter({s: ih.Hand(f"{s}=tcp:127.0.0.1:{port}") for s in sides}, **kw)
        made.append((hands, stop))
        return fake, hands

    yield make
    for hands, stop in made:
        hands.close()
        stop()


def _events(hands, side="right"):
    return [(e["action"], e["event"]) for e in hands.events if e["side"] == side]


def test_signatures_match_dreamcontrols_hand_class():
    # deploy_real_base_UB.py UnitreeInspire: grasp(self, hand="", value=0.0), release(self, hand=""), publish_cmd(self)
    a = dha.InspireHandAdapter
    assert [(p.name, p.default) for p in inspect.signature(a.grasp).parameters.values()][1:] == [("hand", ""), ("value", 0.0)]
    assert [(p.name, p.default) for p in inspect.signature(a.release).parameters.values()][1:] == [("hand", "")]
    assert all(p.default is not inspect.Parameter.empty
               for p in list(inspect.signature(a.publish_cmd).parameters.values())[1:])


def test_grasp_returns_at_once_and_stops_at_contact(rig):
    fake, hands = rig(block=OBJECT, debounce_ticks=1)
    t0 = time.perf_counter()
    hands.grasp("right")
    hands.publish_cmd()
    assert time.perf_counter() - t0 < 0.05                      # the close itself takes about a second here
    assert hands.busy("right")
    assert hands.wait_idle(15.0)
    res = hands.result("right")
    assert res["held"] and hands.state("right") == "closed"
    # contact-stop close: the blocked joints were frozen where they touched, not driven on to the closed pose
    assert all(fake.f["angle_set"][i] >= OBJECT[i] - 60 for i in OBJECT)
    assert fake.f["angle_set"][0] == 0                          # the pinky met nothing and closed fully
    assert hands.slowest_call_s < 0.05
    assert _events(hands)[-1] == ("grasp", "done")


def test_empty_hand_reports_not_held(rig):
    _, hands = rig(debounce_ticks=1)
    hands.grasp("right")
    hands.publish_cmd()
    assert hands.wait_idle(20.0)
    assert hands.result("right")["held"] is False


def test_debounce_ignores_a_flickering_request(rig):
    _, hands = rig(debounce_ticks=5)
    for _ in range(5):
        hands.release("right")
        hands.publish_cmd()
    assert ("release", "commit") in _events(hands)
    assert hands.wait_idle(10.0)
    for k in range(12):                                         # the policy output crossing its threshold every tick
        (hands.grasp if k % 2 == 0 else hands.release)("right")
        hands.publish_cmd()
    assert ("grasp", "commit") not in _events(hands)
    for k in range(5):
        hands.grasp("right")
        hands.publish_cmd()
        assert (("grasp", "commit") in _events(hands)) == (k == 4)   # on the fifth consecutive request
    assert hands.wait_idle(20.0)


def test_release_during_a_close_aborts_it_and_opens(rig):
    fake, hands = rig(debounce_ticks=1, settings={"speed": 300, "timeout": 4.0})
    hands.grasp("right")
    hands.publish_cmd()
    time.sleep(0.5)
    assert hands.state("right") == "closing"
    hands.release("right")
    hands.publish_cmd()
    assert hands.wait_idle(15.0)
    assert ("grasp", "aborted") in _events(hands) and _events(hands)[-1] == ("release", "done")
    assert hands.state("right") == "open" and min(fake.f["angle_act"]) >= 970


def test_side_without_a_hand_is_ignored_and_empty_side_means_both(rig):
    _, hands = rig(debounce_ticks=1)
    hands.grasp("left")
    hands.publish_cmd()
    assert hands.ignored == {"left"} and hands.events == [] and hands.state("left") == "absent"
    hands.release("")                                           # DreamControl's default argument: both hands
    hands.publish_cmd()
    assert ("release", "commit") in _events(hands)
    assert hands.wait_idle(10.0)


def test_publish_now_skips_the_debounce(rig):
    _, hands = rig(debounce_ticks=5)
    hands.release("right")
    hands.publish_cmd(now=True)
    assert ("release", "commit") in _events(hands)
    assert hands.wait_idle(10.0)


def test_a_dead_hand_is_an_event_not_an_exception():
    class Dead:
        def read(self, field):
            raise ih.HandError("no reply")

        def write(self, field, values):
            raise ih.HandError("no reply")

        clear_errors = close = lambda self: None

    hands = dha.InspireHandAdapter({"right": Dead()}, debounce_ticks=1)
    for _ in range(3):
        hands.grasp("right")
        hands.publish_cmd()
    assert hands.wait_idle(5.0)
    assert ("grasp", "error") in _events(hands) and hands.state("right") == "error"
    hands.close()


def test_cli_dry_run(capsys):
    port, stop = sim.serve_tcp(sim.FakeHand(block=OBJECT))
    rc = dha.main(["--hand", f"right=tcp:127.0.0.1:{port}", "--at", "0.3:right:grasp", "--seconds", "0.8",
                   "--speed", "1000", "--yes"])
    stop()
    out = capsys.readouterr().out
    assert rc == 0 and "right grasp commit" in out and "right grasp done held=True" in out
    assert dha.main(["--hand", "right=tcp:127.0.0.1:1", "--at", "0.1:left:grasp", "--yes"]) == 2   # no left hand given
