"""Sim tests (Isaac Lab, one GPU): the contact-verified button rule in real PhysX contact.

Marked ``sim`` and ``gpu``. Runs ``scripts/sim/contact_probe_sim.py`` once into ``runs/sim/contact_probe/`` unless its
``results.json`` is newer than the detector / sensor code, then checks (fixed-base SONIC G1 asset, main-tier cap):
  * hand: the plate moves onto the right index finger -> pressed, activating link = the link the offline geometry
    says is deepest (``right_hand_index_1_link``), force from the right hand body, read through the LIVE detector path;
  * forearm: the forearm pushes the cap (travel >= 5 mm) -> NOT pressed (non-hand push recorded);
  * box_near_hand: a kinematic box pushes the cap while the hand's press-tip marker is ~4 cm away -> NOT pressed under
    the contact rule, although the legacy proximity rule says pressed;
  * untouched: nothing touches the cap -> not pressed, no force.
Run: scripts/remote/clifford/run_job.sh <gpu> logs/sim_contact_test.log .envs/sonic/bin/python -m pytest tests/sim/test_button_contact_sim.py -m sim -q
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/sim/contact_probe"
CODE = [ROOT / "src/agentic_humanoids/sim" / f for f in ("detector.py", "cap_contact.py", "scene_builder.py", "dex3_hulls.py")]
CODE.append(ROOT / "scripts/sim/contact_probe_sim.py")


@pytest.fixture(scope="module")
def res():
    f = OUT / "results.json"
    if not f.exists() or f.stat().st_mtime < max(p.stat().st_mtime for p in CODE):
        subprocess.run([sys.executable, str(ROOT / "scripts/sim/contact_probe_sim.py"), "--out", str(OUT)], check=True,
                       cwd=ROOT, timeout=1200)  # fmt: skip
    return json.loads(f.read_text())["results"]


@pytest.mark.sim
@pytest.mark.gpu
def test_hand_link_push_is_pressed_with_the_contacting_link(res):
    r = res["hand"]
    d = r["detector"]
    assert d["success"] and d["rule"] == "contact" and d["contact_data"] == "sensor" and r["live_contact_path"]
    assert d["activating_link"] == r["expected_link_geometric"] == "right_hand_index_1_link"
    assert d["activating_body"] == "right_wrist_yaw_link" and r["peak_cap_hand_force_n"][0] == 0.0
    assert d["peak_hand_force_n"] >= 1.5 and r["max_travel_mm"] >= 8.0 and r["peak_cap_non_hand_push_n"] < 0.1


@pytest.mark.sim
@pytest.mark.gpu
def test_forearm_push_is_not_pressed(res):
    r = res["forearm"]
    assert r["max_travel_mm"] >= 5.0 and not r["detector"]["success"]
    assert r["detector"]["peak_hand_force_n"] < 0.5 and r["peak_cap_non_hand_push_n"] >= 1.5


@pytest.mark.sim
@pytest.mark.gpu
def test_box_push_near_the_hand_is_not_pressed_but_legacy_would_be(res):
    d = res["box_near_hand"]["detector"]
    assert res["box_near_hand"]["max_travel_mm"] >= 5.0 and not d["success"] and d["success_legacy"]
    assert d["peak_hand_force_n"] < 0.5 and d["non_hand_activation_steps"] >= 3


@pytest.mark.sim
@pytest.mark.gpu
def test_untouched_button_is_not_pressed(res):
    r = res["untouched"]
    assert r["max_travel_mm"] < 0.5 and not r["detector"]["success"] and r["peak_cap_total_force_n"] < 0.1
