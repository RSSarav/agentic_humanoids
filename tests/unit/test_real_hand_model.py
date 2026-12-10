"""Inspire hand model (HD-05): the URDF tool on a tiny synthetic hand, the config loader, and the sim's wrist mass.

Run (CPU):
    python -m pytest -q tests/unit/test_real_hand_model.py --doctest-modules src/agentic_humanoids/real/hand_model.py
The last two tests load SONIC's MuJoCo models and need ``mujoco`` and ``AH_GR00T_WBC_DIR`` (skipped otherwise).
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import yaml

from agentic_humanoids.real.config import REPO_ROOT, load_real_config
from agentic_humanoids.real.hand_model import HandModel, load_hand_model, write_sim_payload


def _script(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


tool = _script("inspire_hand_model_tool", "scripts/real/tools/inspire_hand_model.py")
hand_mass = _script("inspire_hand_mass", "scripts/real/sim/inspire_hand_mass.py")

HALF_PI = "1.5707963267948966"


def _side_urdf(s: str) -> str:
    """One synthetic hand. The base is turned so its z is the wrist's x (as on the G1); fingers lie along base z and
    curl towards +y; the thumb points to base -x and its first joint swings it to +y; the ring finger is a massless
    mimic chain (x0.5, x0.5, the last one clipped at 0.3 rad)."""
    def link(name, mass=None, com="0 0 0", inertia=None):
        if mass is None:
            return f'<link name="{s}_{name}"/>'
        i = inertia or (0, 0, 0)
        return (f'<link name="{s}_{name}"><inertial><origin xyz="{com}" rpy="0 0 0"/><mass value="{mass}"/>'
                f'<inertia ixx="{i[0]}" iyy="{i[1]}" izz="{i[2]}" ixy="0" ixz="0" iyz="0"/></inertial></link>')

    def joint(name, parent, child, xyz, kind="fixed", rpy="0 0 0", axis="-1 0 0", upper=HALF_PI, mimic=None):
        body = f'<origin xyz="{xyz}" rpy="{rpy}"/><parent link="{s}_{parent}"/><child link="{s}_{child}"/>'
        if kind != "fixed":
            body += f'<axis xyz="{axis}"/><limit lower="0" upper="{upper}"/>'
        if mimic:
            body += f'<mimic joint="{s}_{mimic[0]}" multiplier="{mimic[1]}" offset="0"/>'
        return f'<joint name="{s}_{name}" type="{kind}">{body}</joint>'

    return "".join([
        link("wrist_yaw_link", 0.1, "0.02 0 0"),
        link("base_link", 0.5, "0 0 0.05", (1e-3, 2e-3, 3e-4)), link("palm_force_sensor"),
        link("index_1", 0.02, "0 0 0.02"), link("index_2", 0.01, "0 0 0.015"), link("index_tip"),
        link("middle_1", 0.02, "0 0 0.03"), link("middle_tip"),
        link("ring_1"), link("ring_2"), link("ring_3"),
        link("thumb_1", 0.01), link("thumb_tip"),
        joint("base_joint", "wrist_yaw_link", "base_link", "0.05 0 0", rpy=f"0 {HALF_PI} 0"),
        joint("palm_force_sensor_joint", "base_link", "palm_force_sensor", "0 0.01 0.06"),
        joint("index_1_joint", "base_link", "index_1", "0 0 0.10", "revolute"),
        joint("index_2_joint", "index_1", "index_2", "0 0 0.04", "revolute", upper="3.14", mimic=("index_1_joint", 1.0)),
        joint("index_tip_joint", "index_2", "index_tip", "0 0 0.03"),
        joint("middle_1_joint", "base_link", "middle_1", "0.02 0 0.10", "revolute"),
        joint("middle_tip_joint", "middle_1", "middle_tip", "0 0 0.07"),
        joint("ring_1_joint", "base_link", "ring_1", "-0.02 0 0.10", "revolute"),
        joint("ring_3_joint", "ring_2", "ring_3", "0 0 0.01", "revolute", upper="0.3", mimic=("ring_2_joint", 0.5)),
        joint("ring_2_joint", "ring_1", "ring_2", "0 0 0.01", "revolute", upper="3.14", mimic=("ring_1_joint", 0.5)),
        joint("thumb_1_joint", "base_link", "thumb_1", "0 0.02 0.05", "revolute", axis="0 0 -1"),
        joint("thumb_tip_joint", "thumb_1", "thumb_tip", "-0.05 0 0"),
    ])


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    """Paths of a synthetic two-hand URDF and of a MuJoCo XML whose wrist bodies lump a 0.2 kg hand at x = 0.08."""
    d = tmp_path_factory.mktemp("hand")
    urdf = d / "tiny_hand.urdf"
    urdf.write_text(f'<robot name="tiny">{_side_urdf("left")}{_side_urdf("right")}</robot>')
    bodies = "".join(f'<body name="{s}_wrist_yaw_link"><inertial pos="0.06 0 0" mass="0.3" quat="1 0 0 0" '
                     f'diaginertia="1e-4 4.4e-4 5.4e-4"/><geom mesh="{s}_rubber_hand" pos="0.04 0 0"/></body>'
                     for s in ("left", "right"))
    mjcf = d / "tiny.xml"
    mjcf.write_text(f"<mujoco><worldbody>{bodies}</worldbody></mujoco>")
    return urdf, mjcf


def test_tool_masses_mimic_joints_and_fk(synthetic):
    u = tool.load_urdf(synthetic[0])
    joints = tool.subtree_joints(u, "right_wrist_yaw_link")
    assert len(joints) == 12 and joints[0].child == "right_base_link"

    q = tool.joint_angles(u, joints, 1.0)
    assert q["right_index_2_joint"] == pytest.approx(np.pi / 2)            # mimic x1.0
    assert q["right_ring_2_joint"] == pytest.approx(np.pi / 4)             # mimic x0.5, declared after its follower
    assert q["right_ring_3_joint"] == pytest.approx(0.3)                   # chain x0.5 = 0.39 rad, clipped to 0.3
    assert tool.joint_angles(u, joints, {"right_index_1_joint": 0.5})["right_index_2_joint"] == pytest.approx(np.pi / 4)

    h = tool.hand_model(u, "right")
    assert h["links"] == 12 and h["mass_kg"] == pytest.approx(0.56)
    assert h["fingertip_links"] == {"index": "right_index_tip", "middle": "right_middle_tip", "ring": "right_ring_3",
                                    "thumb": "right_thumb_tip"}
    assert h["palm_centre_link"] == "right_palm_force_sensor"
    np.testing.assert_allclose(h["palm_centre_m"], [0.11, 0.01, 0.0], atol=1e-12)

    op, cl, opp = (h["poses"][k] for k in ("open", "closed", "open_opposed"))
    np.testing.assert_allclose(op["fingertips_m"]["index"], [0.22, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(op["fingertips_m"]["middle"], [0.22, 0.0, -0.02], atol=1e-12)
    np.testing.assert_allclose(op["fingertips_m"]["thumb"], [0.10, 0.02, 0.05], atol=1e-12)     # out to the side
    np.testing.assert_allclose(opp["fingertips_m"]["thumb"], [0.10, 0.07, 0.0], atol=1e-12)     # across the palm
    np.testing.assert_allclose(cl["fingertips_m"]["index"], [0.12, 0.04, 0.0], atol=1e-12)      # both joints at 90 deg
    np.testing.assert_allclose(cl["fingertips_m"]["middle"], [0.15, 0.07, -0.02], atol=1e-12)
    assert (op["reach_x_m"], op["reach_part"]) == (pytest.approx(0.22), "index")
    assert cl["front_x_m"]["index"] == pytest.approx(0.15) and cl["front_x_m"]["palm"] == pytest.approx(0.11)
    np.testing.assert_allclose(op["box_min_m"], [0.05, 0.0, -0.02], atol=1e-12)
    np.testing.assert_allclose(op["box_max_m"], [0.22, 0.02, 0.05], atol=1e-12)

    np.testing.assert_allclose(op["com_m"], [0.06005 / 0.56, 0.0002 / 0.56, -0.0004 / 0.56], atol=1e-12)
    points = [(0.5, [0.10, 0, 0]), (0.02, [0.17, 0, 0]), (0.01, [0.205, 0, 0]), (0.02, [0.18, 0, -0.02]), (0.01, [0.10, 0.02, 0])]
    expect = np.diag([3e-4, 2e-3, 1e-3])                                   # the base's inertia, turned into the wrist frame
    for m, p in points:
        d = np.array(p) - op["com_m"]
        expect = expect + m * (d @ d * np.eye(3) - np.outer(d, d))
    np.testing.assert_allclose(op["inertia_kgm2"], expect, atol=1e-15)

    g = h["grasp"]
    assert g["max_width_m"] == pytest.approx(np.sqrt(0.0194))              # thumb (0.10, 0.07, 0) to (0.22, 0, -0.01)
    np.testing.assert_allclose(g["centre_open_m"], [0.16, 0.035, -0.005], atol=1e-12)
    assert len(g["table"]) == tool.GRASP_STEPS and g["min_width_m"] < g["max_width_m"]


def test_tool_reads_the_lumped_hand_from_a_mujoco_xml_and_writes_a_loadable_config(synthetic, tmp_path):
    u = tool.load_urdf(synthetic[0])
    body = tool.mjcf_wrist_body(synthetic[1], "right")
    np.testing.assert_allclose(body["rubber_hand_geom_pos_m"], [0.04, 0, 0])
    rubber = tool.subtract_inertial(body, tool.hand_model(u, "right")["wrist_link_inertial"])
    assert rubber["mass_kg"] == pytest.approx(0.2)
    np.testing.assert_allclose(rubber["com_m"], [0.08, 0, 0], atol=1e-12)
    np.testing.assert_allclose(rubber["inertia_kgm2"], np.diag([1e-4, 2e-4, 3e-4]), atol=1e-15)

    d = tool.build(*synthetic)
    assert d["hands"]["right"]["added_mass_vs_mjcf_hand_kg"] == pytest.approx(0.36)
    out = tmp_path / "hand.yaml"
    out.write_text(tool.to_yaml(d))
    hm = load_hand_model(out)
    assert hm.measured is False and hm.source.urdf == "tiny_hand.urdf" and hm.source.mjcf == "tiny.xml"
    assert hm.hands["left"].rubber_hand.mass_kg == pytest.approx(0.2)
    assert hm.hands["right"].poses["closed"].fingertips_m["index"] == pytest.approx([0.12, 0.04, 0.0])
    assert hm.hands["right"].wrist_inertial("open")["mass_kg"] == pytest.approx(0.66)


def test_loader_reads_the_committed_model():
    hm = load_hand_model()
    assert hm.measured is False and hm.source.urdf == "g1_29dof_rev_1_0_with_inspire_hand_FTP.urdf"
    assert set(hm.hands) == {"left", "right"} and hm.sim.pose in hm.hands["right"].poses
    for side, sign in (("left", -1.0), ("right", 1.0)):
        h = hm.hands[side]
        assert h.wrist_link == f"{side}_wrist_yaw_link" and h.mount.xyz_m == [0.0415, 0.0, 0.0]
        assert h.added_mass_vs_rubber_kg == pytest.approx(h.mass_kg - h.rubber_hand.mass_kg, abs=1e-6)
        assert sign * h.palm_centre_m[1] > 0                               # the palm faces +y on the right, -y on the left
        op, cl = h.poses["open"], h.poses["closed"]
        assert op.reach_part == "middle" and op.reach_x_m == pytest.approx(op.fingertips_m["middle"][0])
        assert cl.reach_x_m < op.reach_x_m and set(op.fingertips_m) == {"thumb", "index", "middle", "ring", "little"}
        assert sign * h.poses["open_opposed"].fingertips_m["thumb"][1] > sign * op.fingertips_m["thumb"][1]
        assert h.grasp.table[0][1] == h.grasp.max_width_m and h.grasp.min_width_m < 0.02
    lt, rt = (hm.hands[s].poses["open"].fingertips_m for s in ("left", "right"))
    for f in rt:                                                           # the two hands are mirror images in y
        np.testing.assert_allclose(lt[f], np.array(rt[f]) * [1, -1, 1], atol=2e-6)


def test_loader_grasp_lookup_payload_and_validation(tmp_path):
    hm = load_hand_model()
    r = hm.hands["right"]
    closing, centre = r.grasp_at_width(r.grasp.table[4][1])
    assert closing == pytest.approx(r.grasp.table[4][0]) and centre == pytest.approx(r.grasp.table[4][2:])
    with pytest.raises(ValueError):
        r.grasp_at_width(r.grasp.max_width_m + 0.01)

    p = hm.sim_payload()
    assert p["pose"] == "closed" and set(p["bodies"]) == {"left_wrist_yaw_link", "right_wrist_yaw_link"}
    w = p["bodies"]["right_wrist_yaw_link"]
    assert w["mass_kg"] == pytest.approx(r.wrist_link_inertial.mass_kg + r.mass_kg)
    lo, hi = r.wrist_link_inertial.com_m[0], r.poses["closed"].com_m[0]
    assert lo < w["com_m"][0] < hi and len(w["inertia_kgm2"]) == 6

    out = tmp_path / "hand_mass.json"
    assert write_sim_payload(out, enabled=False) is False and not out.exists()   # hands not mounted: nothing for the sim
    assert write_sim_payload(out, enabled=True) is True and json.loads(out.read_text()) == p

    data = yaml.safe_load((REPO_ROOT / "configs/real/inspire_hand_model.yaml").read_text())
    data["hands"]["right"]["mass_kg"] = -1.0
    with pytest.raises(ValueError):
        HandModel.model_validate(data)
    data["hands"]["right"]["mass_kg"] = 0.9
    data["surprise"] = 1
    with pytest.raises(ValueError):
        HandModel.model_validate(data)


def test_sim_gate_hooks_are_opt_in():
    """The two hooks only act on an explicit payload file; nothing is passed when the file was not written."""
    sh = (REPO_ROOT / "scripts/real/sim_gate.sh").read_text()
    assert '[ -f "$L/hand_mass.json" ] && HAND_FLAG="--hand-mass $L/hand_mass.json"' in sh and 'HAND_FLAG=""' in sh
    py = (REPO_ROOT / "scripts/real/sim/headless_sim.py").read_text()
    assert 'ap.add_argument("--hand-mass", default=None' in py and "if a.hand_mass:" in py


# ---------------------------------------------------------------------------------------------- MuJoCo: the wrist mass

TINY_MJCF = """<mujoco><worldbody><body name="arm" pos="0 0 1"><freejoint/>
  <inertial pos="0 0 0" mass="2" diaginertia="0.01 0.01 0.01"/>
  <body name="right_wrist_yaw_link" pos="0.3 0 0"><joint name="wrist" axis="0 0 1"/>
    <inertial pos="0.05 0 0" mass="0.4" diaginertia="1e-3 1e-3 1e-3"/>
    <body name="finger" pos="0.1 0 0" quat="0.7071068 0 0 0.7071068"><joint name="f" axis="0 1 0"/>
      <inertial pos="0.02 0 0" mass="0.1" diaginertia="1e-5 1e-5 1e-5"/></body></body></body>
</worldbody></mujoco>"""
TARGET = {"mass_kg": 0.9, "com_m": [0.12, 0.004, 0.002], "inertia_kgm2": [5e-4, 2e-3, 2.1e-3, -2e-4, -4e-5, -7e-5]}
DERIVED = {"body_subtreemass", "body_invweight0", "dof_invweight0", "dof_M0", "dof_length", "actuator_acc0",
           "tendon_invweight0", "light_poscom0", "cam_poscom0",  # constants mj_setConst recomputes from the masses
           "body_sameframe"}                                      # "inertial frame = body frame" shortcut flag


def _sym(v):
    xx, yy, zz, xy, xz, yz = v
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])


def _arrays(model) -> dict:
    return {k: np.array(getattr(model, k)) for k in dir(model)
            if not k.startswith("_") and isinstance(getattr(model, k), np.ndarray)}


def _check_only_the_wrists_changed(mujoco, model, payload) -> float:
    """Apply ``payload``; assert only the named bodies' inertials (and constants derived from mass) changed and each
    wrist subtree now has the payload's mass and centre of mass. Returns the rise in total mass."""
    data = mujoco.MjData(model)
    mujoco.mj_setConst(model, data)                    # so the comparison below only sees what the change did
    data.qpos[:] = model.qpos0 + 0.01
    qpos, before, total = data.qpos.copy(), _arrays(model), float(model.body_subtreemass[0])
    ids = [model.body(n).id for n in payload["bodies"]]
    line = hand_mass.apply_hand_mass(model, data, payload)
    assert line.startswith("[sim] hand mass (") and all(n in line for n in payload["bodies"])
    np.testing.assert_array_equal(data.qpos, qpos)     # the simulation state is left alone
    after = _arrays(model)
    changed = {k for k in before if not np.array_equal(before[k], after[k])}
    own = {"body_mass", "body_ipos", "body_inertia", "body_iquat"}
    assert own <= changed and changed <= own | DERIVED, changed
    for k in own:
        rows = np.flatnonzero(np.any(np.atleast_2d(before[k].T != after[k].T), axis=0))
        assert sorted(rows.tolist()) == sorted(ids), k
    for name, tgt in payload["bodies"].items():
        m, com, _ = hand_mass.subtree_inertial(model, model.body(name).id)
        assert m == pytest.approx(tgt["mass_kg"], abs=1e-9)
        np.testing.assert_allclose(com, tgt["com_m"], atol=1e-9)
        b = model.body(name).id
        assert np.all(model.body_inertia[b] > 0)
        seen = data.xmat[b].reshape(3, 3).T @ data.ximat[b].reshape(3, 3)   # the inertial frame as MuJoCo itself places it
        np.testing.assert_allclose(seen, hand_mass._rot(model.body_iquat[b]), atol=1e-9)
        np.testing.assert_allclose(data.xmat[b].reshape(3, 3).T @ (data.xipos[b] - data.xpos[b]), model.body_ipos[b], atol=1e-9)
    return float(model.body_subtreemass[0]) - total


def test_wrist_mass_on_a_tiny_model_with_a_finger_body():
    mujoco = pytest.importorskip("mujoco")
    payload = {"pose": "closed", "bodies": {"right_wrist_yaw_link": TARGET}}
    model = mujoco.MjModel.from_xml_string(TINY_MJCF)
    m0, com0, _ = hand_mass.subtree_inertial(model, model.body("right_wrist_yaw_link").id)
    assert m0 == pytest.approx(0.5)
    np.testing.assert_allclose(com0, [(0.4 * 0.05 + 0.1 * 0.10) / 0.5, 0.1 * 0.02 / 0.5, 0], atol=1e-7)  # finger turned 90 deg
    assert _check_only_the_wrists_changed(mujoco, model, payload) == pytest.approx(0.4)
    b = model.body("right_wrist_yaw_link").id
    assert model.body_mass[b] == pytest.approx(0.8)                        # the finger keeps its 0.1 kg
    r = hand_mass._rot(model.body_iquat[b])                                # body inertia = the target's, by mass share
    np.testing.assert_allclose(r @ np.diag(model.body_inertia[b]) @ r.T, _sym(TARGET["inertia_kgm2"]) * 0.8 / 0.9, atol=1e-12)

    with pytest.raises(ValueError, match="not above"):
        light = {"bodies": {"right_wrist_yaw_link": {**TARGET, "mass_kg": 0.05}}}
        hand_mass.apply_hand_mass(model, mujoco.MjData(model), light)
    with pytest.raises(ValueError, match="no body"):
        hand_mass.apply_hand_mass(model, mujoco.MjData(model), {"bodies": {"left_wrist_yaw_link": TARGET}})


def _load_sonic_model(mujoco, path: Path):
    """Compile a SONIC MuJoCo XML. Without ``git lfs pull`` its STL files are pointer stubs: then the mesh assets and
    mesh geoms are dropped first (every body carries an explicit <inertial>, so masses are the same)."""
    try:
        return mujoco.MjModel.from_xml_path(str(path))
    except ValueError:
        def strip(p: Path) -> ET.Element:
            root = ET.parse(p).getroot()
            for parent in list(root.iter()):
                for el in list(parent):
                    if el.tag == "mesh" or (el.tag == "geom" and el.get("mesh")):
                        parent.remove(el)
            return root

        root = strip(path)
        assets = {i.get("file"): ET.tostring(strip(path.parent / i.get("file"))) for i in root.iter("include")}
        return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), assets)


def _gr00t() -> Path:
    root = os.environ.get("AH_GR00T_WBC_DIR")
    if not root or not Path(root).is_dir():
        pytest.skip("AH_GR00T_WBC_DIR is not set (SONIC's MuJoCo models)")
    return Path(root)


def test_wrist_mass_on_sonics_rubber_hand_g1():
    """The 29-DoF G1 with rubber hands (the model the hand's added mass is stated against)."""
    mujoco = pytest.importorskip("mujoco")
    path = _gr00t() / load_real_config().viewer.mjcf_in_gr00t
    hm = load_hand_model()
    payload = hm.sim_payload()
    model = _load_sonic_model(mujoco, path)
    for h in hm.hands.values():                        # the config's rubber hand is what this model carries
        b = model.body(h.wrist_link).id
        assert model.body_mass[b] == pytest.approx(h.wrist_link_inertial.mass_kg + h.rubber_hand.mass_kg, abs=1e-6)
    rise = _check_only_the_wrists_changed(mujoco, model, payload)
    assert rise == pytest.approx(sum(h.added_mass_vs_rubber_kg for h in hm.hands.values()), abs=1e-5)
    for name, tgt in payload["bodies"].items():        # hand lumped into the wrist body: the inertia is the target's too
        _, _, inertia = hand_mass.subtree_inertial(model, model.body(name).id)
        np.testing.assert_allclose(inertia, _sym(tgt["inertia_kgm2"]), atol=1e-9)
        dof = model.jnt_dofadr[model.joint(name.replace("_link", "_joint")).id]   # and MuJoCo's own wrist-yaw inertia
        about_z = tgt["inertia_kgm2"][2] + tgt["mass_kg"] * (tgt["com_m"][0] ** 2 + tgt["com_m"][1] ** 2)
        assert model.dof_M0[dof] - model.dof_armature[dof] == pytest.approx(about_z, abs=1e-9)

    untouched = _load_sonic_model(mujoco, path)        # no payload = SONIC's model
    assert float(untouched.body_subtreemass[0]) == pytest.approx(float(model.body_subtreemass[0]) - rise)


def test_wrist_mass_on_the_model_the_sim_gate_runs():
    """gear_sonic's sim loop loads ROBOT_SCENE of its WBC config (a G1 with Dex3 hands: finger bodies below the wrist)."""
    mujoco = pytest.importorskip("mujoco")
    root = _gr00t()
    wbc = yaml.safe_load((root / "gear_sonic/utils/mujoco_sim/wbc_configs/g1_29dof_sonic_model12.yaml").read_text())
    model = _load_sonic_model(mujoco, root / wbc["ROBOT_SCENE"])
    payload = load_hand_model().sim_payload()
    before = {n: hand_mass.subtree_inertial(model, model.body(n).id)[0] for n in payload["bodies"]}
    rise = _check_only_the_wrists_changed(mujoco, model, payload)
    assert rise == pytest.approx(sum(t["mass_kg"] - before[n] for n, t in payload["bodies"].items()), abs=1e-9)
    assert rise > 0
