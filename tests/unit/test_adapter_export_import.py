import json
from pathlib import Path

import joblib
import numpy as np
import pytest
from _adapter_helpers import dc_file, have_dc_stack

from agentic_humanoids.adapter.export_sonic import (
    DOF_AXIS,
    ExportError,
    export_motionlib,
    motion_to_entry,
)
from agentic_humanoids.frames import quat_from_yaw
from agentic_humanoids.schemas import CanonicalMotion, load_npz

# ------------------------------------------------------------------ 132 (no SONIC import needed)


def test_dof_axis_equals_prototype_constants():
    # the INV prototype's DOF_AXIS (same construction) and the MJCF joint axes (generated constants)
    from agentic_humanoids.adapter import g1_kinematics as K

    assert DOF_AXIS.shape == (29, 3)
    assert np.array_equal(
        DOF_AXIS, np.abs(np.array(K.JOINT_AXIS, dtype=np.float32))
    )  # all MJCF axes are +unit


def test_yaw_90_quaternion_xyzw_and_rotvec():
    m = CanonicalMotion.standing(3)
    m = m.copy(root_quat=np.tile(quat_from_yaw(np.pi / 2), (3, 1)))
    e = motion_to_entry(m)
    s = np.sin(np.pi / 4)
    assert np.allclose(e["root_rot"][0], [0, 0, s, s], atol=1e-6)  # xyzw
    assert np.allclose(e["pose_aa"][0, 0], [0, 0, np.pi / 2], atol=1e-6)


def test_entry_schema_and_no_height_change(tmp_path):
    m = CanonicalMotion.standing(12, pelvis_height_m=0.7919)
    q = m.q.copy()
    q[:, 25] = 0.7
    m = m.copy(q=q)
    p = export_motionlib({"a": m, "b": m}, tmp_path / "o.pkl")
    d = joblib.load(p)
    e = d["a"]
    assert e["pose_aa"].shape == (12, 30, 3) and e["dof"].shape == (12, 29) and e["fps"] == 20
    assert np.allclose(
        e["pose_aa"][:, 1:].sum(-1), e["dof"], atol=1e-7
    )  # loader's dof = pose_aa.sum(-1)
    assert np.array_equal(e["root_trans_offset"], m.root_pos)  # exporter never shifts heights
    meta = json.loads(Path(str(p) + ".meta.json").read_text())
    assert (
        meta["fix_height"] == "no_fix"
        and set(meta["motions"]) == {"a", "b"}
        and "sonic_commit" in meta
    )


def test_bad_names_rejected(tmp_path):
    for bad in ("bad name", "a/b", ""):
        with pytest.raises(ExportError):
            export_motionlib({bad: CanonicalMotion.standing(3)}, tmp_path / "x.pkl")
    with pytest.raises(ExportError):
        export_motionlib({}, tmp_path / "x.pkl")


# ------------------------------------------------------------------ 134
needs_dc = pytest.mark.skipif(not have_dc_stack(), reason="needs jax+torch (trajgen env)")


@needs_dc
@pytest.mark.parametrize("folder,task", [("Button_Press_sim2", "Button_Press"), ("Pick_sim2", "Pick"),
                                         ("Kick_sim2", "Kick"), ("Sit_sim2", "Sit")])  # fmt: skip
def test_shipped_tasks_import_and_satisfy_invariants(folder, task, tmp_path):
    from agentic_humanoids.adapter.import_dc import import_dc_pkl
    from agentic_humanoids.schemas import save_npz

    f = dc_file(folder)
    if f is None:
        pytest.skip("no DC data")
    m = import_dc_pkl(f)
    assert m.num_frames == 215 and m.fps == 20.0 and m.q.shape == (215, 29)
    assert np.isfinite(m.q).all() and np.allclose(
        np.linalg.norm(m.root_quat, axis=1), 1.0, atol=1e-5
    )
    assert (m.q[:, 13:15] == 0).all()
    ph = m.phases
    assert [p.name for p in ph][:2] == ["hold", "blend"] and all(
        a.end <= b.start for a, b in zip(ph, ph[1:], strict=False)
    )
    assert m.provenance["grounded"]["offset_m"] == 0.035 and m.provenance["task"] == task
    assert set(m.target) == {"world", "pelvis", "frame_pose_world"}
    assert m.provenance["target_source"].startswith("FK(")
    out = save_npz(m, tmp_path / "m.npz")
    assert load_npz(out).allclose(m)


@needs_dc
def test_button_target_equals_hit_pos_within_1mm_for_clean_files(tmp_path):
    from agentic_humanoids.adapter.import_dc import import_dc_folder

    d = dc_file("Button_Press_sim2").parent
    rows = import_dc_folder(d, tmp_path / "btn", limit=12)
    assert all(r["status"] == "ok" for r in rows)
    clean = [r for r in rows if r["grab_idx"] != 214]
    assert clean and max(r["tag_error_mm"] for r in clean) <= 1.0


@needs_dc
def test_kick_target_is_right_hand():
    from agentic_humanoids.adapter.import_dc import import_dc_pkl

    f = dc_file("Kick_sim2", "11_n.pkl") or dc_file("Kick_sim2")
    m = import_dc_pkl(f)
    assert m.end_effector == "right_rubber_hand" and "RIGHT HAND" in m.provenance["note"]
    assert m.provenance["target_tag_error_m"] < 1e-3  # kick_pos == right hand FK


@needs_dc
def test_grab_idx_type_variants_and_length_mismatch():
    import torch

    from agentic_humanoids.adapter.import_dc import MotionImportError, import_dc_dict

    t = 60
    base = {"global_pose": np.tile([1.0, 0, 0, 0, 0, 0, 0.757], (t, 1)), "joints": np.zeros((t, 27), np.float32),
            "global_position": np.zeros((t, 3)), "hit_pos": np.zeros(3)}  # fmt: skip
    for v in (45, np.int64(45), torch.tensor(45), np.array(45)):
        assert import_dc_dict({**base, "grab_idx": v}, "Button_Press").contact_frame == 45
    bad = {**base, "grab_idx": 45, "global_position": np.zeros((t - 5, 3))}
    with pytest.raises(MotionImportError) as e:
        import_dc_dict(bad, "Button_Press")
    assert (
        e.value.info.detail["reason"] == "length_mismatch"
        and e.value.code.value == "GENERATION_FAILED"
    )
    with pytest.raises(MotionImportError):
        import_dc_dict(
            {k: v for k, v in base.items() if k != "hit_pos"} | {"grab_idx": 1}, "Button_Press"
        )


@needs_dc
def test_open_drawer_length_mismatch_files_rejected(tmp_path):
    from agentic_humanoids.adapter.import_dc import import_dc_folder

    d = dc_file("Open_Drawer_sim2", "0_280_-100_700.pkl")
    if d is None:
        pytest.skip("no Open_Drawer data")
    rows = import_dc_folder(
        d.parent, tmp_path / "od", task="Open_Drawer", limit=20, pattern="*.pkl"
    )
    mism = [r for r in rows if r["status"] == "length_mismatch"]
    assert len(rows) == 20 and len(mism) == len(
        rows
    )  # 195 vs 215: 100 % rejected with the typed error
