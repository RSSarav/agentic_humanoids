import numpy as np
import pytest

from agentic_humanoids.adapter.joint_map import (
    DC_JOINT_NAMES,
    JointMapError,
    map_27_to_29,
    map_29_to_27,
)
from agentic_humanoids.schemas.g1 import G1_JOINT_NAMES


def test_name_mapping_equals_index_insertion_at_13_14():
    q27 = np.random.default_rng(0).normal(size=(7, 27))
    ref = np.insert(q27, 13, 0.0, axis=1)
    ref = np.insert(ref, 13, 0.0, axis=1)  # two zeros after waist_yaw (index 12)
    out = map_27_to_29(q27)
    assert np.array_equal(out, ref)
    assert (out[:, 13:15] == 0).all() and G1_JOINT_NAMES[13:15] == (
        "waist_roll_joint",
        "waist_pitch_joint",
    )


def test_roundtrip_exact_and_waist_fill():
    q27 = np.random.default_rng(1).normal(size=(5, 27)).astype(np.float32)
    assert np.array_equal(map_29_to_27(map_27_to_29(q27)), q27)
    assert (map_27_to_29(q27, waist_fill=0.1)[:, 13:15] == np.float32(0.1)).all()


def test_reordered_input_maps_by_name():
    q27 = np.arange(27.0)[None]
    perm = np.random.default_rng(2).permutation(27)
    names = [DC_JOINT_NAMES[i] for i in perm]
    assert np.array_equal(map_27_to_29(q27[:, perm], names27=names), map_27_to_29(q27))


@pytest.mark.parametrize(
    "bad",
    [DC_JOINT_NAMES[:-1] + ("bogus_joint",), DC_JOINT_NAMES[:26] + (DC_JOINT_NAMES[0],)],
)
def test_unknown_or_duplicate_names_raise(bad):
    with pytest.raises(JointMapError):
        map_27_to_29(np.zeros((1, 27)), names27=bad)


def test_wrong_width_raises():
    with pytest.raises(JointMapError):
        map_27_to_29(np.zeros((1, 29)))
    with pytest.raises(JointMapError):
        map_29_to_27(np.zeros((1, 27)))
