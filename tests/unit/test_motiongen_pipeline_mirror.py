"""Left/right mirroring (user decision: left hand for y > 0): FK equivalence on random poses, involution, limits."""
import numpy as np

from agentic_humanoids.adapter.fk import effector_pos
from agentic_humanoids.adapter.validate import limits_table
from agentic_humanoids.motiongen.mirror import MIRROR_PERM, MIRROR_SIGN, mirror_motion, mirror_q
from agentic_humanoids.schemas import CanonicalMotion


def _random_motion(seed=0, n=6):
    rng = np.random.default_rng(seed)
    lo, hi = limits_table()
    q = rng.uniform(0.7 * lo, 0.7 * hi, (n, 29)).astype(np.float32)
    quat = rng.normal(size=(n, 4))
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    pos = np.column_stack([rng.uniform(-1, 1, n), rng.uniform(-1, 1, n), rng.uniform(0.6, 0.8, n)])
    return CanonicalMotion(q=q, root_pos=pos.astype(np.float32), root_quat=quat.astype(np.float32), fps=20.0,
                           end_effector="right_rubber_hand", contact_frame=2, target={"world": [0.3, -0.2, 1.0]})


def test_fk_of_mirrored_left_hand_is_reflected_right_hand():
    for seed in range(3):
        m = _random_motion(seed)
        mm = mirror_motion(m)
        r = effector_pos(m.q.astype(float), m.root_pos, m.root_quat, "right_rubber_hand")
        left = effector_pos(mm.q.astype(float), mm.root_pos, mm.root_quat, "left_rubber_hand")
        assert np.abs(left - r * [1, -1, 1]).max() < 1e-4
        for body in ("left_ankle_roll_link", "right_wrist_yaw_link"):
            other = body.replace("left_", "@").replace("right_", "left_").replace("@", "right_")
            a = effector_pos(m.q.astype(float), m.root_pos, m.root_quat, body)
            b = effector_pos(mm.q.astype(float), mm.root_pos, mm.root_quat, other)
            assert np.abs(b - a * [1, -1, 1]).max() < 1e-4


def test_involution_and_metadata():
    m = _random_motion(5)
    mm = mirror_motion(mirror_motion(m))
    assert mm.q.tobytes() == m.q.tobytes() and np.allclose(mm.root_quat, m.root_quat) and mm.end_effector == m.end_effector
    one = mirror_motion(m)
    assert one.target["world"] == [0.3, 0.2, 1.0] and one.provenance["mirrored"] is True


def test_mirror_maps_limits_onto_limits():
    lo, hi = limits_table()
    mlo, mhi = mirror_q(lo[None])[0], mirror_q(hi[None])[0]
    assert np.allclose(np.minimum(mlo, mhi), lo, atol=1e-3) and np.allclose(np.maximum(mlo, mhi), hi, atol=1e-3)
    assert sorted(MIRROR_PERM.tolist()) == list(range(29)) and set(np.unique(MIRROR_SIGN)) == {-1.0, 1.0}
