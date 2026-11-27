"""Squat (161) and punch (160) hint templates: bit-exact against upstream ``pelvis_squat_real`` and ``wrist_boxing``.

The skills are not in ``configs/skills.yaml`` yet, so a minimal spec object stands in for the registry entry.
The upstream comparison needs the trajgen env (torch); the schedule checks run anywhere.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from agentic_humanoids.motiongen.hints import TEMPLATES, build_hint, spatial_norm

SQUAT_TEXT = "A person squats in place and stands up."
PUNCH_TEXT = "a person performs a single boxing punch with his right hand"


def _spec(tmpl: str, text: str) -> SimpleNamespace:
    return SimpleNamespace(skill_id=tmpl, hint_template=tmpl, text_prompt=text, hint_box_hml=None)


@pytest.fixture(scope="module")
def up():
    pytest.importorskip("torch")
    from agentic_humanoids.motiongen.trajgen_env import ensure_trajgen_on_path

    ensure_trajgen_on_path()
    import utils.text_control_example as tce

    return tce


def test_schedules() -> None:
    ctl, ids, t = TEMPLATES["pelvis_squat"](np.array([0.0, 0.4, -0.1]), 196)
    assert ids.tolist() == [0] and t == 40 and np.flatnonzero(ctl[0, :, 1]).tolist() == list(range(36, 44))
    ctl, _, _ = TEMPLATES["pelvis_squat_short"](np.array([0.0, 0.4, -0.1]), 196)
    assert np.flatnonzero(ctl[0, :, 1]).tolist() == list(range(38, 42))
    ctl, ids, t = TEMPLATES["wrist_punch"](np.array([-0.1, 1.2, 1.3]), 196)
    assert ids.tolist() == [21] and t == 30 and np.flatnonzero(ctl[0, :, 2]).tolist() == list(range(20, 40))


def test_squat_bit_exact_all_10_upstream_indices(up) -> None:
    rm, rs = spatial_norm()
    zs = [-0.2, -0.15, -0.1, -0.05, 0.0] * 2
    for i in range(10):
        text, hint, jid = up.pelvis_squat_real(196, rm, rs, index=i)
        tmpl = "pelvis_squat" if i < 5 else "pelvis_squat_short"
        ours = build_hint(_spec(tmpl, SQUAT_TEXT), [0.0, 0.4, zs[i]])
        assert np.array_equal(ours.hint, hint[0]) and ours.hint.dtype == hint.dtype, i
        assert ours.text == text[0] and ours.meta["joint_ids"] == [int(jid[i])]


def test_punch_bit_exact_vs_upstream(up) -> None:
    rm, rs = spatial_norm()
    n = 0
    for seed in (0, 1, 2, 3):
        np.random.seed(seed)
        draws = [(np.random.uniform(-0.2, 0.0), np.random.uniform(1.2, 1.5), np.random.uniform(1.0, 1.5))
                 for _ in range(100)]
        targets = [(x, y, z) for x, z, y in draws]  # upstream draws x, then z, then y
        for i in (0, 7, 23, 41, 58):
            np.random.seed(seed)
            text, hint, jid = up.wrist_boxing(196, rm, rs, index=i)
            ours = build_hint(_spec("wrist_punch", PUNCH_TEXT), targets[i])
            assert np.array_equal(ours.hint, hint[0]), (seed, i)
            assert ours.text == text[0] and ours.meta["joint_ids"] == [21]
            n += 1
    assert n == 20
