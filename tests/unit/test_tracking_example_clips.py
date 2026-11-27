"""SONIC example clip catalogue and loader (issue 155): every clip loads, joint order matches SONIC's own conversion."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from agentic_humanoids.tracking.example_clips import (
    clip_config,
    clip_info,
    list_example_clips,
    load_example_clip,
)

REPO = Path(__file__).resolve().parents[2]
PKL = REPO / "runs" / "tracking" / "motions" / "deploy_examples.pkl"

pytestmark = pytest.mark.skipif(not clip_config()["clip_dir"].is_dir(), reason="SONIC submodule not cloned")


def test_catalogue_has_13_clips_and_mirror_pairs() -> None:
    names = list_example_clips()
    assert len(names) == 13
    infos = [clip_info(n) for n in names]
    assert sum(i.mirrored for i in infos) == 7
    assert all(i.frames > 0 and i.duration_s == pytest.approx(i.frames / 50.0, abs=1e-3) for i in infos)


def test_every_clip_loads_as_canonical_motion() -> None:
    for n in list_example_clips():
        m = load_example_clip(n)
        assert m.q.shape[1] == 29 and m.root_pos.shape == (len(m.q), 3)
        assert np.allclose(np.linalg.norm(m.root_quat, axis=1), 1.0, atol=1e-3)


def test_unknown_clip_raises_keyerror() -> None:
    with pytest.raises(KeyError):
        load_example_clip("no_such_clip")


@pytest.mark.skipif(not PKL.exists(), reason="host-local SONIC motion-lib conversion absent")
def test_matches_sonic_motion_lib_conversion() -> None:
    from agentic_humanoids.tracking.native import list_motions, load_motion

    assert sorted(list_motions(str(PKL))) == list_example_clips()
    for n in list_example_clips():
        ref, m = load_motion(str(PKL), n), load_example_clip(n)
        assert np.abs(m.q - ref["q"]).max() < 1e-5
        assert np.abs(m.root_pos - ref["root_pos"]).max() < 1e-5
        assert np.abs(m.root_quat - ref["root_quat"]).max() < 1e-5
