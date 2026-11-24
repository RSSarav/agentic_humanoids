"""Motion cache + bank (issue 135): key stability, hit/miss, corruption detection, nearest lookup. CPU only."""
from types import SimpleNamespace

import numpy as np
import pytest

from agentic_humanoids.motiongen.cache import MotionBank, cache_key, cache_put, file_sha256
from agentic_humanoids.motiongen.config import load_config
from agentic_humanoids.schemas import CanonicalMotion
from agentic_humanoids.schemas.api import JobState, MotionResult


def _key(t, **kw):
    a = dict(skill_id="press_button_stand", variant="stand", seed=0, k=8, params={}, ik_on=True)
    a.update(kw)
    return cache_key(a["skill_id"], SimpleNamespace(gen_target_rb=np.asarray(t)), a["variant"], a["seed"], a["k"],
                     a["params"], a["ik_on"], load_config(), registry_version="r", model_sha="m")


def test_key_stable_and_sensitive():
    k = _key([0.3, -0.15, 1.0])
    assert k == _key([0.3004, -0.1501, 1.0]) and len(k) == 64
    for kw in (dict(seed=1), dict(k=4), dict(params={"respacing": "ddim100"}), dict(ik_on=False),
               dict(skill_id="press_button", variant="approach")):
        assert _key([0.3, -0.15, 1.0], **kw) != k
    assert _key([0.302, -0.15, 1.0]) != k


def test_put_then_files_and_hash(tmp_path):
    cfg = {"cache": {"dir": str(tmp_path)}}
    r = MotionResult(request_id="r", state=JobState.SUCCEEDED, motion_path="x.npz")
    d = cache_put("ab" * 32, r, CanonicalMotion.standing(5), cfg)
    import json
    meta = json.loads((d / "meta.json").read_text())
    assert meta["sha256"] == file_sha256(d / "motion_rb.npz")


def test_bank_nearest_per_skill_and_corruption(tmp_path):
    b = MotionBank(tmp_path)
    m = CanonicalMotion.standing(10).copy(contact_frame=5, end_effector="right_rubber_hand")
    for z in (0.9, 1.0, 1.1):
        b.add(m, "press_button_stand", "stand", [0.3, -0.2, z])
    b.add(m, "press_button", "approach", [1.6, -0.2, 1.0])
    b.save()
    b2 = MotionBank(tmp_path)
    e, d = b2.nearest("press_button_stand", [0.31, -0.2, 1.04])
    assert e["target_rb"] == [0.3, -0.2, 1.0] and abs(d - np.hypot(0.01, 0.04)) < 1e-9
    assert b2.nearest("press_button", [0.3, -0.2, 1.0])[0]["skill_id"] == "press_button"
    assert b2.load(e).num_frames == 10
    p = tmp_path / e["path"]
    p.write_bytes(p.read_bytes()[:-4] + b"xxxx")
    with pytest.raises(ValueError):
        b2.load(e)
