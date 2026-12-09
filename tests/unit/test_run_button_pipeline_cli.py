"""scripts/motiongen/run_button_pipeline.py on CPU (no models): ``--profile`` / ``--offset`` replace the hint map of the
variant's skill (``hint_frame.per_skill.<skill>``), and summary.json records the profile the candidates were generated
with, not the flag (fake engine)."""
from __future__ import annotations

import importlib.util
import json

import numpy as np
import pytest

from agentic_humanoids.motiongen.config import load_config, repo_root
from agentic_humanoids.motiongen.hint_frame import ROT_MAT, skill_map_config, to_hint_frame


def _script():
    spec = importlib.util.spec_from_file_location(
        "run_button_pipeline", repo_root() / "scripts" / "motiongen" / "run_button_pipeline.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_profile_flag_reaches_the_walk_up_map():
    mod = _script()
    ov = mod.hint_overrides("approach", profile="shipped_affine_v0")
    assert ov == {"hint_frame": {"per_skill": {"press_button": {"profile": "shipped_affine_v0"}}}}
    assert to_hint_frame([1.6, -0.15, 1.0], skill="press_button", cfg=load_config(ov)).profile == "shipped_affine_v0"
    # a GLOBAL hint_frame.profile (what the script used to pass) loses against per_skill.press_button (the 031.2 map)
    glob = load_config({"hint_frame": {"profile": "shipped_affine_v0"}})
    assert to_hint_frame([1.6, -0.15, 1.0], skill="press_button", cfg=glob).profile == "file"
    # an approach override leaves the stand skill's map alone
    assert skill_map_config(load_config(ov), "press_button_stand") == skill_map_config(load_config(), "press_button_stand")


@pytest.mark.parametrize("variant,skill,target", [("approach", "press_button", [1.6, -0.15, 1.0]),
                                                  ("stand", "press_button_stand", [0.3, -0.15, 1.0])])
def test_offset_flag_is_the_identity_map_of_the_variants_skill(variant, skill, target):
    mod = _script()
    off = [0.02, -0.01, 0.1]
    h = to_hint_frame(target, skill=skill, cfg=load_config(mod.hint_overrides(variant, offset=off)))
    assert h.profile == "identity" and not h.clipped
    assert np.allclose(ROT_MAT @ h.hint, np.asarray(target) + off, atol=1e-12)       # hint = target + offset


def test_no_flags_and_bad_combinations(tmp_path):
    mod = _script()
    assert mod.hint_overrides("approach") is None and mod.hint_overrides("stand") is None
    for kw in ({"profile": "shipped_affine_v0", "offset": [0.0, 0.0, 0.1]}, {"profile": "bogus"}):
        with pytest.raises(ValueError):
            mod.hint_overrides("approach", **kw)
    with pytest.raises(ValueError):
        mod.hint_overrides("fly")
    with pytest.raises(SystemExit):            # refused before any engine is built
        mod.main(["--target", "1.6", "-0.15", "1.0", "--out", str(tmp_path / "x"), "--profile", "shipped_affine_v0",
                  "--offset", "0", "0", "0.1"], engine_factory=lambda cfg: pytest.fail("engine built"))
    assert not (tmp_path / "x").exists()


class _ProfileFake:
    """CPU FakeEngine whose candidates carry, like ButtonEngine's, the profile of the engine's hint map for the
    variant's skill in their provenance."""

    def __init__(self, cfg=None):
        from agentic_humanoids.motiongen.service.fake import FakeEngine

        self.fe = FakeEngine()
        self.cfg = load_config(cfg)

    def run(self, target_xyz, frame="robot_base", variant="approach", seed=0, num_candidates=8, **kw):
        from agentic_humanoids.motiongen.pipelines.button import press_skill_for

        hp = to_hint_frame(target_xyz, frame, skill=press_skill_for(variant), cfg=self.cfg)
        out = self.fe.run(target_xyz, frame, variant, seed, num_candidates, **kw)
        for c in out["candidates"]:
            c["provenance"]["profile"] = hp.profile
        return out


@pytest.mark.parametrize("argv,profile", [([], "file"), (["--profile", "shipped_affine_v0"], "shipped_affine_v0"),
                                          (["--variant", "stand", "--offset", "0", "0", "0.1"], "identity"),
                                          (["--variant", "stand"], "file")])
def test_summary_records_the_effective_profile(tmp_path, argv, profile):
    mod = _script()
    s = mod.main(["--target", "1.6", "-0.15", "1.0", "--k", "2", "--out", str(tmp_path), *argv],
                 engine_factory=_ProfileFake)
    disk = json.loads((tmp_path / "summary.json").read_text())
    assert s["profile"] == disk["profile"] == profile                  # from the candidates' provenance
    assert disk["profile_flag"] == (argv[argv.index("--profile") + 1] if "--profile" in argv else None)
    assert len(disk["candidates"]) == 2 and (tmp_path / "cand_0.npz").exists() and (tmp_path / "cand_1.npz").exists()
    assert mod.effective_profile([{"provenance": {"profile": "file"}}, {"provenance": {"profile": "identity"}}]) is None
