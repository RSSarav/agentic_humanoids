"""Named generation profiles (plan_generalist_mvp M2): registries, profiles.yaml bundles, routing lookups (CPU, any env)."""

from __future__ import annotations

import copy

import pytest
import yaml

from agentic_humanoids.motiongen import profiles as P
from agentic_humanoids.motiongen.pick.config import load_pick_config
from agentic_humanoids.skills import load_catalogue

#: kinds whose implementations import in any env (contact rules / refines need the trajgen stack)
PURE_KINDS = ("ik", "reach", "import_task", "hint_map", "sampling", "extra", "config", "bank")


def _raw() -> dict:
    return yaml.safe_load(P.default_profiles_path().read_text())


def test_profiles_file_validates_and_names_resolve():
    prof = P.load_profiles()
    assert prof.generator_impl == "legacy"     # generic only after the GPU parity test passes
    for kind in PURE_KINDS:
        for name in P.registered(kind):
            assert callable(P.resolve(kind, name)), (kind, name)
    used = {(k, getattr(b, k)) for b in prof.bundles.values() for k in ("ik", "import_task", "hint_map", "sampling",
                                                                          "extra", "config")}
    assert all(name in P.registered(kind) for kind, name in used)


def test_generatable_skills_unchanged_by_the_refactor():
    """The same five skills as before M2 (button + pick routing tables) plus M3's free_motion and the four M14
    data-only skills; reach stays refused, with a reason."""
    assert P.generatable_skills() == {"press_button", "press_button_stand", "pick_side_table", "pick_top_table",
                                      "pick_ground", "free_motion", "squat", "punch", "press_table", "place_generated"}
    ok, why = P.generation_status("reach")
    assert not ok and "refine" in why
    for sid in ("kick_ball", "sit", "play_motion", "walk_to", "rotate_wrist"):
        assert not P.generation_status(sid)[0], sid
    assert set(P.load_profiles().not_generated) <= set(load_catalogue().skills)


@pytest.mark.parametrize("skill,variant,bundle", [
    ("press_button", None, "press_approach"), ("press_button_stand", None, "press_stand"),
    ("pick_side_table", "stand", "pick_side_stand"), ("pick_side_table", "approach", "pick_side_approach"),
    ("pick_side_table", None, "pick_side_approach"),       # catalogue default_variant (API-1 resolves auto first)
    ("pick_top_table", None, "pick_top_stand"), ("pick_ground", None, "pick_ground"),
    ("push button", None, "press_approach"),                # alias
])
def test_bundle_for(skill, variant, bundle):
    assert P.bundle_for(skill, variant)[0] == bundle


def test_bundle_for_unknown_variant_and_no_pipeline():
    with pytest.raises(KeyError, match="no variant"):
        P.bundle_for("press_button", "stand")
    with pytest.raises(KeyError, match="no generation pipeline"):
        P.bundle_for("walk_to")


def test_pick_bundles_agree_with_pick_yaml():
    """profiles.yaml (variant -> bundle) and pick.yaml (variant -> profile) must describe the same pipelines."""
    prof, pcfg = P.load_profiles(), load_pick_config()
    cat = load_catalogue()
    for sid, sk in pcfg["skills"].items():
        pid = cat.get(sid).motion.resolve().pipeline
        entry = prof.pipelines[pid]
        assert entry.reach == "stance_search"
        assert set(entry.variants) == set(sk["variants"]), sid
        for v, pname in sk["variants"].items():
            b = prof.bundles[entry.variants[v]]
            pc = pcfg["profiles"][pname]
            assert (b.pick_profile, b.variant, b.retarget) == (pname, pc["variant"], pc["retarget"]), (sid, v)


def test_press_rule_params_are_the_upstream_numbers():
    """press_* bundles carry the numbers that used to live in motiongen.yaml retarget (freeze_for, approach filters)."""
    from agentic_humanoids.motiongen.config import load_config

    prof, cfg = P.load_profiles(), load_config()
    assert P.rule_params(prof.bundles["press_approach"], cfg) == {
        "freeze_for": 10, "filters": [{"heading_max_deg": 60.0}, {"forward_margin_m": 0.05}]}
    assert P.rule_params(prof.bundles["press_stand"], cfg) == {"freeze_for": 20, "filters": []}
    for k in ("freeze_for", "max_heading_deg_approach", "forward_margin_m_approach"):
        assert k not in cfg["retarget"], k          # one source of truth: profiles.yaml


def test_pick_rule_params_come_from_the_pick_profile():
    from agentic_humanoids.motiongen.config import load_config

    p = P.rule_params(P.load_profiles().bundles["pick_ground"], load_config())
    assert p == {"freeze_for": 10, "search": 196, "filters": [{"max_contact_dist_m": 0.15},
                                                              {"min_wrist_height_m": None},
                                                              {"heading_max_deg": 60.0},
                                                              {"forward_margin_m": None}]}


def test_register_override_and_unknown_kind():
    P.register_ik("test_ik_demo", lambda b, c, o: "x")
    try:
        assert P.resolve("ik", "test_ik_demo")(None, None, None) == "x"
        with pytest.raises(ValueError, match="already registered"):
            P.register_ik("test_ik_demo", print)
        P.register_ik("test_ik_demo", lambda b, c, o: "y", override=True)
        assert P.resolve("ik", "test_ik_demo")(None, None, None) == "y"
    finally:
        P._REGISTRY["ik"].pop("test_ik_demo")
    with pytest.raises(ValueError, match="unknown profile kind"):
        P.register_profile("teleport", "x", print)
    with pytest.raises(KeyError, match="not registered"):
        P.resolve("refine", "nope")


def test_a_new_profile_name_in_yaml_needs_registration(tmp_path):
    raw = _raw()
    bad = copy.deepcopy(raw)
    bad["bundles"]["press_stand"]["refine"] = "press_hold"
    with pytest.raises(ValueError, match="refine profile 'press_hold' is not registered"):
        P.Profiles.model_validate(bad)
    P.register_refine("press_hold", lambda *a: None)
    try:
        P.Profiles.model_validate(bad)        # registered -> the same YAML now loads
    finally:
        P._REGISTRY["refine"].pop("press_hold")


def test_filter_must_be_implemented_by_the_rule():
    bad = copy.deepcopy(_raw())
    bad["bundles"]["press_stand"]["rule_params"]["filters"] = [{"max_contact_dist_m": 0.1}]
    with pytest.raises(ValueError, match="not implemented by contact rule 'max_forward_reach'"):
        P.Profiles.model_validate(bad)
    bad = copy.deepcopy(_raw())
    bad["pipelines"]["pick_top"]["variants"]["stand"] = "pick_top_sideways"
    with pytest.raises(ValueError, match="unknown bundle"):
        P.Profiles.model_validate(bad)
    bad = copy.deepcopy(_raw())
    bad["generator_impl"] = "fast"
    with pytest.raises(ValueError, match="legacy | generic"):
        P.Profiles.model_validate(bad)
    bad = copy.deepcopy(_raw())                 # one pipeline, two configs: the pre-variant config hash would lie
    bad["bundles"]["pick_side_approach"]["config"] = "motiongen"
    with pytest.raises(ValueError, match="different config profiles"):
        P.Profiles.model_validate(bad)


@pytest.mark.parametrize("field, value, msg", [
    ("generator", "dreamcontral", "generator 'dreamcontral' is not registered"),
    ("retarget", "sit", "retarget weight set 'sit' is not in motiongen.yaml"),
    ("variant", "crouch", "variant 'crouch' is not one of generation.ik_postpass"),
])
def test_generator_weight_set_and_variant_are_checked_at_load(field, value, msg):
    """A typo in a bundle's generator / retarget / variant fails load_profiles(), not the first request."""
    bad = copy.deepcopy(_raw())
    bad["bundles"]["press_stand"][field] = value
    with pytest.raises(ValueError, match=msg):
        P.Profiles.model_validate(bad)


def test_bundle_skills_reverse_lookup():
    assert P.bundle_skills("press_approach") == [("press_button", "approach")]
    assert P.bundle_skills("pick_side_stand") == [("pick_side_table", "stand")]
    assert P.bundle_skills("no_such_bundle") == []


def test_load_profiles_reloads_after_edit(tmp_path):
    p = tmp_path / "profiles.yaml"
    raw = _raw()
    p.write_text(yaml.safe_dump(raw))
    assert P.load_profiles(p).generator_impl == "legacy"
    raw["generator_impl"] = "generic"
    import os
    import time

    p.write_text(yaml.safe_dump(raw))
    st = p.stat()
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))   # coarse mtime filesystems
    time.sleep(0)
    assert P.load_profiles(p).generator_impl == "generic"
