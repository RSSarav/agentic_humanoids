"""M2 parity: the contact rules of ``motiongen/retarget.py`` equal the pre-M2 post-processes BIT FOR BIT (CPU).

Stored solve outputs: the retarget outputs DreamControl ships (``TrajGen/sample/{Button_Press_sim1,Pick_sim1,
Ground_Pick_sim1}/*.pkl``: root SE3 + 27 joint angles, 195 frames) plus perturbed copies that trip every filter
(yawed root -> heading; pelvis jumping forward, also with the arm swung back -> forward margins), and the OmniControl sampler outputs
``Pick_sim/results.npy`` for the constraint rule's SMPL wrist track. Each is post-processed by

* the frozen oracle (``tests/unit/_postprocess_oracle.py``: the old ``ButtonRetargeter._postprocess``,
  ``make_pick_postprocess`` and ``make_free_postprocess``, copied verbatim, with the pre-M2 numbers), and
* the new path (``make_postprocess(<rule>, **profiles.rule_params(bundle))``, the ``ButtonRetargeter`` shim and the
  ``pick.retarget`` wrapper),

and every output array, the contact frame, the reject reason and the meta are compared with ``np.array_equal`` / ``==``.

trajgen env only (torch, pytorch_kinematics, jax to unpickle); skipped elsewhere or without the DreamControl submodule.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pytorch_kinematics")
pytest.importorskip("jaxlie")

REPO = Path(__file__).resolve().parents[2]
SAMPLE = REPO / "submodules" / "DreamControl" / "TrajGen" / "sample"
if not (SAMPLE / "Button_Press_sim1").is_dir():
    pytest.skip("DreamControl submodule (TrajGen/sample) not present", allow_module_level=True)

import _postprocess_oracle as O  # noqa: E402

from agentic_humanoids.motiongen.config import load_config, resolve_path  # noqa: E402
from agentic_humanoids.motiongen.pick.config import load_pick_config  # noqa: E402
from agentic_humanoids.motiongen.profiles import load_profiles, rule_params  # noqa: E402
from agentic_humanoids.motiongen.retarget import make_postprocess  # noqa: E402

#: the pre-M2 motiongen.yaml retarget numbers the oracle ran with (now profiles.yaml press bundles)
OLD_RC = {"freeze_for": {"approach": 10, "stand": 20}, "max_heading_deg_approach": 60.0,
          "forward_margin_m_approach": 0.05, "right_hand_joint_index": 38, "right_hand_index": 21}
N_PRESS, N_PICK, N_GROUND = 6, 6, 3


@pytest.fixture(scope="module")
def chain():
    import pytorch_kinematics as pk2

    return pk2.build_chain_from_urdf(open(resolve_path(load_config()["paths"]["g1_urdf"])).read())


def _load(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with open(path, "rb") as f:
        d = pickle.load(f)
    se3 = d["global_pose"]
    gp = np.asarray(se3.translation(), dtype=np.float32)
    go = np.asarray(se3.rotation().wxyz, dtype=np.float32)
    jt = np.asarray(d["joints"], dtype=np.float32)
    return gp, go, jt


def _yaw(go: np.ndarray, deg: float) -> np.ndarray:
    """Pre-multiply every wxyz quaternion by a yaw of ``deg`` about world z."""
    h = np.deg2rad(deg) / 2.0
    w1, z1 = np.cos(h), np.sin(h)
    w, x, y, z = go.T
    return np.stack([w1 * w - z1 * z, w1 * x - z1 * y, w1 * y + z1 * x, w1 * z + z1 * w], axis=1).astype(np.float32)


def _cases(folder: str, n: int) -> list[tuple[str, tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    files = sorted((SAMPLE / folder).glob("*.pkl"), key=lambda p: (len(p.stem), p.stem))
    files = [p for p in files if p.stem.isdigit()][:n]
    out = []
    for p in files:
        gp, go, jt = _load(p)
        out.append((f"{folder}/{p.name}", (gp, go, jt)))
        out.append((f"{folder}/{p.name}+yaw70", (gp, _yaw(go, 70.0), jt)))           # trips heading filters
        fwd = gp.copy()
        fwd[-10:, 0] += 2.0          # pelvis jumps forward at the end: trips the pick forward-margin filter
        out.append((f"{folder}/{p.name}+fwd", (fwd, go, jt)))
        back, jb = gp.copy(), jt.copy()
        back[100:110, 0] += 1.0      # pelvis forward with the right arm swung back (shoulder pitch +1.2 rad): the
        jb[100:110, 20] = 1.2        # press rule's hand is then behind its pelvis (pelvis_near_or_past_hand)
        out.append((f"{folder}/{p.name}+armback", (back, go, jb)))
    return out


def _t(a: np.ndarray):
    return torch.tensor(a).float().clone()


def _same(a, b, label: str) -> None:
    for k in ("global_position", "global_orientation", "joints", "hit_pos"):
        x, y = getattr(a, k), getattr(b, k)
        assert x.dtype == y.dtype and x.shape == y.shape and np.array_equal(x, y), f"{label}: {k} differs"
    assert a.grab_idx == b.grab_idx and type(a.grab_idx) is type(b.grab_idx), f"{label}: grab_idx {a.grab_idx} != {b.grab_idx}"
    assert a.reject_reason == b.reject_reason, f"{label}: reason {a.reject_reason} != {b.reject_reason}"
    assert a.meta == b.meta, f"{label}: meta differs"


@pytest.fixture(scope="module")
def press_cases():
    return _cases("Button_Press_sim1", N_PRESS) + _cases("Pick_sim1", 2)


def test_max_forward_reach_equals_old_button_postprocess(chain, press_cases):
    prof, cfg = load_profiles(), load_config()
    seen: set = set()
    for bname, variant in (("press_approach", "approach"), ("press_stand", "stand")):
        b = prof.bundles[bname]
        assert b.variant == variant
        for label, (gp, go, jt) in press_cases:
            old = O.oracle_press_postprocess(chain, OLD_RC, _t(gp), _t(go), _t(jt), variant,
                                             OLD_RC["freeze_for"][variant], OLD_RC["right_hand_joint_index"])
            post = make_postprocess(b.contact_rule, chain=chain, effector_joint=38, **rule_params(b, cfg))
            _same(old, post(0, _t(gp), _t(go), _t(jt)), f"{bname} {label}")
            seen.add(old.reject_reason)
    # the perturbed inputs exercise both walk-up filters and the accept path
    assert {None, "heading_too_large", "pelvis_near_or_past_hand"} <= seen, seen


def test_button_retargeter_shim_uses_the_same_rule(chain, press_cases):
    from agentic_humanoids.motiongen.upstream_adapted.button_retarget import ButtonRetargeter

    rt = ButtonRetargeter.__new__(ButtonRetargeter)           # no URDF/JAX load: the post-process needs only these
    rt.chain, rt.cfg = chain, load_config()
    rt.rc = rt.cfg["retarget"]
    for variant in ("approach", "stand"):
        post = rt.press_postprocess(variant)
        for label, (gp, go, jt) in press_cases[:6]:
            old = O.oracle_press_postprocess(chain, OLD_RC, _t(gp), _t(go), _t(jt), variant,
                                             OLD_RC["freeze_for"][variant], 38)
            _same(old, post(0, _t(gp), _t(go), _t(jt)), f"shim {variant} {label}")


@pytest.fixture(scope="module")
def pick_inputs():
    """Solve outputs from Pick_sim1 / Ground_Pick_sim1 + the matching OmniControl samples of Pick_sim/results.npy."""
    res = np.load(SAMPLE / "Pick_sim" / "results.npy", allow_pickle=True).item()
    motion, hint = np.asarray(res["motion"]), np.asarray(res["hint"])
    cases = _cases("Pick_sim1", N_PICK) + _cases("Ground_Pick_sim1", N_GROUND)
    K = len(cases)
    idx = [int(Path(lbl.split("+")[0]).stem) % len(motion) for lbl, _ in cases]
    mot = motion[idx]
    targets = np.zeros((K, 3), dtype=np.float32)
    for k, i in enumerate(idx):                                 # the wrist hint of the sample (first hinted frame)
        w = hint[i, :, 21]
        t = int(np.argmax(np.abs(w).sum(axis=1) > 0))
        targets[k] = w[t]
    return cases, mot, targets


@pytest.mark.parametrize("profile", ["side_stand", "side_approach", "top_stand", "ground"])
def test_nearest_to_constraint_equals_old_pick_postprocess(chain, pick_inputs, profile):
    from agentic_humanoids.motiongen.pick.retarget import make_pick_postprocess

    cases, mot, targets = pick_inputs
    pcfg, cfg, prof = load_pick_config(), load_config(), load_profiles()
    scfg = pcfg["profiles"][profile]
    bname = next(n for n, b in prof.bundles.items() if b.pick_profile == profile)
    b = prof.bundles[bname]
    old_post = O.oracle_make_pick_postprocess(chain, OLD_RC, mot, targets, scfg)
    new_post = make_postprocess(b.contact_rule, chain=chain, effector_joint=38, wrist_index=21, motion_xyz=mot,
                                targets_gen=targets, **rule_params(b, cfg))
    wrap_post = make_pick_postprocess(chain, OLD_RC, mot, targets, scfg)
    reasons: list = []
    for i, (label, (gp, go, jt)) in enumerate(cases):
        old = old_post(i, _t(gp), _t(go), _t(jt))
        _same(old, new_post(i, _t(gp), _t(go), _t(jt)), f"{bname} {label}")
        _same(old, wrap_post(i, _t(gp), _t(go), _t(jt)), f"wrapper {profile} {label}")
        reasons += old.meta["all_reasons"]
    if scfg.get("max_heading_deg") is not None:            # the yawed copies must trip the heading filter
        assert "heading_too_large" in reasons, (profile, sorted(set(reasons)))
    if scfg.get("forward_margin_m") is not None:           # the forward-jump copies the forward-margin filter
        assert "moving_forward_after_grab" in reasons, (profile, sorted(set(reasons)))


@pytest.mark.parametrize("ground", ["per_frame", "clip_min"])
def test_none_rule_equals_old_free_postprocess(chain, press_cases, ground):
    from agentic_humanoids.motiongen.free_probe import make_free_postprocess

    old_post = O.oracle_make_free_postprocess(chain, 38, ground=ground, contact_frame_fraction=0.5)
    new_post = make_free_postprocess(chain, 38, ground=ground)
    for label, (gp, go, jt) in press_cases[:6]:
        _same(old_post(0, _t(gp), _t(go), _t(jt)), new_post(0, _t(gp), _t(go), _t(jt)), f"none/{ground} {label}")


def test_rules_reject_filters_they_do_not_implement(chain):
    with pytest.raises(ValueError, match="does not implement"):
        make_postprocess("max_forward_reach", chain=chain, effector_joint=38, freeze_for=10,
                         filters=[{"max_contact_dist_m": 0.1}])
    with pytest.raises(ValueError, match="needs motion_xyz"):
        make_postprocess("nearest_to_constraint", chain=chain, effector_joint=38, freeze_for=10, search=10)
