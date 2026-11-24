"""CPU unit tests for per-reset domain randomization (eval request 1): the reset decision table, the re-draw of every
startup term on nominal properties (same seed -> same draw, different seeds -> different draws, nothing accumulates),
the draw summary, the config switch, and SonicTracker.reset's call sequence (DR off unchanged) with Isaac stubbed out."""
import contextlib
from types import SimpleNamespace as N

import numpy as np
import pytest

from agentic_humanoids.tracking import dr as D
from agentic_humanoids.tracking.config import TrackerConfig
from agentic_humanoids.tracking.launch import hydra_overrides

BODIES = ["pelvis", "torso_link", "right_wrist_yaw_link"]
JOINTS = ["j0", "j1", "j2"]


# ---------------------------------------------------------------- decision table
@pytest.mark.parametrize("dr,phys,per,n,exp", [
    (False, True, True, 0, (False, False)),   # DR off: first reset as before (no PhysX re-creation)
    (False, True, True, 1, (True, False)),    # DR off: 2nd reset on re-creates PhysX (unchanged)
    (False, False, True, 4, (False, False)),  # DR off, reset_physics off
    (False, True, False, 2, (True, False)),   # dr_per_reset is ignored with DR off
    (True, True, True, 0, (True, True)),      # DR on: every reset re-creates PhysX and re-draws (first one too)
    (True, False, True, 3, (True, True)),     # ... independent of reset_physics
    (True, True, False, 0, (False, False)),   # legacy: one draw per process, no PhysX re-creation
    (True, True, False, 5, (False, False)),
])
def test_reset_plan(dr, phys, per, n, exp):
    assert D.reset_plan(dr, phys, per, n) == exp


def test_config_switch_and_launch_overrides_unchanged():
    assert TrackerConfig.load().dr_per_reset is True
    assert TrackerConfig.load(overrides={"dr_per_reset": False}).dr_per_reset is False
    for dr in (False, True):  # the switch never changes how Isaac is launched
        a = hydra_overrides(TrackerConfig(domain_randomization=dr, dr_per_reset=True), "p.pkl", "w")
        b = hydra_overrides(TrackerConfig(domain_randomization=dr, dr_per_reset=False), "p.pkl", "w")
        assert a == b


# ---------------------------------------------------------------- fake Isaac objects
class FakeView:
    """PhysX articulation view: masses (1,B), coms (1,B,7), materials (1,S,3); nominal = 'USD' values."""

    def __init__(self):
        self.reload()

    def reload(self):  # what a PhysX re-creation does
        self.m = np.array([[3.0, 9.0, 0.5]])
        self.c = np.zeros((1, 3, 7))
        self.c[..., 6] = 1.0
        self.mat = np.full((1, 4, 3), [0.8, 0.6, 0.0])

    def get_masses(self):
        return self.m.copy()

    def get_coms(self):
        return self.c.copy()

    def get_material_properties(self):
        return self.mat.copy()


class MaterialTerm:
    """Class-based term (like Isaac Lab's randomize_rigid_body_material): buckets sampled in __init__."""

    def __init__(self, cfg, env):
        self.cfg, self._env = cfg, env
        self.buckets = np.random.uniform(0.3, 1.6, size=(64, 3))

    def __call__(self, env, env_ids, **_):
        ids = np.random.randint(0, 64, size=4)
        env.robot.root_physx_view.mat[0] = self.buckets[ids]


def com_term(env, env_ids, **_):  # cumulative, like SONIC's randomize_rigid_body_com
    env.robot.root_physx_view.c[0, 1, :3] += np.random.uniform(-0.05, 0.05, 3)


def mass_term(env, env_ids, **_):  # on default values, like Isaac Lab's randomize_rigid_body_mass
    v = env.robot.root_physx_view
    v.m[0, 1:] = env.robot.data.default_mass[1:] * np.random.uniform(0.8, 1.5, 2)


def joint_term(env, env_ids, **_):  # cumulative ('add'), like SONIC's randomize_joint_default_pos; updates the offset
    env.robot.data.default_joint_pos[0] += np.random.uniform(-0.01, 0.01, 3)
    env.action.offset[0] = env.robot.data.default_joint_pos[0]


class FakeEventManager:
    def __init__(self, env):
        cfg = N(func=None, params={})
        cfg.func = MaterialTerm(cfg, env)
        self._mode_term_cfgs = {"startup": [cfg, N(func=joint_term, params={}), N(func=com_term, params={}),
                                            N(func=mass_term, params={})]}
        self._mode_term_names = {"startup": list(D.DR_TERMS)}
        self.env = env

    def apply(self, mode):
        for c in self._mode_term_cfgs[mode]:
            c.func(self.env, None, **c.params)


def fake_env():
    view = FakeView()
    robot = N(root_physx_view=view, body_names=BODIES, joint_names=JOINTS,
              data=N(default_joint_pos=np.zeros((1, 3)), default_mass=view.m[0].copy()))
    env = N(robot=robot)
    env.action = N(offset=np.zeros((1, 3)))
    env.action_manager = N(get_term=lambda name: N(_offset=env.action.offset, _joint_names=JOINTS))
    env.event_manager = FakeEventManager(env)
    return env


def hard_reset(env):
    env.robot.root_physx_view.reload()
    env.robot.data.default_joint_pos = np.zeros((1, 3))  # Isaac Lab re-creates the articulation data


def draw(env, seed):
    hard_reset(env)
    np.random.seed(seed)
    return D.redraw_startup_dr(env, env.robot, [0, 1, 2], JOINTS)


# ---------------------------------------------------------------- re-draw
def test_redraw_same_seed_same_draw_different_seed_different_draw_no_accumulation():
    env = fake_env()
    draws = [draw(env, s) for s in (0, 1, 2, 0, 1, 2)]
    hashes = [d["draw_hash"] for d in draws]
    assert hashes[:3] == hashes[3:]                     # same seed -> identical draw (interleaved order)
    assert len(set(hashes[:3])) == 3                    # different seeds -> different draws
    assert len({d["nominal_hash"] for d in draws}) == 1  # the draw always starts from the same nominal values
    for d in draws:
        assert d["terms"] == list(D.DR_TERMS)
        assert set(d["mass_scale"]) == {"torso_link", "right_wrist_yaw_link"}
        assert all(0.8 <= v <= 1.5 for v in d["mass_scale"].values())
        assert list(d["com_offset_m"]) == ["torso_link"]
        assert max(abs(v) for v in d["com_offset_m"]["torso_link"]) <= 0.05
        assert max(abs(v) for v in d["joint_default_offset_rad"].values()) <= 0.01
        assert 0.3 <= d["friction_static_range"][0] <= d["friction_static_range"][1] <= 1.6
        assert d["action_offset_err_rad"] == 0.0


def test_class_terms_are_reinitialised_so_buckets_follow_the_seed():
    env = fake_env()
    term = env.event_manager._mode_term_cfgs["startup"][0].func
    draw(env, 3)
    b3 = term.buckets.copy()
    draw(env, 4)
    assert not np.array_equal(b3, term.buckets)
    draw(env, 3)
    assert np.array_equal(b3, term.buckets)


def test_without_physx_recreation_cumulative_terms_would_accumulate():
    """Why reset() re-creates PhysX before the draw: re-applying SONIC's additive terms on top of the last draw drifts."""
    env = fake_env()
    hard_reset(env)
    np.random.seed(0)
    a = D.redraw_startup_dr(env, env.robot, [0, 1, 2], JOINTS)
    np.random.seed(0)
    b = D.redraw_startup_dr(env, env.robot, [0, 1, 2], JOINTS)  # no hard reset in between
    assert a["nominal_hash"] != b["nominal_hash"] and a["draw_hash"] != b["draw_hash"]


def test_describe_draw_and_read_physics_orders():
    env = fake_env()
    nom = D.read_physics(env.robot, [2, 0, 1])
    env.robot.data.default_joint_pos[0] = [0.1, 0.2, 0.3]
    assert D.read_physics(env.robot, [2, 0, 1])["default_joint_pos"].tolist() == [0.3, 0.1, 0.2]  # MuJoCo order
    d = D.describe_draw(nom, nom, BODIES, JOINTS)
    assert d["mass_scale"] == {} and d["com_offset_m"] == {} and d["nominal_hash"] == d["draw_hash"]
    assert d["friction_static"] == [0.8] * 4 and d["friction_dynamic_range"] == [0.6, 0.6]
    assert D.array_hash(np.zeros(3)) != D.array_hash(np.zeros((1, 3)))  # shape is part of the identity


def test_redraw_without_startup_terms_is_a_noop():
    env = fake_env()
    env.event_manager._mode_term_cfgs = {}
    env.event_manager._mode_term_names = {}
    d = D.redraw_startup_dr(env, env.robot, [0, 1, 2], JOINTS)
    assert d["terms"] == [] and d["nominal_hash"] == d["draw_hash"]


# ---------------------------------------------------------------- SonicTracker.reset call sequence (Isaac stubbed)
def _stub_tracker(tmp_path, monkeypatch, **cfg):
    from agentic_humanoids.tracking import sonic_tracker as ST
    from agentic_humanoids.tracking.guards import GuardSet

    calls = []
    tr = ST.SonicTracker.__new__(ST.SonicTracker)
    tr.cfg = TrackerConfig(**cfg)
    tr._torch = N(manual_seed=lambda s: calls.append(("seed", s)),
                  cuda=N(manual_seed_all=lambda s: None), no_grad=contextlib.nullcontext,
                  zeros=lambda n, **k: np.zeros(n), long=int)
    tr._launch_log = str(tmp_path / "launch.log")
    tr._n_resets, tr._segments, tr._dr_draw = 0, [], None
    tr.body_names, tr.device, tr._il2mj = ["pelvis"], "cpu", np.arange(29)
    tr.guards = GuardSet(tr.cfg.guard_config())
    tr.mc, tr.robot = N(_env="isaac_env"), "robot"
    tr.env = N(reset_all=lambda: "obs", num_envs=1)
    tr.policy = N(init_rollout=lambda: None)
    tr._install = lambda *a, **k: None
    tr._reset_props = lambda: None
    tr._gather = lambda: {}
    tr._state_from_snap = lambda s: {"state": True}
    tr._isaac_scene_sim = lambda: N(reset=lambda soft: calls.append(("hard", soft)))

    def fake_redraw(env, robot, il2mj, names):
        calls.append(("redraw", env))
        assert len(names) == 29
        return {"draw_hash": "h", "terms": list(D.DR_TERMS)}

    monkeypatch.setattr(ST, "redraw_startup_dr", fake_redraw)
    return tr, calls


def test_reset_sequence_dr_off_unchanged(tmp_path, monkeypatch):
    tr, calls = _stub_tracker(tmp_path, monkeypatch)
    assert tr.reset(seed=5) == {"state": True}
    assert calls == [("seed", 5)]                     # first reset: no PhysX re-creation (as before)
    calls.clear()
    tr.reset(seed=6, dr_seed=99)                      # dr_seed ignored with DR off
    assert calls == [("seed", 6), ("hard", False)]    # later resets: seed, then re-create PhysX (as before)
    assert tr.dr_draw() is None and tr._dr_draw is None


def test_reset_sequence_dr_on_per_reset(tmp_path, monkeypatch):
    tr, calls = _stub_tracker(tmp_path, monkeypatch, domain_randomization=True)
    tr.reset(seed=5)
    assert calls == [("seed", 5), ("hard", False), ("seed", 5), ("redraw", "isaac_env"), ("seed", 5)]
    assert tr.dr_draw()["seed"] == 5 and tr.dr_draw()["mode"] == "per_reset"
    calls.clear()
    tr.reset(seed=5, dr_seed=7)                       # draw from 7, episode RNG from 5
    assert calls == [("seed", 5), ("hard", False), ("seed", 7), ("redraw", "isaac_env"), ("seed", 5)]
    assert tr.dr_draw()["seed"] == 7


def test_reset_sequence_dr_on_legacy_per_process(tmp_path, monkeypatch):
    tr, calls = _stub_tracker(tmp_path, monkeypatch, domain_randomization=True, dr_per_reset=False)
    tr.reset(seed=1)
    tr.reset(seed=2)
    assert calls == [("seed", 1), ("seed", 2)]        # never re-creates PhysX, never re-draws
    assert tr.dr_draw() == {"mode": "per_process", "seed": None}


def test_reset_dr_failure_is_structured_sim_error(tmp_path, monkeypatch):
    from agentic_humanoids.common.errors import AHError
    from agentic_humanoids.tracking import sonic_tracker as ST

    tr, _ = _stub_tracker(tmp_path, monkeypatch, domain_randomization=True)

    def boom(*a, **k):
        raise RuntimeError("physx view invalid")

    monkeypatch.setattr(ST, "redraw_startup_dr", boom)
    with pytest.raises(AHError) as e:
        tr.reset(seed=0)
    assert e.value.code.value == "SIM_ERROR" and "re-draw" in e.value.info.message
