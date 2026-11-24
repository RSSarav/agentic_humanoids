"""032.3 stand-refine upstream equivalence helpers (motiongen/refine_equivalence.py).

Pure tests run in every env; the CPU port check (ours == the verbatim upstream script, ~45 s) needs .envs/trajgen.
"""
import difflib

import numpy as np
import pytest

from agentic_humanoids.motiongen import refine_equivalence as eq


def test_config_has_both_bound_sets_and_the_spec_bound():
    sc = eq.load_equivalence_config()["stand"]
    assert set(sc["port_bounds"]) == {"max_abs_joint_rad", "max_abs_root_m", "n_iters_abs_diff"}
    assert {"max_abs_root_m", "hold_max_abs_joint_rad", "final_cost_abs_diff", "window_wrist_max_m",
            "hand_rot_max_deg", "max_abs_joint_rad"} <= set(sc["shipped_bounds"])
    assert sc["shipped_bounds"]["max_abs_root_m"] == pytest.approx(1.1e-3)     # spec root bound kept
    assert sc["spec_max_abs_joint_rad"] == pytest.approx(0.036)
    assert sc["upstream_max_iters"] == 10000
    assert sc["upstream_stack_bounds"] == {"max_abs_joint_rad": 0.036, "max_abs_root_m": 1.1e-3}   # spec, unchanged
    assert str(sc["upstream_stack"]["pytorch_kinematics"]) == "0.7.5" and sc["upstream_stack"]["pk_path"].startswith(".tmp/")


def test_neutralized_script_keeps_every_maths_line():
    """Only the viser imports, VIS, the two cwd-relative paths and the loop header change; the rest is added."""
    src = eq.upstream_stand_source()
    out = eq.neutralize_upstream_script(src, urdf_path="/abs/g1_27dof.urdf", snapshot_iters=(0, 5))
    removed = [ln[2:] for ln in difflib.ndiff(src.splitlines(), out.splitlines()) if ln.startswith("- ")]
    assert sorted(removed) == sorted([
        "import viser", "from viser.extras import ViserUrdf", "VIS = True",
        "urdf_path = '../../../Training/HumanoidVerse/humanoidverse/data/robots/g1/g1_27dof.urdf'",
        'SAVE_DIR = "../Button_Press_real2/"', "for i in tqdm.tqdm(range(len(SHIFT_Xs))):"])
    start = src.index("def compute_cost(")
    body = src[start:src.index("motion_data_base = pkl.load")]
    assert body in out                                    # the cost function is untouched
    loop = src[src.index("    for j in range(10000):"):src.index("    joint_angles_next.append")]
    for line in loop.splitlines():                        # optimiser loop lines all kept (instrumentation is added)
        assert line in out
    assert "torch.randn" not in out and "for i in range(1):" in out


def test_perturbation_is_opt_in_and_changed_upstream_is_refused():
    src = eq.upstream_stand_source()
    assert "torch.randn" in eq.neutralize_upstream_script(src, urdf_path="x", perturb_rad=1e-7, perturb_seed=3)
    with pytest.raises(ValueError, match="upstream script changed"):
        eq.neutralize_upstream_script(src.replace("VIS = True", "VIS = 1"), urdf_path="x")
    with pytest.raises(ValueError, match="n_shifts"):
        eq.neutralize_upstream_script(src, urdf_path="x", n_shifts=502)


def test_metrics_windows_and_bounds():
    a = np.zeros((205, 27), np.float32)
    b = a.copy()
    b[30, 24] = 0.02       # inside the press window [29, 59)
    b[150, 22] = 0.07      # outside
    m = eq.stand_metrics(a, b, ours_root=np.zeros((205, 3)), ref_root=np.full((205, 3), 1e-4))
    assert m["window"] == [29, 59]
    assert m["window_max_abs_joint_rad"] == pytest.approx(0.02)
    assert m["outside_window_max_abs_joint_rad"] == pytest.approx(0.07)
    assert m["max_abs_root_m"] == pytest.approx(1e-4) and m["hold_max_abs_joint_rad"] == 0.0
    assert eq.check_bounds(m, {"max_abs_joint_rad": 0.12, "max_abs_root_m": 1.1e-3}) == []
    assert eq.check_bounds(m, {"max_abs_joint_rad": 0.036}) == ["max_abs_joint_rad=0.07 > 0.036"]
    with pytest.raises(ValueError):
        eq.stand_metrics(a, a[:-1])


def test_spread_and_divergence_curve():
    a = np.zeros((205, 27))
    runs = {"a": a, "b": a + 0.01, "c": a - 0.03}
    s = eq.pairwise_spread(runs)
    assert s["n_pairs"] == 3 and s["max_pair"] == ["b", "c"] and s["max_abs_joint_rad"] == pytest.approx(0.04)
    d = eq.divergence_curve({0: np.zeros(2), 2: np.zeros(2)}, {0: np.full(2, 1e-9), 2: np.full(2, 1e-3)})
    assert d["first_iter_above_tol"] == 2 and d["max_abs_dq"] == [1e-9, 1e-3]


def test_recorded_library_paths_are_repo_relative():
    """Result JSONs record which pytorch_kinematics ran, without host or user names."""
    from agentic_humanoids.motiongen.config import repo_root
    assert eq.repo_relative(repo_root() / ".tmp/pk_0.7.5/pytorch_kinematics/__init__.py") == \
        ".tmp/pk_0.7.5/pytorch_kinematics/__init__.py"
    assert eq.repo_relative("/a/b/c/site-packages/pytorch_kinematics/__init__.py") == \
        "site-packages/pytorch_kinematics/__init__.py"


def test_ours_on_cuda_refuses_silent_cpu_fallback(tmp_path, monkeypatch):
    """device="cuda" with no visible GPU must fail, not quietly run (and pass a CUDA-only check) on CPU."""
    for mod in ("torch", "pytorch_kinematics", "jaxlie"):
        pytest.importorskip(mod)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with pytest.raises(RuntimeError, match="our refine failed"):
        eq.run_ours_stand_refine(tmp_path / "ours_cuda", device="cuda")
    assert "refusing a silent CPU fallback" in (tmp_path / "ours_cuda" / "run.log").read_text()


@pytest.mark.slow
def test_cpu_port_check_ours_equals_verbatim_upstream(tmp_path):
    """refine_stand on CPU == the upstream script on CPU, bit for bit (same iteration count)."""
    for mod in ("torch", "pytorch_kinematics", "jaxlie", "isaac_utils", "pyroki", "yourdfpy", "tqdm", "trimesh"):
        pytest.importorskip(mod)
    import pytorch_kinematics as pk

    from agentic_humanoids.motiongen.config import load_config, resolve_path
    from agentic_humanoids.motiongen.upstream_adapted.button_refine import refine_stand
    sc = eq.load_equivalence_config()["stand"]
    cfg = load_config({"refine": {"stand": {"max_iters": int(sc["upstream_max_iters"])}}})
    chain = pk.build_chain_from_urdf(open(resolve_path(cfg["paths"]["g1_urdf"])).read())
    base = eq.load_dc_pkl(resolve_path(sc["base_pkl"]))
    grab = int(cfg["refine"]["stand"]["grab_idx"]) + int(cfg["refine"]["stand"]["start_from"])
    ours = refine_stand(chain, base["joints"], grab, cfg, device="cpu")
    up = eq.run_upstream_stand_refine(tmp_path / "upstream", device="cpu")
    m = eq.stand_metrics(ours["joints"], up["joints"], ours_root=ours["root_pos"], ref_root=up["root_pos"])
    m["n_iters_abs_diff"] = abs(int(ours["n_iters"]) - int(up["n_iters"]))
    assert up["info"]["device"] == "cpu"
    assert eq.check_bounds(m, sc["port_bounds"]) == [], m
