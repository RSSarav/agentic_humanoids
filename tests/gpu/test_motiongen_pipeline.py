"""GPU tests for the button pipeline (032.3): upstream-equivalence regression + warm-cache latency.
Run in .envs/trajgen through scripts/remote/clifford/run_job.sh <idle gpu> (XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONDONTWRITEBYTECODE=1)."""
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytestmark = [pytest.mark.gpu, pytest.mark.slow]

REPO = Path(__file__).resolve().parents[2]
SAMPLE = REPO / "submodules/DreamControl/TrajGen/sample"
OUT = REPO / "runs/motiongen/pipeline_tests"


def _np(x):
    if hasattr(x, "wxyz_xyz"):
        return np.asarray(x.wxyz_xyz)
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


@pytest.fixture(scope="module")
def retargeter():
    from agentic_humanoids.motiongen.upstream_adapted.button_retarget import ButtonRetargeter
    return ButtonRetargeter()


def test_approach_equivalence_with_shipped_sample0(retargeter):
    """Shipped Button_Press_sim results.npy sample 0 -> our retarget+refine == shipped Button_Press_sim2/0_n.pkl."""
    from agentic_humanoids.motiongen.config import load_config
    from agentic_humanoids.motiongen.upstream_adapted.button_refine import refine_approach
    cfg = load_config()
    d = np.load(SAMPLE / "Button_Press_sim/results.npy", allow_pickle=True).item()
    t0 = time.time()
    # upstream retargets all 100 together but each motion is solved independently; sample 0 alone is equivalent
    out = retargeter.retarget(d["motion"][:1], d["hint"][:1], "approach")[0]
    first_s = time.time() - t0
    assert out.reject_reason is None
    r = refine_approach(retargeter.chain, out.global_position, out.global_orientation, out.joints, out.grab_idx, cfg)
    ship = pickle.load(open(SAMPLE / "Button_Press_sim2/0_n.pkl", "rb"))
    sj, sp = _np(ship["joints"]), _np(ship["global_position"])
    dj = float(np.abs(r["joints"] - sj).max())
    dp = float(np.abs(r["root_pos"] - sp).max())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "regression_approach.json").write_text(json.dumps({"max_abs_joint_rad": dj, "max_abs_root_m": dp,
                                                               "first_retarget_s": first_s,
                                                               "grab_idx": [int(r["grab_idx"]), int(_np(ship["grab_idx"]))]}))
    assert r["joints"].shape == sj.shape == (215, 27)
    assert dj <= 0.036 and dp <= 1.1e-3, (dj, dp)


def _stand_inputs():
    from agentic_humanoids.motiongen import refine_equivalence as eq
    from agentic_humanoids.motiongen.config import load_config, resolve_path
    eqc = eq.load_equivalence_config()
    sc = eqc["stand"]
    cfg = load_config({"refine": {"stand": {"max_iters": int(sc["upstream_max_iters"])}}})   # upstream 10000, not our cap
    base = eq.load_dc_pkl(resolve_path(sc["base_pkl"]))
    grab = int(cfg["refine"]["stand"]["grab_idx"]) + int(cfg["refine"]["stand"]["start_from"])   # upstream grab 19
    return eq, eqc, cfg, base, grab


def test_stand_refine_matches_upstream_script(retargeter):
    """Port check: our refine_stand == the shipped upstream refine script run verbatim on the same device and input.

    ``refine_equivalence.run_upstream_stand_refine`` executes ``Button_Press_real1/refine_motions.py`` with only the
    viser GUI, the cwd-relative paths and the 501-shift loop neutralised (first shift = (0, 0, 0), no warm start).
    Measured on the GPU host: 0.0 rad, same iteration count, on CPU and GPU (internal/results/phase1_M2A_refine_equivalence.md).
    """
    import torch

    from agentic_humanoids.motiongen.upstream_adapted.button_refine import refine_stand
    eq, eqc, cfg, base, grab = _stand_inputs()
    ours = refine_stand(retargeter.chain, base["joints"], grab, cfg)          # cuda:0 when visible
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    up = eq.run_upstream_stand_refine(OUT / f"upstream_stand_{dev}", device=dev, eq_cfg=eqc)
    m = eq.stand_metrics(ours["joints"], up["joints"], ours_root=ours["root_pos"], ref_root=up["root_pos"])
    m["n_iters_abs_diff"] = abs(int(ours["n_iters"]) - int(up["n_iters"]))
    bad = eq.check_bounds(m, eqc["stand"]["port_bounds"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "regression_stand_port.json").write_text(json.dumps({
        "max_abs_joint_rad": m["max_abs_joint_rad"], "max_abs_root_m": m["max_abs_root_m"],
        "n_iters": [int(ours["n_iters"]), int(up["n_iters"])], "upstream_info": up["info"], "violations": bad}))
    assert up["info"]["device"] == ("cuda:0" if dev == "cuda" else "cpu"), up["info"]
    assert bad == [], (bad, m["n_iters_abs_diff"])


def test_stand_equivalence_with_shipped_base(retargeter):
    """Our refine_stand on the shipped base.pkl vs the shipped Button_Press_real2/2_0_0_0.pkl (made upstream elsewhere).

    The shipped file is one of many equal-cost stopping points: under float-rounding-sized changes the verbatim
    upstream script lands 0.04-0.10 rad away from it (and up to 0.11 rad from its own reruns), so the joint bound is
    that reproducibility floor rounded up (0.12 rad, replacing
    the spec's proposed 0.036, pending planner review) and the cost-pinned quantities carry the tight bounds: hold
    frames and root exact, upstream cost equal, wrist path in the press window, hand orientation. Measured on the GPU host
    (GPU): see regression_stand.json and internal/results/phase1_M2A_refine_equivalence.md.
    """
    from agentic_humanoids.motiongen.config import resolve_path
    from agentic_humanoids.motiongen.upstream_adapted.button_refine import refine_stand
    eq, eqc, cfg, base, grab = _stand_inputs()
    sc = eqc["stand"]
    ship = eq.load_dc_pkl(resolve_path(sc["shipped_pkl"]))
    r = refine_stand(retargeter.chain, base["joints"], grab, cfg)
    assert r["joints"].shape == ship["joints"].shape == (205, 27)
    m = eq.stand_metrics(r["joints"], ship["joints"], ours_root=r["root_pos"], ref_root=ship["root_pos"])
    m.update(eq.task_space_metrics(r["joints"], ship["joints"], retargeter.chain))
    c_ours = eq.stand_cost_terms(r["joints"], base["joints"], retargeter.chain)
    c_ship = eq.stand_cost_terms(ship["joints"], base["joints"], retargeter.chain)
    m["final_cost_abs_diff"] = abs(c_ours["total"] - c_ship["total"])
    bad = eq.check_bounds(m, sc["shipped_bounds"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "regression_stand.json").write_text(json.dumps({
        **{k: v for k, v in m.items() if k != "per_joint_max_abs_rad"}, "base_grab_idx": grab, "n_iters": r["n_iters"],
        "final_cost": r["final_cost"], "cost_ours": c_ours, "cost_shipped": c_ship, "opt_s": r["opt_s"],
        "spec_max_abs_joint_rad": sc["spec_max_abs_joint_rad"],
        "within_spec_0036": m["max_abs_joint_rad"] <= float(sc["spec_max_abs_joint_rad"]), "violations": bad}))
    assert bad == [], bad


def test_stand_reproduces_shipped_on_upstream_stack():
    """Spec bound (0.036 rad, 1.1 mm) on the library stack the shipped file was made with: our refine_stand, run in a
    subprocess with pytorch_kinematics 0.7.5 (``.tmp/pk_0.7.5``, outside the env) on CUDA, vs Button_Press_real2/2_0_0_0.pkl.

    Measured on the GPU host (RTX 3090): max |dq| 0.0 rad, root 0.0 m, 1460 iterations (the verbatim upstream script on
    the same stack gives the same). Skips when the reference stack is not installed (install command in the config).
    """
    import torch

    from agentic_humanoids.motiongen import refine_equivalence as eq
    from agentic_humanoids.motiongen.config import resolve_path
    eqc = eq.load_equivalence_config()
    sc, st = eqc["stand"], eqc["stand"]["upstream_stack"]
    if not (resolve_path(st["pk_path"]) / "pytorch_kinematics").is_dir():
        pytest.skip(f"reference stack missing; install with: {st['install']}")
    if not torch.cuda.is_available():
        pytest.skip("the shipped file is reproduced on CUDA only (CPU rounding differs)")
    r = eq.run_ours_stand_refine(OUT / "ours_stand_upstream_stack", device="cuda", pk_path=st["pk_path"], eq_cfg=eqc)
    ship = eq.load_dc_pkl(resolve_path(sc["shipped_pkl"]))
    m = eq.stand_metrics(r["joints"], ship["joints"], ours_root=r["root_pos"], ref_root=ship["root_pos"])
    bad = eq.check_bounds(m, sc["upstream_stack_bounds"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "regression_stand_upstream_stack.json").write_text(json.dumps({
        "max_abs_joint_rad": m["max_abs_joint_rad"], "max_abs_root_m": m["max_abs_root_m"],
        "window_max_abs_joint_rad": m["window_max_abs_joint_rad"], "n_iters": r["n_iters"], "info": r["info"],
        "violations": bad}))
    assert r["info"]["pytorch_kinematics"] == str(st["pytorch_kinematics"]), r["info"]
    assert r["info"]["device"] == "cuda:0" and r["info"]["pk_file"].startswith(str(st["pk_path"])), r["info"]
    assert bad == [], bad


def test_second_call_is_warm(retargeter):
    """Same-process later retarget calls are much faster than the first one (JAX jit kept warm).

    The module fixture is shared, so the first (compiling) call happened in the regression test; its time is read
    from ``regression_approach.json`` written there (or measured here when this test runs alone)."""
    d = np.load(SAMPLE / "Button_Press_sim/results.npy", allow_pickle=True).item()
    reg = OUT / "regression_approach.json"
    first = json.loads(reg.read_text())["first_retarget_s"] if reg.exists() else None
    t = time.time(); retargeter.retarget(d["motion"][1:2], d["hint"][1:2], "approach"); a = time.time() - t
    t = time.time(); retargeter.retarget(d["motion"][2:3], d["hint"][2:3], "approach"); b = time.time() - t
    first = a if first is None else first
    (OUT / "warm_retarget.json").write_text(json.dumps({"first_call_s": first, "call_a_s": a, "call_b_s": b}))
    assert b <= 0.5 * first, (first, a, b)


def test_stand_batch_matches_sequential(retargeter):
    """refine_stand_batch (one Adam loop for K candidates) reproduces the per-candidate refine_stand loop."""
    from agentic_humanoids.motiongen.config import load_config
    from agentic_humanoids.motiongen.upstream_adapted.button_refine import refine_stand, refine_stand_batch
    cfg = load_config()
    base = pickle.load(open(SAMPLE / "Button_Press_real1/base.pkl", "rb"))
    bj = _np(base["joints"])
    s0 = int(cfg["refine"]["stand"]["start_from"])
    grabs = [19 + s0, 30 + s0, 45 + s0]
    t = time.time()
    seq = [refine_stand(retargeter.chain, bj, g, cfg) for g in grabs]
    seq_s = time.time() - t
    t = time.time()
    bat = refine_stand_batch(retargeter.chain, [bj] * len(grabs), grabs, cfg)
    bat_s = time.time() - t
    dj = [float(np.abs(a["joints"] - b["joints"]).max()) for a, b in zip(seq, bat)]
    di = [abs(int(a["n_iters"]) - int(b["n_iters"])) for a, b in zip(seq, bat)]
    (OUT / "stand_batch.json").write_text(json.dumps({"max_abs_joint_rad": dj, "n_iters_seq": [a["n_iters"] for a in seq],
                                                       "n_iters_batch": [b["n_iters"] for b in bat], "seq_s": seq_s,
                                                       "batch_s": bat_s}))
    assert max(dj) <= 1e-3 and max(di) <= 2, (dj, di)
