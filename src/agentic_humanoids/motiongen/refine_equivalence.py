"""Stand-refine upstream equivalence (032.3): run DreamControl's stand refine script verbatim and compare outputs.

Two separate questions, two separate checks:

1. **Port check**: is our ``refine_stand`` the same code as upstream's ``Button_Press_real1/refine_motions.py``?
   :func:`run_upstream_stand_refine` executes the UNMODIFIED upstream script in a subprocess (only the viser GUI, the
   cwd-relative URDF/save paths and the 501-shift loop length are neutralised, plus read-only instrumentation) on the
   same host, device and input as ours, and :func:`stand_metrics` compares the two outputs (measured: 0.0 rad).
2. **Shipped-file check**: how close is either to the shipped ``Button_Press_real2/2_0_0_0.pkl``, which was made on
   another machine and library stack? The stand cost is flat away from the press window and has L1 terms that start
   exactly at their kink, so Adam turns float-rounding differences into different (equally good) stopping points:
   when only rounding changes, the verbatim upstream script itself lands 0.04-0.10 rad from the shipped file and up to
   0.11 rad from its own reruns. :func:`task_space_metrics`
   and :func:`stand_cost_terms` measure what the cost actually pins down (cost value, wrist path in the press window,
   hand orientation); :func:`check_bounds` applies ``configs/motiongen/refine_equivalence.yaml``.

Pure parts (config, script neutralisation, joint metrics, bound checks) import in every env; running a refine,
reading the upstream pickles (jaxlie objects) and the FK metrics need ``.envs/trajgen``.

Example (any env)::

    >>> cfg = load_equivalence_config()
    >>> cfg["stand"]["port_bounds"]["max_abs_joint_rad"], cfg["stand"]["window"]
    (1e-06, [-10, 20])
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .config import load_config, repo_root, resolve_path

__all__ = ["load_equivalence_config", "upstream_stand_source", "neutralize_upstream_script", "run_ours_stand_refine",
           "run_upstream_stand_refine", "stand_metrics", "task_space_metrics", "stand_cost_terms", "check_bounds",
           "pairwise_spread", "divergence_curve", "load_dc_pkl", "repo_relative"]

_TRACE = "_ah_trace.npz"
_INFO = "_ah_info.json"


def load_equivalence_config(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return ``configs/motiongen/refine_equivalence.yaml`` (``overrides`` merged recursively on top).

    Example:
        >>> load_equivalence_config({"stand": {"omp_threads": 2}})["stand"]["omp_threads"]
        2
    """
    with open(repo_root() / "configs" / "motiongen" / "refine_equivalence.yaml") as f:
        cfg = yaml.safe_load(f)

    def merge(a: dict, b: dict | None) -> dict:
        out = copy.deepcopy(a)
        for k, v in (b or {}).items():
            out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
        return out
    return merge(cfg, overrides)


def upstream_stand_source(eq_cfg: dict[str, Any] | None = None) -> str:
    """Text of the shipped upstream stand refine script (read-only submodule file).

    Example:
        >>> "def compute_cost(joint_angles, trans, quats, ref_dists):" in upstream_stand_source()
        True
    """
    eq_cfg = eq_cfg or load_equivalence_config()
    return resolve_path(eq_cfg["stand"]["upstream_script"]).read_text()


def _replace_once(src: str, old: str, new: str) -> str:
    n = src.count(old)
    if n != 1:
        raise ValueError(f"upstream script changed: expected exactly one {old!r}, found {n}")
    return src.replace(old, new)


def neutralize_upstream_script(src: str, *, urdf_path: str, n_shifts: int = 1, snapshot_iters: tuple[int, ...] = (),
                               perturb_rad: float = 0.0, perturb_seed: int = 0) -> str:
    """Make the upstream script runnable headless in a scratch folder WITHOUT touching its maths.

    Edits (each pattern must occur exactly once, else ``ValueError``): drop the two viser imports, ``VIS = False``,
    ``urdf_path`` (absolute, or relative to the folder the script runs in), ``SAVE_DIR = "./out/"``, loop over the
    first ``n_shifts`` shifts (shift 0 is (0, 0, 0)). Added, read-only: per-iteration cost list and joint snapshots of shift 0 (dumped to ``out/_ah_trace.npz``), device and
    library versions (``out/_ah_info.json``). ``perturb_rad > 0`` (probe only) adds ``N(0, perturb_rad)`` noise to the
    base joints right after loading; 0 leaves the input untouched.

    Example:
        >>> s = neutralize_upstream_script(upstream_stand_source(), urdf_path="/x/g1.urdf")
        >>> "import viser" in s, "VIS = False" in s, "for i in range(1):" in s, "torch.randn" in s
        (False, True, True, False)
    """
    s = _replace_once(src, "import viser\n", "")
    s = _replace_once(s, "from viser.extras import ViserUrdf\n", "")
    s = _replace_once(s, "VIS = True", "VIS = False")
    s = _replace_once(s, "urdf_path = '../../../Training/HumanoidVerse/humanoidverse/data/robots/g1/g1_27dof.urdf'",
                      f"urdf_path = {str(urdf_path)!r}")
    s = _replace_once(s, 'SAVE_DIR = "../Button_Press_real2/"', 'SAVE_DIR = "./out/"')
    if not 1 <= int(n_shifts) <= 501:
        raise ValueError("n_shifts must be in [1, 501] (the upstream grid has 1 + 5*10*10 shifts)")
    s = _replace_once(s, "for i in tqdm.tqdm(range(len(SHIFT_Xs))):", f"for i in range({int(n_shifts)}):")
    head = (f"_AH_COSTS = []\n_AH_SNAPS = {{}}\n_AH_SNAP_ITERS = set({sorted(int(j) for j in snapshot_iters)!r})\n")
    load = "motion_data_base = pkl.load(open(pkl_path, 'rb'))\n"
    pert = ""
    if perturb_rad > 0:
        pert = (f"_ah_g = torch.Generator().manual_seed({int(perturb_seed)})\n"
                f"motion_data_base['joints'] = motion_data_base['joints'] + {float(perturb_rad)!r} * "
                "torch.randn(motion_data_base['joints'].shape, generator=_ah_g)\n")
    s = _replace_once(s, load, head + load + pert)
    stop = "        if cost.item() < 0.016 :"
    s = _replace_once(s, stop, "        if i == 0:\n            _AH_COSTS.append(cost.item())\n"
                               "            if j in _AH_SNAP_ITERS:\n"
                               "                _AH_SNAPS['snap_%d' % j] = joint_angles.detach().cpu().numpy().copy()\n" + stop)
    s += ("\nimport json as _ah_json, importlib.metadata as _ah_md\n"
          "np.savez('./out/" + _TRACE + "', costs=np.array(_AH_COSTS), **_AH_SNAPS)\n"
          "_ah_json.dump({'device': str(DEVICE), 'torch': torch.__version__, "
          "'pytorch_kinematics': _ah_md.version('pytorch_kinematics'), 'pk_file': pk.__file__, "
          "'n_costs': len(_AH_COSTS)}, open('./out/" + _INFO + "', 'w'))\n")
    return s


def load_dc_pkl(path: str | os.PathLike) -> dict[str, np.ndarray]:
    """Read an upstream refine pickle (needs jaxlie, i.e. ``.envs/trajgen``) into numpy arrays.

    Example (trajgen)::

        d = load_dc_pkl("submodules/DreamControl/TrajGen/sample/Button_Press_real2/2_0_0_0.pkl")
        d["joints"].shape, d["root_pos"].shape, d["grab_idx"]        # ((205, 27), (205, 3), 56)
    """
    import pickle

    with open(path, "rb") as f:
        d = pickle.load(f)

    def a(x):
        return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)
    return {"joints": a(d["joints"]).astype(np.float32), "root_pos": a(d["global_position"]).astype(np.float32),
            "grab_idx": int(a(d["grab_idx"]))}


def run_upstream_stand_refine(work_dir: str | os.PathLike, *, device: str = "cpu", base_pkl: str | None = None,
                              pk_path: str | None = None, n_shifts: int = 1, perturb_rad: float = 0.0,
                              perturb_seed: int = 0, eq_cfg: dict[str, Any] | None = None,
                              python: str | None = None) -> dict[str, Any]:
    """Run the upstream stand refine script verbatim (see :func:`neutralize_upstream_script`) in ``work_dir``.

    ``device="cpu"`` hides every GPU from the subprocess (``CUDA_VISIBLE_DEVICES=""``); ``"cuda"`` keeps the caller's
    ``CUDA_VISIBLE_DEVICES`` (the script then uses ``cuda:0``; ``RuntimeError`` if it fell back to CPU because no GPU
    was visible). JAX is pinned to CPU (it only wraps the output pose).
    ``pk_path`` prepends a folder holding another ``pytorch_kinematics`` version to ``PYTHONPATH`` (probe only).
    stdout/stderr go to ``work_dir/run.log``.

    Returns:
        dict: ``joints`` (205, 27), ``root_pos`` (205, 3), ``grab_idx``, ``n_iters`` (the iteration index of the stop,
        same meaning as ``refine_stand``'s), ``final_cost``, ``costs`` (per iteration), ``snapshots``
        ({iteration: (195, 24) active joints}), ``info`` (device, torch, pytorch_kinematics), ``wall_s``, ``log``.

    Example (trajgen, ~25 s on 8 CPU threads)::

        r = run_upstream_stand_refine("runs/motiongen/refine_equivalence/demo/cpu_upstream", device="cpu")
        r["n_iters"], r["joints"].shape, r["info"]["device"]          # (1476, (205, 27), 'cpu')
    """
    eq_cfg = eq_cfg or load_equivalence_config()
    sc = eq_cfg["stand"]
    mg = load_config()
    wd = Path(work_dir).resolve()
    (wd / "out").mkdir(parents=True, exist_ok=True)
    base = resolve_path(base_pkl or sc["base_pkl"]).resolve()
    for name in ["base.pkl"] + [f"{i}.pkl" for i in range(int(n_shifts))]:
        link = wd / name
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(base)   # upstream reads base.pkl (joints) and {i}.pkl (hit_pos, grab_idx metadata only)
    urdf = os.path.relpath(resolve_path(mg["paths"]["g1_urdf"]).resolve(), wd)   # the script runs with cwd = wd
    script = neutralize_upstream_script(upstream_stand_source(eq_cfg), urdf_path=urdf, n_shifts=n_shifts,
                                        snapshot_iters=tuple(sc["snapshot_iters"]), perturb_rad=perturb_rad,
                                        perturb_seed=perturb_seed)
    (wd / "refine_upstream_neutralized.py").write_text(script)
    t0 = time.time()
    _run_logged([python or sys.executable, "refine_upstream_neutralized.py"], wd, _sub_env(device, pk_path, sc),
                float(sc["timeout_s"]), "upstream refine")
    wall = time.time() - t0
    out = load_dc_pkl(wd / "out" / "0_0_0_0.pkl")
    tr = np.load(wd / "out" / _TRACE)
    costs = tr["costs"]
    snaps = {int(k.split("_")[1]): tr[k] for k in tr.files if k.startswith("snap_")}
    info = json.loads((wd / "out" / _INFO).read_text())
    info["pk_file"] = repo_relative(info["pk_file"])
    (wd / "out" / _INFO).write_text(json.dumps(info))         # keep host paths out of the saved outputs
    if device == "cuda" and not str(info["device"]).startswith("cuda"):   # upstream silently falls back to CPU
        raise RuntimeError(f"upstream refine ran on {info['device']!r}, not CUDA; see {wd / 'run.log'}")
    return {**out, "n_iters": int(len(costs) - 1), "final_cost": float(costs[-1]), "costs": costs,
            "snapshots": snaps, "info": info, "wall_s": wall, "log": str(wd / "run.log")}


def repo_relative(path: str | os.PathLike) -> str:
    """``path`` relative to the repository root, for logs and result JSONs (no host or user names in outputs).

    A path outside the repository keeps only its last three parts.

    Example:
        >>> repo_relative(repo_root() / ".tmp/pk_0.7.5/pytorch_kinematics/__init__.py")
        '.tmp/pk_0.7.5/pytorch_kinematics/__init__.py'
        >>> repo_relative("/elsewhere/site-packages/pytorch_kinematics/__init__.py")
        'site-packages/pytorch_kinematics/__init__.py'
    """
    p = Path(path)
    try:
        return p.resolve().relative_to(repo_root().resolve()).as_posix()
    except ValueError:
        return Path(*p.parts[-3:]).as_posix()


def _sub_env(device: str, pk_path: str | None, sc: dict[str, Any]) -> dict[str, str]:
    env = dict(os.environ)
    env.update({"JAX_PLATFORMS": "cpu", "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
                "OMP_NUM_THREADS": str(int(sc["omp_threads"])), "PYTHONDONTWRITEBYTECODE": "1"})
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    if pk_path:
        env["PYTHONPATH"] = str(resolve_path(pk_path)) + os.pathsep + env.get("PYTHONPATH", "")
    return env


def _run_logged(cmd: list[str], cwd: Path, env: dict[str, str], timeout_s: float, what: str) -> None:
    with open(cwd / "run.log", "w") as log:
        proc = subprocess.run(cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout_s)
    if proc.returncode != 0:
        raise RuntimeError(f"{what} failed (exit {proc.returncode}); see {cwd / 'run.log'}")


def run_ours_stand_refine(work_dir: str | os.PathLike, *, device: str = "cpu", pk_path: str | None = None,
                          eq_cfg: dict[str, Any] | None = None, python: str | None = None) -> dict[str, Any]:
    """Run OUR ``refine_stand`` on the shipped base in a fresh subprocess (optionally on another pytorch_kinematics).

    Same input, settings (upstream ``max_iters`` 10000, grab 19) and subprocess environment as
    :func:`run_upstream_stand_refine`, so ``pk_path`` lets our code run on the upstream library stack (the shipped file
    is reproduced bit for bit with pytorch_kinematics 0.7.5 on CUDA). Writes ``work_dir/ours.npz`` and ``run.log``.
    ``device="cuda"`` with no visible GPU fails (``RuntimeError``) instead of silently running on CPU.

    Returns:
        dict: ``joints`` (205, 27), ``root_pos`` (205, 3), ``n_iters``, ``final_cost``, ``info`` (device, torch,
        pytorch_kinematics), ``wall_s``.

    Example (trajgen, GPU job)::

        r = run_ours_stand_refine("runs/motiongen/refine_equivalence/demo/ours_pk", device="cuda", pk_path=".tmp/pk_0.7.5")
        r["info"]["pytorch_kinematics"], r["n_iters"]          # ('0.7.5', 1460)
    """
    eq_cfg = eq_cfg or load_equivalence_config()
    sc = eq_cfg["stand"]
    wd = Path(work_dir).resolve()
    wd.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    _run_logged([python or sys.executable, "-m", "agentic_humanoids.motiongen.refine_equivalence", "--ours",
                 "--device", device, "--out", str(wd / "ours.npz")], wd, _sub_env(device, pk_path, sc),
                float(sc["timeout_s"]), "our refine")
    z = np.load(wd / "ours.npz")
    info = json.loads(str(z["info"]))
    return {"joints": z["joints"], "root_pos": z["root_pos"], "n_iters": int(z["n_iters"]),
            "final_cost": float(z["final_cost"]), "info": info, "wall_s": time.time() - t0}


def _ours_main(device: str, out: str) -> None:
    """Subprocess body of :func:`run_ours_stand_refine` (uses whatever pytorch_kinematics is first on sys.path)."""
    import importlib.metadata as md

    import pytorch_kinematics as pk
    import torch

    from .upstream_adapted.button_refine import refine_stand
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but no CUDA device is visible (refusing a silent CPU fallback)")
    dev = "cuda:0" if device == "cuda" else "cpu"
    sc = load_equivalence_config()["stand"]
    cfg = load_config({"refine": {"stand": {"max_iters": int(sc["upstream_max_iters"])}}})
    chain = pk.build_chain_from_urdf(open(resolve_path(cfg["paths"]["g1_urdf"])).read())
    base = load_dc_pkl(resolve_path(sc["base_pkl"]))
    grab = int(cfg["refine"]["stand"]["grab_idx"]) + int(cfg["refine"]["stand"]["start_from"])
    r = refine_stand(chain, base["joints"], grab, cfg, device=dev)
    info = {"device": dev, "torch": torch.__version__, "pytorch_kinematics": md.version("pytorch_kinematics"),
            "pk_file": repo_relative(pk.__file__)}
    np.savez(out, joints=r["joints"], root_pos=r["root_pos"], n_iters=r["n_iters"], final_cost=r["final_cost"],
             info=json.dumps(info))


def _frames(cfg: dict[str, Any] | None, eq_cfg: dict[str, Any] | None) -> tuple[int, int, int, int]:
    cfg = cfg or load_config()
    eq_cfg = eq_cfg or load_equivalence_config()
    rc = cfg["refine"]
    P, I = int(rc["pause_amt"]), int(rc["interp_amt"])
    g = int(rc["stand"]["grab_idx"])
    w0, w1 = (int(v) for v in eq_cfg["stand"]["window"])
    return P, P + I, P + I + g + w0, P + I + g + w1


def stand_metrics(ours: np.ndarray, ref: np.ndarray, *, ours_root: np.ndarray | None = None,
                  ref_root: np.ndarray | None = None, cfg: dict[str, Any] | None = None,
                  eq_cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Joint-space differences of two refined stand motions (output frames: hold, blend, refine).

    The press window is output frames ``[P+I+grab-10, P+I+grab+20)`` (grab = ``refine.stand.grab_idx`` = 19, the
    upstream constant), i.e. ``[29, 59)`` with the defaults.

    Example:
        >>> a = np.zeros((205, 27), np.float32); b = a.copy(); b[100, 22] = 0.05; b[40, 23] = 0.01
        >>> m = stand_metrics(a, b)
        >>> round(m["max_abs_joint_rad"], 3), m["argmax"], round(m["window_max_abs_joint_rad"], 3), m["window"]
        (0.05, [100, 22], 0.01, [29, 59])
        >>> round(m["outside_window_max_abs_joint_rad"], 3), m["hold_max_abs_joint_rad"]
        (0.05, 0.0)
    """
    ours, ref = np.asarray(ours, np.float64), np.asarray(ref, np.float64)
    if ours.shape != ref.shape:
        raise ValueError(f"shape mismatch {ours.shape} vs {ref.shape}")
    P, _, w0, w1 = _frames(cfg, eq_cfg)
    d = np.abs(ours - ref)
    outside = np.delete(d, range(w0, w1), axis=0)
    t, j = np.unravel_index(int(d.argmax()), d.shape)
    m = {"max_abs_joint_rad": float(d.max()), "argmax": [int(t), int(j)], "window": [w0, w1],
         "window_max_abs_joint_rad": float(d[w0:w1].max()), "outside_window_max_abs_joint_rad": float(outside.max()),
         "hold_max_abs_joint_rad": float(d[:P].max()), "per_joint_max_abs_rad": [float(v) for v in d.max(axis=0)]}
    if ours_root is not None and ref_root is not None:
        m["max_abs_root_m"] = float(np.abs(np.asarray(ours_root, np.float64) - np.asarray(ref_root, np.float64)).max())
    return m


def task_space_metrics(ours: np.ndarray, ref: np.ndarray, chain, *, cfg: dict[str, Any] | None = None,
                       eq_cfg: dict[str, Any] | None = None) -> dict[str, float]:
    """Right wrist / hand differences (pelvis frame, FK of the 27-DoF chain) of two refined stand motions.

    ``window_wrist_max_m`` is the cost's own target (``right_wrist_pitch_link`` in the press window);
    ``hand_rot_max_deg`` covers the 0.3 x orientation term on ``right_rubber_hand`` (all frames).

    Example (trajgen)::

        m = task_space_metrics(ours_joints, shipped_joints, retargeter.chain)
        m["window_wrist_max_m"], m["hand_rot_max_deg"]        # (0.0010, 1.0) for ours vs shipped
    """
    import torch

    from .upstream_adapted.button_retarget import JOINT_NAMES_27

    _, _, w0, w1 = _frames(cfg, eq_cfg)

    def fk(q):
        q = torch.tensor(np.asarray(q, np.float32))
        f = chain.forward_kinematics({n: q[:, i] for i, n in enumerate(JOINT_NAMES_27)})
        return (f["right_wrist_pitch_link"].get_matrix().detach().cpu().numpy(),
                f["right_rubber_hand"].get_matrix().detach().cpu().numpy())
    wa, ha = fk(ours)
    wb, hb = fk(ref)
    dw = np.linalg.norm(wa[:, :3, 3] - wb[:, :3, 3], axis=1)
    dh = np.linalg.norm(ha[:, :3, 3] - hb[:, :3, 3], axis=1)
    rel = np.einsum("tji,tjk->tik", ha[:, :3, :3], hb[:, :3, :3])
    ang = np.degrees(np.arccos(np.clip((np.trace(rel, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0)))
    return {"wrist_max_m": float(dw.max()), "window_wrist_max_m": float(dw[w0:w1].max()),
            "hand_pos_max_m": float(dh.max()), "hand_rot_max_deg": float(ang.max()),
            "hand_rot_median_deg": float(np.median(ang))}


def stand_cost_terms(out_joints: np.ndarray, base_joints: np.ndarray, chain, *,
                     cfg: dict[str, Any] | None = None) -> dict[str, float]:
    """Upstream stand cost (refine_motions.py ``compute_cost``, shift 0) of a refined output, split into its terms.

    ``out_joints`` is a (T+20, 27) refine output (hold + blend frames are dropped); ``base_joints`` the (T+10, 27)
    base it was refined from. ``total`` is the value the upstream loop compares with 0.016.

    Example (trajgen)::

        stand_cost_terms(shipped["joints"], base["joints"], chain)["total"]     # 0.0160
    """
    import torch

    from .upstream_adapted.button_refine import _stand_setup
    from .upstream_adapted.button_retarget import JOINT_NAMES_27 as names

    cfg = cfg or load_config()
    rc = cfg["refine"]
    P, I = int(rc["pause_amt"]), int(rc["interp_amt"])
    s0 = int(rc["stand"]["start_from"])
    dev = torch.device("cpu")
    su = _stand_setup(chain, np.asarray(base_joints), int(rc["stand"]["grab_idx"]) + s0, cfg, dev)
    g = su["grab"]
    q = su["tja"].clone()
    q[:, su["active_ids"]] = torch.tensor(np.asarray(out_joints, np.float32)[P + I:])[:, su["active_ids"]]
    with torch.no_grad():
        f = chain.forward_kinematics({n: q[:, i] for i, n in enumerate(names)})
        tk = f[su["wrist_link"]].get_matrix()[:, :3, 3] + su["trans"]
        vals = torch.norm(tk[1:] - tk[:-1], dim=1) - su["ref_dists"]
        T = tk.shape[0]
        z = lambda: torch.zeros(T)  # noqa: E731
        jerk, l1, l2, first, win = z(), z(), z(), z(), z()
        jerk[1:-1] = torch.abs(vals[1:] - vals[:-1])
        l1[1:] = torch.abs(vals)
        l2[1:] = 10 * vals ** 2
        first[0] = torch.norm(tk[0] - su["tk_ref0"])
        win[g - 10:g + 20] = torch.norm(tk[g - 10:g + 20] - su["tk_ref"][g - 10:g + 20], dim=1)
        rm = f[su["hand_link"]].get_matrix()[:, :3, :3]
        ang = torch.acos(torch.clamp((rm[:, 0, 0] + rm[:, 1, 1] + rm[:, 2, 2] - 1) / 2, -0.999, .999))
        terms = {"step_change": jerk.mean(), "step_abs": l1.mean(), "step_sq": l2.mean(), "first_frame": first.mean(),
                 "press_window": win.mean(), "hand_orientation": (0.3 * ang).mean()}
    out = {k: float(v) for k, v in terms.items()}
    out["total"] = float(sum(terms.values()))
    return out


def check_bounds(values: dict[str, Any], bounds: dict[str, float]) -> list[str]:
    """Violations of ``value <= bound`` for every bound key (a missing value is a violation).

    Example:
        >>> check_bounds({"max_abs_joint_rad": 0.06, "max_abs_root_m": 0.0}, {"max_abs_joint_rad": 0.036,
        ...              "max_abs_root_m": 1.1e-3, "hand_rot_max_deg": 3.0})
        ['max_abs_joint_rad=0.06 > 0.036', 'hand_rot_max_deg missing']
    """
    bad = []
    for k, b in bounds.items():
        if k not in values or values[k] is None:
            bad.append(f"{k} missing")
        elif float(values[k]) > float(b):
            bad.append(f"{k}={float(values[k]):.6g} > {float(b):.6g}")
    return bad


def pairwise_spread(runs: dict[str, np.ndarray], **kw: Any) -> dict[str, Any]:
    """Largest pairwise :func:`stand_metrics` differences among runs that should agree (reproducibility floor).

    Example:
        >>> a = np.zeros((205, 27)); b = a.copy(); b[150, 20] = 0.07; c = a.copy(); c[40, 21] = 0.02
        >>> s = pairwise_spread({"a": a, "b": b, "c": c})
        >>> round(s["max_abs_joint_rad"], 3), s["max_pair"], round(s["window_max_abs_joint_rad"], 3), s["n_pairs"]
        (0.07, ['a', 'b'], 0.02, 3)
    """
    names = list(runs)
    best: dict[str, Any] = {"max_abs_joint_rad": 0.0, "window_max_abs_joint_rad": 0.0,
                            "outside_window_max_abs_joint_rad": 0.0, "max_pair": None, "n_pairs": 0}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            m = stand_metrics(runs[a], runs[b], **kw)
            best["n_pairs"] += 1
            for k in ("window_max_abs_joint_rad", "outside_window_max_abs_joint_rad"):
                best[k] = max(best[k], m[k])
            if m["max_abs_joint_rad"] > best["max_abs_joint_rad"]:
                best["max_abs_joint_rad"], best["max_pair"] = m["max_abs_joint_rad"], [a, b]
    return best


def divergence_curve(snaps_a: dict[int, np.ndarray], snaps_b: dict[int, np.ndarray],
                     tol: float = 1e-6) -> dict[str, Any]:
    """Max |dq| per snapshot iteration of two optimisation runs and the first iteration above ``tol``.

    Example:
        >>> a = {0: np.zeros(3), 1: np.zeros(3), 2: np.zeros(3)}; b = {0: np.zeros(3), 1: np.full(3, 1e-8),
        ...      2: np.full(3, 2e-3)}
        >>> divergence_curve(a, b)
        {'iters': [0, 1, 2], 'max_abs_dq': [0.0, 1e-08, 0.002], 'first_iter_above_tol': 2, 'tol': 1e-06}
    """
    its = sorted(set(snaps_a) & set(snaps_b))
    d = [float(np.abs(np.asarray(snaps_a[i], np.float64) - np.asarray(snaps_b[i], np.float64)).max()) for i in its]
    first = next((i for i, v in zip(its, d) if v > tol), None)
    return {"iters": its, "max_abs_dq": [float(f"{v:.3g}") for v in d], "first_iter_above_tol": first, "tol": tol}


if __name__ == "__main__":   # subprocess entry of run_ours_stand_refine
    import argparse

    _ap = argparse.ArgumentParser(description="run our refine_stand on the shipped base (see run_ours_stand_refine)")
    _ap.add_argument("--ours", action="store_true", required=True)
    _ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    _ap.add_argument("--out", required=True)
    _a = _ap.parse_args()
    _ours_main(_a.device, _a.out)
