"""Locate GPU nondeterminism in live generation (047.1): run each stage twice on identical inputs in ONE process.

Stages: sampler (same seed) -> retarget (same sampler output) -> batched stand refine (same retarget output), and
optionally two full ``generate_motion`` calls (``--full``). Each comparison reports max |diff| and whether the arrays
are byte-identical, plus per-call seconds. Switches (``--torch`` / ``--xla``) are applied before any CUDA/XLA work.

Usage (trajgen env, one GPU; the first retarget call of a process compiles for ~2-3 min)::

    scripts/remote/clifford/run_job.sh 3 logs/motiongen_det_probe_off.log \
        .envs/trajgen/bin/python scripts/motiongen/determinism_probe.py --tag off
    # -> runs/motiongen/determinism/off.json
    #    {"sampler": {"identical": true, ...}, "retarget": {"identical": false, "max_abs": 1e-3, ...}, ...}
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def _cmp(a: np.ndarray, b: np.ndarray) -> dict:
    a, b = np.asarray(a), np.asarray(b)
    d = float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max()) if a.size else 0.0
    return {"identical": bool(a.shape == b.shape and a.tobytes() == b.tobytes()), "max_abs": d}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--torch", action="store_true", help="torch deterministic algorithms + cuBLAS workspace")
    ap.add_argument("--xla", action="store_true", help="XLA_FLAGS --xla_gpu_deterministic_ops=true")
    ap.add_argument("--target", type=float, nargs=3, default=[0.30, -0.15, 1.0])
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--full", action="store_true", help="also two full generate_motion calls")
    a = ap.parse_args()

    from agentic_humanoids.motiongen.determinism import determinism_state, enable_determinism

    out: dict = {"tag": a.tag, "switches": enable_determinism(torch=a.torch, xla=a.xla), "k": a.k,
                 "target_rb": a.target, "seed": a.seed}
    from agentic_humanoids.motiongen.api import _sampling_params
    from agentic_humanoids.motiongen.hint_frame import to_hint_frame
    from agentic_humanoids.motiongen.hints import build_hint, denormalize_hint
    from agentic_humanoids.motiongen.pipelines.button import ButtonEngine
    from agentic_humanoids.motiongen.sampling import validate_params
    from agentic_humanoids.motiongen.upstream_adapted.button_refine import refine_stand_batch
    from agentic_humanoids.schemas.api import MotionRequest

    eng = ButtonEngine()
    skill = "press_button_stand"
    req = MotionRequest(skill_id=skill, seed=a.seed, num_candidates=a.k,
                        target={"position": a.target, "frame": "robot_base", "frame_pose_world": {"pos": [0, 0, 0]}})
    params = _sampling_params(req, eng.cfg, skill)
    out["sampling"] = params
    p = validate_params({**params, "seed": a.seed, "num_candidates": a.k})
    hp = to_hint_frame(np.array(a.target), "robot_base", None, skill=skill, cfg=eng.cfg)
    hr = build_hint(eng.registry.get(skill), hp.hint)
    hints = np.repeat(hr.hint[None], a.k, axis=0)

    caught: list[str] = []
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        ms, ts = [], []
        for _ in range(2):
            t0 = time.time()
            m, _t = eng.sampler.sample([hr.text] * a.k, hints, p)
            ts.append(time.time() - t0)
            ms.append(m)
        out["sampler"] = {**_cmp(ms[0], ms[1]), "s": ts}
        rt = eng.retargeter
        outs, ts = [], []
        for _ in range(2):
            t0 = time.time()
            outs.append(rt.retarget(ms[0], denormalize_hint(hints), "stand"))
            ts.append(time.time() - t0)
        out["retarget"] = {**_cmp(np.stack([o.joints for o in outs[0]]), np.stack([o.joints for o in outs[1]])),
                           "root": _cmp(np.stack([o.global_position for o in outs[0]]),
                                        np.stack([o.global_position for o in outs[1]])),
                           "grab_idx": [[o.grab_idx for o in oo] for oo in outs], "s": ts}
        o0 = outs[0]
        rs, ts = [], []
        for _ in range(2):
            t0 = time.time()
            rs.append(refine_stand_batch(rt.chain, [o.joints for o in o0], [o.grab_idx for o in o0], eng.cfg))
            ts.append(time.time() - t0)
        ok = [i for i, r in enumerate(rs[0]) if "joints" in r]
        out["refine"] = {**_cmp(np.stack([rs[0][i]["joints"] for i in ok]), np.stack([rs[1][i]["joints"] for i in ok])),
                         "n_iters": [[r.get("n_iters") for r in rr] for rr in rs], "s": ts}
        if a.full:
            from agentic_humanoids.motiongen.api import LoadedModels, generate_motion
            from agentic_humanoids.schemas import load_npz

            qs, ts = [], []
            for j in range(2):
                r = req.model_copy(update={"request_id": f"det_probe_{a.tag}_{j}"})
                t0 = time.time()
                res = generate_motion(r, models=LoadedModels(engine=eng))
                ts.append(time.time() - t0)
                if res.state.value != "SUCCEEDED":
                    out["full"] = {"error": res.error.model_dump() if res.error else None}
                    break
                qs.append(load_npz(ROOT / res.motion_path).q)
            if len(qs) == 2:
                out["full"] = {**_cmp(qs[0], qs[1]), "s": ts}
        caught = sorted({str(x.message)[:160] for x in w if "determin" in str(x.message).lower()})
    out["determinism_warnings"] = caught
    out["state"] = determinism_state()
    d = ROOT / "runs/motiongen/determinism"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{a.tag}.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: out[k] for k in ("tag", "sampler", "retarget", "refine") if k in out}, default=str))
    if "full" in out:
        print("full", json.dumps(out["full"], default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
