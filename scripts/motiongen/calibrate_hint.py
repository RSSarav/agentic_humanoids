#!/usr/bin/env python3
"""Provisional hint -> robot-hand calibration for one button skill (trajgen env, one GPU). Not the 031.2 study.

  scripts/remote/clifford/run_job.sh 3 logs/motiongen_gen_calib.log .envs/trajgen/bin/python \
      scripts/motiongen/calibrate_hint.py --skill press_button_stand --out runs/motiongen/calib_stand_v1 \
      --respacing ddim100 --guidance-scale 0.5 --refine-max-iters 2000 --model height_affine \
      --write configs/motiongen/calib_press_button_stand.yaml --hints 0.45 -0.05 1.05 --hints ...
  (the exact 8-point command used for the shipped file is in internal/results/phase1_M2A_completed.md; hint points
  already in <out>/rows.json are not regenerated, so re-running it on an existing run dir only refits, CPU only)

Runs the full candidate pipeline (sample -> retarget -> refine, no IK) at a grid of hint points with the identity map
(target == hint, robot axes), records the right_rubber_hand position at each candidate's contact frame (robot_base,
sole at z=0) and fits ``hand = A @ hint + b`` (least squares, all refined candidates) plus a constant-offset model, with
leave-one-hint-out errors. ``--write`` stores A, b in the ``file`` profile format of ``motiongen.hint_frame`` (the hint
for a desired hand position is then ``A^-1 (target - b)``).
"""
import argparse
import json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--skill", default="press_button_stand")
ap.add_argument("--out", required=True)
ap.add_argument("--k", type=int, default=8)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--respacing", default=None)
ap.add_argument("--guide", default="default", help="latency.guide_variant name")
ap.add_argument("--hints", type=float, nargs=3, action="append", default=None, help="hint points, robot axes")
ap.add_argument("--write", default=None)
ap.add_argument("--guidance-scale", type=float, default=None, help="SamplingParams.guidance_scale (None = upstream 20/keyframes)")
ap.add_argument("--refine-max-iters", type=int, default=None)
ap.add_argument("--model", choices=["affine", "height_affine"], default="affine",
                help="model written by --write: full 3x3 affine, or unit forward/lateral slope + affine height")
a = ap.parse_args()

from agentic_humanoids.motiongen.latency import guide_variant  # noqa: E402
from agentic_humanoids.motiongen.pipelines.button import ButtonEngine  # noqa: E402
from agentic_humanoids.motiongen.profiles import bundle_for  # noqa: E402

STAND_GRID = [(0.42, -0.10, 1.15), (0.42, -0.35, 1.15), (0.45, -0.10, 1.35), (0.45, -0.35, 1.35),
              (0.48, -0.10, 1.55), (0.48, -0.30, 1.50), (0.55, -0.15, 1.30)]
WALK_GRID = [(1.45, -0.10, 1.05), (1.60, -0.30, 1.10), (1.75, -0.10, 1.20), (1.60, 0.0, 1.30), (1.50, -0.25, 1.25)]
variant = bundle_for(a.skill)[1].variant
hints = a.hints or (STAND_GRID if variant == "stand" else WALK_GRID)
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
over = {"hint_frame": {"per_skill": {a.skill: {"profile": "identity", "offset_xyz": [0.0, 0.0, 0.0],
                                              "scale_xy": 1.0, "scale_z": 1.0}}}}
if a.refine_max_iters:
    over["refine"] = {"stand": {"max_iters": a.refine_max_iters}}
eng = ButtonEngine(over)
params = {"respacing": a.respacing, "guide_steps": guide_variant(a.respacing, a.guide)}
if a.guidance_scale is not None:
    params["guidance_scale"] = a.guidance_scale
rows = []
done = out / "rows.json"
if done.exists():
    rows = json.loads(done.read_text())
have = {tuple(r["hint"]) for r in rows}
hints = [tuple(float(v) for v in h) for h in hints]
for h in hints:
    if tuple(h) in have:
        continue
    run = eng.run(h, "robot_base", variant, a.seed, a.k, params=params)
    for c in run["candidates"]:
        rows.append({"hint": list(h), "i": c["candidate_index"], "refined": c["refined"], "accepted": c["accepted"],
                     "reasons": c["reject_reasons"], "hand": [float(v) for v in c["hand_pos_robot_base"]],
                     "contact_frame": c["contact_frame"]})
    done.write_text(json.dumps(rows))
    print(json.dumps({"hint": h, "timings": {k: round(v, 1) for k, v in run["timings"].items() if isinstance(v, float)},
                      "hand_mean": np.mean([r["hand"] for r in rows if r["hint"] == list(h)], 0).round(3).tolist()}),
          flush=True)

R = [r for r in rows if r["refined"]]
H = np.array([r["hint"] for r in R])
P = np.array([r["hand"] for r in R])
X = np.hstack([H, np.ones((len(H), 1))])
W, *_ = np.linalg.lstsq(X, P, rcond=None)
A, b = W[:3].T, W[3]
off = (P - H).mean(0)


def loo(model: str) -> list[float]:
    errs = []
    for hp in {tuple(r["hint"]) for r in R}:
        m = np.all(H == np.array(hp), axis=1)
        if model == "affine":
            Wm, *_ = np.linalg.lstsq(X[~m], P[~m], rcond=None)
            pred = X[m] @ Wm
        else:
            pred = H[m] + (P[~m] - H[~m]).mean(0)
        errs += np.linalg.norm(pred - P[m], axis=1).tolist()
    return errs


def fit_height_affine(Hm: np.ndarray, Pm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """hand_xy = hint_xy + b_xy, hand_z = a * hint_z + b_z (least squares). Returns (A, b)."""
    bxy = (Pm[:, :2] - Hm[:, :2]).mean(0)
    (az, bz), *_ = np.linalg.lstsq(np.c_[Hm[:, 2], np.ones(len(Hm))], Pm[:, 2], rcond=None)
    return np.diag([1.0, 1.0, az]), np.array([bxy[0], bxy[1], bz])


def loo_height_affine() -> list[float]:
    errs = []
    for hp in {tuple(r["hint"]) for r in R}:
        m = np.all(H == np.array(hp), axis=1)
        Am, bm = fit_height_affine(H[~m], P[~m])
        errs += np.linalg.norm(H[m] @ Am.T + bm - P[m], axis=1).tolist()
    return errs


la, lc = loo("affine"), loo("offset")
Ad, bd = fit_height_affine(H, P)
lh = loo_height_affine()
res = {"skill": a.skill, "n": len(R), "n_hints": len({tuple(h) for h in H.tolist()}), "A": A.round(4).tolist(),
       "b": b.round(4).tolist(), "offset_hand_minus_hint": off.round(4).tolist(),
       "fit_resid_mean_m": float(np.linalg.norm(X @ W - P, axis=1).mean()),
       "loo_affine_mean_m": float(np.mean(la)), "loo_affine_p90_m": float(np.quantile(la, 0.9)),
       "loo_offset_mean_m": float(np.mean(lc)), "loo_offset_p90_m": float(np.quantile(lc, 0.9)),
       "sampling": params, "seed": a.seed, "k": a.k,
       "diag_model": {"A": Ad.round(4).tolist(), "b": bd.round(4).tolist(),
                      "fit_resid_mean_m": float(np.linalg.norm(H @ Ad.T + bd - P, axis=1).mean()),
                      "loo_mean_m": float(np.mean(lh)), "loo_p90_m": float(np.quantile(lh, 0.9))}}
(out / "fit.json").write_text(json.dumps(res, indent=1))
print("fit", json.dumps(res), flush=True)
if a.write and a.model == "height_affine":
    d = res["diag_model"]
    txt = (f"# Provisional hint->hand calibration for {a.skill} (scripts/motiongen/calibrate_hint.py --model height_affine; "
           "NOT the\n# 031.2 study). robot_hand = A @ hint + b (robot_base axes, sole at z=0); hint for a target = "
           "A^-1 (target - b).\n"
           f"# Run {out.as_posix()}: {res['n']} refined candidates, {res['n_hints']} hint points ({a.respacing}, "
           f"guidance_scale {a.guidance_scale}, K={a.k}, seed {a.seed}).\n"
           f"# Model: unit slope forward/lateral (constant offset), affine in height (slope {d['A'][2][2]}). "
           f"Leave-one-hint-out\n# {100 * d['loo_mean_m']:.1f} cm (p90 {100 * d['loo_p90_m']:.1f} cm); the full 3x3 "
           f"affine fits {100 * res['loo_affine_mean_m']:.1f} cm in LOO\n# but its forward slope ({res['A'][0][0]}) "
           "inverts to implausible hints, so it is not used; a constant offset gives "
           f"{100 * res['loo_offset_mean_m']:.1f} cm.\n# The arm IK post-pass removes the residual.\n"
           + json.dumps({"A": d["A"], "b": d["b"]}) + "\n")
    Path(a.write).write_text(txt)
elif a.write:
    txt = (f"# Provisional hint->hand calibration for {a.skill} (scripts/motiongen/calibrate_hint.py; NOT the 031.2 study).\n"
           f"# robot_hand = A @ hint + b (robot_base axes, sole at z=0); hint for a target = A^-1 (target - b).\n"
           f"# Fit on {res['n']} refined candidates at {res['n_hints']} hint points (run {out.as_posix()}): residual mean "
           f"{100 * res['fit_resid_mean_m']:.1f} cm; leave-one-hint-out {100 * res['loo_affine_mean_m']:.1f} cm "
           f"(constant offset: {100 * res['loo_offset_mean_m']:.1f} cm).\n"
           + json.dumps({"A": res["A"], "b": res["b"]}) + "\n")
    Path(a.write).write_text(txt)
