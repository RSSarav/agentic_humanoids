#!/usr/bin/env python3
"""Fit the feed-forward touch correction ``executor.aim_model`` (b + B (hand_target - t0)) from touch-bench results.

Each scored trial (``<bench>/trial_<k>/result.json`` of scripts/real/touch_sim.py) gives the error of the touch in the
motion frame: forward = how much deeper than ``executor.press_depth_m`` the tool went (or minus the shortfall plus that
depth, without a touch), left / up = the tool centre's offset from the press point on the face. The aim moves the hand
one to one (small corrections), so the new model is the current one MINUS the fitted error: refitting on results that
were made with a correction applied refines it (iterative learning across trials). Ridge on B keeps it a bias when the
targets do not span enough.

Usage:
  python scripts/real/fit_touch_model.py runs/real/touch_bench/stand_base [more bench dirs] [--bias-only] [--write]
Sample output:
  14 trials (12 touched, 2 short); error now: forward +0.031, left -0.004, up -0.012 m (rms 0.036 m)
  fit residual rms 0.006 m; new aim_model: b [-0.031, 0.004, 0.012], B [[...]]
  --write: configs/real/g1_real.yaml executor.aim_model updated (source: stand_base)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from agentic_humanoids.real.config import load_real_config  # noqa: E402


def trial_error(rec: dict, depth_target: float) -> tuple[np.ndarray, np.ndarray] | None:
    """``(hand_target (3,), error (3,), motion frame)`` of one trial result (real.touch_bench.touch_error), or None.

    Example:
        >>> r = {"planned": True, "touched": True, "press_depth_m": 0.05, "tool_center_err_face_m": [0.01, -0.02],
        ...      "plan": {"hand_target": [0.3, -0.1, 0.95]}, "press_depth_target_m": 0.02, "scene": {"box_yaw": 0.0}}
        >>> t, e = trial_error(r, 0.02); e.round(3).tolist()
        [0.03, 0.01, -0.02]
    """
    from agentic_humanoids.real.touch_bench import touch_error

    if not rec.get("planned") or not rec.get("plan"):
        return None
    e = touch_error(rec, float(rec.get("press_depth_target_m", depth_target)), float((rec.get("scene") or {}).get("box_yaw", 0.0)))
    return None if e is None else (np.asarray(rec["plan"]["hand_target"], float), e)


def touch_tilt(rec: dict) -> tuple[float, float] | None:
    """``(pitch up, yaw left)`` degrees of the tool's axis at the touch, relative to the face's inward normal, from the
    trial's ``trace`` (``touch_sim.py``); None without a touch or a trace.

    Example (axis tipped up 0.1 rad, straight face):
        >>> r = {"touched": True, "t_touch_s": 1.0, "scene": {"box_yaw": 0.0},
        ...      "trace": {"t_s": [0.9, 1.0], "axis": [[1, 0, 0], [0.995, 0.0, 0.0998]]}}
        >>> [round(v, 1) for v in touch_tilt(r)]
        [5.7, 0.0]
    """
    tr = rec.get("trace")
    if not rec.get("touched") or not tr or rec.get("t_touch_s") is None:
        return None
    i = int(np.argmin(np.abs(np.asarray(tr["t_s"]) - float(rec["t_touch_s"]))))
    ax = np.asarray(tr["axis"][i], float)
    yaw = float((rec.get("scene") or {}).get("box_yaw", 0.0))
    return (float(np.degrees(np.arcsin(np.clip(ax[2] / np.linalg.norm(ax), -1, 1)))),
            float(np.degrees(np.arctan2(ax[1], ax[0]) - yaw)))


def fit(T: np.ndarray, E: np.ndarray, t0: np.ndarray, ridge: float, bias_only: bool) -> tuple[np.ndarray, np.ndarray]:
    """Least squares ``E ~ b + B (T - t0)`` (ridge on B only). Returns ``(b (3,), B (3, 3))``.

    Example (an exact affine error is recovered):
        >>> rng = np.random.default_rng(0); T = rng.uniform(-0.1, 0.1, (20, 3)) + [0.3, -0.15, 0.95]
        >>> E = 0.02 + (T - [0.3, -0.15, 0.95]) @ np.diag([0.1, -0.2, 0.0]).T
        >>> b, B = fit(T, E, np.array([0.3, -0.15, 0.95]), 1e-9, False); np.round(b, 3).tolist(), np.round(np.diag(B), 2).tolist()
        ([0.02, 0.02, 0.02], [0.1, -0.2, 0.0])
    """
    if bias_only or len(T) < 6:
        return E.mean(0), np.zeros((3, 3))
    X = np.hstack([np.ones((len(T), 1)), T - t0])
    R = np.diag([0.0, ridge, ridge, ridge])
    W = np.linalg.solve(X.T @ X + R, X.T @ E)  # (4, 3)
    return W[0], W[1:].T


def write_yaml(model: dict, path: Path) -> None:
    """Replace the ``aim_model:`` block under ``executor:`` in the YAML text (comments elsewhere kept)."""
    s = path.read_text()
    m = re.search(r"(  aim_model:\n)((?:    .*\n)+)", s)
    if not m:
        sys.exit(f"no executor.aim_model block in {path}")
    f = lambda v: "[" + ", ".join(f"{x:.4f}" for x in v) + "]"
    body = (f"    t0: {f(model['t0'])}\n    b: {f(model['b'])}\n    B: [{', '.join(f(r) for r in model['B'])}]\n"
            f"    tilt_deg: {f(model['tilt_deg'])}   # [pitch down, yaw right] of the approach's hand orientation\n"
            f"    source: \"{model['source']}\"\n")  # fmt: skip
    path.write_text(s[: m.start(2)] + body + s[m.end(2):])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("bench", nargs="+")
    ap.add_argument("--bias-only", action="store_true")
    ap.add_argument("--ridge", type=float, default=0.5, help="ridge on B (targets span ~0.1 m: 0.5 keeps B small)")
    ap.add_argument("--write", action="store_true", help="update configs/real/g1_real.yaml executor.aim_model")
    a = ap.parse_args()
    cfg = load_real_config()
    am = cfg.executor.aim_model
    T, E, short, tilts = [], [], 0, []
    for b in a.bench:
        for p in sorted(Path(b).glob("trial_*/result.json")):
            rec = json.loads(p.read_text())
            tt = touch_tilt(rec)
            if tt is not None:
                tilts.append(tt)
            te = trial_error(rec, cfg.executor.press_depth_m)
            if te is not None:
                T.append(te[0])
                E.append(te[1])
                short += int(not rec.get("touched"))
    if len(T) < 3:
        sys.exit(f"only {len(T)} usable trials: run the bench first")
    T, E = np.asarray(T), np.asarray(E)
    t0 = np.asarray(am.t0, float)
    b, B = fit(T, E, t0, a.ridge, a.bias_only)
    res = E - (b + (T - t0) @ B.T)
    rms = lambda x: float(np.sqrt((x**2).sum(1).mean()))
    print(f"{len(T)} trials ({len(T) - short} touched, {short} short); error now: forward {E[:, 0].mean():+.3f}, "
          f"left {E[:, 1].mean():+.3f}, up {E[:, 2].mean():+.3f} m (rms {rms(E):.3f} m)")
    tilt = np.mean(tilts, axis=0) if tilts else np.zeros(2)
    new = {"t0": t0.tolist(), "b": (np.asarray(am.b) - b).tolist(), "B": (np.asarray(am.B) - B).tolist(),
           "tilt_deg": (np.asarray(am.tilt_deg) + tilt).round(2).tolist(), "source": ",".join(Path(x).name for x in a.bench)}  # fmt: skip
    if tilts:
        print(f"tilt at the touch ({len(tilts)} traces): pitch up {tilt[0]:+.1f} (sd {np.std(np.asarray(tilts)[:, 0]):.1f}), "
              f"yaw left {tilt[1]:+.1f} (sd {np.std(np.asarray(tilts)[:, 1]):.1f}) deg")
    print(f"fit residual rms {rms(res):.3f} m; new aim_model: b {np.round(new['b'], 4).tolist()}, "
          f"B {np.round(new['B'], 3).tolist()}, tilt_deg {new['tilt_deg']}")
    if a.write:
        write_yaml(new, REPO / "configs/real/g1_real.yaml")
        print(f"--write: configs/real/g1_real.yaml executor.aim_model updated (source: {new['source']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
