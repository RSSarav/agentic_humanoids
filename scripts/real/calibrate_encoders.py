"""Measure the G1's ankle encoder zero offsets from standing captures (``real.encoder_offsets.estimate_from_standing``).

Input: capture directories (each with ``lowstate.npz``: raw ``q`` + ``imu_quat_wxyz``, as ``g1_task.sh capture``
writes them) taken while the robot stands still on a flat floor with both soles down (controller holding the stance,
rope slack or carrying, it does not matter), and / or ``--deploy-log`` directories of the controller
(``q.csv`` + ``base_quat.csv``; only rows from ``--log-window`` seconds; NOTE a log of a controller started with
``AH_JOINT_OFFSETS`` is already corrected, so it measures what is left).

Output: the per-capture foot readings, the spread, and the ``encoders.offsets_deg`` block to put in
``configs/real/g1_real.yaml`` (``--write`` does it). Exit 1 when the readings disagree (spread above 1.5 deg) or there
are fewer than 3.

Usage::

    .envs/local/bin/python scripts/real/calibrate_encoders.py runs/real/captures/*/          # report only
    .envs/local/bin/python scripts/real/calibrate_encoders.py runs/real/captures/*/ --write  # and update the config

Example output::

    capture_20261209_0803  foot pitch L/R -3.02 -1.31  roll L/R -0.88 +0.05
    ...
    15 states, spread pitch L/R 1.9 1.4 deg -> encoders.offsets_deg: {left_ankle_pitch_joint: -3.0, ...}
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from agentic_humanoids.real.config import load_real_config  # noqa: E402
from agentic_humanoids.real.encoder_offsets import check_standing, estimate_from_standing, flat_foot_reading_deg  # noqa: E402

CFG = ROOT / "configs/real/g1_real.yaml"


def _deploy_log_states(d: Path, window: tuple[float, float], every_s: float = 10.0) -> list[tuple]:
    """Sample ``(q29, quat_wxyz, tau29)`` every ``every_s`` from a controller log's ``q.csv`` / ``base_quat.csv`` /
    ``motor_torque.csv``, skipping moving samples (any joint faster than 0.25 rad/s)."""
    q = np.genfromtxt(d / "q.csv", delimiter=",", skip_header=1)
    b = np.genfromtxt(d / "base_quat.csv", delimiter=",", skip_header=1)
    tq = np.genfromtxt(d / "motor_torque.csv", delimiter=",", skip_header=1)
    n = min(len(q), len(b), len(tq))
    t = q[:n, 0] - q[0, 0]
    t = t / 1e3 if t[-1] > 1e5 else t  # ms or s
    out, last = [], -1e9
    for i in range(5, n - 5):
        still = np.abs(q[i + 5, -29:] - q[i - 5, -29:]).max() / max(1e-3, t[i + 5] - t[i - 5]) < 0.25
        if window[0] <= t[i] <= window[1] and t[i] - last >= every_s and still:
            out.append((q[i, -29:], b[i, -4:], tq[i, -29:]))
            last = t[i]
    return out


def write_config(offsets: dict[str, float], path: Path = CFG) -> None:
    """Replace the ``encoders.offsets_deg`` block of ``g1_real.yaml`` (comments elsewhere kept)."""
    s = path.read_text()
    block = "encoders:\n  offsets_deg:\n" + "".join(f"    {k}: {v}\n" for k, v in offsets.items() if v != 0.0)
    new, n = re.subn(r"^encoders:\n  offsets_deg:\n(?:    .*\n)*", block, s, flags=re.M)
    path.write_text(new if n else s.rstrip("\n") + "\n\n" + block)


def main() -> int:
    """CLI (see the module doc)."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("captures", nargs="*", type=Path, help="capture dirs with lowstate.npz")
    ap.add_argument("--deploy-log", nargs="*", type=Path, default=[], help="controller log dirs (q.csv, base_quat.csv)")
    ap.add_argument("--log-window", nargs=2, type=float, default=[60.0, 1e9], help="seconds of the log to use")
    ap.add_argument("--write", action="store_true", help="write encoders.offsets_deg into configs/real/g1_real.yaml")
    ap.add_argument("--check", action="store_true", help="only check each state against the configured offsets "
                    "(exit 1 if any ankle reads more than encoders.gate_deg off flat after the correction)")
    a = ap.parse_args()
    cfg = load_real_config()
    comp = cfg.encoders.compliance_deg_per_nm
    states = []
    for d in a.captures:
        z = np.load(d / "lowstate.npz")
        tau = np.asarray(z["tau"], float).reshape(29) if "tau" in z.files else None
        states.append((np.asarray(z["q"], float).reshape(29), np.asarray(z["imu_quat_wxyz"], float).reshape(4), tau))
        t = flat_foot_reading_deg(*states[-1], comp)
        print(f"{d.name[:30]:30s} flat-foot reading pitch L/R {t[0, 0]:+.2f} {t[1, 0]:+.2f}  roll L/R {t[0, 1]:+.2f} "
              f"{t[1, 1]:+.2f}  {'(torque removed)' if tau is not None else '(no tau in capture: torque NOT removed)'}")
    for d in a.deploy_log:
        s = _deploy_log_states(d, tuple(a.log_window))
        print(f"{d.name}: {len(s)} still samples")
        states += s
    if a.check:
        bad = 0
        for st in states:
            c = check_standing(*st, cfg)
            bad += not c["ok"]
            print(("ok  " if c["ok"] else "OFF ") + f"residual after correction {c['residual_deg']} (gate {c['gate_deg']} deg)")
        print("ENCODER CHECK OK" if states and not bad else f"ENCODER CHECK FAILED ({bad} of {len(states)}): re-calibrate "
              "(scripts/real/calibrate_encoders.py <standing captures> --write, then g1_task.sh setup)")
        return 0 if states and not bad else 1
    r = estimate_from_standing(states, comp)
    if len(states) > 20:
        r.pop("readings_deg", None)
    print(f"{r['n']} states, spread {r.get('spread_deg')}, torque removed: {r.get('torque_removed')} "
          f"-> encoders.offsets_deg: {r['offsets_deg']}")
    if not r["ok"]:
        print("NOT OK: need >= 3 standing states that agree to 1.0 deg (max - min; 5th-95th percentile from 20 states on): "
              "moving robot, a foot not flat, or a mixed set")
        return 1
    if a.write:
        write_config(r["offsets_deg"])
        print(f"wrote {CFG.relative_to(ROOT)}; then: scripts/real/g1_task.sh setup (copies encoder_offsets.env)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
