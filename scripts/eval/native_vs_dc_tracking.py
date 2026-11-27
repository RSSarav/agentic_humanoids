#!/usr/bin/env python3
"""Ticket 063: SONIC tracking of native (mocap-derived) vs DreamControl references, one metric implementation.

Reads a batched SONIC eval recording (``traj.npz`` written by ``scripts/sonic/run_sonic_eval_record.sh`` or the
compatibility-run recorder), splits it per motion with ``eval.telemetry.load_compat_traj``, groups motions by key prefix
and reports per group: survival (no termination), mpjpe_l / mpjpe_g (mean over frames, then over motions) and the
per-body root-relative error (``eval.metrics.tracking_per_frame`` -> ``mpjpe_l_body``).

Usage:
    .envs/sonic/bin/python scripts/eval/native_vs_dc_tracking.py runs/compat_investigation/experiment/run2_unlocked/traj.npz \\
        --group native=EX__ --group shipped_dc=F29__ --out docs/results_data/063/native_vs_dc.json

Example (the pure aggregation helper):

>>> import numpy as np
>>> summarize_group({"a": {"mpjpe_l": np.array([10.0, 20.0]), "mpjpe_g": np.array([30.0, 30.0]),
...                        "mpjpe_l_body": np.ones((2, 14)), "survived": True}})["mpjpe_l_mm"]
15.0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def per_motion(path: str) -> dict[str, dict]:
    """Per-motion frame errors + survival from a batched recording (needs the ``agentic_humanoids`` package)."""
    from agentic_humanoids.eval.metrics import tracking_per_frame
    from agentic_humanoids.eval.telemetry import load_compat_traj

    raw = np.load(path, allow_pickle=True)
    keys = [str(k) for k in raw["motion_keys"]]
    term = raw["terminated"]
    ids = raw["motion_ids"]
    out = {}
    for name, tel in load_compat_traj(path).items():
        pf = tracking_per_frame(tel)
        e = keys.index(name)
        env = int(np.argmax(ids[0] == e)) if (ids[0] == e).any() else e
        out[name] = {"mpjpe_l": pf["mpjpe_l"], "mpjpe_g": pf["mpjpe_g"], "mpjpe_l_body": pf["mpjpe_l_body"],
                     "survived": not bool(term[:, env].any())}
    return out


def summarize_group(motions: dict[str, dict]) -> dict:
    """Mean over motions of each motion's frame-mean error; per-body means; survival count.

    >>> import numpy as np
    >>> summarize_group({"m": {"mpjpe_l": np.array([1.0]), "mpjpe_g": np.array([2.0]), "mpjpe_l_body": np.zeros((1, 14)),
    ...                        "survived": False}})["survived"]
    '0/1'
    """
    ml = [float(np.mean(v["mpjpe_l"])) for v in motions.values()]
    mg = [float(np.mean(v["mpjpe_g"])) for v in motions.values()]
    body = np.mean([np.mean(v["mpjpe_l_body"], axis=0) for v in motions.values()], axis=0)
    return {"n": len(motions), "survived": f"{sum(v['survived'] for v in motions.values())}/{len(motions)}",
            "mpjpe_l_mm": round(float(np.mean(ml)), 2), "mpjpe_l_mm_range": [round(min(ml), 2), round(max(ml), 2)],
            "mpjpe_g_mm": round(float(np.mean(mg)), 2), "per_body_mpjpe_l_mm": [round(float(x), 2) for x in body]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("traj")
    ap.add_argument("--group", action="append", required=True, help="name=KEY_PREFIX (repeatable)")
    ap.add_argument("--out")
    a = ap.parse_args()
    from agentic_humanoids.eval.telemetry import SONIC_BODY_NAMES

    pm = per_motion(a.traj)
    res = {"source": a.traj, "body_names": list(SONIC_BODY_NAMES), "groups": {}}
    for g in a.group:
        name, prefix = g.split("=", 1)
        res["groups"][name] = summarize_group({k: v for k, v in pm.items() if k.startswith(prefix)}) | {"key_prefix": prefix}
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_body_mpjpe_l_mm"} for k, v in res["groups"].items()}, indent=1))


if __name__ == "__main__":
    main()
