#!/usr/bin/env python3
"""Re-verify recorded button presses with the offline (geometric) contact verifier (CPU, sonic env).

For every ``telemetry.npz`` of the selected run sets: the legacy verdict the run reported (per-step ``pressed`` flag of
the in-loop detector; open-loop sim runs: ``pressed`` in the set's ``metrics.json``; plus ``metrics.success`` /
``provenance.extra.detector`` of a ``result.json`` next to it, and the online contact verdict when the run already has
one) versus ``sim.contact_offline.verify_press_offline`` (Dex3 hulls at the recorded wrist pose must reach the moved cap
face for >= 3 consecutive steps; non-hand robot bodies checked with MuJoCo FK). Writes ``<out>/rows.jsonl`` (one row
per run) and ``<out>/summary.json`` (per set: runs, legacy successes, contact-verified successes, flips with why).

Run (CPU):
  .envs/sonic/bin/python scripts/sim/reverify_press_contact.py --out runs/sim/contact_reverify
  .envs/sonic/bin/python scripts/sim/reverify_press_contact.py --sets demo --out runs/sim/contact_reverify_demo
Example last line:
  REVERIFY demo: runs=1 legacy=1 verified=1 flips=0 | ... summary=runs/sim/contact_reverify/summary.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(os.environ.get("AH_ROOT") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(REPO / "src"))

#: set name -> glob patterns (repo-relative) of telemetry files
SETS = {
    "060.1_open_loop_v1": ["runs/sim/open_loop_v1/*/telemetry.npz"],
    "M2E_orchestrator_m2e": ["runs/orchestrator/m2e/**/telemetry.npz"],
    "M2E_closed_loop_button": ["runs/integration/closed_loop_button/**/telemetry.npz"],
    "M3D_api3": ["runs/orchestrator/m3d/**/telemetry.npz"],
    "demo_e2e": ["runs/demo/e2e/**/telemetry.npz"],
    "M4_pilot": ["runs/M4_pilot/**/telemetry.npz"],
}
#: selectable with --sets only (not part of the default re-verification): live sweep + the contact-rule demo presses
EXTRA_SETS = {
    "E1_m4_sweep": ["runs/E1_m4/**/telemetry.npz"],
    "contact_rule_api2": ["runs/sim/contact_api2_phaseb/**/telemetry.npz", "runs/sim/contact_api2_real/**/telemetry.npz"],
}


def _legacy(path: Path, tel: dict) -> dict:
    out = {"legacy_success": None, "legacy_source": None, "result_success": None, "online_rule": None,
           "online_success": None, "online_link": None}  # fmt: skip
    if "pressed" in tel:
        out["legacy_success"], out["legacy_source"] = bool(tel["pressed"].any()), "telemetry.pressed"
    else:
        m = path.parent.parent / "metrics.json"
        if m.exists():
            v = json.loads(m.read_text()).get(path.parent.name, {})
            if "pressed" in v:
                out["legacy_success"], out["legacy_source"] = bool(v["pressed"]), "metrics.json"
    r = path.parent / "result.json"
    if r.exists():
        res = json.loads(r.read_text())
        out["result_success"] = (res.get("metrics") or {}).get("success")
        det = ((res.get("provenance") or {}).get("extra") or {}).get("detector") or {}
        if det.get("rule"):
            out["online_rule"], out["online_success"], out["online_link"] = det["rule"], det.get("success"), det.get("activating_link")
    return out


def verify_one(path_s: str) -> dict:
    """Verify one telemetry file (worker).

    Example:
        >>> verify_one("runs/demo/e2e/20261123T193008Z/attempt0_seed0/step0_press_button/telemetry.npz")["verified"]  # doctest: +SKIP
        True
    """
    import numpy as np

    from agentic_humanoids.sim.config import ButtonSceneConfig
    from agentic_humanoids.sim.contact_offline import verify_press_offline

    path = REPO / path_s
    row = {"run": path_s}
    try:
        tel = dict(np.load(path, allow_pickle=False))
        cfg = ButtonSceneConfig.from_yaml()
        if "scene_json" in tel:  # sim runner telemetry carries its scene config
            cfg = ButtonSceneConfig(**json.loads(str(tel["scene_json"])))
        row |= _legacy(path, tel)
        r = verify_press_offline(tel, cfg.detector, cfg.button.radius_m, check_non_hand=True, non_hand=_nh())
        row |= {"verified": r["contact_verified_offline"], **{k: r[k] for k in (
            "activating_link", "first_verified_step", "depth_mm", "travel_mm", "gap_mm", "n_over_threshold", "n_verified",
            "n_non_hand_reach", "max_gap_mm", "min_gap_mm", "max_travel_mm", "reason")}}  # fmt: skip
    except Exception as e:  # noqa: BLE001 - one bad file must not stop the sweep
        row |= {"verified": None, "error": f"{type(e).__name__}: {e}"}
    return row


_NH = None


def _nh():
    global _NH
    if _NH is None:
        from agentic_humanoids.sim.contact_offline import NonHandBodies

        _NH = NonHandBodies()
    return _NH


def summarize(rows: list[dict]) -> dict:
    """Per-set counts: runs, legacy successes, contact-verified successes, flips (legacy != verified) with reasons.

    Example:
        >>> summarize([{"run": "a", "legacy_success": True, "verified": True}])["n_flips"]
        0
    """
    legacy = [r for r in rows if r.get("legacy_success")]
    ver = [r for r in rows if r.get("verified")]
    flips = [{"run": r["run"], "legacy": r.get("legacy_success"), "verified": r.get("verified"), "why": r.get("reason"),
              "max_travel_mm": r.get("max_travel_mm"), "min_gap_mm": r.get("min_gap_mm"), "max_gap_mm": r.get("max_gap_mm")}
             for r in rows if bool(r.get("legacy_success")) != bool(r.get("verified"))]  # fmt: skip
    return {"n_runs": len(rows), "n_legacy_success": len(legacy), "n_contact_verified": len(ver),
            "n_flips": len(flips), "flips": flips, "n_errors": sum(1 for r in rows if r.get("error")),
            "links": {k: sum(1 for r in ver if r.get("activating_link") == k) for k in sorted({r.get("activating_link") for r in ver})}}  # fmt: skip


def main() -> int:
    """CLI (see module docstring).

    Example:
        >>> # main() -> 0 and prints "REVERIFY <set>: runs=... legacy=... verified=... flips=..."
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sets", nargs="*", default=list(SETS), help=f"subset of {list(SETS) + list(EXTRA_SETS)} (prefix match)")
    ap.add_argument("--out", default="runs/sim/contact_reverify")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    os.chdir(REPO)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    every = SETS | EXTRA_SETS
    chosen = [s for s in every if any(s.startswith(p) or p in s for p in a.sets)]
    files = {s: sorted({str(p) for g in every[s] for p in Path(".").glob(g)}) for s in chosen}
    allf = [f for s in chosen for f in files[s]]
    with ProcessPoolExecutor(max_workers=max(1, a.jobs)) as ex:
        rows = dict(zip(allf, ex.map(verify_one, allf, chunksize=2)))
    summary, lines = {}, []
    with open(out / "rows.jsonl", "w") as fh:
        for s in chosen:
            rs = [rows[f] | {"set": s} for f in files[s]]
            for r in rs:
                fh.write(json.dumps(r) + "\n")
            summary[s] = summarize(rs)
            lines.append(f"{s}: runs={summary[s]['n_runs']} legacy={summary[s]['n_legacy_success']} "
                         f"verified={summary[s]['n_contact_verified']} flips={summary[s]['n_flips']}")  # fmt: skip
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("REVERIFY " + " | ".join(lines) + f" summary={out / 'summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
