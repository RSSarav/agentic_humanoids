#!/usr/bin/env python3
"""Bulk import of the SHIPPED DreamControl references (tickets 134 / 044 acceptance), trajgen env, CPU only.

The adapter report (``run_adapter_report.py``) measures the regenerated motions; the ticket acceptance asks for the
shipped sets as well: ``submodules/DreamControl/TrajGen/sample/{Button_Press,Pick,Kick,Sit}_sim2/*_n.pkl``
(96 / 67 / 66 / 1 files). For each task this imports every file through the adapter and summarises
import status, target-tag error, validation pass rate, error/warning codes and foot-contact statistics.

Run:
    JAX_PLATFORMS=cpu .envs/trajgen/bin/python scripts/adapter/run_shipped_import.py \
        --out runs/adapter/shipped --summary "docs/New task/evidence/adapter_shipped.json"

Example output line:
    Button_Press: 96 files, 96 imported, tag error median 0.00 mm, validation passed 95/96
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from agentic_humanoids.adapter.import_dc import import_dc_folder  # noqa: E402
from agentic_humanoids.schemas import load_npz  # noqa: E402

SAMPLE = REPO / "submodules/DreamControl/TrajGen/sample"
TASKS = ("Button_Press", "Pick", "Kick", "Sit")


def _stats(x: list[float]) -> dict[str, float | int | None]:
    """Median / p90 / max of a list (None when empty).

    >>> _stats([1.0, 2.0, 3.0])["max"]
    3.0
    """
    if not x:
        return {"n": 0, "median": None, "p90": None, "max": None}
    a = np.asarray(x, dtype=float)
    return {"n": int(a.size), "median": float(np.median(a)), "p90": float(np.percentile(a, 90)), "max": float(a.max())}


def summarise_task(task: str, out_root: Path) -> dict:
    """Import one shipped ``<task>_sim2`` folder and return its summary dict."""
    rows = import_dc_folder(SAMPLE / f"{task}_sim2", out_root / task, task=task)
    ok = [r for r in rows if r["status"] == "ok"]
    codes_e, codes_w, pen, skate, passed = Counter(), Counter(), [], [], 0
    for r in ok:
        m = load_npz(out_root / task / (Path(r["file"]).stem + ".npz"))
        v = m.validation
        for c in {e["code"] for e in v["errors"]}:
            codes_e[c] += 1
        for c in {w["code"] for w in v["warnings"]}:
            codes_w[c] += 1
        passed += int(bool(r["validation_passed"]))
        pen.append(v["stats"]["contact"]["penetration_m"])
        skate.append(v["stats"]["contact"]["max_skate_m"])
    errs = [r["tag_error_mm"] for r in ok if r["tag_error_mm"] is not None]
    return {
        "files": len(rows), "imported": len(ok),
        "failed": {r["file"]: r["status"] for r in rows if r["status"] != "ok"},
        "tag_error_mm": _stats(errs), "n_tag_le_1mm": int(sum(e <= 1.0 for e in errs)),
        "validation_passed": passed, "error_codes": dict(codes_e), "warning_codes": dict(codes_w),
        "penetration_m": _stats(pen), "max_skate_m": _stats(skate),
    }  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="runs/adapter/shipped")
    ap.add_argument("--summary", default="docs/New task/evidence/adapter_shipped.json")
    a = ap.parse_args()
    out_root = REPO / a.out
    res = {"source": "submodules/DreamControl/TrajGen/sample/<Task>_sim2 (shipped)", "tasks": {}}
    for t in TASKS:
        s = summarise_task(t, out_root)
        res["tasks"][t] = s
        med = s["tag_error_mm"]["median"]
        print(f"{t}: {s['files']} files, {s['imported']} imported, tag error median "
              f"{'n/a' if med is None else f'{med:.2f}'} mm, validation passed {s['validation_passed']}/{s['imported']}")
    p = REPO / a.summary
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, indent=1))
    print(f"wrote {a.summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
