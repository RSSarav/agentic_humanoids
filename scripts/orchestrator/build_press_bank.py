#!/usr/bin/env python3
"""Build the stand-in-place press bank used by the orchestrator (trajgen env: DreamControl pickles need jax/torch).

Source: DreamControl's shipped stand-in-place button clips ``submodules/DreamControl/TrajGen/sample/Button_Press_real2``
(501 shifted variants, pelvis fixed, right hand). Each is imported with the adapter (27 -> 29 DoF, +0.035 m ground fix,
FK target) and written as a CanonicalMotion ``.npz``; then the contact index (``index.json``) is computed.

Run (CPU, ~1-2 min):
    JAX_PLATFORMS=cpu .envs/trajgen/bin/python scripts/orchestrator/build_press_bank.py \
        --out runs/orchestrator/bank/press_stand > logs/orch/build_press_bank.log 2>&1
"""

from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", default=str(REPO / "submodules/DreamControl/TrajGen/sample/Button_Press_real2"))
    ap.add_argument("--out", default=str(REPO / "runs/orchestrator/bank/press_stand"))
    ap.add_argument("--limit", type=int, default=0, help="import only the first N clips (0 = all)")
    a = ap.parse_args()

    from agentic_humanoids.adapter.import_dc import import_dc_dict, load_dc_pkl
    from agentic_humanoids.orchestrator.motion_bank import MotionBank
    from agentic_humanoids.schemas import save_npz

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(str(Path(a.src) / "*.pkl")))
    if a.limit:
        files = files[: a.limit]
    t0, n_ok, bad = time.time(), 0, []
    for f in files:
        try:
            d = load_dc_pkl(f)
            d["hit_pos"] = d["hit_pos_real"]  # importer tag key; the target itself is recomputed from FK
            m = import_dc_dict(d, "Button_Press", "real", f, run_validation=False)
            save_npz(m, out / f"{Path(f).stem}.npz")
            n_ok += 1
        except Exception as e:  # noqa: BLE001 - report and continue
            bad.append({"file": Path(f).name, "error": f"{type(e).__name__}: {e}"})
    bank = MotionBank(out, rebuild=True)
    summary = {"source": str(Path(a.src).relative_to(REPO)) if Path(a.src).is_relative_to(REPO) else a.src,
               "imported": n_ok, "failed": bad, "indexed": len(bank), "seconds": round(time.time() - t0, 1)}  # fmt: skip
    (out / "build_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "failed"} | {"n_failed": len(bad)}))


if __name__ == "__main__":
    main()
