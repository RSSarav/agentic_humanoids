"""071 evaluation: tabletop localization of every frame by every backend variant vs the GT rule (file-in/file-out).

  scripts/remote/clifford/run_job.sh 5 logs/perception/tabletop_eval.log .envs/sonic/bin/python \
      scripts/perception/eval_tabletop.py --frames runs/perception/tabletop/rtx/frames --out runs/perception/tabletop/results

Writes ``<out>/<variant>/<frame>.json`` (TabletopResult), ``<out>/<variant>/rows.jsonl`` (per-object errors),
``<out>/report.json`` ({variant: aggregate}). Learned variants need the GPU (OWLv2 / SAM 2.1 / Depth Anything V2);
``--variants gt oracle`` runs on CPU. Last log line: ``TABLETOP_EVAL_DONE``.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(os.environ.get("AH_ROOT") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(REPO / "src"))

#: label -> (backend, config overrides); the R5 factorial cells that apply to tabletop objects.
VARIANTS = {
    "gt": ("gt", []),
    "oracle": ("oracle", []),
    "hybrid": ("hybrid", ["hybrid.mask_source=learned", "hybrid.depth_source=sensor"]),
    "hybrid_gdino": ("hybrid", ["hybrid.mask_source=learned", "hybrid.depth_source=sensor",
                                "learned.detector=grounding_dino"]),
    "oracle_mask+mono_depth": ("hybrid", ["hybrid.mask_source=oracle", "hybrid.depth_source=mono"]),
    "learned": ("learned", []),
}


def evaluate(frames: list[str], out: Path, variants: list[str], base: list[str]) -> dict:
    """Run every variant over the frames; returns ``{variant: {aggregate, wall_s, errors}}``.

    Example:
        >>> # evaluate(sorted(glob.glob("runs/perception/tabletop/rtx/frames/*.npz")), Path("/tmp/x"), ["gt"], [])
        >>> # -> {"gt": {"aggregate": {"detection_rate": 1.0, ...}, ...}}
    """
    from agentic_humanoids.common.errors import AHError
    from agentic_humanoids.perception.backends import make_backend
    from agentic_humanoids.perception.config import load_perception_config
    from agentic_humanoids.perception.localize_tabletop import aggregate_tabletop, localize_tabletop, tabletop_errors
    from agentic_humanoids.perception.types import PerceptionFrame

    report = {}
    for label in variants:
        backend, ov = VARIANTS[label]
        cfg = load_perception_config([*base, *ov])
        b = backend if backend == "gt" else make_backend(cfg, backend)
        d = out / label
        d.mkdir(parents=True, exist_ok=True)
        rows, n_err, t0 = [], {}, time.perf_counter()
        for p in frames:
            f = PerceptionFrame.load(p)
            try:
                r = localize_tabletop(f, cfg, b)
            except AHError as exc:
                n_err[f.frame_id] = [f"FAILED: {exc.info.message[:160]}"]
                print(f"[eval_tabletop] {label} {f.frame_id}: {exc.info.message}", flush=True)
                continue
            r.backend = label
            (d / f"{f.frame_id}.json").write_text(json.dumps(r.to_dict(), indent=1))
            rows.extend(tabletop_errors(r, f, cfg))
            if r.errors:
                n_err[f.frame_id] = [e.message[:160] for e in r.errors]
        with open(d / "rows.jsonl", "w") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")
        agg = aggregate_tabletop(rows)
        report[label] = {"aggregate": agg, "wall_s": round(time.perf_counter() - t0, 1), "frames": len(frames),
                         "errors": n_err, "describe": b if isinstance(b, str) else b.describe()}
        print(f"[eval_tabletop] {label}: det {agg['detection_rate']} grasp {agg['grasp_err_mm']} "
              f"table {agg['table_err_mm']}", flush=True)
    return report


def main() -> int:
    """CLI (see module doc).

    Example:
        >>> # python scripts/perception/eval_tabletop.py --frames runs/perception/tabletop/rtx/frames --variants gt oracle
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frames", default="runs/perception/tabletop/rtx/frames")
    ap.add_argument("--out", default="runs/perception/tabletop/results")
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    ap.add_argument("--set", nargs="*", default=[], help="perception config overrides for every variant")
    args = ap.parse_args()
    os.chdir(REPO)
    frames = sorted(glob.glob(str(REPO / args.frames / "*.npz")))
    out = REPO / args.out
    out.mkdir(parents=True, exist_ok=True)
    rep = evaluate(frames, out, args.variants, args.set)
    old = json.loads((out / "report.json").read_text()) if (out / "report.json").exists() else {}
    old.update(rep)
    (out / "report.json").write_text(json.dumps(old, indent=1))
    print(f"TABLETOP_EVAL_DONE frames={len(frames)} variants={','.join(args.variants)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
