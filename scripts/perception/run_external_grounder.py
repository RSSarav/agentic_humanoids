"""Run a ``Grounder`` (teammate-API Protocol; ours or theirs) through our pipeline on saved frames (file-in/file-out, CPU
for HSV).

  .envs/sonic/bin/python scripts/perception/run_external_grounder.py --frames runs/perception/m3b/rtx/frames \
      --grounder hsv --query button --out runs/perception/interop/grounder_hsv_button
  .envs/sonic/bin/python scripts/perception/run_external_grounder.py --frames runs/perception/tabletop/rtx/frames \
      --grounder hsv --query mug --mode tabletop --skill any --out runs/perception/interop/grounder_hsv_mug
  # a teammate grounder: --grounder some_module:TheirGrounder (no-argument constructor or from_config());
  # owlv2 / grounding_dino use our detector + SAM 2.1 (GPU: scripts/remote/clifford/run_job.sh <gpu> ...)

``--grounder``: ``hsv`` | ``owlv2`` | ``grounding_dino`` | ``module:Class``. Per frame ``<out>/<frame>.json`` =
``{"perception": PerceptionResult or TabletopResult, "target": TargetResult summary}`` (no arrays, no images);
``<out>/errors.jsonl`` (per-object error vs ground truth) and ``<out>/summary.json`` (aggregate + target statuses).
The target comes from ``PipelineTargetLocator`` (it grounds the frame again: two grounder calls per frame).
Adapted interface: humanoid_skill_execution@c14f5de. Last log line: ``EXTERNAL_GROUNDER_DONE``.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(os.environ.get("AH_ROOT") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(REPO / "src"))


def make_grounder(name: str, cfg, icfg):
    """Grounder from a CLI name.

    Example:
        >>> # make_grounder("hsv", cfg, icfg).name -> 'hsv'
    """
    from agentic_humanoids.perception.interop.backend import load_grounder
    from agentic_humanoids.perception.interop.grounders import HsvGrounder, OpenVocabGrounder

    if name == "hsv":
        return HsvGrounder.from_config(cfg, icfg)
    if name in ("owlv2", "grounding_dino"):
        return OpenVocabGrounder.from_config(cfg.model_copy(update={"learned": cfg.learned.model_copy(
            update={"detector": name})}))
    return load_grounder(name)


def target_summary(r) -> dict:
    """JSON-friendly ``TargetResult`` (detection without its mask).

    Example:
        >>> # target_summary(result)["status"] -> 'ok'
    """
    r3 = lambda a: None if a is None else [round(float(v), 4) for v in np.asarray(a).reshape(-1)]  # noqa: E731
    d = r.detection
    det = None if d is None else {"uv": [round(float(v), 2) for v in d.uv], "score": round(float(d.score), 4),
                                  "label": d.label, "box": r3(d.box), "mask_px": None if d.mask is None
                                  else int(np.asarray(d.mask).sum())}
    return {"status": r.status.value, "skill": r.skill, "query": r.query, "target_base": r3(r.target_base),
            "raw_base": r3(r.raw_base), "confidence": round(float(r.confidence), 4), "detection": det,
            "debug": {k: v for k, v in r.debug.items() if isinstance(v, (str, int, float, bool, list, dict, type(None)))}}


def main() -> int:
    """CLI (see module doc).

    Example:
        >>> # python scripts/perception/run_external_grounder.py --frames DIR --grounder hsv --query button --out OUT
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frames", required=True)
    ap.add_argument("--grounder", default="hsv")
    ap.add_argument("--query", default="button", help="class name (or free text for a text grounder)")
    ap.add_argument("--mode", choices=("object", "tabletop"), default="object")
    ap.add_argument("--skill", default="button_press", help="SkillSpec preset of configs/perception/interop.yaml")
    ap.add_argument("--base", choices=("pelvis", "robot_base", "world"), default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="perception config overrides")
    ap.add_argument("--iset", nargs="*", default=[], help="interop config overrides")
    args = ap.parse_args()
    os.chdir(REPO)
    from agentic_humanoids.common.errors import AHError
    from agentic_humanoids.perception.backends import PerceptionResult
    from agentic_humanoids.perception.config import load_perception_config
    from agentic_humanoids.perception.evaluate import aggregate, object_errors
    from agentic_humanoids.perception.interop.backend import make_grounder_backend
    from agentic_humanoids.perception.interop.config import load_interop_config
    from agentic_humanoids.perception.interop.locator import PipelineTargetLocator
    from agentic_humanoids.perception.localize_tabletop import aggregate_tabletop, localize_tabletop, tabletop_errors
    from agentic_humanoids.perception.types import PerceptionFrame
    from agentic_humanoids.schemas.scene import SceneGraph

    cfg, icfg = load_perception_config(args.set), load_interop_config(args.iset)
    b = make_grounder_backend(cfg, make_grounder(args.grounder, cfg, icfg), icfg)
    skill = icfg.skill_spec(args.skill)
    paths = sorted(glob.glob(str(REPO / args.frames / "*.npz")))
    out = REPO / args.out
    out.mkdir(parents=True, exist_ok=True)
    rows, statuses, t0 = [], {}, time.perf_counter()
    for p in paths:
        f = PerceptionFrame.load(p)
        loc = PipelineTargetLocator(b, lambda _f=f: _f, cfg, icfg, base=args.base, mode=args.mode)
        tr = loc.locate(args.query, skill)
        statuses[tr.status.value] = statuses.get(tr.status.value, 0) + 1
        if args.mode == "tabletop":
            res = localize_tabletop(f, cfg, b)
            rows.extend(tabletop_errors(res, f, cfg))
            pr = res.to_dict()
        else:
            try:
                r = b.observe_detailed(f, args.query)
            except AHError as exc:
                r = PerceptionResult(backend=b.name, frame_id=f.frame_id, scene_graph=SceneGraph(stamp_s=f.obs.stamp_s),
                                     errors=[exc.info])
            rows.extend(object_errors(r, f))
            pr = json.loads(r.model_dump_json(by_alias=True))
        (out / f"{f.frame_id}.json").write_text(json.dumps({"perception": pr, "target": target_summary(tr)}, indent=1))
        print(f"[external_grounder] {f.frame_id}: {tr.status.value}", flush=True)
    with open(out / "errors.jsonl", "w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    summary = {"grounder": args.grounder, "describe": b.describe(), "query": args.query, "mode": args.mode,
               "skill": args.skill, "base": args.base or icfg.base_frame, "frames": len(paths),
               "wall_s": round(time.perf_counter() - t0, 2), "target_status": statuses,
               "summary": aggregate_tabletop(rows) if args.mode == "tabletop" else aggregate(rows)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("EXTERNAL_GROUNDER_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
