#!/usr/bin/env python3
"""What a request text prompt does to live press generation (API-1 ``options.prompt``): for every target and prompt of
``configs/motiongen/prompt_study.yaml`` one live request to the API-1 service, then per prompt the valid candidates,
the hand's distance to the target before the arm IK (what the diffusion + retarget reach on their own) and after it.

Run (any env with the package; the service must be up, services/motiongen_server/start_server.sh):
    CUDA_VISIBLE_DEVICES= .envs/sonic/bin/python scripts/motiongen/prompt_study.py --url http://127.0.0.1:8799 \
        --out runs/motiongen/prompt_study/v1
    -> <out>/rows.jsonl (one line per request), <out>/summary.md
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))


def request_row(res, prompt_name: str, prompt: str | None, target: list[float], wall_s: float) -> dict:
    """One row from an API-1 result: selected candidate and the spread over all K candidates."""
    cands = list(res.candidates or [])
    pre = [c.metrics.get("contact_error_pre_ik_m") for c in cands if c.metrics.get("contact_error_pre_ik_m") is not None]
    sel = next((c for c in cands if c.index == res.selected_index), None)
    sm = {} if sel is None else sel.metrics
    reasons: dict[str, int] = {}
    for c in cands:
        for r in c.rejection_reasons or []:
            reasons[r] = reasons.get(r, 0) + 1
    return {"prompt": prompt_name, "text": prompt, "target": target, "state": res.state.value,
            "error": None if res.error is None else res.error.code.value,
            "error_message": None if res.error is None else res.error.message[:200],
            "used_prompt": res.provenance.prompt, "prompt_source": res.provenance.extra.get("prompt_source"),
            "k": len(cands), "valid": sum(1 for c in cands if c.valid),
            "pre_ik_mm_median": None if not pre else round(1000 * float(np.median(pre)), 1),
            "pre_ik_mm_min": None if not pre else round(1000 * float(np.min(pre)), 1),
            "selected_pre_ik_mm": None if sm.get("contact_error_pre_ik_m") is None else round(1000 * sm["contact_error_pre_ik_m"], 1),
            "selected_post_ik_mm": None if sel is None or sel.ee_error_mm is None else round(float(sel.ee_error_mm), 3),
            "selected_ik_correction_mm": None if sm.get("ik_correction_m") is None else round(1000 * sm["ik_correction_m"], 1),
            "rejections": reasons, "motion_path": res.motion_path, "wall_s": round(wall_s, 1)}  # fmt: skip


def summary_md(rows: list[dict]) -> str:
    """Per-prompt table over the targets."""
    out = ["| prompt | text | requests ok | valid candidates | pre-IK error, all candidates (median mm) | selected pre-IK (median mm) | selected post-IK (max mm) | generation (median s) |",
           "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for name in dict.fromkeys(r["prompt"] for r in rows):
        rs = [r for r in rows if r["prompt"] == name]
        ok = [r for r in rs if r["state"] == "SUCCEEDED"]

        def med(key, f=np.median, src=rs):
            v = [r[key] for r in src if r.get(key) is not None]
            return "-" if not v else f"{float(f(v)):.1f}"

        out.append(f"| {name} | {rs[0]['text'] or '(skill text)'} | {len(ok)}/{len(rs)} | {sum(r['valid'] for r in rs)}/{sum(r['k'] for r in rs)} "
                   f"| {med('pre_ik_mm_median')} | {med('selected_pre_ik_mm', src=ok)} | {med('selected_post_ik_mm', np.max, ok)} | {med('wall_s')} |")
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/motiongen/prompt_study.yaml")
    ap.add_argument("--url", default="http://127.0.0.1:8799")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompts", nargs="+", default=None)
    ap.add_argument("--targets", type=int, nargs="+", default=None, help="indices into targets_robot_base")
    a = ap.parse_args()

    from agentic_humanoids.motiongen.service.client import MotionGenClient

    cfg = yaml.safe_load((REPO / a.config).read_text())
    client = MotionGenClient(base_url=a.url)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    names = a.prompts or list(cfg["prompts"])
    targets = [cfg["targets_robot_base"][i] for i in (a.targets if a.targets is not None else range(len(cfg["targets_robot_base"])))]
    rows = []
    for ti, target in enumerate(targets):
        for name in names:
            text = cfg["prompts"][name]
            req = {"request_id": f"ps-{name}-t{ti}-{int(time.time())}", "skill_id": cfg["skill_id"], "seed": cfg["seed"],
                   "num_candidates": cfg["num_candidates"],
                   "target": {"position": target, "frame": "robot_base", "frame_pose_world": {"pos": [0.0, 0.0, 0.0]}},
                   "options": {"mode": "live"} | ({"prompt": text} if text else {})}  # fmt: skip
            t1 = time.time()
            res = client.generate_motion(req, timeout_s=float(cfg["timeout_s"]))
            row = request_row(res, name, text, target, time.time() - t1)
            rows.append(row)
            print(json.dumps(row), flush=True)
            with (out / "rows.jsonl").open("a") as fh:
                fh.write(json.dumps(row) + "\n")
    (out / "summary.md").write_text(summary_md(rows))
    print(summary_md(rows))


if __name__ == "__main__":
    main()
