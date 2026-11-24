#!/usr/bin/env python3
"""Issue 049: generation benchmark over configs/motiongen/bench.yaml (trajgen env, one GPU, models loaded once).

  scripts/remote/clifford/run_job.sh 3 logs/motiongen_gen_bench.log .envs/trajgen/bin/python \
      scripts/motiongen/bench_generation.py --out runs/bench/generation/v1 [--groups main depth walkup] [--seeds 0 1 2]

Every request goes through agentic_humanoids.motiongen.api.generate_motion in ``cache_first`` mode with a run-private
cache, so a y > 0 cell (left arm) is the exact mirror of its y < 0 cell (same seed) and costs no GPU time; its row says
source=cache. Out-of-workspace cells return TARGET_UNREACHABLE in milliseconds and are reported separately.
Resumable: (cell, seed) pairs already in results.csv are skipped. Writes results.csv, summary.json, summary.md.

Repair (no GPU, any env): ``--rebuild`` re-derives every row of results.csv from the saved requests/*/result.json with
the current ``result_row`` (effective respacing, mirrored contact points of y > 0 cache rows, source on every row); the
old file is kept as results.csv.bak. Example::

  .envs/sonic/bin/python scripts/motiongen/bench_generation.py --out runs/bench/generation/v1 --rebuild --summarize-only
"""
import argparse
import csv
import json
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--config", default=None)
ap.add_argument("--groups", nargs="+", default=None)
ap.add_argument("--seeds", type=int, nargs="+", default=None)
ap.add_argument("--k", type=int, default=None)
ap.add_argument("--respacing", default=None, help="override sampling respacing (default: library default)")
ap.add_argument("--max-requests", type=int, default=None, help="smoke test: stop after this many new requests")
ap.add_argument("--summarize-only", action="store_true")
ap.add_argument("--merge", nargs="+", default=None, help="also read results.csv of these run dirs (parallel shards)")
ap.add_argument("--rebuild", action="store_true", help="re-derive results.csv rows from requests/*/result.json")
ap.add_argument("--deterministic", action="store_true",
                help="generation.deterministic.xla on (byte-identical repeats; ~+40 s per K=8 request). v1 ran without it")
a = ap.parse_args()

from agentic_humanoids.motiongen.bench import (ROW_FIELDS, build_cells, load_bench_config, read_rows,  # noqa: E402
                                               rebuild_row, result_row, summarize, summary_markdown)

out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
bc = load_bench_config(a.config)
seeds = a.seeds or bc["seeds"]
k = a.k or bc["k"]
cells = build_cells(bc, a.groups)
res_p = out / "results.csv"
if a.rebuild and res_p.exists():
    import shutil
    from collections import Counter

    shutil.copy(res_p, out / "results.csv.bak")
    rebuilt = [rebuild_row(r, out) for r in read_rows(res_p)]
    with open(res_p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ROW_FIELDS)
        w.writeheader()
        w.writerows(r for r, _ in rebuilt)
    print("rebuild", json.dumps(Counter(act for _, act in rebuilt)), flush=True)
done = {(r["cell_id"], int(r["seed"])) for r in read_rows(res_p)}
if not a.summarize_only:
    (out / "bench_config.json").write_text(json.dumps({"bench": bc, "seeds": seeds, "k": k, "groups": a.groups,
                                                       "respacing": a.respacing, "deterministic": a.deterministic},
                                                      indent=1))
    from agentic_humanoids.motiongen.api import generate_motion, load_models

    det = {"generation": {"deterministic": {"xla": True, "torch": False}}} if a.deterministic else None
    t = time.time()
    models = load_models(det)
    print(json.dumps({"load_s": round(time.time() - t, 1), "cells": len(cells), "seeds": seeds}), flush=True)
    cfg = {"cache": {"dir": str(out / "cache")}, "generation": {"out_dir": str(out / "requests")}}
    if a.deterministic:
        cfg["generation"]["deterministic"] = {"xla": True, "torch": False}
    n_new = 0
    for seed in seeds:
        for c in cells:
            if (c.cell_id, seed) in done:
                continue
            if a.max_requests is not None and n_new >= a.max_requests:
                break
            sampling = dict(bc.get("sampling") or {})
            if a.respacing:
                sampling["respacing"] = a.respacing
            req = {"request_id": f"{c.cell_id}_s{seed}", "skill_id": c.skill_id, "seed": seed, "num_candidates": k,
                   "options": {"mode": "cache_first", "sampling": sampling},
                   "target": {"position": list(c.target), "frame": "robot_base", "frame_pose_world": {"pos": [0, 0, 0]}}}
            t = time.time()
            r = generate_motion(req, models=models, cfg=cfg)
            row = result_row(c, seed, r, time.time() - t, k, sampling.get("respacing"))
            new = not res_p.exists()
            with open(res_p, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=ROW_FIELDS)
                if new:
                    w.writeheader()
                w.writerow(row)
            n_new += 1
            print(json.dumps({k2: row[k2] for k2 in ("cell_id", "seed", "state", "error_code", "source", "n_valid",
                                                     "err_pre_ik_sel_m", "err_post_ik_sel_m", "total_s", "wall_s")}),
                  flush=True)
rows = read_rows(res_p)
for d in a.merge or []:
    rows += read_rows(Path(d) / "results.csv")
s = summarize(rows)
(out / "summary.json").write_text(json.dumps(s, indent=1))
(out / "summary.md").write_text(summary_markdown(s, "Generation benchmark (issue 049)", out.as_posix()))
print("summary", json.dumps({k2: s[k2] for k2 in ("n_requests", "n_succeeded", "success_rate_2cm")}), flush=True)
