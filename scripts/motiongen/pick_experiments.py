#!/usr/bin/env python3
"""Pick generation experiments (issues 038/039/040) in ONE warm trajgen process (one GPU): calibration probe, benchmark
grid through API-1 (``motiongen.api.generate_motion``), pick motion bank build + bank_only evaluation.

  scripts/remote/clifford/run_job.sh 3 logs/pick_experiments.log .envs/trajgen/bin/python \
      scripts/motiongen/pick_experiments.py --out runs/motiongen/pick/v1 --stages calib,bench,bank,bank_eval

Stages (each resumable: finished rows in <out>/<stage>/rows.jsonl are not redone):

* ``calib``: per profile (side_stand, top_stand, ground; side_approach uses the shipped-data fit) the candidate pipeline
  (no IK) at probe hint points with the IDENTITY map; records the right_rubber_hand position at each candidate's contact
  frame (robot_base, sole at z = 0) and fits ``hand = A hint + b`` with unit forward/lateral slope and an affine height
  (slope clamped to >= ``--min-height-slope``), written to ``configs/motiongen/calib_pick_<profile>.yaml`` (``--write``).
* ``bench``: the grid of ``configs/motiongen/pick_bench.yaml`` per skill/variant through ``generate_motion`` (live,
  K candidates, one seed): state, error, per-candidate pre/post-IK contact error, gates, grasp class, stage timings.
  Out-of-workspace cells are listed separately (answered by the 037 gate in milliseconds).
* ``bank``: harvest the selected motion of every SUCCEEDED bench request into ``runs/motiongen/bank_pick/<version>``.
* ``bank_eval``: ``mode = bank_only`` requests 3 cm away from each bank entry (and their mirror image): latency + error.

Writes ``<out>/summary.json`` (per-skill numbers used by internal/results/phase1_M2A_pick_completed.md).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--stages", default="calib,bench,bank,bank_eval")
ap.add_argument("--grid", default="configs/motiongen/pick_bench.yaml")
ap.add_argument("--k", type=int, default=8)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--write", action="store_true", help="calib: write configs/motiongen/calib_pick_<profile>.yaml")
ap.add_argument("--min-height-slope", type=float, default=0.2)
ap.add_argument("--only", default=None, help="bench: comma list of grid group names to run")
a = ap.parse_args()

import yaml  # noqa: E402

from agentic_humanoids.motiongen.config import repo_root, resolve_path  # noqa: E402

OUT = resolve_path(a.out)
OUT.mkdir(parents=True, exist_ok=True)
GRID = yaml.safe_load(open(resolve_path(a.grid)))
STAGES = [s.strip() for s in a.stages.split(",") if s.strip()]


def log(*x):
    print(time.strftime("%H:%M:%S"), *x, flush=True)


def rows_of(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.exists() else []


def append(p: Path, row: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as f:
        f.write(json.dumps(row, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")


_MODELS = []


def models():
    if not _MODELS:
        from agentic_humanoids.motiongen.api import load_models

        t0 = time.time()
        _MODELS.append(load_models())
        log(f"models loaded in {time.time() - t0:.1f} s")
    return _MODELS[0]


# ---------------------------------------------------------------------------------------------------------------- calib
def stage_calib() -> dict:
    from agentic_humanoids.motiongen.pick.config import load_pick_config
    from agentic_humanoids.motiongen.pick.pipeline import PickEngine

    rows_p = OUT / "calib" / "rows.jsonl"
    done = {(r["profile"], tuple(r["hint"])) for r in rows_of(rows_p)}
    for prof, spec in GRID["calib"].items():
        pcfg = load_pick_config({"hint_frame": {prof: {"profile": "identity", "calibration_file": None}}})
        eng = PickEngine(base=models().engine, pcfg=pcfg)
        skill = spec["skill"]
        for h in spec["hints"]:
            if (prof, tuple(h)) in done:
                continue
            t0 = time.time()
            run = eng.run(h, skill, a.seed, a.k, profile=prof, params=_sampling(prof))
            for c in run["candidates"]:
                append(rows_p, {"profile": prof, "hint": list(h), "i": c["candidate_index"], "hand": c["hand_pos_robot_base"],
                                "reasons": c["reject_reasons"], "refined": c["refined"],
                                "pelvis_z": c["pelvis_z_contact_m"], "retarget": c["retarget_meta"]})
            log(f"calib {prof} hint {h}: {run['meta']['n_accepted']}/{a.k} accepted, {time.time() - t0:.1f} s")
    return fit_calib(rows_of(rows_p))


def _sampling(prof: str) -> dict:
    from agentic_humanoids.motiongen.config import load_config
    from agentic_humanoids.motiongen.pick.api import pick_sampling_params
    from agentic_humanoids.motiongen.pick.config import load_pick_config
    from agentic_humanoids.schemas.api import MotionRequest

    req = MotionRequest(skill_id="pick_top_table", target={"position": [0.3, -0.15, 0.9]})
    return pick_sampling_params(req, load_config(), prof, load_pick_config())


def fit_calib(rows: list[dict]) -> dict:
    """hand = A hint + b; A = diag(1, 1, s) (unit forward/lateral slope, affine height), least squares on candidates that
    passed the retarget pick-distance filter (all refined ones if fewer than 8)."""
    out = {}
    for prof in sorted({r["profile"] for r in rows}):
        rr = [r for r in rows if r["profile"] == prof and r["refined"]]
        ok = [r for r in rr if "pick_distance_too_far" not in r["reasons"]]
        use = ok if len(ok) >= 8 else rr
        H = np.array([r["hint"] for r in use], float)
        P = np.array([r["hand"] for r in use], float)
        bxy = (P[:, :2] - H[:, :2]).mean(0)
        X = np.c_[H[:, 2], np.ones(len(H))]
        (s, bz), *_ = np.linalg.lstsq(X, P[:, 2], rcond=None)
        s_used = float(max(s, a.min_height_slope))
        bz_used = float((P[:, 2] - s_used * H[:, 2]).mean()) if s_used != s else float(bz)
        A = np.diag([1.0, 1.0, s_used])
        b = np.array([bxy[0], bxy[1], bz_used])
        res = P - (H @ A.T + b)
        # leave-one-hint-out error of the same model
        loo = []
        for hp in {tuple(r["hint"]) for r in use}:
            tr = np.array([tuple(r["hint"]) != hp for r in use])
            if tr.sum() < 3 or len({tuple(x) for x in H[tr]}) < 2:
                continue
            bxy_ = (P[tr, :2] - H[tr, :2]).mean(0)
            (s_, bz_), *_ = np.linalg.lstsq(X[tr], P[tr, 2], rcond=None)
            s_ = max(s_, a.min_height_slope)
            bz_ = float((P[tr, 2] - s_ * H[tr, 2]).mean())
            pred = np.c_[H[~tr, :2] + bxy_, s_ * H[~tr, 2] + bz_]
            loo += list(np.linalg.norm(P[~tr] - pred, axis=1))
        out[prof] = {"n": len(use), "n_refined": len(rr), "n_pick_dist_ok": len(ok), "A": A.tolist(), "b": b.round(4).tolist(),
                     "height_slope_fit": round(float(s), 4), "height_slope_used": round(s_used, 4),
                     "rms_m": round(float(np.sqrt((res ** 2).sum(1).mean())), 4),
                     "loo_median_m": round(float(np.median(loo)), 4) if loo else None,
                     "hints": sorted({tuple(r["hint"]) for r in use})}
        log(f"calib fit {prof}: {out[prof]}")
        if a.write:
            p = repo_root() / "configs" / "motiongen" / f"calib_pick_{prof}.yaml"
            p.write_text(
                f"# Provisional hint -> hand calibration for pick profile {prof} (scripts/motiongen/pick_experiments.py calib,\n"
                f"# run {a.out}/calib; K={a.k} seed {a.seed}, {len(out[prof]['hints'])} hint points, identity map; NOT the 031.2 study).\n"
                f"# robot_hand = A @ hint + b (robot_base axes, sole at z=0): unit forward/lateral slope, affine height (fitted slope\n"
                f"# {out[prof]['height_slope_fit']}, used {out[prof]['height_slope_used']}); n={len(use)} candidates, rms {out[prof]['rms_m']} m,\n"
                f"# leave-one-hint-out median {out[prof]['loo_median_m']} m. The arm IK post-pass (130) removes the residual.\n"
                + json.dumps({"A": [[float(v) for v in row] for row in A], "b": [float(v) for v in b.round(4)]}) + "\n")
            log("wrote", p.relative_to(repo_root()))
    (OUT / "calib" / "fit.json").write_text(json.dumps(out, indent=1))
    return out


# ---------------------------------------------------------------------------------------------------------------- bench
def _req(rid: str, skill: str, target, variant: str | None, mode: str = "live") -> dict:
    opts = {"mode": mode, "out_dir": str(OUT / "requests")}
    if variant:
        opts["variant"] = variant
    return {"request_id": rid, "skill_id": skill, "seed": a.seed, "num_candidates": a.k, "options": opts,
            "target": {"position": [float(v) for v in target], "frame": "robot_base", "frame_pose_world": {"pos": [0, 0, 0]}}}


def _row(group: str, skill: str, variant: str | None, target, res, kind: str) -> dict:
    ex = res.provenance.extra or {}
    cands = []
    for c in res.candidates:
        mt = c.metrics or {}
        g = mt.get("grasp") or {}
        cands.append({"i": c.index, "valid": c.valid, "reasons": c.rejection_reasons,
                      "pre_ik_m": mt.get("contact_error_pre_ik_m"), "post_ik_m": mt.get("contact_error_m"),
                      "ik_status": (mt.get("ik") or {}).get("status"), "ik_delta_m": mt.get("ik_correction_m"),
                      "pipeline_warn": mt.get("pipeline_warnings"), "validation_errors": mt.get("validation_errors"),
                      "top": g.get("top"), "palm_z": g.get("palm_z"), "fingers_z": g.get("fingers_z"),
                      "approach_z": g.get("approach_z"), "lift_m": g.get("lift_m"),
                      "pelvis_z_contact": g.get("pelvis_z_contact"), "retarget": mt.get("retarget")})
    sel = res.selected_index
    return {"group": group, "skill": skill, "variant_req": variant, "kind": kind, "target": [float(v) for v in target],
            "state": res.state.value, "error": None if res.error is None else res.error.code.value,
            "error_detail": None if res.error is None else res.error.detail, "variant": ex.get("variant"),
            "profile": ex.get("profile"), "arm": ex.get("arm"), "selected": sel, "motion_path": res.motion_path,
            "total_s": res.timings.total_s if res.timings else None, "stage_timings": ex.get("stage_timings"),
            "reach": ex.get("reachability"), "candidates": cands, "source": ex.get("source")}


def stage_bench() -> list[dict]:
    from agentic_humanoids.motiongen.api import generate_motion

    rows_p = OUT / "bench" / "rows.jsonl"
    done = {(r["group"], tuple(r["target"]), r["kind"]) for r in rows_of(rows_p)}
    only = set(a.only.split(",")) if a.only else None
    for grp, spec in GRID["bench"].items():
        if only and grp not in only:
            continue
        for kind, key in (("reachable", "targets"), ("out_of_workspace", "out_of_workspace")):
            for i, t in enumerate(spec.get(key) or []):
                if (grp, tuple(float(v) for v in t), kind) in done:
                    continue
                rid = f"{grp}-{kind[:3]}-{i:02d}"
                t0 = time.time()
                res = generate_motion(_req(rid, spec["skill"], t, spec.get("variant")), models=models())
                row = _row(grp, spec["skill"], spec.get("variant"), t, res, kind)
                row["wall_s"] = time.time() - t0
                append(rows_p, row)
                pre = [c["pre_ik_m"] for c in row["candidates"] if c["pre_ik_m"] is not None]
                log(f"bench {grp} {kind} {t}: {row['state']} {row['error'] or ''} sel={row['selected']} "
                    f"valid={sum(c['valid'] for c in row['candidates'])}/{len(row['candidates'])} "
                    f"pre_ik_min={min(pre) if pre else None} {row['wall_s']:.1f} s")
    return rows_of(rows_p)


# ----------------------------------------------------------------------------------------------------------------- bank
def stage_bank(rows: list[dict]) -> dict:
    from agentic_humanoids.motiongen.ik.mirror import mirror_motion
    from agentic_humanoids.motiongen.pick.api import bank_for
    from agentic_humanoids.schemas import load_npz

    bank = bank_for()
    n = 0
    for r in rows:
        if r["state"] != "SUCCEEDED" or r["kind"] != "reachable":
            continue
        m = load_npz(repo_root() / r["motion_path"])            # world == robot_base (identity robot pose in the bench)
        tgt = np.asarray(r["target"], float)
        if r["arm"] == "left":
            m = mirror_motion(m)
            tgt = tgt * np.array([1.0, -1.0, 1.0])
        bank.add(m, f"{r['skill']}:{r['profile']}", r["variant"], tgt,
                 meta={"source_request": r["motion_path"], "arm_generated": r["arm"]})
        n += 1
    p = bank.save()
    log(f"bank: {n} entries -> {p.relative_to(repo_root())}")
    return {"n_entries": n, "index": str(p.relative_to(repo_root()))}


def stage_bank_eval() -> list[dict]:
    from agentic_humanoids.motiongen.api import generate_motion
    from agentic_humanoids.motiongen.pick.api import bank_for

    rows_p = OUT / "bank_eval" / "rows.jsonl"
    if rows_p.exists():
        rows_p.unlink()
    off = np.array(GRID.get("bank_eval_offset_m", [0.02, -0.02, 0.02]))
    for j, e in enumerate(bank_for().index["entries"]):
        skill, prof = e["skill_id"].split(":")
        var = {v: k for k, v in __import__("agentic_humanoids.motiongen.pick.config", fromlist=["x"]).load_pick_config()[
            "skills"][skill]["variants"].items()}[prof]
        for side, sign in (("right", 1.0), ("left", -1.0)):
            t = (np.asarray(e["target_rb"], float) + off) * np.array([1.0, sign, 1.0])
            t0 = time.time()
            res = generate_motion(_req(f"bank-{j:02d}-{side}", skill, t, var, mode="bank_only"))
            ex = res.provenance.extra or {}
            c = res.candidates[0] if res.candidates else None
            row = {"entry": e["id"], "skill": skill, "profile": prof, "side": side, "target": t.tolist(),
                   "state": res.state.value, "error": None if res.error is None else res.error.code.value,
                   "latency_s": time.time() - t0, "bank_distance_m": ex.get("bank_distance_m"),
                   "contact_error_mm": None if c is None else c.ee_error_mm,
                   "reasons": None if c is None else c.rejection_reasons}
            append(rows_p, row)
            log(f"bank_eval {e['id']} {side}: {row['state']} {row['error'] or ''} err={row['contact_error_mm']} mm "
                f"{row['latency_s']:.3f} s")
    return rows_of(rows_p)


# -------------------------------------------------------------------------------------------------------------- summary
def summarize(calib: dict | None, rows: list[dict], bank_rows: list[dict]) -> dict:
    def q(v, p):
        v = [x for x in v if x is not None]
        return None if not v else round(float(np.percentile(v, p)), 4)

    out: dict = {"k": a.k, "seed": a.seed, "calib": calib, "groups": {}}
    for grp in GRID["bench"]:
        rr = [r for r in rows if r["group"] == grp]
        reach = [r for r in rr if r["kind"] == "reachable"]
        oow = [r for r in rr if r["kind"] == "out_of_workspace"]
        ok = [r for r in reach if r["state"] == "SUCCEEDED"]
        cands = [c for r in reach for c in r["candidates"]]
        sel = [r["candidates"][[c["i"] for c in r["candidates"]].index(r["selected"])] for r in ok]
        st = [r["stage_timings"] or {} for r in reach if r["candidates"]]
        out["groups"][grp] = {
            "skill": GRID["bench"][grp]["skill"], "variant": GRID["bench"][grp].get("variant"),
            "n_reachable_requests": len(reach), "n_succeeded": len(ok),
            "errors": sorted({r["error"] for r in reach if r["error"]}),
            "error_counts": {e: sum(r["error"] == e for r in reach) for e in {r["error"] for r in reach if r["error"]}},
            "unexpected_unreachable": [r["target"] for r in reach if r["error"] == "TARGET_UNREACHABLE"],
            "n_candidates": len(cands), "n_valid_candidates": sum(c["valid"] for c in cands),
            "retarget_reject_counts": _count([x for c in cands for x in (c["reasons"] or [])]),
            "sel_pre_ik_mm": {"median": q([1e3 * c["pre_ik_m"] for c in sel], 50), "p90": q([1e3 * c["pre_ik_m"] for c in sel], 90),
                              "max": q([1e3 * c["pre_ik_m"] for c in sel], 100)},
            "sel_post_ik_mm": {"median": q([1e3 * c["post_ik_m"] for c in sel], 50),
                               "max": q([1e3 * c["post_ik_m"] for c in sel], 100)},
            "all_pre_ik_mm_median": q([1e3 * c["pre_ik_m"] for c in cands if c["pre_ik_m"] is not None], 50),
            "best_of_k_pre_ik_mm_median": q([min(1e3 * c["pre_ik_m"] for c in r["candidates"] if c["pre_ik_m"] is not None)
                                             for r in reach if any(c["pre_ik_m"] is not None for c in r["candidates"])], 50),
            "total_s": {"median": q([r["total_s"] for r in reach if r["candidates"]], 50),
                        "max": q([r["total_s"] for r in reach if r["candidates"]], 100)},
            "stage_s_median": {k: q([s.get(k) for s in st], 50) for k in ("sample_s", "retarget_s", "refine_s", "import_s",
                                                                          "ik_s", "validate_s", "rank_ms", "save_s")},
            "top_candidates": sum(bool(c["top"]) for c in cands), "top_and_filters_ok": sum(
                bool(c["top"]) and not [x for x in (c["reasons"] or []) if not x.startswith("grasp:")
                                        and x != "hand_error_exceeds_max"] for c in cands),
            "pelvis_z_contact_median": q([c["pelvis_z_contact"] for c in cands], 50),
            "lift_m_median_selected": q([c["lift_m"] for c in sel], 50),
            "out_of_workspace": [{"target": r["target"], "error": r["error"],
                                  "reason": (r["error_detail"] or {}).get("reason"),
                                  "ms": None if r["total_s"] is None else round(1000 * r["total_s"], 2)} for r in oow],
        }
    if bank_rows:
        lat = [r["latency_s"] for r in bank_rows]
        out["bank_eval"] = {"n": len(bank_rows), "n_succeeded": sum(r["state"] == "SUCCEEDED" for r in bank_rows),
                            "latency_s_median": q(lat, 50), "latency_s_max": q(lat, 100),
                            "contact_error_mm_max": q([r["contact_error_mm"] for r in bank_rows], 100),
                            "errors": _count([r["error"] for r in bank_rows if r["error"]])}
    (OUT / "summary.json").write_text(json.dumps(out, indent=1, default=str))
    log("summary ->", (OUT / "summary.json").relative_to(repo_root()))
    return out


def _count(xs):
    d: dict = {}
    for x in xs:
        d[x] = d.get(x, 0) + 1
    return dict(sorted(d.items(), key=lambda kv: -kv[1]))


if __name__ == "__main__":
    os.environ.setdefault("AH_BLAS_THREADS", "1")
    calib = stage_calib() if "calib" in STAGES else (json.loads((OUT / "calib" / "fit.json").read_text())
                                                     if (OUT / "calib" / "fit.json").exists() else None)
    rows = stage_bench() if "bench" in STAGES else rows_of(OUT / "bench" / "rows.jsonl")
    if "bank" in STAGES:
        stage_bank(rows)
    brows = stage_bank_eval() if "bank_eval" in STAGES else rows_of(OUT / "bank_eval" / "rows.jsonl")
    summarize(calib, rows, brows)
    sys.exit(0)
