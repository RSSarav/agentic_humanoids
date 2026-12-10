#!/usr/bin/env python3
"""Issue 031.2: where does DreamControl's target hint put the robot hand? Grid sweep, map fit, held-out A/B, report.

  # GPU (trajgen env, one warm process per shard; resumable: finished requests in <out>/<stage>/rows_<profile>.jsonl are skipped)
  scripts/remote/clifford/run_job.sh <gpu> logs/calib_sweep_a.log .envs/trajgen/bin/python scripts/motiongen/calib_study.py \
      --stages sweep --profiles press_button_stand press_button
  # CPU (any env): fit every model, cross-validate by hint, compare with the baseline calibration, write the set
  .envs/sonic/bin/python scripts/motiongen/calib_study.py --stages fit --write
  # GPU: held-out A/B through generate_motion (baseline calibration vs the new set), then the report (CPU)
  scripts/remote/clifford/run_job.sh <gpu> logs/calib_validate.log .envs/trajgen/bin/python scripts/motiongen/calib_study.py \
      --stages validate --profiles press_button_stand
  .envs/sonic/bin/python scripts/motiongen/calib_study.py --stages report --results internal/results/phase1_M2A_calibration.md

Study definition (grids, seeds, K, validation targets, fit settings, baseline): ``configs/motiongen/hint_calibration.yaml``
section ``study``; the fitted maps go to its ``maps`` section (``--write``). The set's ``press_button`` map is the walk-up
default (``motiongen.yaml`` ``hint_frame.per_skill.press_button``; ``motiongen.calibration.default_keys``), so a
``--write`` changes the live walk-up map at once: clear the ``press_button`` cache entries after re-fitting (the config
hash covers ``motiongen.yaml``, not the set file's bytes). Every other key is opt-in (``motiongen.calibration``).

"Current calibration" = ``study.baseline``: config overrides merged over ``motiongen.yaml`` / ``pick.yaml`` that restore
the defaults the recorded run was made with (v1: the R2 walk-up offset and the stand's upstream guide schedule, before
the code freeze changed both), so re-running a stage reproduces the run. It sets the sweep's hints, the fit's current
map, the validate stage's ``current`` arm and the pinned sampling of every stage. An empty or missing baseline means
today's defaults (a new study).

Stages:

* ``sweep``: for every 037-reachable grid TARGET and seed, one live API-1 request (``generate_motion``, baseline
  calibration, IK on, sampling pinned to the baseline's effective defaults at start). The raw engine output is captured
  (thin proxy, library unchanged), so each candidate row has: the hint (robot axes), the hand after retarget
  (``hand_retarget``, before refine), after refine (``hand_refined``), on the imported 29-DoF motion (``contact_pre_ik``,
  what the 130 IK corrects), the pipeline reject reasons, the API gates, the IK correction size and the post-IK error.
* ``fit``: per profile, ``hand = f(hint)`` for every model of :mod:`agentic_humanoids.motiongen.calibration`, leave-one-hint-
  out errors (per sample, and of the per-hint mean), residual RMS / per-axis sd, seed spread, rejection rate, and the
  baseline calibration's error on the same samples; model choice = lowest CV error among usable inverses (simplest within
  ``tie_m``). ``--write`` stores the chosen maps in the calibration set. Optional ``--external`` result dirs (e.g. the 049
  benchmark) are predicted out of sample.
* ``validate``: held-out targets x {current (= baseline), new} with the same seed and K, live, IK on.
* ``report``: ``<out>/report.md`` + scatter plots; ``--results <md>`` also writes the results document.

``main(argv, models=...)`` accepts injected warm models (tests pass CPU fakes).
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

SOFT = {"hand_error_exceeds_max"}      # pipeline reasons that do not exclude a candidate from the regression
#: API-1 gate reasons that are not pipeline (generation) rejections: IK, 043/044 validation, post-IK error, grasp class
_GATES = ("ik:", "validation:", "contact_error_exceeds_max", "grasp:")


def log(*x: Any) -> None:
    print(time.strftime("%H:%M:%S"), *x, flush=True)


def rows_of(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.exists() else []


def stage_rows(out: Path, stage: str) -> list[dict]:
    """All rows of a stage (one ``rows_<profile>.jsonl`` per profile, so concurrent shards never share a file)."""
    return [r for p in sorted((out / stage).glob("rows_*.jsonl")) for r in rows_of(p)]


def _rows_path(out: Path, stage: str, key: str, tag: str | None = None) -> Path:
    return out / stage / f"rows_{key.replace(':', '_')}{'_' + tag if tag else ''}.jsonl"


def append(p: Path, row: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as f:
        f.write(json.dumps(row, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")


class _Capture:
    """Proxy for an engine: delegates everything, remembers the last ``run(...)`` output (raw candidates)."""

    def __init__(self, inner: Any):
        self.inner = inner
        self.last: dict | None = None

    def __getattr__(self, k: str) -> Any:
        return getattr(self.inner, k)

    def run(self, *a: Any, **kw: Any) -> Any:
        self.last = None
        out = self.inner.run(*a, **kw)
        self.last = out
        return out


def _f3(v: Any) -> list[float] | None:
    return None if v is None else [round(float(x), 5) for x in np.asarray(v, float).reshape(3)]


def grid_targets(g: dict) -> list[list[float]]:
    """Grid cells (robot_base targets) of one study grid.

    Example:
        >>> grid_targets({"x": [0.3], "y": [-0.1, 0.0], "z": [1.0]})
        [[0.3, -0.1, 1.0], [0.3, 0.0, 1.0]]
    """
    return [[float(a), float(b), float(c)] for a, b, c in itertools.product(g["x"], g["y"], g["z"])]


def _req(rid: str, g: dict, target: list[float], seed: int, k: int, out_dir: Path, sampling: dict) -> dict:
    opts = {"mode": "live", "out_dir": str(out_dir), "sampling": sampling}
    if g.get("variant"):
        opts["variant"] = g["variant"]
    return {"request_id": rid, "skill_id": g["skill"], "seed": int(seed), "num_candidates": int(k), "options": opts,
            "target": {"position": [float(v) for v in target], "frame": "robot_base", "frame_pose_world": {"pos": [0, 0, 0]}}}


def baseline_cfg(study: dict | None) -> tuple[dict | None, dict | None]:
    """``(motiongen overrides, pick overrides)`` of the study's baseline (``study.baseline.{motiongen, pick}``: the
    "current calibration" of the recorded run, merged over today's configs); ``None`` = today's default.

    Example:
        >>> mg, pk = baseline_cfg({"baseline": {"motiongen": {"hint_frame": {"per_skill": {"press_button": {
        ...     "profile": "identity", "offset_xyz": [-0.08, -0.013, 0.172]}}}}}})
        >>> mg["hint_frame"]["per_skill"]["press_button"]["offset_xyz"], pk
        ([-0.08, -0.013, 0.172], None)
        >>> baseline_cfg({"baseline": {}}), baseline_cfg(None)
        ((None, None), (None, None))
    """
    import copy

    b = (study or {}).get("baseline") or {}
    return copy.deepcopy(b.get("motiongen")) or None, copy.deepcopy(b.get("pick")) or None


def _baseline_api_cfg(study: dict | None) -> dict | None:
    """``cfg`` for the baseline arm's ``generate_motion`` calls: the motiongen overrides plus a ``study_baseline``
    block (read by nothing; it puts the pick overrides into the hash too), so those rows carry their own config_hash."""
    mg, pk = baseline_cfg(study)
    if mg is None and pk is None:
        return None
    return {**(mg or {}), "study_baseline": {"motiongen": mg or {}, "pick": pk or {}}}


def _baseline_models(models: Any, study: dict | None) -> Any:
    """``LoadedModels`` whose engines use the study's baseline (warm sampler / retargeter shared with ``models``); without
    a baseline, ``models``' own engines."""
    from agentic_humanoids.motiongen.api import LoadedModels
    from agentic_humanoids.motiongen.calibration import _shared_button_engine
    from agentic_humanoids.motiongen.pick.config import load_pick_config
    from agentic_humanoids.motiongen.pick.pipeline import PickEngine

    mg, pk = baseline_cfg(study)
    if mg is None and pk is None:
        eng, peng = models.engine, getattr(models, "pick_engine", None) or PickEngine(base=models.engine)
    else:
        eng = _shared_button_engine(models.engine, mg) if mg else models.engine
        peng = PickEngine(base=eng, pcfg=load_pick_config(pk))
    return LoadedModels(engine=eng, load_s=getattr(models, "load_s", 0.0), pick_engine=peng,
                        determinism=getattr(models, "determinism", {}))


def _pinned_sampling(key: str, g: dict, study: dict | None = None) -> dict:
    """Effective sampling options of the request path at start, under the study's baseline (pinned, so a concurrent
    default change cannot switch settings in the middle of the sweep, and a re-run uses the recorded settings)."""
    from agentic_humanoids.motiongen.api import _sampling_params
    from agentic_humanoids.motiongen.config import load_config
    from agentic_humanoids.schemas.api import MotionRequest

    mg, pk = baseline_cfg(study)
    cfg = load_config(mg)
    req = MotionRequest(skill_id=g["skill"], target={"position": [0.3, -0.15, 1.0]})
    if key.startswith("pick:"):
        from agentic_humanoids.motiongen.pick.api import pick_sampling_params
        from agentic_humanoids.motiongen.pick.config import load_pick_config

        return pick_sampling_params(req, cfg, key.split(":", 1)[1], load_pick_config(pk))
    return _sampling_params(req, cfg, g["skill"])


def _row(key: str, g: dict, target: list[float], seed: int, res: Any, raw: dict | None, arm: str | None = None) -> dict:
    from agentic_humanoids.motiongen.hint_frame import ROT_MAT

    ex = (res.provenance.extra or {}) if res.provenance else {}
    hint_hml = (ex.get("hint") or {}).get("hml3d")
    rc = {int(c["candidate_index"]): c for c in (raw or {}).get("candidates", [])}
    cands = []
    for c in res.candidates or []:
        mt = c.metrics or {}
        r = rc.get(int(c.index), {})
        gz = float(r.get("ground_offset_m", 0.035))
        hr = r.get("hit_pos_retarget")
        ik = mt.get("ik") or {}
        cands.append({"i": int(c.index), "valid": bool(c.valid), "gate_reasons": list(c.rejection_reasons or []),
                      "pipeline_reasons": list(r.get("reject_reasons") or []) if r else None,
                      "refined": mt.get("refined"), "contact_frame": mt.get("contact_frame"),
                      "hand_retarget": None if hr is None else _f3(np.asarray(hr, float) + [0.0, 0.0, gz]),
                      "hand_refined": _f3(r.get("hand_pos_robot_base")) if r else None,
                      "contact_pre_ik": mt.get("contact_point_pre_ik_rb"), "pre_ik_m": mt.get("contact_error_pre_ik_m"),
                      "ik_status": ik.get("status"), "ik_delta_m": mt.get("ik_correction_m"),
                      "ik_max_abs_correction_rad": ik.get("max_abs_correction_rad"), "post_ik_m": mt.get("contact_error_m")})
    return {"key": key, "arm": arm, "skill": g["skill"], "variant_req": g.get("variant"), "target": target, "seed": int(seed),
            "state": res.state.value, "error": None if res.error is None else res.error.code.value,
            "error_reason": None if res.error is None else (res.error.detail or {}).get("reason"),
            "selected": res.selected_index, "profile": ex.get("profile"), "variant": ex.get("variant"),
            "hint_hml": hint_hml, "hint_robot": None if hint_hml is None else _f3(ROT_MAT @ np.asarray(hint_hml, float)),
            "sampling": ex.get("sampling"), "config_hash": res.provenance.config_hash if res.provenance else None,
            "total_s": res.timings.total_s if res.timings else None, "stage_timings": ex.get("stage_timings"),
            "cands": cands}


# ------------------------------------------------------------------------------------------------------------- sweep
def stage_sweep(a: argparse.Namespace, study: dict, out: Path, models: Any) -> None:
    """Main grid through API-1 with the BASELINE calibration (``study.baseline``): the hints of a re-run are the
    recorded run's hints, whatever today's default maps are."""
    from agentic_humanoids.motiongen.api import LoadedModels, generate_motion

    done = {(r["key"], tuple(r["target"]), r["seed"]) for r in stage_rows(out, "sweep")}
    bm = _baseline_models(models, study)
    api_cfg = _baseline_api_cfg(study)
    cap = _Capture(bm.engine)
    pcap = _Capture(bm.pick_engine)
    lm = LoadedModels(engine=cap, load_s=bm.load_s, pick_engine=pcap, determinism=bm.determinism)
    k = int(a.k or study["k"])
    seeds = a.seeds if a.seeds is not None else study["seeds"]
    for key in a.profiles:
        g = study["grids"][key]
        sampling = _pinned_sampling(key, g, study)
        log(f"sweep {key}: {len(grid_targets(g))} cells x seeds {seeds}, K={k}, sampling {sampling}")
        for target in grid_targets(g)[: a.max_cells]:
            for seed in seeds:
                if (key, tuple(target), int(seed)) in done:
                    continue
                rid = f"{key.replace(':', '_')}_x{target[0]:.2f}_y{target[1]:+.2f}_z{target[2]:.2f}_s{seed}"
                t0 = time.time()
                res = generate_motion(_req(rid, g, target, seed, k, out / "sweep" / "requests", sampling), models=lm,
                                      cfg=api_cfg)
                raw = (pcap if key.startswith("pick:") else cap).last
                row = _row(key, g, target, int(seed), res, raw)
                append(_rows_path(out, "sweep", key, a.tag), row)
                pre = [c["pre_ik_m"] for c in row["cands"] if c["pre_ik_m"] is not None]
                log(f"{rid}: {row['state']} {row['error'] or ''} {time.time() - t0:.1f} s; pre-IK median "
                    f"{np.median(pre) if pre else float('nan'):.3f} m")


# -------------------------------------------------------------------------------------------------------------- wide
def _identity_engines(models: Any, key: str, study: dict | None = None):
    """(engine, kind) whose hint map for ``key`` is the identity (hint = requested point), on top of the study's
    baseline, sharing the warm models."""
    from agentic_humanoids.motiongen.calibration import _shared_button_engine
    from agentic_humanoids.motiongen.config import _merge, load_config
    from agentic_humanoids.motiongen.pick.config import load_pick_config
    from agentic_humanoids.motiongen.pick.pipeline import PickEngine

    mg, pk = baseline_cfg(study)
    ident = {"profile": "identity", "scale_xy": 1.0, "scale_z": 1.0, "offset_xyz": [0.0, 0.0, 0.0]}
    if key.startswith("pick:"):
        prof = key.split(":", 1)[1]
        return PickEngine(base=models.engine, cfg=load_config(mg) if mg else None,
                          pcfg=load_pick_config(_merge(pk or {}, {"hint_frame": {prof: ident}}))), "pick"
    return _shared_button_engine(models.engine, _merge(mg or {}, {"hint_frame": {"per_skill": {key: ident}}})), "button"


def stage_wide(a: argparse.Namespace, study: dict, out: Path, models: Any) -> None:
    """Hint-space grid (identity map, engine level: no 037 gate, no IK), so the fit covers the hints an inverse map
    would request; each candidate is imported with the API's own converter for the contact point."""
    from agentic_humanoids.motiongen.convert import candidate_to_motion, ee_contact_point
    from agentic_humanoids.motiongen.hint_frame import ROT_MAT
    from agentic_humanoids.motiongen.pick.convert import pick_candidate_to_motion
    from agentic_humanoids.motiongen.profiles import bundle_for

    done = {(r["key"], tuple(r["hint_robot"]), r["seed"]) for r in stage_rows(out, "wide")}
    k = int(a.k or study["k"])
    for key in a.profiles:
        w = (study.get("wide") or {}).get(key)
        if not w:
            continue
        g = study["grids"][key]
        sampling = _pinned_sampling(key, g, study)
        eng, kind = _identity_engines(models, key, study)
        seeds = a.seeds if a.seeds is not None else w.get("seeds", [0])
        log(f"wide {key}: {len(grid_targets(w))} hints x seeds {seeds}, K={k}")
        for hint in grid_targets(w)[: a.max_cells]:
            for seed in seeds:
                if (key, tuple(round(v, 5) for v in hint), int(seed)) in done:
                    continue
                t0 = time.time()
                if kind == "pick":
                    run = eng.run(hint, g["skill"], int(seed), k, profile=key.split(":", 1)[1], params=sampling)
                    to_motion = pick_candidate_to_motion
                else:
                    run = eng.run(hint, "robot_base", bundle_for(g["skill"])[1].variant, int(seed), k, params=sampling)
                    to_motion = candidate_to_motion
                hint_hml = run["meta"]["hint"]["hml3d"]
                cands = []
                for c in run["candidates"]:
                    try:
                        pre = _f3(ee_contact_point(to_motion(c, run_validation=False)))
                    except Exception as exc:  # noqa: BLE001 - recorded, the candidate is excluded
                        pre = None
                        c["reject_reasons"] = list(c["reject_reasons"]) + [f"import_failed:{type(exc).__name__}"]
                    hr = c.get("hit_pos_retarget")
                    cands.append({"i": int(c["candidate_index"]), "valid": None, "gate_reasons": [],
                                  "pipeline_reasons": list(c["reject_reasons"]), "refined": bool(c["refined"]),
                                  "contact_frame": int(c["contact_frame"]),
                                  "hand_retarget": None if hr is None else _f3(np.asarray(hr, float) + [0, 0, c["ground_offset_m"]]),
                                  "hand_refined": _f3(c["hand_pos_robot_base"]), "contact_pre_ik": pre, "pre_ik_m": None,
                                  "ik_status": None, "ik_delta_m": None, "ik_max_abs_correction_rad": None, "post_ik_m": None})
                row = {"key": key, "grid": "wide", "arm": None, "skill": g["skill"], "target": None, "seed": int(seed),
                       "state": "GENERATED", "error": None, "selected": None, "hint_hml": hint_hml,
                       "hint_robot": _f3(ROT_MAT @ np.asarray(hint_hml, float)), "sampling": run["meta"].get("sampling"),
                       "total_s": time.time() - t0, "stage_timings": {kk: v for kk, v in run["timings"].items()
                                                                       if isinstance(v, (int, float))}, "cands": cands}
                append(_rows_path(out, "wide", key, a.tag), row)
                n_ok = sum(not [x for x in c["pipeline_reasons"] if x not in SOFT] for c in cands)
                log(f"wide {key} hint {hint} s{seed}: {n_ok}/{len(cands)} usable, {row['total_s']:.1f} s")


# ----------------------------------------------------------------------------------------------------------- fit
def _current_map(key: str, study: dict | None = None):
    """The baseline calibration of ``key`` (``study.baseline`` over today's configs; today's default without one) as a
    CalibMap (hint = M target + c  <=>  hand = M^-1 hint - M^-1 c).

    Example:
        >>> st = {"baseline": {"motiongen": {"hint_frame": {"per_skill": {"press_button": {
        ...     "profile": "identity", "offset_xyz": [-0.08, -0.013, 0.172]}}}}}}
        >>> m = _current_map("press_button", st); m.model, m.b.round(3).tolist()
        ('current:identity', [0.08, 0.013, -0.172])
    """
    from agentic_humanoids.motiongen.calibration import CalibMap
    from agentic_humanoids.motiongen.config import load_config
    from agentic_humanoids.motiongen.hint_frame import _map

    mg, pk = baseline_cfg(study)
    if key.startswith("pick:"):
        from agentic_humanoids.motiongen.pick.config import hint_cfg, load_pick_config, pick_motiongen_cfg

        M, c, prof = _map(hint_cfg(pick_motiongen_cfg(load_config(mg), load_pick_config(pk)), key.split(":", 1)[1]), None)
    else:
        M, c, prof = _map(load_config(mg), key)
    Minv = np.linalg.inv(M)
    return CalibMap(f"current:{prof}", Minv, -Minv @ c)


def _samples(rows: list[dict], target_field: str) -> dict[str, Any]:
    """Arrays for the regression (usable candidates) and the counts for the rejection statistics."""
    H, P, T, grp, sd, pre_all, delta, sel_pre, sel_delta = [], [], [], [], [], [], [], [], []
    n_c = n_used = 0
    reasons: dict[str, int] = {}
    ik_status: dict[str, int] = {}
    for r in rows:
        if r["hint_robot"] is None or not r["cands"]:
            continue
        for c in r["cands"]:
            n_c += 1
            hard = [x for x in (c["pipeline_reasons"] or []) if x not in SOFT]
            for x in (c["pipeline_reasons"] or []) + [x for x in c["gate_reasons"] if x.startswith(("ik:", "validation"))]:
                reasons[x.split(":")[0] if x.startswith("refine_failed") else x] = reasons.get(x, 0) + 1
            ik_status[str(c["ik_status"])] = ik_status.get(str(c["ik_status"]), 0) + 1
            if c["pre_ik_m"] is not None:
                pre_all.append(c["pre_ik_m"])
            if c["ik_delta_m"] is not None:
                delta.append(c["ik_delta_m"])
            if c["i"] == r["selected"]:
                sel_pre.append(c["pre_ik_m"])
                sel_delta.append(c["ik_delta_m"])
            p = c.get(target_field)
            if hard or p is None:
                continue
            n_used += 1
            H.append(r["hint_robot"])
            P.append(p)
            T.append(r["target"] if r.get("target") is not None else [np.nan] * 3)
            grp.append(tuple(round(float(v), 4) for v in r["hint_robot"]))
            sd.append(r["seed"])
    return {"H": np.array(H, float).reshape(-1, 3), "P": np.array(P, float).reshape(-1, 3),
            "T": np.array(T, float).reshape(-1, 3), "groups": grp, "seeds": sd, "n_candidates": n_c, "n_used": n_used,
            "reasons": reasons, "ik_status": ik_status, "pre_all": pre_all, "delta": delta, "sel_pre": sel_pre,
            "sel_delta": sel_delta}


def _external(dirs: list[str], key: str) -> list[dict]:
    """result.json files of earlier API-1 runs (e.g. the 049 benchmark) as rows (live, right arm, this key's skill)."""
    from agentic_humanoids.motiongen.config import resolve_path
    from agentic_humanoids.motiongen.hint_frame import ROT_MAT

    skill = {"press_button_stand": "press_button_stand", "press_button": "press_button", "pick:side_stand": "pick_side_table",
             "pick:top_stand": "pick_top_table", "pick:ground": "pick_ground"}[key]
    out = []
    for d in dirs:
        for p in sorted(resolve_path(d).glob("**/result.json")):
            r = json.loads(p.read_text())
            pv = r.get("provenance") or {}
            ex = pv.get("extra") or {}
            if pv.get("skill_id") != skill or ex.get("source") != "live" or ex.get("arm") != "right":
                continue
            if key.startswith("pick:") and ex.get("profile") != key.split(":", 1)[1]:
                continue
            hint = (ex.get("hint") or {}).get("hml3d")
            if hint is None:
                continue
            cands = [{"i": c["index"], "pre_ik_m": (c.get("metrics") or {}).get("contact_error_pre_ik_m"),
                      "contact_pre_ik": (c.get("metrics") or {}).get("contact_point_pre_ik_rb"),
                      "pipeline_reasons": [x for x in c.get("rejection_reasons") or [] if not x.startswith(_GATES)],
                      "gate_reasons": c.get("rejection_reasons") or [], "ik_status": ((c.get("metrics") or {}).get("ik") or {}).get("status"),
                      "ik_delta_m": (c.get("metrics") or {}).get("ik_correction_m")} for c in r.get("candidates") or []]
            out.append({"key": key, "target": ex.get("target_robot_base"), "seed": pv.get("seed"), "selected": r.get("selected_index"),
                        "hint_robot": _f3(ROT_MAT @ np.asarray(hint, float)), "cands": cands, "src": str(p.parent.name)})
    return out


def stage_fit(a: argparse.Namespace, study: dict, out: Path, set_path: str) -> dict:
    from agentic_humanoids.motiongen import calibration as cal

    fc = study["fit"]
    field = a.fit_target or fc["target"]
    rows = [r for r in stage_rows(out, "sweep") if r.get("arm") is None]
    wide = [] if a.no_wide else stage_rows(out, "wide")
    res: dict[str, Any] = {"target_field": field, "profiles": {}}
    chosen: dict[str, Any] = {}
    for key in study["grids"]:
        rk = [r for r in rows if r["key"] == key]
        if not rk:
            continue
        rw = [r for r in wide if r["key"] == key]
        unreach = sorted({tuple(r["target"]) for r in rk if r["error"] == "TARGET_UNREACHABLE"})
        rk_ok = [r for r in rk if r["error"] != "TARGET_UNREACHABLE"]
        s = _samples(rk_ok + rw, field)
        sm = _samples(rk_ok, field)          # main grid only: requested targets in the reachable set
        H, P, grp = s["H"], s["P"], s["groups"]
        if len(set(grp)) < 4:
            log(f"fit {key}: only {len(set(grp))} hint points, skipped")
            continue
        cur = _current_map(key, study)
        # the baseline (current) calibration predicts hand = requested target (hint = its inverse at the target), so its
        # error on a main-grid sample is |hand - target| (does not depend on the config at fit time)
        cur_err = np.linalg.norm(sm["T"] - sm["P"], axis=1)
        per = {}
        usable = {}
        cvs = {}
        for m in cal.MODELS + ("height_quadratic",):
            fm = cal.fit_map(H, P, m)
            resid = P - fm.predict(H)
            cv = cvs[m] = cal.group_cv_errors(H, P, grp, m)
            per[m] = {"A": np.round(fm.A, 4).tolist(), "b": np.round(fm.b, 4).tolist(), "c_z2": round(fm.c, 4),
                      "train_rms_m": round(float(np.sqrt((resid ** 2).sum(1).mean())), 4),
                      "train_sd_axis_m": np.round(resid.std(0), 4).tolist(),
                      "loho": {"sample": cal.error_stats(cv["sample"]), "group_mean": cal.error_stats(cv["group_mean"])},
                      "checks": cal.check_map(fm, min_slope=fc["min_slope"], max_slope=fc["max_slope"], max_cond=fc["max_cond"])}
            per[m]["sample"] = per[m]["loho"]["sample"]
            usable[m] = per[m]["checks"]
        pick = cal.select_model(per, usable, tie_m=float(fc["tie_m"]))
        # lack of fit: RMS of per-hint mean residual (bias) vs the noise floor sd/sqrt(n) of those means
        floor = None
        if pick:
            fm = cal.fit_map(H, P, pick)
            g = np.asarray([str(x) for x in grp])
            mres, fl = [], []
            for kk in dict.fromkeys(g.tolist()):
                mm = g == kk
                mres.append(np.linalg.norm((P[mm] - fm.predict(H[mm])).mean(0)))
                fl.append(np.sqrt(((P[mm] - P[mm].mean(0)) ** 2).sum(1).mean() / max(mm.sum(), 1)))
            floor = {"hint_mean_resid_rms_m": round(float(np.sqrt(np.mean(np.square(mres)))), 4),
                     "noise_floor_rms_m": round(float(np.sqrt(np.mean(np.square(fl)))), 4)}
            m_out = cal.CalibMap(pick, fm.A, fm.b, meta={
                "n": int(len(H)), "n_hints": len(set(grp)), "loho_mean_m": per[pick]["sample"]["mean"],
                "loho_p90_m": per[pick]["sample"]["p90"], "loho_hint_mean_m": per[pick]["loho"]["group_mean"]["mean"],
                "train_rms_m": per[pick]["train_rms_m"], "current_err_mean_m": round(float(cur_err.mean()), 4),
                "source": f"{_relpath(out)} ({field})",
                # hints are clipped to the measured hint range (hint_frame), so the inverse never extrapolates
                "hint_clip": None if a.no_clip else {"lo": np.round(H.min(0), 4).tolist(), "hi": np.round(H.max(0), 4).tolist()}})
            chosen[key] = m_out
        hstats = cal.hint_stats(H, P, grp, s["seeds"])
        rej = 1.0 - s["n_used"] / max(s["n_candidates"], 1)
        ext = {}
        if a.external and pick:
            er = _external(a.external, key)
            es = _samples(er, "contact_pre_ik")
            if len(es["H"]):
                ext = {"n": int(len(es["H"])), "n_requests": len(er),
                       "current": cal.error_stats(np.linalg.norm(es["T"] - es["P"], axis=1)),
                       "new": cal.error_stats(np.linalg.norm(chosen[key].predict(es["H"]) - es["P"], axis=1)),
                       "sel_pre_ik_current": cal.error_stats(es["sel_pre"])}
        res["profiles"][key] = {
            "n_requests": len(rk), "unreachable_cells": [list(t) for t in unreach], "n_candidates": s["n_candidates"],
            "n_reachable_requests": len(rk_ok), "n_succeeded": sum(r["state"] == "SUCCEEDED" for r in rk_ok),
            "errors_main": sorted({str(r["error"]) for r in rk_ok if r["error"]}),
            "n_used": s["n_used"], "rejection_rate": round(rej, 4), "reasons": s["reasons"], "ik_status": sm["ik_status"],
            "hint_lo": np.round(H.min(0), 3).tolist(), "hint_hi": np.round(H.max(0), 3).tolist(),
            "hand_lo": np.round(P.min(0), 3).tolist(), "hand_hi": np.round(P.max(0), 3).tolist(),
            "current_map": cur.to_dict(), "current_err": cal.error_stats(cur_err),
            "current_bias_axis_m": np.round((sm["P"] - sm["T"]).mean(0), 4).tolist(),
            "current_map_check_m": round(float(np.abs(cur.predict(sm["H"]) - sm["T"]).max()), 6),
            "n_wide_requests": len(rw), "n_used_main": sm["n_used"],
            # chosen model, leave-one-hint-out, on the SAME main-grid samples as current_err (main rows come first in s)
            "new_err_main_loho": cal.error_stats(cvs[pick]["sample"][: sm["n_used"]]) if pick else None,
            "current_pre_ik_all": cal.error_stats(sm["pre_all"]), "current_pre_ik_selected": cal.error_stats(sm["sel_pre"]),
            "current_ik_delta_all": cal.error_stats(sm["delta"]), "current_ik_delta_selected": cal.error_stats(sm["sel_delta"]),
            "contact_vs_refined_max_m": _contact_vs_refined(rk_ok + rw),
            "models": per, "chosen": pick, "lack_of_fit": floor, "hint_stats": hstats,
            "hypothesis_affine_rms_le_m": fc["hypothesis_rms_m"],
            "hypothesis_pass": bool(per["affine"]["sample"]["rms"] is not None
                                    and per["affine"]["sample"]["rms"] <= fc["hypothesis_rms_m"]),
            "external": ext, "timing_median_s": _median([r["total_s"] for r in rk if r["state"] == "SUCCEEDED"])}
        log(f"fit {key}: n={len(H)} hints={len(set(grp))} chosen={pick} LOHO "
            f"{ {m: per[m]['sample']['mean'] for m in per} } current {cur_err.mean():.3f}")
    (out / "fit.json").write_text(json.dumps(res, indent=1))
    if a.write and chosen:
        from agentic_humanoids.motiongen.config import resolve_path

        sp = resolve_path(set_path)
        _restore_study_text.prev_text = sp.read_text() if sp.exists() else None
        write_set(set_path, chosen, study, res)
        log(f"wrote {set_path}: {sorted(chosen)}")
        live = sorted(set(chosen) & set(cal.default_keys(set_path)))
        if live:
            log(f"NOTE: {live} are default maps (motiongen.calibration.default_keys): live generation uses the re-fitted "
                f"map(s) now; clear their cache entries (the config hash does not cover {set_path})")
    return res


def _contact_vs_refined(rows: list[dict]) -> float | None:
    """Largest |contact_pre_ik - hand_refined| (the importer's contact point vs the 27-DoF FK hand) over all candidates."""
    d = [float(np.linalg.norm(np.subtract(c["contact_pre_ik"], c["hand_refined"]))) for r in rows for c in r["cands"]
         if c.get("contact_pre_ik") is not None and c.get("hand_refined") is not None]
    return round(max(d), 5) if d else None


def _relpath(p: Path) -> str:
    from agentic_humanoids.motiongen.config import repo_root

    try:
        return Path(p).resolve().relative_to(repo_root().resolve()).as_posix()
    except ValueError:
        return Path(p).name


def _median(v: list) -> float | None:
    v = [x for x in v if x is not None]
    return round(float(np.median(v)), 1) if v else None


def status_lines(set_path: str, cfg: dict | None = None, pcfg: dict | None = None) -> list[str]:
    """Header lines saying which maps of the set the DEFAULT configs read (derived from ``motiongen.yaml`` /
    ``pick.yaml`` through ``calibration.default_keys``, so a re-fit never writes a stale status). ``cfg`` / ``pcfg``
    replace the loaded configs (tests).

    Example:
        >>> status_lines("configs/motiongen/hint_calibration.yaml")[0]
        'ACTIVE BY DEFAULT ONLY FOR press_button (named by motiongen.yaml hint_frame.per_skill.press_button); every other'
        >>> status_lines("configs/motiongen/hint_calibration.yaml", cfg={"hint_frame": {}}, pcfg={"hint_frame": {}})[0][:21]
        'NOT ACTIVE BY DEFAULT'
    """
    from agentic_humanoids.motiongen.calibration import default_keys

    live = default_keys(set_path, cfg, pcfg)
    switch = ["agentic_humanoids.motiongen.calibration.calibration_overrides() / with_calibration() (file profile + calibration_key);",
              "pass generate_motion(..., cfg=calibration_cfg()) too, so provenance config_hash and cache keys differ from the default."]
    if not live:
        return ["NOT ACTIVE BY DEFAULT: generation keeps motiongen.yaml hint_frame.per_skill and pick.yaml hint_frame. Switch on with",
                *switch]
    keys = ", ".join(live)
    where = "; ".join(w for k in live for w in live[k])
    noun = "map" if len(live) == 1 else "maps"
    return [f"ACTIVE BY DEFAULT ONLY FOR {keys} (named by {where}); every other",
            "key is opt-in (motiongen.yaml hint_frame.per_skill / pick.yaml hint_frame keep their own maps). Switch those on with",
            *switch,
            f"A --write changes the live {keys} {noun} at once, and the config hash does not cover this file's bytes: clear the",
            f"{keys} cache entries (motiongen.yaml cache.dir) after re-fitting."]


def kept_maps(set_path: str, chosen: dict) -> dict:
    """Maps of the existing set file that this fit does NOT replace (kept as they are by :func:`write_set`), so a fit over
    a run dir with rows for only some keys never drops a map, e.g. the walk-up ``press_button`` map generation reads by
    default. ``{}`` when the file does not exist yet.

    Example:
        >>> kept_maps("/nonexistent/set.yaml", {})
        {}
    """
    from agentic_humanoids.motiongen import calibration as cal
    from agentic_humanoids.motiongen.config import resolve_path

    if not resolve_path(set_path).exists():
        return {}
    prev = cal.load_calibration_set(set_path).get("maps") or {}
    return {k: dict(v) for k, v in prev.items() if k not in chosen}


def write_set(set_path: str, chosen: dict, study: dict, res: dict) -> None:
    """Write the calibration set: the ``chosen`` maps replace their keys; every other map of the existing file is kept
    unchanged (:func:`kept_maps`, one ``<key>: <model>, n=..., kept from the previous file`` header line each); the header
    states which maps the defaults read (:func:`status_lines`) and the ``study`` block is written back.

    Example (a tmp file; ``res`` carries the per-key errors the header quotes)::

        >>> import tempfile, numpy as np
        >>> from agentic_humanoids.motiongen import calibration as cal
        >>> f = tempfile.mkdtemp() + "/set.yaml"
        >>> cal.write_calibration_set(f, {"press_button": cal.CalibMap("offset", np.eye(3), np.zeros(3))})
        >>> m = cal.CalibMap("offset", np.eye(3), np.zeros(3), meta={"n": 1, "n_hints": 1, "loho_mean_m": 0.05})
        >>> res = {"target_field": "contact_pre_ik", "profiles": {"pick:ground": {"new_err_main_loho": {"mean": 0.05},
        ...                                                                        "current_err": {"mean": 0.07}}}}
        >>> write_set(f, {"pick:ground": m}, {"k": 8}, res); sorted(cal.load_calibration_set(f)["maps"])
        ['pick:ground', 'press_button']
    """
    from agentic_humanoids.motiongen import calibration as cal

    kept = kept_maps(set_path, chosen)
    lines = ["031.2 hint -> robot-hand calibration set (scripts/motiongen/calib_study.py --stages fit --write; fit code",
             "src/agentic_humanoids/motiongen/calibration.py; report internal/results/phase1_M2A_calibration.md).",
             *status_lines(set_path),
             f"Fit target: {res['target_field']} (robot_base, sole at z=0) at the hint of each candidate; leave-one-hint-out CV.",
             "A better cross-validated fit is NOT a better inverse: use only the maps the results document recommends after",
             "its held-out A/B (baseline vs fitted map through API-1; study.baseline = the defaults the study ran with)."]
    for k, m in chosen.items():
        p = res["profiles"][k]
        lines.append(f"{k}: {m.model}, n={m.meta['n']} at {m.meta['n_hints']} hints, leave-one-hint-out mean "
                     f"{100 * m.meta['loho_mean_m']:.1f} cm; on the main-grid samples {100 * p['new_err_main_loho']['mean']:.1f} cm "
                     f"vs the baseline calibration {100 * p['current_err']['mean']:.1f} cm")
    for k, m in kept.items():
        stats = f", n={m['n']}" if "n" in m else ""
        lines.append(f"{k}: {m.get('model', '?')}{stats}, kept from the previous file (not re-fitted in this run)")
    cal.write_calibration_set(set_path, {**kept, **chosen}, header="\n".join(lines), extra={"study": study})
    _restore_study_text(set_path, study)


def _restore_study_text(set_path: str, study: dict) -> None:
    """Put the commented ``study:`` block of the previous file back (yaml.safe_dump drops comments) when it still
    parses to the same study."""
    import yaml

    from agentic_humanoids.motiongen.config import resolve_path

    p = resolve_path(set_path)
    prev = getattr(_restore_study_text, "prev_text", None)
    if not prev:
        return
    blk = _block(prev, "study:")
    if not blk or yaml.safe_load(blk).get("study") != study:
        return
    txt = p.read_text()
    cur = _block(txt, "study:")
    if cur:
        p.write_text(txt.replace(cur, blk))


def _block(text: str, start: str) -> str | None:
    """The top-level YAML block that starts with ``start`` (up to the next top-level key)."""
    lines = text.splitlines(keepends=True)
    try:
        i = next(k for k, ln in enumerate(lines) if ln.startswith(start))
    except StopIteration:
        return None
    j = next((k for k in range(i + 1, len(lines)) if lines[k][:1] not in (" ", "#", "\n") and lines[k].strip()), len(lines))
    return "".join(lines[i:j])


# ------------------------------------------------------------------------------------------------------- validate
def stage_validate(a: argparse.Namespace, study: dict, out: Path, models: Any, set_path: str) -> None:
    """Held-out A/B: ``current`` = the study's baseline calibration (``study.baseline``; for a key that is now a
    default, today's default would be the new map itself), ``new`` = the set's maps; same pinned sampling, seed and K."""
    from agentic_humanoids.motiongen.api import generate_motion
    from agentic_humanoids.motiongen.calibration import calibration_cfg, load_calibration_set, with_calibration

    v = study["validate"]
    done = {(r["key"], tuple(r["target"]), r["arm"], r["seed"]) for r in stage_rows(out, "validate")}
    vseeds = a.seeds if a.seeds is not None else (v.get("seeds") or [v["seed"]])
    have = set((load_calibration_set(set_path).get("maps") or {}).keys())
    cur = _baseline_models(models, study)
    cur_cfg = _baseline_api_cfg(study)
    new = with_calibration(models, set_path)
    new_cfg = calibration_cfg(set_path)      # the new arm's rows carry their own config_hash (provenance, cache key)
    for key in a.profiles:
        if key not in have:
            log(f"validate {key}: no map in {set_path}, skipped")
            continue
        g = study["grids"][key]
        sampling = _pinned_sampling(key, g, study)
        for seed, target in [(sd, t) for sd in vseeds for t in v["targets"][key][: a.max_cells]]:
            for arm, lm, cfg in (("current", cur, cur_cfg), ("new", new, new_cfg)):
                if (key, tuple(target), arm, int(seed)) in done:
                    continue
                rid = f"{key.replace(':', '_')}_x{target[0]:.2f}_y{target[1]:+.2f}_z{target[2]:.2f}_s{seed}_{arm}"
                t0 = time.time()
                res = generate_motion(_req(rid, g, target, int(seed), int(v["k"]), out / "validate" / "requests",
                                           sampling), models=lm, cfg=cfg)
                row = _row(key, g, target, int(seed), res, None, arm=arm)
                append(_rows_path(out, "validate", key, a.tag), row)
                sel = [c for c in row["cands"] if c["i"] == row["selected"]]
                log(f"{rid}: {row['state']} {row['error'] or ''} {time.time() - t0:.1f} s; selected pre-IK "
                    f"{sel[0]['pre_ik_m'] if sel else None}")


def bootstrap_median_ci(x: list[float], n: int = 10000, seed: int = 0) -> list[float] | None:
    """95 % percentile-bootstrap interval of the median (paired differences; fixed RNG, so reports repeat).

    Example:
        >>> lo, hi = bootstrap_median_ci([-0.03, -0.02, -0.025, -0.01, -0.04, -0.015]); hi < 0
        True
    """
    if len(x) < 3:
        return None
    a = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    med = np.median(a[rng.integers(0, len(a), size=(n, len(a)))], axis=1)
    return [round(float(np.quantile(med, 0.025)), 4), round(float(np.quantile(med, 0.975)), 4)]


def bootstrap_median_ci_by_cluster(x: list[float], clusters: list[Any], n: int = 10000,
                                   seed: int = 0) -> list[float] | None:
    """95 % percentile-bootstrap interval of the median when the values come in clusters that are not independent (the
    seeds of one held-out target): whole clusters are resampled with replacement (fixed RNG, so reports repeat).

    Example:
        >>> x = [-0.03, -0.02, -0.025, -0.01, -0.04, -0.015]
        >>> lo, hi = bootstrap_median_ci_by_cluster(x, ["a", "a", "b", "b", "c", "c"]); hi < 0
        True
        >>> bootstrap_median_ci_by_cluster(x[:4], ["a", "a", "b", "b"]) is None            # fewer than 3 clusters
        True
    """
    c = [str(v) for v in clusters]
    keys = list(dict.fromkeys(c))
    if len(keys) < 3 or len(c) != len(x):
        return None
    a = np.asarray(x, float)
    groups = [a[[ci == k for ci in c]] for k in keys]
    rng = np.random.default_rng(seed)
    med = np.array([np.median(np.concatenate([groups[j] for j in rng.integers(0, len(keys), size=len(keys))]))
                    for _ in range(n)])
    return [round(float(np.quantile(med, 0.025)), 4), round(float(np.quantile(med, 0.975)), 4)]


def _bias_scatter(r: dict) -> tuple[float | None, float | None]:
    """|mean hand - target| and the RMS spread of the hands around their mean, for one request."""
    P = np.array([c["contact_pre_ik"] for c in r["cands"] if c.get("contact_pre_ik") is not None], float)
    if not len(P):
        return None, None
    return (float(np.linalg.norm(P.mean(0) - np.asarray(r["target"], float))),
            float(np.sqrt(((P - P.mean(0)) ** 2).sum(1).mean())))


def lookup_bias(out: Path, key: str, target: list[float], field: str = "contact_pre_ik") -> float | None:
    """Offline estimate for a lookup (nearest measured hint) inverse: distance from ``target`` to the nearest per-hint
    mean hand of the sweep + wide grid (usable candidates). Not an A/B measurement.

    Example (no data -> None):
        >>> lookup_bias(Path("/nonexistent"), "press_button_stand", [0.3, -0.15, 1.0]) is None
        True
    """
    s = _samples([r for r in stage_rows(out, "sweep") + stage_rows(out, "wide")
                  if r["key"] == key and r.get("error") != "TARGET_UNREACHABLE"], field)
    if not len(s["H"]):
        return None
    g = np.asarray([str(x) for x in s["groups"]])
    means = np.array([s["P"][g == k].mean(0) for k in dict.fromkeys(g.tolist())])
    return float(np.linalg.norm(means - np.asarray(target, float), axis=1).min())


def validate_summary(out: Path, set_path: str | None = None) -> dict:
    """Per profile and arm: pre-IK error / IK correction (all candidates, selected), mean-hand bias and spread, IK
    status, success, hints on the clip bound, config hashes, paired deltas (target x seed) with bootstrap intervals
    (pairs resampled, and whole targets resampled: ``*_by_target``)."""
    from agentic_humanoids.motiongen.calibration import DEFAULT_SET, error_stats, load_calibration_set

    try:
        maps = load_calibration_set(set_path or DEFAULT_SET).get("maps") or {}
    except Exception:  # noqa: BLE001 - summary still works without the set
        maps = {}
    rows, seen = [], set()
    for r in stage_rows(out, "validate"):      # one row per (profile, target, seed, arm): the first one written
        kk = (r["key"], tuple(r["target"]), r["seed"], r["arm"])
        if kk not in seen:
            seen.add(kk)
            rows.append(r)
    res: dict[str, Any] = {}
    for key in dict.fromkeys(r["key"] for r in rows):
        rk = [r for r in rows if r["key"] == key]
        d: dict[str, Any] = {}
        for arm in ("current", "new"):
            ra = [r for r in rk if r["arm"] == arm]
            allc = [c for r in ra for c in r["cands"]]
            sel = [c for r in ra for c in r["cands"] if c["i"] == r["selected"]]
            d[arm] = {"n_requests": len(ra), "succeeded": sum(r["state"] == "SUCCEEDED" for r in ra),
                      "errors": [r["error"] for r in ra if r["error"]],
                      "pre_ik_all": error_stats([c["pre_ik_m"] for c in allc]),
                      "pre_ik_selected": error_stats([c["pre_ik_m"] for c in sel]),
                      "ik_delta_selected": error_stats([c["ik_delta_m"] for c in sel]),
                      "ik_rad_selected": error_stats([c["ik_max_abs_correction_rad"] for c in sel]),
                      "post_ik_selected_max_m": max([c["post_ik_m"] or 0.0 for c in sel], default=None),
                      "feasible_fraction": round(float(np.mean([c["valid"] for c in allc])), 3) if allc else None,
                      "within_15cm_pre_ik": round(float(np.mean([(c["pre_ik_m"] or 9) <= 0.15 for c in allc])), 3) if allc else None,
                      "bias": error_stats([_bias_scatter(r)[0] for r in ra]),
                      "scatter": error_stats([_bias_scatter(r)[1] for r in ra]),
                      "hint_robot": [r["hint_robot"] for r in ra],
                      "config_hashes": sorted({r["config_hash"] for r in ra if r.get("config_hash")})}
            clip = (maps.get(key) or {}).get("hint_clip")
            if arm == "new" and clip and ra:
                lo, hi = np.asarray(clip["lo"]), np.asarray(clip["hi"])
                on = [bool(np.any(np.isclose(r["hint_robot"], lo, atol=1e-4) | np.isclose(r["hint_robot"], hi, atol=1e-4)))
                      for r in ra if r["hint_robot"] is not None]
                d[arm]["hint_on_clip_fraction"] = round(float(np.mean(on)), 3) if on else None
        d["lookup_bias_offline"] = error_stats([lookup_bias(out, key, list(t)) for t in dict.fromkeys(
            tuple(r["target"]) for r in rk)])
        pairs, pairs_all, pair_target = [], [], []
        for t in dict.fromkeys((tuple(r["target"]), r["seed"]) for r in rk):
            s, sa = {}, {}
            for arm in ("current", "new"):
                rr = [r for r in rk if (tuple(r["target"]), r["seed"]) == t and r["arm"] == arm]
                c = [c for r in rr for c in r["cands"] if c["i"] == r["selected"]]
                s[arm] = c[0]["pre_ik_m"] if c else None
                e = [c["pre_ik_m"] for r in rr for c in r["cands"] if c["pre_ik_m"] is not None]
                sa[arm] = float(np.median(e)) if e else None
            if s["current"] is not None and s["new"] is not None:
                pairs.append(s["new"] - s["current"])
                pair_target.append(t[0])
            if sa["current"] is not None and sa["new"] is not None:
                pairs_all.append(sa["new"] - sa["current"])
        d["paired_selected_pre_ik_new_minus_current"] = error_stats(pairs) if pairs else None
        d["paired_selected_ci95_median"] = bootstrap_median_ci(pairs)
        d["paired_all_median_new_minus_current"] = error_stats(pairs_all) if pairs_all else None
        d["paired_all_ci95_median"] = bootstrap_median_ci(pairs_all)
        d["paired_n_new_better"] = int(sum(p < 0 for p in pairs))
        d["paired_n"] = len(pairs)
        # the seeds of one target are not independent: resample whole targets, and count targets better on average
        d["paired_selected_ci95_median_by_target"] = bootstrap_median_ci_by_cluster(pairs, pair_target)
        tmeans = [float(np.mean([p for p, q in zip(pairs, pair_target) if q == t])) for t in dict.fromkeys(pair_target)]
        d["paired_n_targets"] = len(tmeans)
        d["paired_n_targets_new_better"] = int(sum(m < 0 for m in tmeans))
        res[key] = d
    return res


# --------------------------------------------------------------------------------------------------------- report
def _plots(out: Path, field: str) -> list[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # noqa: BLE001 - plots are optional
        return []
    rows = stage_rows(out, "sweep")
    wide = stage_rows(out, "wide")
    made = []
    for key in dict.fromkeys(r["key"] for r in rows):
        s = _samples([r for r in rows if r["key"] == key and r["error"] != "TARGET_UNREACHABLE"], field)
        sw = _samples([r for r in wide if r["key"] == key], field)
        if not len(s["H"]):
            continue
        fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
        for j, nm in enumerate(("forward x", "lateral y", "height z")):
            ax[j].scatter(s["H"][:, j], s["P"][:, j], s=8, alpha=0.5, label="hand (main grid)")
            if len(sw["H"]):
                ax[j].scatter(sw["H"][:, j], sw["P"][:, j], s=8, alpha=0.4, label="hand (wide grid)")
            ax[j].scatter(s["H"][:, j], s["T"][:, j], s=14, marker="x", label="requested target")
            ax[j].set_xlabel(f"hint {nm} (m)")
            ax[j].set_ylabel(f"hand {nm} (m)")
        ax[0].legend(fontsize=7)
        fig.suptitle(f"{key}: hint vs hand ({field})")
        fig.tight_layout()
        p = out / f"scatter_{key.replace(':', '_')}.png"
        fig.savefig(p, dpi=90)
        plt.close(fig)
        made.append(p.name)
    return made


def _cm(v: Any) -> str:
    return "-" if v is None else f"{100 * float(v):.1f}"


def stage_report(a: argparse.Namespace, study: dict, out: Path, set_path: str) -> str:
    fit = json.loads((out / "fit.json").read_text())
    val = validate_summary(out, set_path)
    (out / "validate_summary.json").write_text(json.dumps(val, indent=1))
    plots = _plots(out, fit["target_field"])
    L = [f"# 031.2 hint -> robot-hand calibration (run `{out.as_posix()}`)", "",
         f"Fit target: `{fit['target_field']}`; robot_base metres; CV = leave-one-hint-out. Plots: {', '.join(plots) or 'none'}.", "",
         "## Model comparison (CV error per sample, mean / p90, cm; current = the baseline calibration, same samples)", "",
         "| profile | n (hints) | reject | current | offset | height_affine | per_axis | affine | height_quadratic | chosen |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for k, p in fit["profiles"].items():
        cells = [f"{_cm(p['models'][m]['sample']['mean'])} / {_cm(p['models'][m]['sample']['p90'])}"
                 + ("*" if p["models"][m]["checks"] else "") for m in ("offset", "height_affine", "per_axis", "affine", "height_quadratic")]
        L.append(f"| {k} | {p['n_used']} ({p['models']['offset']['loho']['group_mean']['n']}) | {100 * p['rejection_rate']:.0f} % | "
                 f"{_cm(p['current_err']['mean'])} / {_cm(p['current_err']['p90'])} | " + " | ".join(cells) + f" | {p['chosen']} |")
    L += ["", "`*` = not usable as an inverse (check_map reasons in fit.json).", ""]
    (out / "report.md").write_text("\n".join(L) + "\n")
    return "\n".join(L)


# ------------------------------------------------------------------------------------------------------------ main
def main(argv: list[str] | None = None, models: Any = None) -> dict:
    """Run the stages; ``models`` injects warm models (tests pass CPU fakes). Returns ``{"fit": ..., "validate": ...}``.

    Example (CPU, fake engine; tests/unit/test_motiongen_calib.py)::

        main(["--out", tmp, "--stages", "sweep,fit", "--profiles", "press_button_stand", "--max-cells", "4"], models=fake)
    """
    import yaml

    from agentic_humanoids.motiongen.calibration import DEFAULT_SET
    from agentic_humanoids.motiongen.config import resolve_path

    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="sweep,fit")
    ap.add_argument("--set", default=DEFAULT_SET, help="calibration set (study definition in, maps out)")
    ap.add_argument("--out", default=None, help="run dir (default: study.out)")
    ap.add_argument("--profiles", nargs="+", default=None)
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--max-cells", type=int, default=None, help="first N cells/targets per profile (smoke runs)")
    ap.add_argument("--tag", default=None, help="sweep/validate: rows file suffix of this shard (concurrent shards)")
    ap.add_argument("--fit-target", default=None, choices=["contact_pre_ik", "hand_refined", "hand_retarget"])
    ap.add_argument("--write", action="store_true", help="fit: write the chosen maps into --set")
    ap.add_argument("--write-to", default=None, help="fit: write the maps to this file instead of --set")
    ap.add_argument("--external", nargs="*", default=None, help="fit: earlier API-1 run dirs predicted out of sample")
    ap.add_argument("--no-wide", action="store_true", help="fit: main grid only (ignore the wide hint-space grid)")
    ap.add_argument("--no-clip", action="store_true", help="fit: write maps without hint_clip (inverse may extrapolate)")
    ap.add_argument("--results", default=None, help="report: also write this results markdown")
    a = ap.parse_args(argv)
    with open(resolve_path(a.set)) as f:
        study = yaml.safe_load(f)["study"]
    out = resolve_path(a.out or study["out"])
    out.mkdir(parents=True, exist_ok=True)
    a.profiles = a.profiles or list(study["grids"])
    stages = [s.strip() for s in a.stages.split(",") if s.strip()]
    ret: dict[str, Any] = {}
    if any(s in ("sweep", "wide", "validate") for s in stages) and models is None:
        from agentic_humanoids.motiongen.api import load_models

        t0 = time.time()
        models = load_models()
        log(f"models loaded in {time.time() - t0:.1f} s")
    if "sweep" in stages:
        stage_sweep(a, study, out, models)
    if "wide" in stages:
        stage_wide(a, study, out, models)
    if "fit" in stages:
        ret["fit"] = stage_fit(a, study, out, a.write_to or a.set)
    if "validate" in stages:
        stage_validate(a, study, out, models, a.set)
    if "report" in stages:
        ret["report"] = stage_report(a, study, out, a.set)
        if a.results:
            from calib_report import write_results  # noqa: PLC0415 - sibling script

            write_results(resolve_path(a.results), out, a.set)
    return ret


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
