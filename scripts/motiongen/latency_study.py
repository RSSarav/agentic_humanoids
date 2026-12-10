#!/usr/bin/env python3
"""Issue 033.2 full latency study: sampling configs measured AFTER retarget + IK in robot space (trajgen env, one GPU).

Experiment config: ``configs/motiongen/latency_study.yaml`` (library defaults are never changed by this script).
Phases (each resumable; rows already in the CSVs are skipped):

  targets   pick N reachable targets in the box (CPU, ms)                              -> targets.json
  quality   per (seed, config): ONE sampler call for all targets x K, per-request retarget, one batched stand refine
            for all candidates, then each request is replayed through the real ``generate_motion`` (import, mirror,
            arm IK 130, validation 043/044, ranking 131; result.json + motion.npz saved)    -> quality.csv, batch.csv
  latency   real, unmodified K=8 ``generate_motion`` requests (library defaults + the config's sampling), round-robin
            over configs, after one warm-up request (JAX compile)                         -> latency.csv
  profile   model-forward vs guide-gradient time of one K=8 sampler call per listed config -> profile.json
  report    aggregates, paired bootstrap deltas, the selection rule (CPU, any env)       -> summary.json, report.md, pareto.png

Run from the repository root through the GPU runner (two shards may split ``--configs``):

  scripts/remote/clifford/run_job.sh <gpu> logs/gen_latency_v2_quality.log .envs/trajgen/bin/python \
      scripts/motiongen/latency_study.py --phase targets quality
  scripts/remote/clifford/run_job.sh <gpu> logs/gen_latency_v2_latency.log .envs/trajgen/bin/python \
      scripts/motiongen/latency_study.py --phase profile latency
  .envs/sonic/bin/python scripts/motiongen/latency_study.py --phase report

``--walkup`` switches skill / out dir / box to the ``walkup_check`` block (the spec's walk-up skill).
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

REPO = Path(os.environ.get("AH_ROOT") or Path(__file__).resolve().parents[2])
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from agentic_humanoids.motiongen.latency_study import (  # noqa: E402
    QUALITY_FIELDS, aggregate_latency, aggregate_quality, config_sampling, config_slug, load_study_config,
    paired_delta, pick_targets, request_row, select_fastest)

HOST_FIELDS = ["gpu", "load1"]


def log(*a: Any) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _read(p: Path) -> list[dict]:
    if not p.exists():
        return []
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def _read_all(out: Path, stem: str) -> list[dict]:
    """Rows of ``<stem>.csv`` and every shard file ``<stem>_<shard>.csv`` in ``out``."""
    rows = _read(out / f"{stem}.csv")
    for p in sorted(out.glob(f"{stem}_*.csv")):
        rows += _read(p)
    return rows


def _dedupe(rows: list[dict], key: tuple[str, ...]) -> list[dict]:
    """First row per ``key`` (a cell re-run by a second shard is counted once).

    Example:
        >>> _dedupe([{"c": "a", "v": 1}, {"c": "a", "v": 2}, {"c": "b", "v": 3}], ("c",))
        [{'c': 'a', 'v': 1}, {'c': 'b', 'v': 3}]
    """
    seen, out = set(), []
    for r in rows:
        k = tuple(str(r.get(x)) for x in key)
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


def _append(p: Path, rows: list[dict], fields: list[str]) -> None:
    new = not p.exists()
    with open(p, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        for r in rows:
            w.writerow(r)


def _rel(p: Path) -> str:
    """Repo-relative path string when ``p`` is inside the repository (request ``out_dir`` values stay host-independent)."""
    try:
        return p.resolve().relative_to(REPO.resolve()).as_posix()
    except ValueError:
        return str(p)


def _host() -> dict[str, Any]:
    return {"gpu": os.environ.get("CUDA_VISIBLE_DEVICES", ""), "load1": round(os.getloadavg()[0], 1)}


def make_request(target, seed: int, k: int, skill: str, config: str, rid: str, out_dir: str) -> dict:
    """API-1 request dict of one study cell (robot_base target, right arm for y <= 0, live mode).

    Example:
        >>> r = make_request([0.3, -0.2, 1.0], 1, 8, "press_button_stand", "ddim50/noburst", "x", "runs/t")
        >>> r["options"]["sampling"]["respacing"], r["seed"], r["target"]["frame"]
        ('ddim50', 1, 'robot_base')
    """
    return {"request_id": rid, "skill_id": skill, "seed": int(seed), "num_candidates": int(k),
            "target": {"position": [float(v) for v in target], "frame": "robot_base", "frame_pose_world": {"pos": [0, 0, 0]}},
            "options": {"sampling": config_sampling(config), "out_dir": out_dir, "mode": "live"}}


# ----------------------------------------------------------------------------------------------- batched replay
class BatchedReplay:
    """Precomputes the GPU stages of many requests of one (config, seed) in large batches, then serves each request to
    the real ``ButtonEngine.run`` (and so to ``generate_motion``) through replay stand-ins.

    Stages: one ``sampler.sample`` call for all requests (chunked by the sampler), ``retargeter.retarget`` per request
    (as in a live request), ``refine_fn`` (default ``refine_stand_batch``) over all accepted stand candidates in chunks
    of ``refine_chunk``. Per-candidate results equal a live request with the same sampler draws: the retarget is per
    motion and the batched refine optimises per-candidate costs (GPU test: batched == sequential, 0.0 rad).

    Example (trajgen env; see tests/unit/test_motiongen_latency_study.py for a CPU run with fakes)::

        br = BatchedReplay(models.engine)
        tim = br.prepare(reqs, params, "stand")          # {'sample_s': ..., 'retarget_s': ..., 'refine_s': ...}
        res = generate_motion(reqs[0], models=LoadedModels(engine=br.engine(0)))
    """

    def __init__(self, engine, refine_fn: Callable | None = None, refine_chunk: int = 160):
        self.eng = engine
        self.refine_fn = refine_fn
        self.refine_chunk = int(refine_chunk)

    def prepare(self, reqs: list, params: dict, variant: str) -> dict[str, Any]:
        from agentic_humanoids.motiongen.api import resolve_target
        from agentic_humanoids.motiongen.hint_frame import to_hint_frame
        from agentic_humanoids.motiongen.hints import build_hint, denormalize_hint
        from agentic_humanoids.motiongen.sampling import validate_params

        eng = self.eng
        k, seed, skill = reqs[0].num_candidates, int(reqs[0].seed), reqs[0].skill_id
        spec = eng.registry.get(skill)
        p = validate_params({**params, "seed": seed, "num_candidates": k})
        self.p_eff = p.effective()
        texts: list[str] = []
        hints = []
        for r in reqs:
            hp = to_hint_frame(resolve_target(r).gen_target_rb, "robot_base", None, skill=skill, cfg=eng.cfg)
            hr = build_hint(spec, hp.hint)
            hints.append(np.repeat(hr.hint[None], k, axis=0))
            texts += [hr.text] * k
        H = np.concatenate(hints)
        mem = _cuda_mem_reset()
        t0 = time.time()
        motion, st = eng.sampler.sample(texts, H, p)
        sample_wall = time.time() - t0
        self.motion = [motion[j * k:(j + 1) * k] for j in range(len(reqs))]
        self.hints = [H[j * k:(j + 1) * k] for j in range(len(reqs))]
        rt = eng.retargeter
        t0 = time.time()
        self.outs = [rt.retarget(self.motion[j], denormalize_hint(self.hints[j]), variant) for j in range(len(reqs))]
        retarget_s = time.time() - t0
        self.refined: dict[int, list[dict]] = {}
        refine_s, iters = 0.0, []
        if variant == "stand" and bool(eng.cfg["refine"]["stand"].get("batched", True)):
            fn = self.refine_fn
            if fn is None:
                from agentic_humanoids.motiongen.upstream_adapted.button_refine import refine_stand_batch as fn
            todo = [(j, i) for j, o in enumerate(self.outs) for i, oi in enumerate(o) if not oi.reject_reason]
            res: dict[tuple[int, int], dict] = {}
            t0 = time.time()
            for lo in range(0, len(todo), self.refine_chunk):
                ch = todo[lo:lo + self.refine_chunk]
                try:
                    rs = fn(rt.chain, [self.outs[j][i].joints for j, i in ch], [self.outs[j][i].grab_idx for j, i in ch],
                            eng.cfg)
                except Exception as exc:  # noqa: BLE001 - same per-candidate reason as ButtonEngine.run
                    rs = [{"reject": f"refine_failed:{type(exc).__name__}:{str(exc)[:80]}"}] * len(ch)
                res.update(zip(ch, rs))
            refine_s = time.time() - t0
            for j in range(len(reqs)):
                self.refined[j] = [res[(jj, i)] for jj, i in todo if jj == j]
            iters = [r.get("n_iters") for r in res.values() if r.get("n_iters") is not None]
        n = len(texts)
        return {"n_requests": len(reqs), "n_samples": n, "sample_s": float(st.get("sample_s", sample_wall)),
                "sample_wall_s": sample_wall, "s_per_sample": float(st.get("sample_s", sample_wall)) / n,
                "chunk_size": st.get("chunk_size"), "n_chunks": st.get("n_chunks"), "retarget_s": retarget_s,
                "retarget_s_per_motion": retarget_s / n, "refine_s": refine_s, "n_refined": len(iters),
                "refine_iters_med": float(np.median(iters)) if iters else float("nan"),
                "refine_iters_max": float(max(iters)) if iters else float("nan"),
                "n_denoise_steps": self.p_eff["n_denoise_steps"], "total_guide_steps": self.p_eff["total_guide_steps"],
                "peak_mem_gb": _cuda_mem_peak(mem)}

    def engine(self, j: int) -> "_ReplayEngine":
        return _ReplayEngine(self, j)


def _cuda_mem_reset():
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            return True
    except Exception:  # noqa: BLE001
        pass
    return None


def _cuda_mem_peak(flag) -> float:
    if not flag:
        return float("nan")
    import torch

    return round(torch.cuda.max_memory_allocated() / 2**30, 2)


class _ReplaySampler:
    def __init__(self, br: BatchedReplay, j: int):
        self.br, self.j = br, j
        self.checkpoint = br.eng.sampler.checkpoint

    def sample(self, texts, hints, p, **_kw):
        if not np.array_equal(np.asarray(hints, dtype=np.float32), np.asarray(self.br.hints[self.j], dtype=np.float32)):
            raise RuntimeError(f"replay: hints of request {self.j} differ from the prepared batch")
        if p.effective() != self.br.p_eff:
            raise RuntimeError(f"replay: sampling params differ: {p.effective()} vs {self.br.p_eff}")
        return self.br.motion[self.j], {"load_s": 0.0, "replay": 1.0}


class _ReplayRetargeter:
    def __init__(self, br: BatchedReplay, j: int):
        self.br, self.j = br, j
        self.chain = br.eng.retargeter.chain

    def retarget(self, motion, hint_abs, variant, postprocess=None):
        if postprocess is not None:
            raise RuntimeError("replay: postprocess hooks are not supported")
        return self.br.outs[self.j]


class _ReplayEngine:
    """``ButtonEngine``-like object for ``LoadedModels(engine=...)``: runs the REAL ``ButtonEngine.run`` (candidate
    building, filters, FK) on the prepared sampler / retarget / refine outputs of request ``j``."""

    def __init__(self, br: BatchedReplay, j: int):
        self.br, self.j = br, j

    def run(self, target_xyz, frame="robot_base", variant="approach", seed=0, num_candidates=8, *, frame_ctx=None,
            params=None, progress=False, stage_hook=None):
        from agentic_humanoids.motiongen.pipelines.button import ButtonEngine
        from agentic_humanoids.motiongen.upstream_adapted import button_refine as brm

        shell = ButtonEngine.__new__(ButtonEngine)
        shell.cfg, shell.registry = self.br.eng.cfg, self.br.eng.registry
        shell._sampler, shell._retargeter = _ReplaySampler(self.br, self.j), _ReplayRetargeter(self.br, self.j)
        cached = self.br.refined.get(self.j, [])

        def replay_refine(chain, joints_list, grab_list, cfg, device="cuda:0"):
            if len(joints_list) != len(cached):
                raise RuntimeError(f"replay: refine got {len(joints_list)} candidates, prepared {len(cached)}")
            return [dict(r) for r in cached]

        orig = brm.refine_stand_batch
        brm.refine_stand_batch = replay_refine
        try:
            return ButtonEngine.run(shell, target_xyz, frame, variant, seed, num_candidates, frame_ctx=frame_ctx,
                                    params=params, progress=progress, stage_hook=stage_hook)
        finally:
            brm.refine_stand_batch = orig


# ----------------------------------------------------------------------------------------------- phases
def phase_targets(sc: dict, out: Path, skill: str, box: dict) -> np.ndarray:
    from agentic_humanoids.motiongen.api import check_reachability
    from agentic_humanoids.motiongen.config import load_config
    from agentic_humanoids.motiongen.profiles import bundle_for

    p = out / "targets.json"
    if p.exists():
        return np.array(json.loads(p.read_text())["targets_robot_base"])
    cfg = load_config()
    variant = bundle_for(skill)[1].variant
    reasons: list[str] = []

    def ok(t):
        r = check_reachability(variant, np.asarray(t, float), "right", cfg)
        reasons.append(r["reason"])
        return bool(r["reachable"])

    T = pick_targets(int(sc["targets"]["n"]), box, int(sc["targets"]["rng_seed"]), ok)
    p.write_text(json.dumps({"skill": skill, "box_robot_base": box, "rng_seed": sc["targets"]["rng_seed"],
                             "n_draws": len(reasons), "rejected": {r: reasons.count(r) for r in set(reasons) if r != "ok"},
                             "targets_robot_base": T.tolist()}, indent=1))
    log("targets", len(T), "from", len(reasons), "draws")
    return T


def phase_quality(sc: dict, out: Path, skill: str, T: np.ndarray, configs: list[str], seeds: list[int], engine=None,
                  refine_fn=None, cfg_override: dict | None = None, shard: str = "") -> None:  # fmt: skip
    from agentic_humanoids.motiongen.api import LoadedModels, _sampling_params, generate_motion, load_models
    from agentic_humanoids.motiongen.profiles import bundle_for
    from agentic_humanoids.schemas.api import MotionRequest

    k = int(sc["num_candidates"])
    variant = bundle_for(skill)[1].variant
    sfx = f"_{shard}" if shard else ""
    qp, bp = out / f"quality{sfx}.csv", out / f"batch{sfx}.csv"
    have: dict[tuple[str, int], int] = {}
    for r in _read_all(out, "quality"):
        have[(r["config"], int(r["seed"]))] = have.get((r["config"], int(r["seed"])), 0) + 1
    todo = [(s, c) for s in seeds for c in configs if have.get((c, s), 0) < len(T)]
    if not todo:
        log("quality: nothing to do")
        return
    cfg = cfg_override if cfg_override is not None else {
        "sampler": {"vram_mb_per_sample": int(sc["batch"]["sampler_vram_mb_per_sample"])}}
    if engine is None:
        t0 = time.time()
        engine = load_models(cfg).engine
        log(f"models loaded {time.time() - t0:.1f}s")
    br = BatchedReplay(engine, refine_fn=refine_fn, refine_chunk=int(sc["batch"]["refine_chunk"]))
    for seed, c in todo:
        if sum(1 for r in _read_all(out, "quality") if r["config"] == c and int(r["seed"]) == seed) >= len(T):
            log(f"quality {c} s{seed}: done by another shard, skipped")
            continue
        rids = [f"{config_slug(c)}_t{j:02d}_s{seed}" for j in range(len(T))]
        reqs = [MotionRequest.model_validate(make_request(T[j], seed, k, skill, c, rids[j], _rel(out / "requests")))
                for j in range(len(T))]
        params = _sampling_params(reqs[0], engine.cfg, skill)
        t0 = time.time()
        tim = br.prepare(reqs, params, variant)
        rows = []
        tp = time.time()
        for j, req in enumerate(reqs):
            res = generate_motion(req, models=LoadedModels(engine=br.engine(j)), cfg=cfg)
            rows.append(request_row(res.model_dump(mode="json"), config=c, target_index=j, seed=seed))
        tim.update(config=c, seed=seed, post_s=time.time() - tp, wall_s=time.time() - t0, **_host())
        _append(qp, rows, QUALITY_FIELDS)
        _append(bp, [tim], list(tim))
        ok = [r for r in rows if r["state"] == "SUCCEEDED"]
        log(f"quality {c} s{seed}: {len(ok)}/{len(rows)} ok, pre-IK sel med "
            f"{np.nanmedian([r['err_pre_sel_m'] for r in ok]) if ok else float('nan'):.3f} m, feasible "
            f"{np.mean([r['feasible_share'] for r in rows]):.2f}, sample {tim['sample_s']:.0f}s ({tim['n_chunks']}x"
            f"{tim['chunk_size']}), retarget {tim['retarget_s']:.0f}s, refine {tim['refine_s']:.0f}s, post "
            f"{tim['post_s']:.0f}s, mem {tim['peak_mem_gb']} GB")


def phase_latency(sc: dict, out: Path, skill: str, T: np.ndarray, configs: list[str], models=None,
                  shard: str = "") -> None:  # fmt: skip
    from agentic_humanoids.motiongen.api import generate_motion, load_models

    k, seed, n = int(sc["num_candidates"]), int(sc["latency"]["seed"]), int(sc["latency"]["n_targets"])
    lp = out / (f"latency_{shard}.csv" if shard else "latency.csv")
    done = {(r["config"], int(r["target_index"])) for r in _read_all(out, "latency")}
    todo = [(j, c) for j in range(n) for c in configs if (c, j) not in done]
    if not todo:
        log("latency: nothing to do")
        return
    if models is None:
        t0 = time.time()
        models = load_models()            # library defaults, unmodified
        log(f"models loaded {time.time() - t0:.1f}s")
        w = generate_motion(make_request(T[0], 99, k, skill, configs[-1], "warmup", _rel(out / "latency_requests")),
                            models=models)
        log(f"warm-up request {w.state.value} {w.timings.total_s:.1f}s (JAX compile, not recorded)")
    order = 0
    for j in range(n):
        cs = [c for c in configs if (c, j) not in done]
        np.random.default_rng(j).shuffle(cs)          # round-robin, shuffled per round (host load drifts)
        for c in cs:
            rid = f"lat_{config_slug(c)}_t{j:02d}_s{seed}"
            res = generate_motion(make_request(T[j], seed, k, skill, c, rid, _rel(out / "latency_requests")), models=models)
            row = request_row(res.model_dump(mode="json"), config=c, target_index=j, seed=seed, kind="latency")
            row.update(order=order, **_host())
            order += 1
            _append(lp, [row], QUALITY_FIELDS + HOST_FIELDS + ["order"])
            log(f"latency {c} t{j}: {row['state']} sample {row['sample_s']:.1f}s retarget {row['retarget_s']:.1f}s "
                f"refine {row['refine_s']:.1f}s ik {row['ik_s']:.2f}s total {row['total_s']:.1f}s")


def phase_profile(sc: dict, out: Path, skill: str, T: np.ndarray, models=None) -> None:
    import torch

    from agentic_humanoids.motiongen.api import _sampling_params, load_models
    from agentic_humanoids.motiongen.hint_frame import to_hint_frame
    from agentic_humanoids.motiongen.hints import build_hint
    from agentic_humanoids.motiongen.sampling import validate_params
    from agentic_humanoids.motiongen.upstream_adapted import guided_diffusion as gd
    from agentic_humanoids.schemas.api import MotionRequest

    pp = out / "profile.json"
    prof = json.loads(pp.read_text()) if pp.exists() else {}
    todo = [c for c in sc["profile"]["configs"] if c not in prof]
    if not todo:
        return
    models = models or load_models()
    eng = models.engine
    sampler = eng.sampler
    n = int(sc["profile"]["n"])
    spec = eng.registry.get(skill)
    hr = build_hint(spec, to_hint_frame(T[0], "robot_base", None, skill=skill, cfg=eng.cfg).hint)
    hints = np.repeat(hr.hint[None], n, axis=0)
    for c in todo:
        req = MotionRequest.model_validate(make_request(T[0], 0, n, skill, c, "profile", _rel(out)))
        p = validate_params({**_sampling_params(req, eng.cfg, skill), "seed": 0, "num_candidates": n})
        acc = {"forward_s": 0.0, "n_forward": 0, "guide_s": 0.0, "n_guide_calls": 0}
        orig_guide, m = gd.GuidedSpacedDiffusion.guide, sampler._model
        orig_fwd = m.forward

        def timed_guide(self, *a, **kw):
            torch.cuda.synchronize()
            t = time.time()
            r = orig_guide(self, *a, **kw)
            torch.cuda.synchronize()
            acc["guide_s"] += time.time() - t
            acc["n_guide_calls"] += 1
            return r

        def timed_fwd(*a, **kw):
            torch.cuda.synchronize()
            t = time.time()
            r = orig_fwd(*a, **kw)
            torch.cuda.synchronize()
            acc["forward_s"] += time.time() - t
            acc["n_forward"] += 1
            return r

        gd.GuidedSpacedDiffusion.guide, m.forward = timed_guide, timed_fwd
        try:
            t0 = time.time()
            _, st = sampler.sample([hr.text] * n, hints, p)
            acc["wall_s"] = time.time() - t0
        finally:
            gd.GuidedSpacedDiffusion.guide, m.forward = orig_guide, orig_fwd
        acc.update(n_samples=n, total_guide_steps=p.effective()["total_guide_steps"],
                   n_denoise_steps=p.effective()["n_denoise_steps"], **_host())
        prof[c] = acc
        pp.write_text(json.dumps(prof, indent=1))
        log("profile", c, {k: round(v, 2) if isinstance(v, float) else v for k, v in acc.items()})


# ----------------------------------------------------------------------------------------------- report
def _cm(v: float, nd: int = 1) -> str:
    return "-" if v is None or not np.isfinite(v) else f"{100 * v:.{nd}f}"


def _fmt(v: Any, nd: int = 1) -> str:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "-"
    return "-" if not np.isfinite(f) else f"{f:.{nd}f}"


def paired_savings(rows: list[dict], a: str, b: str, keys: tuple[str, ...] = ("sample_s", "total_s")
                   ) -> dict[str, dict[str, Any]]:  # fmt: skip
    """Per-request time saved by ``b`` against ``a`` (``a - b`` in s), paired by ``(target_index, seed)``, per key.

    Returns ``{key: {"per_pair": [...], "median": s, "median_rel": share of a's time, "n": pairs}}``; the latency arm
    has only a few requests per config, so the report lists every pair instead of a bootstrap interval.

    Example:
        >>> rows = [{"config": "a", "target_index": t, "seed": 0, "total_s": 100.0 + 10 * t} for t in range(3)]
        >>> rows += [{"config": "b", "target_index": t, "seed": 0, "total_s": 60.0 + 20 * t} for t in range(3)]
        >>> s = paired_savings(rows, "a", "b", ("total_s",))["total_s"]; s["per_pair"], s["median"], s["n"]
        ([40.0, 30.0, 20.0], 30.0, 3)
        >>> round(s["median_rel"], 3)
        0.273
    """
    out: dict[str, dict[str, Any]] = {}
    for key in keys:
        fa = {(int(r["target_index"]), int(r["seed"])): float(r.get(key) or "nan") for r in rows if r["config"] == a}
        fb = {(int(r["target_index"]), int(r["seed"])): float(r.get(key) or "nan") for r in rows if r["config"] == b}
        ks = sorted(k for k in fa if k in fb and np.isfinite(fa[k]) and np.isfinite(fb[k]))
        d = [round(fa[k] - fb[k], 1) for k in ks]
        rel = [(fa[k] - fb[k]) / fa[k] for k in ks if fa[k]]
        out[key] = {"per_pair": d, "median": float(np.median(d)) if d else float("nan"),
                    "median_rel": float(np.median(rel)) if rel else float("nan"), "n": len(ks)}
    return out


def phase_report(sc: dict, out: Path, skill: str, configs: list[str]) -> dict[str, Any]:
    qrows, lrows, brows = (_dedupe(_read_all(out, "quality"), ("config", "target_index", "seed")),
                           _dedupe(_read_all(out, "latency"), ("config", "target_index", "seed")),
                           _dedupe(_read_all(out, "batch"), ("config", "seed")))
    prof = json.loads((out / "profile.json").read_text()) if (out / "profile.json").exists() else {}
    q, lat = aggregate_quality(qrows), aggregate_latency(lrows)
    ref, cur = sc["reference"], sc["current_default"]
    tol = sc["tolerance"]
    batch: dict[str, dict] = {}
    for c in {r["config"] for r in brows}:
        rs = [r for r in brows if r["config"] == c]
        batch[c] = {"s_per_sample": float(np.mean([float(r["s_per_sample"]) for r in rs])),
                    "refine_iters_med": float(np.nanmedian([float(r["refine_iters_med"]) for r in rs])),
                    "seeds": sorted(int(r["seed"]) for r in rs)}
    cs = [c for c in configs if c in q]
    summary: dict[str, Any] = {"skill": skill, "reference": ref, "current_default": cur, "tolerance": tol,
                               "quality": q, "latency": lat, "batch": batch, "profile": prof,
                               "n_quality_rows": len(qrows), "n_latency_rows": len(lrows)}
    keys = [("err_pre_sel_m", "median"), ("feasible_share", "mean"), ("accel_sel", "median"), ("ik_corr_sel_m", "median")]
    deltas: dict[str, dict] = {}
    for base in (ref, cur):
        if base not in q:
            continue
        deltas[base] = {c: {k: paired_delta(qrows, base, c, k, stat=s) for k, s in keys} for c in cs if c != base}
    summary["paired_deltas"] = deltas
    lines = [f"# 033.2 latency study ({skill}, run `{_rel(out)}`)", ""]
    if ref in q and ref in lat:
        sel = select_fastest({c: q[c] for c in cs}, lat, ref, tol)
        # the spec hypothesis is checked on the sampling stage by select_fastest; record the whole-request verdict too
        sel["hypothesis_pass_total"] = bool(np.isfinite(sel["speedup_total"])
                                            and sel["speedup_total"] >= tol["hypothesis_speedup"])
        summary["selection_vs_reference"] = sel
        if cur in q and cur in lat:
            summary["selection_vs_current"] = select_fastest({c: q[c] for c in cs}, lat, cur, tol)
        lines += [f"Rule (fastest sampling stage within tolerance of `{ref}`, go if >= {tol['min_speedup']}x): "
                  f"**{'GO' if sel['go'] else 'NO-GO'}** -> `{sel['choice']}` ({sel['reason']}); end-to-end speedup "
                  f"{sel['speedup_total']}x. Hypothesis (>= {tol['hypothesis_speedup']}x within +2 cm / +10 pp), "
                  f"sampling stage: **{'PASS' if sel['hypothesis_pass'] else 'FAIL'}** {sel['hypothesis_configs']}; "
                  f"whole request (`{sel['choice']}`, {sel['speedup_total']}x): "
                  f"**{'PASS' if sel['hypothesis_pass_total'] else 'FAIL'}**.", ""]
        if "selection_vs_current" in summary:
            s2 = summary["selection_vs_current"]
            lines += [f"Same rule against the current default `{cur}`: fastest within tolerance `{s2['fastest_eligible']}`"
                      f" ({s2['speedup']}x sampling, {s2['speedup_total']}x end-to-end).", ""]
        if cur in lat and sel["choice"] in lat and sel["choice"] != cur:
            sv = paired_savings(lrows, cur, sel["choice"])
            summary["latency_savings_vs_current"] = {"config": sel["choice"], "base": cur, **sv}
            lines += [f"Time saved per live request by `{sel['choice']}` against `{cur}` (paired by target, s): "
                      f"sampling {sv['sample_s']['per_pair']} (median {sv['sample_s']['median']:.1f}), whole request "
                      f"{sv['total_s']['per_pair']} (median {sv['total_s']['median']:.1f}, "
                      f"{100 * sv['total_s']['median_rel']:.0f} %); {sv['total_s']['n']} pairs.", ""]
    lines += ["## Quality (robot space, after retarget + refine + import; IK = 130 arm IK)", "",
              "| config | guide steps | n | ok | pre-IK err sel med / p90 (cm) | best-of-K med (cm) | all-cand med (cm) | "
              "infeasible share | IK corr sel med (cm) | post-IK max (mm) | peak accel med (rad/s2) | peak speed med | "
              "seed sd med (cm) | checks |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    checks = (summary.get("selection_vs_reference") or {}).get("checks", {})
    gsteps = {r["config"]: r["total_guide_steps"] for r in brows}
    for c in cs:
        a = q[c]
        ck = checks.get(c, {})
        fails = [k for k, v in ck.items() if not v]
        lines.append(f"| {c} | {gsteps.get(c, '-')} | {a['n']} | {a['success']:.2f} | {_cm(a['err_sel_med_m'])} / "
                     f"{_cm(a['err_sel_p90_m'])} | {_cm(a['err_best_med_m'])} | {_cm(a['err_all_med_m'])} | "
                     f"{a['infeasible']:.3f} | {_cm(a['ik_corr_sel_med_m'])} | {_fmt(1000 * a['err_post_sel_max_m'], 2)} | "
                     f"{_fmt(a['accel_sel_med'], 0)} | {_fmt(a['speed_sel_med'], 3)} | {_cm(a['seed_sd_med_m'])} | "
                     f"{'ok' if ck and not fails else ('fail: ' + ','.join(fails)) if fails else '-'} |")
    lines += ["", "## Latency per live K=8 request (s; median, p90 in brackets; real generate_motion calls)", "",
              "| config | n | sample | retarget | refine | import | IK | validate | rank (ms) | total | sampling speedup | "
              "end-to-end speedup | batch s/sample |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    rl = lat.get(ref, {})
    for c in configs:
        if c not in lat:
            continue
        L = lat[c]
        sp = rl.get("sample_s_med", float("nan")) / L["sample_s_med"] if L["sample_s_med"] else float("nan")
        st = rl.get("total_s_med", float("nan")) / L["total_s_med"] if L["total_s_med"] else float("nan")
        lines.append(f"| {c} | {int(L['n'])} | " + " | ".join(
            f"{_fmt(L[s + '_med'], 2 if s in ('import_s', 'ik_s', 'validate_s') else 1)} "
            f"({_fmt(L[s + '_p90'], 2 if s in ('import_s', 'ik_s', 'validate_s') else 1)})"
            for s in ("sample_s", "retarget_s", "refine_s", "import_s", "ik_s", "validate_s", "rank_ms", "total_s"))
            + f" | {_fmt(sp, 2)} | {_fmt(st, 2)} | {_fmt(batch.get(c, {}).get('s_per_sample'), 3)} |")
    for base, dd in deltas.items():
        lines += ["", f"## Paired differences vs `{base}` (same target and seed; 95 % bootstrap interval)", "",
                  "| config | d pre-IK err sel median (cm) | d feasible share (mean) | d peak accel median (rad/s2) | "
                  "d IK corr median (cm) | pairs |", "|---|---|---|---|---|---|"]
        for c, d in dd.items():
            e, f, a, i = (d[k] for k, _ in keys)
            lines.append(f"| {c} | {_cm(e['delta'])} [{_cm(e['lo'])}, {_cm(e['hi'])}] | {_fmt(f['delta'], 3)} "
                         f"[{_fmt(f['lo'], 3)}, {_fmt(f['hi'], 3)}] | {_fmt(a['delta'], 0)} [{_fmt(a['lo'], 0)}, "
                         f"{_fmt(a['hi'], 0)}] | {_cm(i['delta'])} [{_cm(i['lo'])}, {_cm(i['hi'])}] | {e['n']} |")
    if prof:
        lines += ["", "## Sampler profile (one K=8 call, cuda-synchronised timers)", "",
                  "| config | denoise steps | guide grad steps / sample | wall s | model forward s | guide gradient s |",
                  "|---|---|---|---|---|---|"]
        for c, p in prof.items():
            lines.append(f"| {c} | {p['n_denoise_steps']} | {p['total_guide_steps']} | {p['wall_s']:.1f} | "
                         f"{p['forward_s']:.1f} ({p['n_forward']} calls) | {p['guide_s']:.1f} |")
    reasons = {c: q[c]["reason_share"] for c in cs}
    allr = sorted({k for v in reasons.values() for k in v})
    if allr:
        lines += ["", "## Gate reasons (share of all candidates)", "", "| config | " + " | ".join(allr) + " |",
                  "|---|" + "---|" * len(allr)]
        for c in cs:
            lines.append(f"| {c} | " + " | ".join(f"{reasons[c].get(k, 0.0):.3f}" for k in allr) + " |")
    (out / "report.md").write_text("\n".join(lines) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        for c in cs:
            if c not in lat:
                continue
            x, y = lat[c]["sample_s_med"], 100 * q[c]["err_sel_med_m"]
            good = bool(checks.get(c)) and all(checks[c].values())
            ax.scatter(x, y, c="tab:blue" if good else "tab:gray", marker="*" if c == ref else "o")
            ax.annotate(c, (x, y), fontsize=6)
        ax.set_xscale("log")
        ax.set_xlabel("sampling stage of a K=8 request (s, median, log)")
        ax.set_ylabel("pre-IK contact error, selected (cm, median)")
        ax.set_title("033.2: blue = within tolerance of the 1000-step reference", fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "pareto.png", dpi=130)
    except Exception as exc:  # noqa: BLE001
        log("plot failed", exc)
    log("report written", out / "report.md")
    return summary


# ----------------------------------------------------------------------------------------------- main
def main(argv: list[str] | None = None, *, engine=None, refine_fn=None, models=None, cfg_override=None) -> dict:
    """CLI entry; tests inject ``engine`` / ``refine_fn`` (quality) or ``models`` (latency/profile) fakes.

    Returns ``{"targets": [...], "summary": <report summary or None>}``.

    Example (CPU, fakes; tests/unit/test_motiongen_latency_study.py)::

        main(["--out", tmp, "--phase", "targets", "quality", "report", "--configs", "1000/default", "ddim10/noburst",
              "--seeds", "0", "--n-targets", "2", "--k", "2"], engine=FakeEngine(), refine_fn=fake_refine)
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--phase", nargs="+", required=True, choices=["targets", "quality", "latency", "profile", "report"])
    ap.add_argument("--config-file", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--configs", nargs="+", default=None, help="subset of the config list (shards)")
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--n-targets", type=int, default=None)
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--latency-n", type=int, default=None)
    ap.add_argument("--walkup", action="store_true", help="use the walkup_check block (skill, out, box)")
    ap.add_argument("--shard", default="", help="suffix of this process's CSV files (parallel processes, same out dir)")
    a = ap.parse_args(argv)
    sc = load_study_config(a.config_file)
    skill, out, box = sc["skill"], sc["out"], sc["targets"]["box_robot_base"]
    if a.walkup:
        w = sc["walkup_check"]
        skill, out, box = w["skill"], w["out"], w["box_robot_base"]
    if a.out:
        out = a.out
    if a.n_targets:
        sc["targets"]["n"] = a.n_targets
    if a.k:
        sc["num_candidates"] = a.k
    if a.latency_n:
        sc["latency"]["n_targets"] = a.latency_n
    out = Path(out) if Path(out).is_absolute() else REPO / out
    out.mkdir(parents=True, exist_ok=True)
    configs = a.configs or list(sc["configs"])
    seeds = a.seeds if a.seeds is not None else list(sc["seeds"])
    log("latency_study", {"phase": a.phase, "skill": skill, "out": _rel(out), "configs": configs, "seeds": seeds, **_host()})
    T = phase_targets(sc, out, skill, box) if ("targets" in a.phase or (out / "targets.json").exists()) else None
    if T is None and any(p in a.phase for p in ("quality", "latency", "profile")):
        T = phase_targets(sc, out, skill, box)
    if "profile" in a.phase:
        phase_profile(sc, out, skill, T, models=models)
    if "quality" in a.phase:
        phase_quality(sc, out, skill, T, configs, seeds, engine=engine, refine_fn=refine_fn, cfg_override=cfg_override,
                      shard=a.shard)
    if "latency" in a.phase:
        phase_latency(sc, out, skill, T, configs, models=models, shard=a.shard)
    summary = phase_report(sc, out, skill, configs) if "report" in a.phase else None
    return {"targets": None if T is None else np.asarray(T).tolist(), "summary": summary}


if __name__ == "__main__":
    main()
