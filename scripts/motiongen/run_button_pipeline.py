#!/usr/bin/env python3
"""Run the button pipeline (032.3) for one target and save candidates + a JSON summary. Trajgen env, one GPU.

  scripts/remote/clifford/run_job.sh <gpu> logs/button_pipeline.log .envs/trajgen/bin/python \
    scripts/motiongen/run_button_pipeline.py \
      --target 1.2 -0.15 1.15 --variant approach --seed 0 --k 8 --out runs/motiongen/button_approach_demo \
      [--respacing ddim50] [--repeat 2] [--profile shipped_affine_v0 | --offset dx dy dz]

``--profile`` / ``--offset`` replace the hint map of the variant's skill (``hint_frame.per_skill.<skill>``:
``press_button`` for ``approach``, ``press_button_stand`` for ``stand``); ``--offset`` is the ``identity`` profile with
that offset (hint = target + offset, robot axes). summary.json records the profile the candidates were generated
with (their provenance), not the flag.

Writes: <out>/cand_<i>.npz (q27, q29, root_pos (+0.035 z fix applied for q29/root_pos_fixed), root_quat, fps,
contact_frame, target, hand_error, accepted), <out>/summary.json (timings per stage, per-candidate errors/reasons).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

#: map profiles the flags accept (``file`` = the skill's configured calibration file, i.e. no change)
PROFILES = ("identity", "shipped_affine_v0", "file")


def hint_overrides(variant: str, profile: str | None = None,
                   offset: Sequence[float] | None = None) -> dict[str, Any] | None:
    """``ButtonEngine`` config overrides for ``--profile`` / ``--offset`` (``None`` = the configured maps).

    They go under ``hint_frame.per_skill.<the variant's skill>``: a global ``hint_frame`` key loses against the skill's
    own ``per_skill`` entry (both button skills have one). ``offset`` is the ``identity`` profile with that
    ``offset_xyz``, so it cannot be combined with another profile (``ValueError``).

    Example:
        >>> hint_overrides("approach", profile="shipped_affine_v0")
        {'hint_frame': {'per_skill': {'press_button': {'profile': 'shipped_affine_v0'}}}}
        >>> hint_overrides("stand", offset=[0.0, 0.0, 0.1])
        {'hint_frame': {'per_skill': {'press_button_stand': {'profile': 'identity', 'offset_xyz': [0.0, 0.0, 0.1]}}}}
        >>> hint_overrides("approach") is None
        True
    """
    from agentic_humanoids.motiongen.pipelines.button import press_skill_for, press_variants

    if variant not in press_variants():
        raise ValueError(f"variant must be one of {press_variants()}, got {variant!r}")
    if profile is not None and profile not in PROFILES:
        raise ValueError(f"profile must be one of {PROFILES}, got {profile!r}")
    ov: dict[str, Any] = {}
    if profile is not None:
        ov["profile"] = profile
    if offset is not None:
        if profile not in (None, "identity"):
            raise ValueError(f"--offset is the identity profile plus an offset; it cannot be combined with {profile!r}")
        ov.update(profile="identity", offset_xyz=[float(v) for v in offset])
    return {"hint_frame": {"per_skill": {press_skill_for(variant): ov}}} if ov else None


def effective_profile(cands: list[dict[str, Any]]) -> str | None:
    """The hint-map profile the candidates were generated with (their provenance; ``None`` without candidates or when
    they disagree).

    Example:
        >>> effective_profile([{"provenance": {"profile": "file"}}, {"provenance": {"profile": "file"}}])
        'file'
        >>> effective_profile([]) is None
        True
    """
    profs = {(c.get("provenance") or {}).get("profile") for c in cands}
    return profs.pop() if len(profs) == 1 else None


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Command-line arguments (see the module docstring).

    Example:
        >>> a = parse_args(["--target", "1.2", "-0.15", "1.15", "--out", "runs/x", "--profile", "identity"])
        >>> a.variant, a.profile, a.offset, a.k
        ('approach', 'identity', None, 8)
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--target", type=float, nargs=3, required=True)
    ap.add_argument("--frame", default="robot_base")
    ap.add_argument("--variant", default="approach", choices=["approach", "stand"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--respacing", default=None)
    ap.add_argument("--profile", default=None, choices=list(PROFILES),
                    help="hint map of the variant's skill (hint_frame.per_skill.<skill>.profile)")
    ap.add_argument("--offset", type=float, nargs=3, default=None,
                    help="identity map with this hint_frame.per_skill.<skill>.offset_xyz (robot axes, m)")
    ap.add_argument("--repeat", type=int, default=1, help="run the call this many times (2nd call = warm timings)")
    ap.add_argument("--out", required=True)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None, engine_factory: Callable[[dict | None], Any] | None = None) -> dict:
    """Run the pipeline, write the candidates and summary.json; returns the summary. ``engine_factory(cfg)`` builds
    the engine (default ``ButtonEngine``; tests pass a CPU fake).

    Example (GPU, trajgen)::

        main(["--target", "1.2", "-0.15", "1.15", "--out", "runs/motiongen/button_approach_demo"])["profile"]   # 'file'
    """
    a = parse_args(argv)
    try:
        cfg = hint_overrides(a.variant, a.profile, a.offset)
    except ValueError as exc:
        raise SystemExit(f"run_button_pipeline.py: {exc}") from exc
    if engine_factory is None:
        from agentic_humanoids.motiongen.pipelines.button import ButtonEngine

        engine_factory = ButtonEngine
    eng = engine_factory(cfg)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    params = {"respacing": a.respacing} if a.respacing else None
    runs = []
    run: dict[str, Any] = {}
    for r in range(a.repeat):
        t = time.time()
        run = eng.run(tuple(a.target), a.frame, a.variant, a.seed, a.k, params=params)
        wall = time.time() - t
        runs.append({"call": r, "wall_s": wall, "timings": run["timings"], "meta": run["meta"]})
        print(f"call {r}: wall {wall:.1f}s timings "
              f"{({k: round(v, 1) for k, v in run['timings'].items() if isinstance(v, float)})}", flush=True)
    cands = run.get("candidates") or []
    summary = {"target": a.target, "frame": a.frame, "variant": a.variant, "seed": a.seed, "k": a.k,
               "respacing": a.respacing, "profile": effective_profile(cands), "profile_flag": a.profile,
               "offset": a.offset, "hint_overrides": cfg, "calls": runs,
               "candidates": [{"i": c["candidate_index"], "hand_error_m": c["hand_error_m"], "accepted": c["accepted"],
                               "reject_reasons": c["reject_reasons"], "contact_frame": c["contact_frame"],
                               "T": int(c["q27"].shape[0]), "refine_s": c["refine_s"],
                               "hand_robot_base": np.asarray(c["hand_pos_robot_base"]).round(4).tolist()} for c in cands]}
    for c in cands:
        q29 = np.insert(c["q27"].astype(np.float64), [13, 13], 0.0, axis=1)
        rp = c["root_pos"].astype(np.float64).copy()
        rp[:, 2] += c["ground_offset_m"]
        np.savez(out / f"cand_{c['candidate_index']}.npz", q27=c["q27"], q=q29, root_pos=rp,
                 root_quat=c["root_quat_wxyz"].astype(np.float64), fps=20.0, contact_frame=c["contact_frame"],
                 target_pos=np.asarray(c["target_robot_base"]), hand_pos=c["hand_pos_robot_base"],
                 hand_error_m=c["hand_error_m"], accepted=c["accepted"], reject_reasons=json.dumps(c["reject_reasons"]),
                 phases=json.dumps(c["phases"]))
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=lambda o: o.tolist()
                                                 if hasattr(o, "tolist") else str(o)))
    print(json.dumps([(s["i"], round(s["hand_error_m"], 3), s["accepted"], s["reject_reasons"])
                      for s in summary["candidates"]]))
    return summary


if __name__ == "__main__":
    main()
