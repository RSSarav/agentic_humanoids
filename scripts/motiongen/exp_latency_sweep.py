#!/usr/bin/env python3
"""Issue 033.2: generation latency vs accuracy sweep over (respacing x guide-schedule variant). trajgen env, one GPU.

  scripts/remote/clifford/run_job.sh 3 logs/motiongen_gen_latency.log .envs/trajgen/bin/python \
      scripts/motiongen/exp_latency_sweep.py --out runs/gen_latency/v1

Per configuration:
  * accuracy batch: N fixed targets (stand skill: x 0.25-0.40, y -0.40..0, z 0.90-1.30 robot_base; the benchmark range)
    x K candidates per target, one sampler call per seed. HumanML3D-space metrics (no retarget): wrist-to-hint error at
    the most-forward wrist frame (the frame the retargeter calls contact) and over the hinted frames; reject proxy =
    error > 0.15 m; stand: max horizontal pelvis drift.
  * latency run: one full K=8 pipeline request (sample -> retarget -> refine, no IK) on target 0, seed 0, giving the
    per-stage wall times and the robot hand error after retarget+refine.
  * profile (default config only): split of the sampling time into model forward and guide-gradient time.
Resumable: rows already in results.csv / latency.csv are skipped. Writes results.csv, latency.csv, profile.json,
summary.json, report.md, pareto.png and, on a "go", configs/motiongen/sampling.yaml ('recommended:' block).
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np



def main(argv: list[str] | None = None, engine=None) -> dict:
    """Run the sweep; ``engine`` injects a :class:`ButtonEngine`-like object (tests pass one with a mocked sampler).

    Returns the summary dict (also written to ``<out>/summary.json``).

    Example (CPU, mocked sampler; see tests/unit/test_motiongen_sampling_sweep.py)::

        main(["--out", tmp, "--n-targets", "1", "--k", "1", "--respacings", "none", "ddim50", "--variants",
              "default", "--no-latency", "--no-profile"], engine=FakeEngine())["selection"]["choice"]
        # 'ddim50/default'
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--skill", default="press_button_stand")
    ap.add_argument("--n-targets", type=int, default=8)
    ap.add_argument("--k", type=int, default=2, help="candidates per target in the accuracy batch")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--respacings", nargs="+", default=["none", "ddim250", "ddim100", "ddim50"])
    ap.add_argument("--variants", nargs="+", default=["default", "scaled", "noburst"])
    ap.add_argument("--latency-k", type=int, default=8)
    ap.add_argument("--no-latency", action="store_true")
    ap.add_argument("--latency-configs", nargs="+", default=None, help="only these configs get the full K=8 latency run")
    ap.add_argument("--no-profile", action="store_true")
    ap.add_argument("--write-config", action="store_true", help="write configs/motiongen/sampling.yaml on a go")
    ap.add_argument("--out", required=True)
    ap.add_argument("--report-only", action="store_true", help="rebuild report/summary from the CSVs (no model, no GPU)")
    a = ap.parse_args(argv)

    from agentic_humanoids.motiongen.config import load_config, repo_root, resolve_path
    from agentic_humanoids.motiongen.hint_frame import to_hint_frame
    from agentic_humanoids.motiongen.hints import build_hint, denormalize_hint
    from agentic_humanoids.motiongen.latency import guide_variant, pareto_front, select_config, total_guide_steps
    from agentic_humanoids.motiongen.pipelines.button import ButtonEngine
    from agentic_humanoids.motiongen.profiles import bundle_for
    from agentic_humanoids.motiongen.registry import load_registry
    from agentic_humanoids.motiongen.sampling import SamplingParams

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    spec = load_registry().get(a.skill)
    variant = bundle_for(spec.skill_id)[1].variant
    rng = np.random.default_rng(123)
    if variant == "stand":
        T = np.column_stack([rng.uniform(0.25, 0.40, a.n_targets), rng.uniform(-0.40, 0.0, a.n_targets),
                             rng.uniform(0.90, 1.30, a.n_targets)])
    else:
        T = np.column_stack([rng.uniform(1.45, 1.85, a.n_targets), rng.uniform(-0.40, 0.0, a.n_targets),
                             rng.uniform(0.90, 1.10, a.n_targets)])
    (out / "targets.json").write_text(json.dumps({"skill": spec.skill_id, "targets_robot_base": T.round(4).tolist()}))
    hps = [to_hint_frame(t, skill=spec.skill_id) for t in T]
    hrs = [build_hint(spec, hp.hint) for hp in hps]
    if a.report_only:
        a.no_profile, a.no_latency, a.seeds = True, True, []
    else:
        eng = engine if engine is not None else ButtonEngine()
        sampler = eng.sampler

    def configs():
        for r in a.respacings:
            for v in a.variants:
                resp = None if r == "none" else r
                yield ("default" if resp is None else resp) + "/" + v, resp, v


    def read_csv(p):
        return list(csv.DictReader(open(p))) if p.exists() else []


    def append(p, row):
        new = not p.exists()
        with open(p, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)


    def hml_metrics(motion, hint_abs, target_hml):
        """motion (22,3,196), hint_abs (196,22,3): errors of joint 21 (right wrist)."""
        wr = motion[21].T                                   # (196,3)
        mask = np.abs(hint_abs[:, 21]).sum(-1) != 0
        t_star = int(np.argmax(wr[:, 2]))                   # most forward (HumanML3D z = forward)
        e_c = float(np.linalg.norm(wr[t_star] - target_hml))
        e_h = float(np.linalg.norm(wr[mask] - hint_abs[mask, 21], axis=1).mean()) if mask.any() else float("nan")
        pel = motion[0].T
        drift = float(np.linalg.norm(pel[:, [0, 2]] - pel[:1, [0, 2]], axis=1).max())
        return e_c, e_h, drift, t_star


    res_p, lat_p = out / "results.csv", out / "latency.csv"
    done = {(r["config"], int(r["seed"])) for r in read_csv(res_p)}
    done_lat = {r["config"] for r in read_csv(lat_p)}

    # ---------------------------------------------------------------- profile (forward vs guide gradient)
    if not a.no_profile and not (out / "profile.json").exists():
        import torch

        from agentic_humanoids.motiongen.upstream_adapted import guided_diffusion as gd

        acc = {"forward_s": 0.0, "n_forward": 0, "guide_s": 0.0, "n_guide": 0}
        orig_guide = gd.GuidedSpacedDiffusion.guide

        def timed_guide(self, *args, **kw):
            torch.cuda.synchronize(); t = time.time()
            r = orig_guide(self, *args, **kw)
            torch.cuda.synchronize(); acc["guide_s"] += time.time() - t; acc["n_guide"] += 1
            return r

        m = sampler._model
        orig_fwd = m.forward

        def timed_fwd(*args, **kw):
            torch.cuda.synchronize(); t = time.time()
            r = orig_fwd(*args, **kw)
            torch.cuda.synchronize(); acc["forward_s"] += time.time() - t; acc["n_forward"] += 1
            return r

        gd.GuidedSpacedDiffusion.guide = timed_guide
        m.forward = timed_fwd
        n = min(8, len(hrs))
        t0 = time.time()
        sampler.sample([hrs[0].text] * n, np.stack([h.hint for h in hrs[:n]]), SamplingParams(seed=0))
        acc["wall_s"] = time.time() - t0
        acc["n_samples"] = n
        gd.GuidedSpacedDiffusion.guide = orig_guide
        m.forward = orig_fwd
        (out / "profile.json").write_text(json.dumps(acc, indent=1))
        print("profile", acc, flush=True)

    # ---------------------------------------------------------------- accuracy batches
    for name, resp, gv in configs():
        for seed in a.seeds:
            if (name, seed) in done:
                continue
            p = SamplingParams(seed=seed, respacing=resp, guide_steps=guide_variant(resp, gv))
            hints = np.repeat(np.stack([h.hint for h in hrs]), a.k, axis=0)
            texts = [hrs[0].text] * len(hints)
            t0 = time.time()
            motion, tim = sampler.sample(texts, hints, p)
            wall = time.time() - t0
            habs = denormalize_hint(hints)
            rows = [hml_metrics(motion[i], habs[i], hps[i // a.k].hint) for i in range(len(hints))]
            ec = np.array([r[0] for r in rows]); eh = np.array([r[1] for r in rows]); dr = np.array([r[2] for r in rows])
            row = {"config": name, "respacing": resp or "none", "guide": gv, "seed": seed, "n_samples": len(hints),
                   "guide_steps_total": total_guide_steps(resp, gv), "sample_s": round(tim["sample_s"], 2),
                   "s_per_sample": round(tim["sample_s"] / len(hints), 3),
                   "err_contact_med_m": round(float(np.median(ec)), 4), "err_contact_mean_m": round(float(ec.mean()), 4),
                   "err_contact_p90_m": round(float(np.quantile(ec, 0.9)), 4),
                   "err_hint_mean_m": round(float(np.nanmean(eh)), 4), "reject_proxy": round(float((ec > 0.15).mean()), 3),
                   "pelvis_drift_max_m": round(float(dr.max()), 4), "wall_s": round(wall, 1)}
            append(res_p, row)
            print("acc", row, flush=True)

    # ---------------------------------------------------------------- per-request latency (full pipeline, K=8, no IK)
    if not a.no_latency:
        for name, resp, gv in configs():
            if name in done_lat or (a.latency_configs and name not in a.latency_configs):
                continue
            params = {"respacing": resp, "guide_steps": guide_variant(resp, gv)}
            t0 = time.time()
            run = eng.run(T[0], "robot_base", variant, 0, a.latency_k, params=params)
            tm = run["timings"]
            errs = [c["hand_error_m"] for c in run["candidates"]]
            row = {"config": name, "respacing": resp or "none", "guide": gv, "k": a.latency_k,
                   "sample_s": round(tm["sample_s"], 2), "retarget_s": round(tm["retarget_s"], 2),
                   "refine_s": round(tm["refine_s"], 2), "total_s": round(tm["total_s"], 2),
                   "hand_err_best_m": round(float(min(errs)), 4), "hand_err_med_m": round(float(np.median(errs)), 4),
                   "n_accepted": int(sum(c["accepted"] for c in run["candidates"]))}
            append(lat_p, row)
            print("lat", row, flush=True)

    # ---------------------------------------------------------------- report
    acc = read_csv(res_p)
    lat = {r["config"]: r for r in read_csv(lat_p)}
    agg = []
    for name in sorted({r["config"] for r in acc}):
        rs = [r for r in acc if r["config"] == name]
        # rule metric: sampling time per sample in the common accuracy batch (same batch size, same process, back to back)
        # x 8; the measured K=8 request latency (one call, host load varies) is reported next to it where it was run.
        lat_s = float(np.mean([float(r["s_per_sample"]) for r in rs])) * 8
        agg.append({"config": name, "latency_s": lat_s, "latency_measured": name in lat,
                    "k8_sample_s": float(lat[name]["sample_s"]) if name in lat else None, "err_m": float(np.mean([float(r["err_contact_med_m"]) for r in rs])),
                    "reject": float(np.mean([float(r["reject_proxy"]) for r in rs])),
                    "err_p90_m": float(np.mean([float(r["err_contact_p90_m"]) for r in rs])),
                    "guide_steps_total": int(rs[0]["guide_steps_total"]),
                    "pipeline_total_s": float(lat[name]["total_s"]) if name in lat else None,
                    "hand_err_best_m": float(lat[name]["hand_err_best_m"]) if name in lat else None})
    base = "default/default"
    summary = {"configs": agg}
    if any(r["config"] == base for r in agg):
        sel = select_config(agg, base)
        front = pareto_front(agg)
        b = next(r for r in agg if r["config"] == base)
        hyp = [r["config"] for r in agg if b["latency_s"] / r["latency_s"] >= 5 and r["err_m"] <= b["err_m"] + 0.02
               and r["reject"] <= b["reject"] + 0.10]
        summary.update(selection=sel, pareto=[r["config"] for r in front], hypothesis_5x_configs=hyp,
                       hypothesis_pass=bool(hyp))
        lines = [f"# 033.2 latency sweep ({spec.skill_id})", "",
                 f"Targets: {a.n_targets} fixed (robot_base), K={a.k} per target, one batch per seed; 'sampling s' = 8 x the "
                 "per-sample sampling time of that common batch (the rule's latency, comparable across configs); 'K=8 req "
                 "sample s' / 'pipeline s' = one measured K=8 request (sample / sample+retarget+refine) where it was run. "
                 "Error = HumanML3D wrist-to-hint distance at the most-forward wrist frame (median over samples); reject = "
                 "share with error > 0.15 m. Host CPU load average was 80-100 on 80 cores during the run.", "",
                 "| config | guide steps | sampling s (K=8 equiv.) | speedup | K=8 req sample s | pipeline s | err med (cm) | err p90 (cm) | reject | robot hand err best-of-8 (cm) |",
                 "|---|---|---|---|---|---|---|---|---|---|"]
        for r in sorted(agg, key=lambda r: r["latency_s"]):
            f2 = (lambda v, k=1: "-" if v is None else f"{k * v:.1f}")
            lines.append(f"| {r['config']}{' *' if r['config'] in summary['pareto'] else ''} | {r['guide_steps_total']} | "
                         f"{r['latency_s']:.1f} | {b['latency_s'] / r['latency_s']:.2f} | {f2(r['k8_sample_s'])} | "
                         f"{f2(r['pipeline_total_s'])} | {100 * r['err_m']:.1f} | {100 * r['err_p90_m']:.1f} | {r['reject']:.2f} | "
                         f"{f2(r['hand_err_best_m'], 100)} |")
        lines += ["", "`*` = Pareto front (latency, error, reject). Robot hand error = best of the K=8 request after "
                  "retarget+refine (no IK) on target 0, one seed (noisy, n=1 request).", "",
                  f"Selection rule (fastest with +2 cm / +10 pp vs default and >= 2x): **{'GO' if sel['go'] else 'NO-GO'}**, "
                  f"choice `{sel['choice']}` ({sel['reason']}).",
                  f"Hypothesis (>= 5x at +2 cm / +10 pp): **{'PASS' if hyp else 'FAIL'}** {hyp}."]
        if (out / "profile.json").exists():
            pr = json.loads((out / "profile.json").read_text())
            lines += ["", f"Profile (default, N={pr['n_samples']}): wall {pr['wall_s']:.1f} s; model forward "
                      f"{pr['forward_s']:.1f} s ({pr['n_forward']} calls); guide gradients {pr['guide_s']:.1f} s "
                      f"({pr['n_guide']} calls)."]
        (out / "report.md").write_text("\n".join(lines) + "\n")
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(6, 4))
            for r in agg:
                ax.scatter(r["latency_s"], 100 * r["err_m"], c="tab:red" if r["config"] in summary["pareto"] else "tab:gray")
                ax.annotate(r["config"], (r["latency_s"], 100 * r["err_m"]), fontsize=6)
            ax.set_xscale("log"); ax.set_xlabel("K=8 sampling latency (s)"); ax.set_ylabel("median wrist-hint error (cm)")
            fig.tight_layout(); fig.savefig(out / "pareto.png", dpi=120)
        except Exception as exc:  # noqa: BLE001
            print("plot failed", exc)
        if a.write_config and sel["go"]:
            resp, gv = sel["choice"].split("/")
            resp = None if resp == "default" else resp
            rec = {"respacing": resp, "guide_steps": guide_variant(resp, gv)}
            txt = ("# Written by scripts/motiongen/exp_latency_sweep.py (issue 033.2). Merged into every generate_motion request\n"
                   f"# (generation.sampling_file). Justification: {sel['reason']}; run {out.as_posix()} (report.md).\n"
                   + json.dumps({"recommended": rec, "selection": sel}, indent=1) + "\n")
            (repo_root() / "configs/motiongen/sampling.yaml").write_text(txt)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("done", json.dumps(summary.get("selection")), flush=True)
    return summary


if __name__ == "__main__":
    main()
