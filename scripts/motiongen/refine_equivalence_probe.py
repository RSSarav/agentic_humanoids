#!/usr/bin/env python
"""032.3 stand-refine equivalence probe: ours vs the verbatim upstream script vs the shipped file (trajgen env).

Runs variants of the stand refine on the shipped ``Button_Press_real1/base.pkl`` and writes one folder per variant
(``<out>/<device>_<variant>/result.npz + meta.json``), then ``<out>/summary.json`` and ``<out>/summary.md``:
metrics of every variant vs the shipped ``Button_Press_real2/2_0_0_0.pkl``, the port check (ours vs upstream script,
same device), the reproducibility floor of the upstream script itself (pairwise spread of its variants) and the
iteration at which two upstream runs that differ only by float rounding start to diverge.

Variants (``--variants``):
  ours                  our refine_stand in this process (max_iters = upstream 10000)
  ours@<name>           our refine_stand in a subprocess with another pytorch_kinematics (``--pk-path``)
  upstream              the upstream script, unmodified maths, this env's libraries
  upstream@<name>       same, with another pytorch_kinematics from ``--pk-path <name>=<dir>`` on PYTHONPATH
  upstream+pert<seed>   same, base joints + N(0, perturb_rad) (float32-rounding-sized input change)
  upstream@<name>+pert<seed>

Usage (repo root; CPU, then GPU through the job runner, then the summary):
  .envs/trajgen/bin/python scripts/motiongen/refine_equivalence_probe.py --out runs/motiongen/refine_equivalence/v1 \
      --device cpu --jobs 3 --pk-path pk075=.tmp/pk_0.7.5 --variants ours upstream upstream@pk075 upstream+pert0
  scripts/remote/clifford/run_job.sh <gpu> logs/refine_eq_gpu.log .envs/trajgen/bin/python \
      scripts/motiongen/refine_equivalence_probe.py --out runs/motiongen/refine_equivalence/v1 --device cuda ...
  .envs/trajgen/bin/python scripts/motiongen/refine_equivalence_probe.py --out runs/motiongen/refine_equivalence/v1 \
      --summarize-only

Sample output line (one per variant): ``cpu_upstream: n_iters 1476 cost 0.015995 vs shipped max|dq| 0.0594 rad``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from agentic_humanoids.motiongen import refine_equivalence as eq  # noqa: E402
from agentic_humanoids.motiongen.config import load_config, resolve_path  # noqa: E402

VAR_RE = re.compile(r"^(ours|upstream)(?:@(\w+))?(?:\+pert(\d+))?$")


def tag_of(device: str, variant: str) -> str:
    """Folder name of a variant, e.g. ``tag_of("cpu", "upstream@pk075+pert1") == "cpu_upstream_pk075_pert1"``."""
    return f"{device}_" + variant.replace("@", "_").replace("+", "_")


def run_variant(out: Path, device: str, variant: str, pk_paths: dict[str, str], eq_cfg: dict, chain) -> str:
    m = VAR_RE.match(variant)
    if not m:
        raise SystemExit(f"bad variant {variant!r}")
    kind, pk_name, pert = m.group(1), m.group(2), m.group(3)
    d = out / tag_of(device, variant)
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if pk_name and pk_name not in pk_paths:
        raise SystemExit(f"--pk-path {pk_name}=<dir> missing")
    if kind == "ours" and pert:
        raise SystemExit("ours runs unperturbed")
    if kind == "ours" and pk_name:
        r = eq.run_ours_stand_refine(d, device=device, pk_path=pk_paths[pk_name], eq_cfg=eq_cfg)
        res = {**r, "costs": np.array([r["final_cost"]]), "snapshots": {}}
        meta = {"n_iters": r["n_iters"], "final_cost": r["final_cost"], "info": r["info"]}
    elif kind == "ours":
        import torch

        from agentic_humanoids.motiongen.upstream_adapted.button_refine import refine_stand
        cfg = load_config({"refine": {"stand": {"max_iters": int(eq_cfg["stand"]["upstream_max_iters"])}}})
        base = eq.load_dc_pkl(resolve_path(eq_cfg["stand"]["base_pkl"]))
        grab = int(cfg["refine"]["stand"]["grab_idx"]) + int(cfg["refine"]["stand"]["start_from"])
        torch.set_num_threads(int(eq_cfg["stand"]["omp_threads"]))
        r = refine_stand(chain, base["joints"], grab, cfg, device="cuda:0" if device == "cuda" else "cpu")
        res = {"joints": r["joints"], "root_pos": r["root_pos"], "costs": np.array([r["final_cost"]]), "snapshots": {}}
        import importlib.metadata as md
        meta = {"n_iters": int(r["n_iters"]), "final_cost": float(r["final_cost"]),
                "info": {"device": "cuda:0" if (device == "cuda" and torch.cuda.is_available()) else "cpu",
                         "torch": torch.__version__, "pytorch_kinematics": md.version("pytorch_kinematics")}}
    else:
        r = eq.run_upstream_stand_refine(d, device=device, pk_path=pk_paths.get(pk_name) if pk_name else None,
                                         perturb_rad=float(eq_cfg["stand"]["perturb_rad"]) if pert else 0.0,
                                         perturb_seed=int(pert or 0), eq_cfg=eq_cfg)
        res = r
        meta = {"n_iters": r["n_iters"], "final_cost": r["final_cost"], "info": r["info"]}
    meta.update(variant=variant, device=device, wall_s=round(time.time() - t0, 1))
    np.savez(d / "result.npz", joints=res["joints"], root_pos=res["root_pos"], costs=res["costs"],
             **{f"snap_{k}": v for k, v in res["snapshots"].items()})
    (d / "meta.json").write_text(json.dumps(meta, indent=1))
    return f"{d.name}: n_iters {meta['n_iters']} cost {meta['final_cost']:.6f} wall {meta['wall_s']} s"


def load_runs(out: Path) -> dict[str, dict]:
    runs = {}
    for d in sorted(out.iterdir()):
        if (d / "result.npz").exists() and (d / "meta.json").exists():
            z = np.load(d / "result.npz")
            runs[d.name] = {"joints": z["joints"], "root_pos": z["root_pos"], "meta": json.loads((d / "meta.json").read_text()),
                            "snapshots": {int(k[5:]): z[k] for k in z.files if k.startswith("snap_")}}
    return runs


def summarize(out: Path, eq_cfg: dict, chain) -> dict:
    sc = eq_cfg["stand"]
    ship = eq.load_dc_pkl(resolve_path(sc["shipped_pkl"]))
    base = eq.load_dc_pkl(resolve_path(sc["base_pkl"]))
    runs = load_runs(out)
    rows = {}
    ship_cost = eq.stand_cost_terms(ship["joints"], base["joints"], chain)
    for name, r in runs.items():
        m = eq.stand_metrics(r["joints"], ship["joints"], ours_root=r["root_pos"], ref_root=ship["root_pos"])
        m.update(eq.task_space_metrics(r["joints"], ship["joints"], chain))
        c = eq.stand_cost_terms(r["joints"], base["joints"], chain)
        m["final_cost_abs_diff"] = abs(c["total"] - ship_cost["total"])
        rows[name] = {"variant": r["meta"]["variant"], "device": r["meta"]["device"], "n_iters": r["meta"]["n_iters"],
                      "cost": c["total"], "pytorch_kinematics": r["meta"]["info"].get("pytorch_kinematics", "env"),
                      "vs_shipped": {k: v for k, v in m.items() if k != "per_joint_max_abs_rad"},
                      "shipped_bound_violations": eq.check_bounds(m, sc["shipped_bounds"]),
                      "spec_bound_ok": m["max_abs_joint_rad"] <= float(sc["spec_max_abs_joint_rad"])}
    port = {}
    pairs = [(f"{dev}_ours{sfx}", f"{dev}_upstream{sfx}") for dev in ("cpu", "cuda")
             for sfx in [""] + sorted({n[len(f"{dev}_ours"):] for n in runs if n.startswith(f"{dev}_ours_")})]
    for na, nb in pairs:
        a, b = runs.get(na), runs.get(nb)
        dev = f"{na} vs {nb}"
        if a and b:
            m = eq.stand_metrics(a["joints"], b["joints"], ours_root=a["root_pos"], ref_root=b["root_pos"])
            m["n_iters_abs_diff"] = abs(int(a["meta"]["n_iters"]) - int(b["meta"]["n_iters"]))
            port[dev] = {"max_abs_joint_rad": m["max_abs_joint_rad"], "max_abs_root_m": m["max_abs_root_m"],
                         "n_iters": [a["meta"]["n_iters"], b["meta"]["n_iters"]],
                         "violations": eq.check_bounds(m, sc["port_bounds"])}
    up = {n: r["joints"] for n, r in runs.items() if r["meta"]["variant"].startswith("upstream")}
    spread = eq.pairwise_spread(up) if len(up) > 1 else None
    div = {}
    for dev in ("cpu", "cuda"):
        ref = runs.get(f"{dev}_upstream")
        for n, r in runs.items():
            if ref and n != f"{dev}_upstream" and n.startswith(f"{dev}_upstream") and r["snapshots"]:
                div[f"{dev}_upstream vs {n}"] = eq.divergence_curve(ref["snapshots"], r["snapshots"])
    ups = [r for n, r in rows.items() if r["variant"].startswith("upstream")]
    agg = {k: max(r["vs_shipped"][k] for r in ups) for k in
           ("max_abs_joint_rad", "window_max_abs_joint_rad", "window_wrist_max_m", "hand_rot_max_deg",
            "hand_pos_max_m", "final_cost_abs_diff", "max_abs_root_m", "hold_max_abs_joint_rad")}
    summary = {"shipped_cost": ship_cost, "variants": rows, "port_check": port, "upstream_spread": spread,
               "divergence": div, "max_vs_shipped_over_upstream_variants": agg,
               "n_upstream_variants": len(ups), "n_upstream_within_spec_0036": sum(r["spec_bound_ok"] for r in ups),
               "n_variants_within_shipped_bounds": sum(not r["shipped_bound_violations"] for r in rows.values()),
               "shipped_bounds": sc["shipped_bounds"], "port_bounds": sc["port_bounds"]}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    lines = ["| variant | device | pk | iters | cost | max dq (rad) | window dq | wrist in window (mm) | hand rot (deg) | "
             "within 0.036 | within new bounds |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, r in rows.items():
        v = r["vs_shipped"]
        lines.append(f"| {r['variant']} | {r['device']} | {r['pytorch_kinematics']} | {r['n_iters']} | {r['cost']:.6f} | "
                     f"{v['max_abs_joint_rad']:.4f} | {v['window_max_abs_joint_rad']:.4f} | "
                     f"{1e3 * v['window_wrist_max_m']:.2f} | {v['hand_rot_max_deg']:.2f} | {'yes' if r['spec_bound_ok'] else 'no'} | "
                     f"{'yes' if not r['shipped_bound_violations'] else 'no: ' + '; '.join(r['shipped_bound_violations'])} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--variants", nargs="*", default=["ours", "upstream"])
    ap.add_argument("--pk-path", action="append", default=[], help="name=dir with another pytorch_kinematics")
    ap.add_argument("--jobs", type=int, default=1, help="parallel upstream subprocesses (CPU)")
    ap.add_argument("--summarize-only", action="store_true")
    a = ap.parse_args(argv)
    out = resolve_path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    eq_cfg = eq.load_equivalence_config()
    pk_paths = dict(s.split("=", 1) for s in a.pk_path)
    import pytorch_kinematics as pk
    chain = pk.build_chain_from_urdf(open(resolve_path(load_config()["paths"]["g1_urdf"])).read())
    if not a.summarize_only:
        ours = [v for v in a.variants if v == "ours"]          # in-process; everything else is a subprocess
        rest = [v for v in a.variants if v != "ours"]
        for v in ours:
            print(run_variant(out, a.device, v, pk_paths, eq_cfg, chain), flush=True)
        with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex:
            for line in ex.map(lambda v: run_variant(out, a.device, v, pk_paths, eq_cfg, chain), rest):
                print(line, flush=True)
    s = summarize(out, eq_cfg, chain)
    for n, r in s["variants"].items():
        print(f"{n}: n_iters {r['n_iters']} cost {r['cost']:.6f} vs shipped max|dq| {r['vs_shipped']['max_abs_joint_rad']:.4f} rad")
    print("port check:", json.dumps(s["port_check"]))
    print("upstream spread:", json.dumps(s["upstream_spread"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
