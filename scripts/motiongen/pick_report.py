#!/usr/bin/env python3
"""Per-sample CSVs + markdown tables for the pick experiments (CPU, any env; reads the run of pick_experiments.py).

  .envs/sonic/bin/python scripts/motiongen/pick_report.py runs/motiongen/pick/v1 > runs/motiongen/pick/v1/report.md

Writes ``<run>/samples_<group>.csv`` (one row per candidate) and prints markdown: per-skill generation success,
pre/post-IK grasp-point error, latency; the 039 top-approach go/no-go (>= 30 % of samples are top approaches that pass
the retarget filters) and the 040 ground-pick go/no-go (>= 20 % accepted: retarget filters, pre-IK hand error <= 0.15 m,
no 043/044 validation error).
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

RUN = Path(sys.argv[1])
rows = [json.loads(x) for x in (RUN / "bench" / "rows.jsonl").read_text().splitlines() if x.strip()]
bank = [json.loads(x) for x in (RUN / "bank_eval" / "rows.jsonl").read_text().splitlines() if x.strip()] \
    if (RUN / "bank_eval" / "rows.jsonl").exists() else []
fit = json.loads((RUN / "calib" / "fit.json").read_text()) if (RUN / "calib" / "fit.json").exists() else {}
RETARGET = {"pick_distance_too_far", "hand_too_low", "heading_too_large", "moving_forward_after_grab"}


def pct(v, p):
    v = [x for x in v if x is not None]
    return float("nan") if not v else float(np.percentile(v, p))


def f(x, d=1):
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def retarget_ok(c):
    return not any(r in RETARGET or r.startswith("refine_failed") for r in (c["reasons"] or []))


ORDER = ["side_stand", "side_approach", "top_stand", "top_stand_ik", "ground"]
groups = sorted({r["group"] for r in rows}, key=lambda g: ORDER.index(g) if g in ORDER else 9)
print("| skill / variant | reachable requests | SUCCEEDED | valid candidates | pre-IK err sel. median / p90 / max (mm) | "
      "best-of-K pre-IK median (mm) | post-IK err sel. max (mm) | total s median (max) | sample / retarget / refine / IK s (median) |")
print("|---|---|---|---|---|---|---|---|---|")
for g in groups:
    rr = [r for r in rows if r["group"] == g and r["kind"] == "reachable"]
    ok = [r for r in rr if r["state"] == "SUCCEEDED"]
    cands = [c for r in rr for c in r["candidates"]]
    sel = [next(c for c in r["candidates"] if c["i"] == r["selected"]) for r in ok]
    pre = [1e3 * c["pre_ik_m"] for c in sel]
    post = [1e3 * c["post_ik_m"] for c in sel]
    bok = [min(1e3 * c["pre_ik_m"] for c in r["candidates"] if c["pre_ik_m"] is not None) for r in rr
           if any(c["pre_ik_m"] is not None for c in r["candidates"])]
    tot = [r["total_s"] for r in rr if r["candidates"]]
    st = [r["stage_timings"] or {} for r in rr if r["candidates"]]
    med = {k: pct([s.get(k) for s in st], 50) for k in ("sample_s", "retarget_s", "refine_s", "ik_s")}
    errs = {}
    for r in rr:
        if r["error"]:
            errs[r["error"]] = errs.get(r["error"], 0) + 1
    print(f"| {rr[0]['skill'] if rr else g} / {g} | {len(rr)} | {len(ok)}{' (' + ', '.join(f'{k} {v}' for k, v in errs.items()) + ')' if errs else ''} | "
          f"{sum(c['valid'] for c in cands)}/{len(cands)} | {f(pct(pre, 50))} / {f(pct(pre, 90))} / {f(pct(pre, 100))} | "
          f"{f(pct(bok, 50))} | {f(pct(post, 100), 2)} | {f(pct(tot, 50))} ({f(pct(tot, 100))}) | "
          f"{f(med['sample_s'])} / {f(med['retarget_s'])} / {f(med['refine_s'], 2)} / {f(med['ik_s'])} |")
    with open(RUN / f"samples_{g}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["target_x", "target_y", "target_z", "arm", "cand", "valid", "selected", "reasons", "pre_ik_mm", "post_ik_mm",
                    "top", "palm_z", "fingers_z", "approach_z", "lift_m", "pelvis_z_contact", "pick_dist_hml_m",
                    "retarget_ok"])
        for r in rr:
            for c in r["candidates"]:
                w.writerow([*r["target"], r["arm"], c["i"], c["valid"], c["i"] == r["selected"], ";".join(c["reasons"] or []),
                            None if c["pre_ik_m"] is None else round(1e3 * c["pre_ik_m"], 1),
                            None if c["post_ik_m"] is None else round(1e3 * c["post_ik_m"], 3), c["top"], c["palm_z"],
                            c["fingers_z"], c["approach_z"], c["lift_m"], c["pelvis_z_contact"],
                            (c["retarget"] or {}).get("pick_dist_hml_m"), retarget_ok(c)])

print("\nGate reasons (all candidates of reachable requests):\n")
for g in groups:
    cands = [c for r in rows if r["group"] == g and r["kind"] == "reachable" for c in r["candidates"]]
    cnt = {}
    for c in cands:
        for x in c["reasons"] or []:
            x = x.split(":")[0] + ":" + x.split(":")[1] if x.startswith(("ik:", "grasp:")) else x
            cnt[x] = cnt.get(x, 0) + 1
    print(f"- {g}: " + (", ".join(f"{k} {v}" for k, v in sorted(cnt.items(), key=lambda kv: -kv[1])) or "none"))

print("\nOut-of-workspace cells (037 gate, never generated):\n")
for r in rows:
    if r["kind"] == "out_of_workspace":
        print(f"- {r['group']} {r['target']}: {r['error']} ({(r['error_detail'] or {}).get('reason')}), "
              f"{1000 * (r['total_s'] or 0):.1f} ms")

top = [c for r in rows if r["group"] == "top_stand" and r["kind"] == "reachable" for c in r["candidates"]]
if top:
    n = len(top)
    pd = sum(bool(c["top"]) and (c["palm_z"] or 0) <= -0.8 for c in top)
    fd = sum((c["fingers_z"] or 0) <= -0.8 for c in top)
    succ = sum(bool(c["top"]) and retarget_ok(c) for c in top)
    print(f"\n039 top grasp: {n} samples; top approach (palm down OR fingers down) {sum(bool(c['top']) for c in top)} "
          f"(palm down {pd}, fingers down {fd}); top AND retarget filters ok {succ} = {100 * succ / n:.1f} % "
          f"-> {'GO' if succ >= 0.3 * n else 'NO-GO'} (bound 30 %); fully valid after IK + gates {sum(c['valid'] for c in top)}; "
          f"palm_z median {f(pct([c['palm_z'] for c in top], 50), 2)}, fingers_z median {f(pct([c['fingers_z'] for c in top], 50), 2)}")
tik = [r for r in rows if r["group"] == "top_stand_ik" and r["kind"] == "reachable"]
if tik:
    cc = [c for r in tik for c in r["candidates"]]
    print(f"\n039 fallback (palm-down IK, group top_stand_ik): {sum(r['state'] == 'SUCCEEDED' for r in tik)}/{len(tik)} requests "
          f"SUCCEEDED; {sum(bool(c['top']) for c in cc)}/{len(cc)} candidates top after IK (palm z median "
          f"{f(pct([c['palm_z'] for c in cc], 50), 2)}), {sum(c['valid'] for c in cc)} fully valid; IK failures "
          f"{sum(any(x.startswith('ik:') for x in (c['reasons'] or [])) for c in cc)}")
gr = [c for r in rows if r["group"] == "ground" and r["kind"] == "reachable" for c in r["candidates"]]
if gr:
    n = len(gr)
    # spec 040: upstream Ground_Pick_sim/retarget.py has NO filter; accepted = pre-IK hand <= 0.15 m + no 043/044 error
    acc = [c for c in gr if not any(x.startswith("refine_failed") for x in (c["reasons"] or []))
           and c["pre_ik_m"] is not None and c["pre_ik_m"] <= 0.15 and not (c["validation_errors"] or [])]
    head = [c for c in acc if "heading_too_large" not in (c["reasons"] or [])]
    crouch = [c for c in head if "pelvis_not_crouched" not in (c["reasons"] or [])]
    print(f"\n040 ground pick: {n} samples; accepted (pre-IK hand <= 0.15 m, no 043/044 error) {len(acc)} = "
          f"{100 * len(acc) / n:.1f} % -> {'GO' if len(acc) >= 0.2 * n else 'NO-GO'} (bound 20 %); + our heading <= 60 deg "
          f"{len(head)}; + crouched (pelvis <= 0.65 m) {len(crouch)}; fully valid after IK + all gates "
          f"{sum(c['valid'] for c in gr)}; pelvis z at contact median {f(pct([c['pelvis_z_contact'] for c in gr], 50), 3)} m "
          f"(min {f(pct([c['pelvis_z_contact'] for c in gr], 0), 3)})")

if fit:
    print("\nCalibration (hand = A hint + b; unit fwd/lat slope, affine height):\n")
    for p, v in fit.items():
        print(f"- {p}: b = {v['b']}, height slope fit {v['height_slope_fit']} (used {v['height_slope_used']}), n = {v['n']} "
              f"({v['n_pick_dist_ok']} pass the pick-distance filter of {v['n_refined']}), rms {1000 * v['rms_m']:.0f} mm, "
              f"leave-one-hint-out median {f(None if v['loo_median_m'] is None else 1000 * v['loo_median_m'], 0)} mm")
if bank:
    lat = [b["latency_s"] for b in bank]
    print(f"\nBank (bank_only, 2 cm off each entry + mirror image): {sum(b['state'] == 'SUCCEEDED' for b in bank)}/{len(bank)} "
          f"SUCCEEDED, latency median {f(pct(lat, 50), 3)} s (max {f(pct(lat, 100), 3)}), contact error max "
          f"{f(pct([b['contact_error_mm'] for b in bank], 100), 3)} mm; errors "
          f"{sorted({b['error'] for b in bank if b['error']})}")
