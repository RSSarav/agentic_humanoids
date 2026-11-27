#!/usr/bin/env python3
"""Issue 031.2 results document from a calib_study run dir (CPU, any env).

  .envs/sonic/bin/python scripts/motiongen/calib_report.py --run runs/calib_hint/v1 \
      --out internal/results/phase1_M2A_calibration.md

Reads ``<run>/fit.json`` (``calib_study.py --stages fit``) and the validate rows (``--stages validate``), and writes the
results markdown: setup, model comparison per skill (leave-one-hint-out), the hand gain per axis, the held-out A/B
(current calibration vs the new set), the decision per skill and the config change recommended for the code freeze.
Every number in the document is computed here from those files.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

LABEL = {"press_button_stand": "press_button_stand (stand, main mode)", "press_button": "press_button (walk-up ablation)",
         "pick:side_stand": "pick_side_table / stand", "pick:top_stand": "pick_top_table", "pick:ground": "pick_ground"}
SLOT_TEXT = {"motiongen": "configs/motiongen/motiongen.yaml hint_frame.per_skill.{slot}",
             "pick": "configs/motiongen/pick.yaml hint_frame.{slot}"}


def cm(v: Any, nd: int = 1) -> str:
    """Metres -> centimetres text ('-' for None).

    Example:
        >>> cm(0.0812), cm(None)
        ('8.1', '-')
    """
    return "-" if v is None else f"{100 * float(v):.{nd}f}"


def _ci(c: list[float] | None) -> str:
    """'[lo, hi] cm' text of a metre interval ('n/a' for None).

    Example:
        >>> _ci([-0.058, -0.013]), _ci(None)
        ('[-5.8, -1.3] cm', 'n/a')
    """
    return "n/a" if c is None else f"[{cm(c[0])}, {cm(c[1])}] cm"


def decide(fit_p: dict, val_p: dict | None, min_gain_m: float = 0.01) -> tuple[str, str]:
    """Per-skill decision: ``adopt`` when the held-out A/B lowers the selected candidate's median pre-IK error by at least
    ``min_gain_m``, the paired 95 % bootstrap interval of that change lies below 0 (both the pair-resampled one and,
    when present, the one that resamples whole targets), and no request fails that succeeded with the current map;
    ``keep`` otherwise (every reason that applies is listed, the interval first); ``untested`` without an A/B.

    Example:
        >>> v = {"current": {"pre_ik_selected": {"median": 0.08}, "succeeded": 6, "n_requests": 6},
        ...      "new": {"pre_ik_selected": {"median": 0.05}, "succeeded": 6, "n_requests": 6},
        ...      "paired_selected_ci95_median": [-0.04, -0.01]}
        >>> decide({"chosen": "per_axis"}, v)[0], decide({"chosen": "per_axis"}, None)[0]
        ('adopt', 'untested')
        >>> decide({"chosen": "per_axis"}, {**v, "paired_selected_ci95_median": [-0.04, 0.01]})[0]
        'keep'
        >>> decide({"chosen": "per_axis"}, {**v, "paired_selected_ci95_median_by_target": [-0.04, 0.002]})[0]
        'keep'
        >>> lost = {**v, "paired_selected_ci95_median": [-0.04, 0.01], "new": {**v["new"], "succeeded": 5}}
        >>> decide({"chosen": "per_axis"}, lost)[1].split(":")[0], "also fewer successes" in decide({"chosen": "x"}, lost)[1]
        ('no clear gain', True)
    """
    if not fit_p.get("chosen"):
        return "keep", "no usable map (every model fails the inverse checks)"
    if not val_p:
        return "untested", "no held-out A/B run"
    c, n = val_p["current"], val_p["new"]
    mc, mn = c["pre_ik_selected"]["median"], n["pre_ik_selected"]["median"]
    if mc is None or mn is None:
        return "keep", "A/B incomplete"
    ci, cit = val_p.get("paired_selected_ci95_median"), val_p.get("paired_selected_ci95_median_by_target")
    change = (f"selected pre-IK median {cm(mc)} -> {cm(mn)} cm, paired 95 % CI of the change {_ci(ci)}"
              + ("" if cit is None else f", resampling whole targets {_ci(cit)}"))
    gain = mc - mn >= min_gain_m and ci is not None and ci[1] < 0 and (cit is None or cit[1] < 0)
    lost = n["succeeded"] < c["succeeded"]
    if gain and not lost:
        return "adopt", change
    why = []
    if ci is not None and ci[0] > 0:
        why.append(f"worse with the new map: {change}")
    elif not gain:
        why.append(f"no clear gain: {change}; the interval includes no change (adopt needs >= {cm(min_gain_m)} cm "
                   "and every interval below 0)")
    if lost:
        tot = n.get("n_requests", "?")
        why.append(f"{'also ' if why else ''}fewer successes with the new map ({n['succeeded']} vs {c['succeeded']} "
                   f"of {tot}{', a one-request difference' if c['succeeded'] - n['succeeded'] == 1 else ''})")
    return "keep", "; ".join(why)


def status_text(set_path: str, live: dict[str, list[str]]) -> str:
    """The results document's status line: which maps of the set the default configs read (``live`` =
    ``motiongen.calibration.default_keys(set_path)``), what a re-fit then changes, and how the other maps are switched on.

    Example:
        >>> status_text("configs/motiongen/hint_calibration.yaml", {})[:46]
        'Status: built, awaiting approval. Nothing here'
        >>> t = status_text("configs/motiongen/hint_calibration.yaml",
        ...                 {"press_button": ["motiongen.yaml hint_frame.per_skill.press_button"]})
        >>> t.split(":")[0], "changes the live `press_button` map at once" in t
        ('Status', True)
    """
    switch = ("switched on only through `motiongen.calibration.calibration_overrides` / `with_calibration`; a caller of "
              "`generate_motion` also passes `cfg=calibration_cfg()`, so switched results carry their own config hash "
              "and cache keys.")
    tail = " Kinematic only (no physics); RTX 3090s shared with other jobs."
    if not live:
        return (f"Status: built, awaiting approval. Nothing here changes a default: the new maps live in `{set_path}` and "
                f"are {switch}{tail}")
    keys = ", ".join(f"`{k}`" for k in live)
    where = "; ".join(f"`{w}`" for k in live for w in live[k])
    one = len(live) == 1
    return (f"Status: the {keys} map{'' if one else 's'} of `{set_path}` {'is a default' if one else 'are defaults'} "
            f"(named by {where}), so a re-fit of the set (`calib_study.py --stages fit --write`) changes the live {keys} "
            f"map{'' if one else 's'} at once; the config hash does not cover the set file's bytes, so clear the {keys} "
            f"cache entries after re-fitting. Every other map is {switch} The `current` arm of this study is its "
            "baseline (`study.baseline` in the set file: the defaults the run was made with), not today's default."
            f"{tail}")


def write_results(out_md: Path, run: Path, set_path: str, extra_text: str = "") -> str:
    """Build the results markdown from ``run`` and write it to ``out_md``; returns the text."""
    import yaml

    from agentic_humanoids.motiongen.calibration import SLOTS, default_keys, load_calibration_set
    from agentic_humanoids.motiongen.config import repo_root, resolve_path
    from calib_study import stage_rows, validate_summary

    fit = json.loads((run / "fit.json").read_text())
    val = validate_summary(run, set_path)
    cset = load_calibration_set(set_path)
    study = cset.get("study") or yaml.safe_load(open(resolve_path(set_path)))["study"]
    live = default_keys(set_path)
    sweep = stage_rows(run, "sweep")
    wide = stage_rows(run, "wide")
    rel = lambda p: Path(p).resolve().relative_to(repo_root()).as_posix() if Path(p).resolve().is_relative_to(repo_root()) else str(p)  # noqa: E731
    L: list[str] = []
    L += ["# Phase 1 / M2A — 031.2 where DreamControl's target hint puts the robot hand (calibration study)", "",
          status_text(set_path, live), ""]
    if extra_text:
        L += [extra_text.strip(), ""]
    n_req = len(sweep)
    n_c = sum(len(r["cands"]) for r in sweep)
    L += ["## Setup", "",
          f"- Main grid: robot_base TARGETS over the 037 reachable set (right arm), {len(study['seeds'])} seeds "
          f"{study['seeds']} x K={study['k']} candidates per cell, through API-1 (`generate_motion`, live, IK on, sampling "
          f"pinned to the baseline's defaults at start). The hint of each cell is the BASELINE (`current`) calibration's hint "
          "for that target (`study.baseline`: the defaults the run was made with). "
          f"{n_req} requests, {n_c} candidates.",
          f"- Wide grid (stand-type skills): HINT points on a 3x3x3 grid beyond the current hints (identity map, engine "
          f"level, no IK), one seed: {len(wide)} runs, {sum(len(r['cands']) for r in wide)} candidates. Needed because the "
          "stand generators move the hand much less than the hint, so an inverse map asks for hints far outside the "
          "current ones.",
          f"- Measured point: `{fit['target_field']}` = right_rubber_hand at the contact frame of the imported 29-DoF "
          "motion (robot_base, sole at z = 0), i.e. exactly the point the 130 arm IK then moves (after retarget and refine, "
          "before IK). Candidates rejected by the generator's own filters (retarget / refine / pick filters) are counted "
          "in the rejection rate and left out of the regression; the 0.15 m pre-IK distance flag is not a rejection here.",
          "- Models: `offset` (A = I), `height_affine` (unit forward/lateral, affine height: the current stand and pick "
          "files), `per_axis` (one gain + offset per axis), `affine` (full 3x3), `height_quadratic` (diagnostic only: does "
          "the height response bend?). CV = leave-one-HINT-out (a hint's samples never train its own prediction). Chosen "
          f"model: lowest CV error among usable inverses, a simpler model wins within {cm(study['fit']['tie_m'])} cm.",
          f"- Held-out A/B: {len(next(iter(study['validate']['targets'].values())))} off-grid targets per skill x seeds "
          f"{study['validate'].get('seeds') or [study['validate']['seed']]} (not used by the sweep), K={study['validate']['k']}, "
          "baseline (`current`) calibration vs the new set, same requests otherwise (full API-1: ranking, IK, validation). Paired by "
          "target and seed; 95 % intervals are percentile bootstraps of the median paired difference, once resampling "
          "pairs and once resampling whole targets (the 2 seeds of a target are not independent samples).", ""]
    same = [LABEL.get(k, k) for k, v in val.items()
            if v["current"].get("config_hashes") and v["current"]["config_hashes"] == v["new"].get("config_hashes")]
    if same:
        who = "every skill" if len(same) == len(val) else ", ".join(same)
        L[-1:-1] = ["- Provenance of the A/B rows: in this run both arms carry the same (default) config hash for "
                    f"{who}, because the rows were written before `calibration_cfg` existed; the arms are told "
                    "apart by the row's `arm` field and its hint. Generation was not affected (mode `live`, no cache)."]

    L += ["## How well each map predicts the hand (CV error per candidate, mean / p90, cm)", "",
          "`current` = the baseline calibration the run was made with, on the main-grid samples (|hand - requested target|); "
          "`new (main)` = the chosen model's CV error on the same main-grid samples. `*` = not usable as an inverse.", "",
          "| skill | n cand. (hints) | rejected | current | offset | height_affine | per_axis | affine | height_quadratic | chosen | new (main) |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, p in fit["profiles"].items():
        cells = []
        for m in ("offset", "height_affine", "per_axis", "affine", "height_quadratic"):
            s = p["models"][m]["sample"]
            cells.append(f"{cm(s['mean'])} / {cm(s['p90'])}" + ("*" if p["models"][m]["checks"] else ""))
        nm = p.get("new_err_main_loho") or {}
        L.append(f"| {LABEL.get(k, k)} | {p['n_used']} ({p['models']['offset']['loho']['group_mean']['n']}) | "
                 f"{100 * p['rejection_rate']:.0f} % | {cm(p['current_err']['mean'])} / {cm(p['current_err']['p90'])} | "
                 + " | ".join(cells) + f" | {p['chosen']} | {cm(nm.get('mean'))} / {cm(nm.get('p90'))} |")
    L += ["", "Hypothesis (spec 031.2): an affine map explains the contact position with residual RMS <= "
          f"{cm(study['fit']['hypothesis_rms_m'])} cm (leave-one-hint-out RMS of the affine model):", ""]
    for k, p in fit["profiles"].items():
        r = p["models"]["affine"]["sample"]["rms"]
        L.append(f"- {LABEL.get(k, k)}: affine CV RMS {cm(r)} cm -> **{'PASS' if p['hypothesis_pass'] else 'FAIL'}**; "
                 f"bias part (RMS of per-hint mean residual) {cm((p.get('lack_of_fit') or {}).get('hint_mean_resid_rms_m'))} cm "
                 f"vs noise floor {cm((p.get('lack_of_fit') or {}).get('noise_floor_rms_m'))} cm; candidate scatter around its "
                 f"hint's mean hand {cm(p['hint_stats']['sample_sd_3d_median_m'])} cm (median over hints), seed-to-seed "
                 f"{cm(p['hint_stats']['seed_sd_3d_median_m'])} cm.")
    L += ["", "## What the generator does with the hint (chosen map, robot_base axes)", "",
          "Gain = how many metres the hand moves per metre of hint along that axis (1 = follows the hint).", "",
          "| skill | chosen | gain fwd / lat / up | offset b (cm) | hint range used (fwd, lat, up) | hand range reached | current bias of hand - target (cm) |",
          "|---|---|---|---|---|---|---|"]
    for k, p in fit["profiles"].items():
        if not p["chosen"]:
            L.append(f"| {LABEL.get(k, k)} | none | - | - | - | - | - |")
            continue
        A = p["models"][p["chosen"]]["A"]
        b = p["models"][p["chosen"]]["b"]
        rng = lambda lo, hi: ", ".join(f"{a:.2f}..{c:.2f}" for a, c in zip(lo, hi))  # noqa: E731
        L.append(f"| {LABEL.get(k, k)} | {p['chosen']} | {A[0][0]:.2f} / {A[1][1]:.2f} / {A[2][2]:.2f} | "
                 f"{', '.join(cm(v) for v in b)} | {rng(p['hint_lo'], p['hint_hi'])} | {rng(p['hand_lo'], p['hand_hi'])} | "
                 f"{', '.join(cm(v) for v in p['current_bias_axis_m'])} |")
    L += ["", "Reasons by count (generator filters, which set the rejection rate, plus API-1 IK / validation gates and the "
          "soft 0.15 m flag; main + wide grid): " + "; ".join(
        f"{LABEL.get(k, k)}: " + (", ".join(f"{r} {n}" for r, n in sorted(p["reasons"].items(), key=lambda x: -x[1])) or "none")
        for k, p in fit["profiles"].items()), ""]

    L += ["## Current calibration in the main sweep (API-1, IK on; K=8 per request)", "",
          "| skill | reachable requests: succeeded | pre-IK all cand. median / p90 (cm) | pre-IK selected median / p90 | IK correction selected median / max | IK status (all candidates) |",
          "|---|---|---|---|---|---|"]
    for k, p in fit["profiles"].items():
        a_, s_, d_ = p["current_pre_ik_all"], p["current_pre_ik_selected"], p["current_ik_delta_selected"]
        L.append(f"| {LABEL.get(k, k)} | {p['n_reachable_requests']}: {p['n_succeeded']} | {cm(a_['median'])} / {cm(a_['p90'])} | {cm(s_['median'])} / "
                 f"{cm(s_['p90'])} | {cm(d_['median'])} / {cm(d_['max'])} | "
                 + ", ".join(f"{x} {n}" for x, n in p["ik_status"].items()) + " |")

    L += ["", "## Held-out A/B: current calibration vs the new set", "",
          "`bias` = distance from the mean hand of a request's K candidates to the target (median over requests); `spread` = "
          "RMS distance of the candidates from their mean; `on clip` = share of new-map hints held at the measured hint range.", "",
          "| skill | arm | succeeded | pre-IK selected median / p90 (cm) | pre-IK all median | bias / spread median (cm) | within 15 cm (all) | IK correction selected median / max (cm) | IK joint change selected median (rad) | feasible K-fraction | on clip |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    decisions = {}
    for k in fit["profiles"]:
        v = val.get(k)
        decisions[k] = decide(fit["profiles"][k], v)
        if not v:
            L.append(f"| {LABEL.get(k, k)} | - | not run | | | | | | |")
            continue
        for arm in ("current", "new"):
            d = v[arm]
            L.append(f"| {LABEL.get(k, k)} | {arm} | {d['succeeded']}/{d['n_requests']} | {cm(d['pre_ik_selected']['median'])} / "
                     f"{cm(d['pre_ik_selected']['p90'])} | {cm(d['pre_ik_all']['median'])} | {cm(d['bias']['median'])} / "
                     f"{cm(d['scatter']['median'])} | {d['within_15cm_pre_ik']} | "
                     f"{cm(d['ik_delta_selected']['median'])} / {cm(d['ik_delta_selected']['max'])} | "
                     f"{d['ik_rad_selected']['median']} | {d['feasible_fraction']} | {d.get('hint_on_clip_fraction', '-')} |")
        pr = v.get("paired_selected_pre_ik_new_minus_current") or {}
        pa = v.get("paired_all_median_new_minus_current") or {}
        ci, cia = v.get("paired_selected_ci95_median"), v.get("paired_all_ci95_median")
        fmt = lambda c: "-" if c is None else f"[{cm(c[0])}, {cm(c[1])}]"  # noqa: E731
        cit = v.get("paired_selected_ci95_median_by_target")
        tb = (f"; {v['paired_n_targets_new_better']}/{v['paired_n_targets']} targets better on average"
              if v.get("paired_n_targets") else "")
        L.append(f"| | paired (new - current) | new better on {v['paired_n_new_better']}/{v['paired_n']} target x seed pairs{tb} | "
                 f"median {cm(pr.get('median'))}, 95 % CI {fmt(ci)}, by target {fmt(cit)} | median {cm(pa.get('median'))}, CI {fmt(cia)} | "
                 f"lookup inverse (offline estimate, not run): bias median {cm((v.get('lookup_bias_offline') or {}).get('median'))} | | | | | |")
    ext = {k: p["external"] for k, p in fit["profiles"].items() if p.get("external")}
    if ext:
        L += ["", "Out-of-sample check on earlier API-1 runs (049 benchmark / pick bench, current calibration, every "
              "candidate): prediction error of the hand, current map vs new map (mean / p90, cm):", ""]
        for k, e in ext.items():
            L.append(f"- {LABEL.get(k, k)} (n = {e['n']} candidates, {e['n_requests']} requests): current {cm(e['current']['mean'])} / "
                     f"{cm(e['current']['p90'])}, new {cm(e['new']['mean'])} / {cm(e['new']['p90'])}")
    L += ["", "## Decision per skill and the default change recommended for the code freeze", ""]
    snippet_mg, snippet_pk = [], []
    for k, (dec, why) in decisions.items():
        L.append(f"- {LABEL.get(k, k)}: **{dec}** ({why}).")
        if dec == "adopt":
            where, slot = SLOTS[k]
            line = (f"    {slot}: {{profile: file, calibration_file: {set_path}, calibration_key: \"{k}\"}}")
            (snippet_mg if where == "motiongen" else snippet_pk).append(line)
    hyp_failed = any(not p.get("hypothesis_pass") for p in fit["profiles"].values())
    for k in [k for k, (dec, _) in decisions.items() if dec == "adopt"]:
        m = (cset.get("maps") or {}).get(k) or {}
        v = val.get(k) or {}
        clip = m.get("hint_clip")
        on = (v.get("new") or {}).get("hint_on_clip_fraction")
        head = (f"**{LABEL.get(k, k)}: adopted, it is the default now** (named by "
                + "; ".join(f"`{w}`" for w in live[k]) + "). " if k in live
                else f"**{LABEL.get(k, k)}: this needs your decision.** ")
        L += ["", head
              + ("The spec's dependent decision says: if the 3 cm hypothesis fails, rely on the arm IK alone. It failed, "
                 "so adopting a map departs from that rule; the recommendation rests on the held-out A/B instead. "
                 if hyp_failed and not fit["profiles"][k].get("hypothesis_pass") else "")
              + f"What {'was' if k in live else 'would be'} adopted is the fitted `{m.get('model', '?')}` inverse "
              + (f"plus clipping of the hint to the measured hint box (lo {clip['lo']}, hi {clip['hi']}, robot axes); "
                 f"{'-' if on is None else f'{100 * on:.0f} %'} of the held-out new hints sat on that box edge, so the "
                 "result is the inverse and the clip together, not the inverse alone. " if clip else ". ")
              + f"Evidence: {v.get('paired_n_targets_new_better', '?')}/{v.get('paired_n_targets', '?')} held-out targets "
              "better on average and every interval below 0; limits: "
              f"{v.get('paired_n_targets', '?')} targets x {len(study['validate'].get('seeds') or [study['validate']['seed']])} "
              "seeds, kinematic only (no SONIC tracking)."
              + (" `press_button` is the walk-up ablation skill (the stand skill is the main mode), so the impact is "
                 "limited." if k == "press_button" else "")]
    if snippet_mg or snippet_pk:
        applied = all(k in live for k, (dec, _) in decisions.items() if dec == "adopt")
        L += ["", f"Code-freeze change{', applied' if applied else ''} (config only; the exact-match cache keys contain the "
              "config hash, so `cache_first` "
              "requests of that skill regenerate once; motion-bank entries of that skill were made with the old map). "
              "The config hash covers `motiongen.yaml` but not the bytes of the calibration file it names (true for the "
              "existing `calib_*.yaml` files too), so a later re-fit of the set needs a cache clear for that skill:",
              "", "```yaml"]
        if snippet_mg:
            L += ["# configs/motiongen/motiongen.yaml  hint_frame.per_skill:"] + snippet_mg
        if snippet_pk:
            L += ["# configs/motiongen/pick.yaml  hint_frame:"] + snippet_pk
        L += ["```"]
    else:
        L += ["", "No default change recommended."]
    L += ["", "## Re-run", "", "Run from the repository root; `<gpu>` = a GPU with room (run_job.sh refuses busy ones).", "",
          "```bash",
          "# main grid (resumable; shards by profile / seed write separate rows files)",
          "scripts/remote/clifford/run_job.sh <gpu> logs/calib_sweep_btn_s0.log .envs/trajgen/bin/python scripts/motiongen/calib_study.py --stages sweep --profiles press_button_stand press_button --seeds 0 --tag s0",
          "scripts/remote/clifford/run_job.sh <gpu> logs/calib_sweep_btn_s1.log .envs/trajgen/bin/python scripts/motiongen/calib_study.py --stages sweep --profiles press_button_stand press_button --seeds 1 --tag s1",
          "scripts/remote/clifford/run_job.sh <gpu> logs/calib_sweep_pick_s0.log .envs/trajgen/bin/python scripts/motiongen/calib_study.py --stages sweep --profiles pick:side_stand pick:top_stand pick:ground --seeds 0 --tag s0",
          "scripts/remote/clifford/run_job.sh <gpu> logs/calib_sweep_pick_s1.log .envs/trajgen/bin/python scripts/motiongen/calib_study.py --stages sweep --profiles pick:side_stand pick:top_stand pick:ground --seeds 1 --tag s1",
          "# wide hint-space grid (stand-type skills)",
          "scripts/remote/clifford/run_job.sh <gpu> logs/calib_wide_stand.log .envs/trajgen/bin/python scripts/motiongen/calib_study.py --stages wide --profiles press_button_stand --tag w0",
          "scripts/remote/clifford/run_job.sh <gpu> logs/calib_wide_pick.log .envs/trajgen/bin/python scripts/motiongen/calib_study.py --stages wide --profiles pick:side_stand pick:top_stand --tag w0",
          "# fit (CPU) + write the set, held-out A/B (GPU), report (CPU)",
          ".envs/sonic/bin/python scripts/motiongen/calib_study.py --stages fit --write --external runs/bench/generation/v1 runs/bench/generation/v1_s2 runs/motiongen/pick/v1/requests",
          "scripts/remote/clifford/run_job.sh <gpu> logs/calib_validate.log .envs/trajgen/bin/python scripts/motiongen/calib_study.py --stages validate --tag v0",
          ".envs/sonic/bin/python scripts/motiongen/calib_study.py --stages report     # run-dir report.md + scatter plots",
          f".envs/sonic/bin/python scripts/motiongen/calib_report.py --run {rel(run)} --out internal/results/phase1_M2A_calibration.md "
          f"--notes {rel(run)}/notes.md",
          "# tests (CPU)",
          "PYTHONDONTWRITEBYTECODE=1 .envs/sonic/bin/python -m pytest -p no:cacheprovider -o addopts='' -q tests/unit/test_motiongen_calib.py",
          "```", ""]
    text = "\n".join(L)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(text)
    return text


def main(argv: list[str] | None = None) -> str:
    """CLI. Example: ``main(["--run", "runs/calib_hint/v1", "--out", "/tmp/x.md"])``."""
    from agentic_humanoids.motiongen.calibration import DEFAULT_SET
    from agentic_humanoids.motiongen.config import resolve_path

    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/calib_hint/v1")
    ap.add_argument("--set", default=DEFAULT_SET)
    ap.add_argument("--out", default="internal/results/phase1_M2A_calibration.md")
    ap.add_argument("--notes", default=None, help="markdown file with the plain-words summary placed at the top")
    a = ap.parse_args(argv)
    notes = Path(resolve_path(a.notes)).read_text() if a.notes else ""
    return write_results(resolve_path(a.out), resolve_path(a.run), a.set, notes)


if __name__ == "__main__":
    main()
