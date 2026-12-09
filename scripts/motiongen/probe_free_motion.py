#!/usr/bin/env python3
"""M0e probe: free-text OmniControl quality (text only, no hint) -> retarget -> adapter -> SONIC -> contact sheet.

Four stages, each its own process (the envs must not be merged; Isaac launches once per process), run from the repo
root through the GPU wrapper (``ah_remote.sh run`` on the laptop):

  generate (trajgen env, GPU)  K text-only samples per prompt -> ButtonRetargeter with the generic postprocess and
                               hint_abs=None -> adapter import (validation on) -> <out>/motions/p<PP>_s<S>.npz
                               + <out>/generate.json
  track    (sonic env, GPU)    tracks track.per_prompt samples per prompt (adapter-valid first) in Isaac SONIC from a
                               standing start (play_motion settings) -> <out>/track.json (+ telemetry/)
  render   (sonic env, EGL)    one row per prompt (the first tracked sample, reference motion, MuJoCo EGL)
                               -> <out>/contact_sheet.png
  report   (any env, CPU)      -> <out>/summary.json and a markdown table on stdout

  .envs/trajgen/bin/python scripts/motiongen/probe_free_motion.py --stage generate
  .envs/sonic/bin/python   scripts/motiongen/probe_free_motion.py --stage track
  MUJOCO_GL=egl .envs/sonic/bin/python scripts/motiongen/probe_free_motion.py --stage render
  .envs/sonic/bin/python   scripts/motiongen/probe_free_motion.py --stage report

Numbers come from configs/motiongen/free_motion_probe.yaml (``--config`` to use another file). ``track`` resumes: runs
already in track.json are skipped.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(os.environ.get("AH_ROOT") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(REPO / "src"))  # this checkout's code, even when the env's editable install points elsewhere

import numpy as np  # noqa: E402

from agentic_humanoids.motiongen.free_probe import (  # noqa: E402
    ProbeConfig, issue_codes, key_frames, load_probe_config, select_for_tracking, summarize, tile_sheet,
)  # fmt: skip


def log(*a) -> None:
    """Print and flush (logs are tailed while the job runs)."""
    print(*a, flush=True)


def _jdump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    os.replace(tmp, path)


# ---------------------------------------------------------------------------------------------------------- generate
def stage_generate(cfg: ProbeConfig, out: Path) -> None:
    """Sample, retarget, import; every sample gets a record (a failed import is recorded, never dropped)."""
    from agentic_humanoids.adapter.import_dc import import_dc_dict
    from agentic_humanoids.motiongen.convert import adapter_config, candidate_to_dc_dict
    from agentic_humanoids.motiongen.free_probe import make_free_postprocess
    from agentic_humanoids.motiongen.sampler import OmniControlSampler
    from agentic_humanoids.motiongen.sampling import SamplingParams
    from agentic_humanoids.motiongen.upstream_adapted.button_retarget import ButtonRetargeter
    from agentic_humanoids.schemas.motion import save_npz

    texts = [p for p in cfg.prompts for _ in range(cfg.k)]
    t0 = time.time()
    sampler = OmniControlSampler()
    motion, timings = sampler.sample(texts, None, SamplingParams(seed=cfg.seed, num_candidates=1,
                                                                 respacing=cfg.respacing, cfg_scale=cfg.cfg_scale))
    log(f"[generate] sampled {motion.shape} load {timings['load_s']:.1f}s sample {timings['sample_s']:.1f}s")
    np.save(out / "motion_xyz.npy", motion)
    rt = ButtonRetargeter()
    post = make_free_postprocess(rt.chain, int(rt.rc["right_hand_joint_index"]), cfg.ground, cfg.contact_frame_fraction)
    t1 = time.time()
    outs = rt.retarget(motion, None, cfg.retarget_weights, postprocess=post)
    retarget_s = time.time() - t1
    log(f"[generate] retargeted {len(outs)} in {retarget_s:.1f}s")
    acfg = adapter_config()
    recs = []
    for n, o in enumerate(outs):
        pi, si = divmod(n, cfg.k)
        rec = {"prompt_idx": pi, "sample_idx": si, "prompt": texts[n], "motion_path": None, "valid": False,
               "error_codes": [], "warning_codes": [], "n_errors": 0, "n_warnings": 0,
               "solve_s": o.meta.get("solve_s"), "ground_shift_range_m": o.meta.get("ground_shift_range_m"),
               "height_span_m": o.meta.get("height_span_m")}
        try:
            cand = {"q27": o.joints, "root_pos": o.global_position, "root_quat_wxyz": o.global_orientation,
                    "contact_frame": o.grab_idx, "hit_pos_retarget": o.hit_pos}
            m = import_dc_dict(candidate_to_dc_dict(cand), task=cfg.adapter_task, kind=cfg.adapter_kind,
                               source_path="motiongen.free_probe", cfg=acfg, run_validation=True)
            prov = dict(m.provenance, generation={"prompt": texts[n], "seed": cfg.seed, "batch_index": n,
                                                  "respacing": cfg.respacing, "hint": None, "probe": "M0e"})
            m = m.copy(provenance=prov)
            errs, warns = issue_codes(m.validation)
            rel = f"motions/p{pi:02d}_s{si}.npz"
            save_npz(m, out / rel)
            rp = m.root_pos.astype(np.float64)
            rec.update(motion_path=rel, valid=bool((m.validation or {}).get("passed")), error_codes=errs,
                       warning_codes=warns, n_errors=len((m.validation or {}).get("errors", [])),
                       n_warnings=len((m.validation or {}).get("warnings", [])), n_frames=int(len(m.q)),
                       fps=float(m.fps), root_xy_travel_m=float(np.linalg.norm(rp[-1, :2] - rp[0, :2])),
                       pelvis_z_range_m=[float(rp[:, 2].min()), float(rp[:, 2].max())])  # fmt: skip
        except Exception as ex:  # noqa: BLE001 - recorded as an import failure, never hidden
            rec["import_error"] = repr(ex)[:300]
        recs.append(rec)
        log(f"[generate] p{pi:02d} s{si} valid={rec['valid']} errors={rec['error_codes']} '{texts[n]}'")
    _jdump(out / "generate.json", {"config": cfg.model_dump(), "timings": {**timings, "retarget_s": retarget_s,
                                   "total_s": time.time() - t0}, "records": recs})
    nv = sum(r["valid"] for r in recs)
    log(f"[generate] adapter-valid {nv}/{len(recs)}; wrote {out / 'generate.json'}")


# ------------------------------------------------------------------------------------------------------------- track
def stage_track(cfg: ProbeConfig, out: Path) -> None:
    """Track the selected samples in Isaac SONIC from a standing start; one record per run, saved after each run."""
    from agentic_humanoids.schemas.motion import load_npz
    from agentic_humanoids.tracking.config import TrackerConfig
    from agentic_humanoids.tracking.sonic_tracker import SonicTracker

    gen = json.loads((out / "generate.json").read_text())["records"]
    todo = select_for_tracking(gen, cfg.track.per_prompt)
    tpath = out / "track.json"
    done = json.loads(tpath.read_text())["records"] if tpath.exists() else []
    seen = {(r["prompt_idx"], r["sample_idx"]) for r in done}
    todo = [r for r in todo if (r["prompt_idx"], r["sample_idx"]) not in seen]
    log(f"[track] {len(todo)} runs to do ({len(done)} done)")
    if not todo:
        return
    t0 = time.time()
    tr = SonicTracker(TrackerConfig.load(overrides={"seed": cfg.track.seed, **cfg.track.tracker_overrides}))
    log(f"[track] SONIC up in {time.time() - t0:.0f}s")
    tc = cfg.track
    for n, g in enumerate(todo):
        t1 = time.time()
        rec = {k: g[k] for k in ("prompt_idx", "sample_idx", "prompt", "valid", "motion_path", "error_codes")}
        try:
            m = load_npz(str(out / g["motion_path"]))
            dur = len(m.q) / m.fps
            tr.reset(seed=tc.seed)
            tel = out / "telemetry" / f"p{g['prompt_idx']:02d}_s{g['sample_idx']}.npz"
            s = tr.execute(m, name=f"free:{g['prompt_idx']}:{g['sample_idx']}", align=True, lead_in_s=tc.lead_in_s,
                           extra_hold_s=tc.extra_hold_s, max_s=dur + tc.lead_in_s + tc.extra_hold_s + tc.max_extra_s,
                           telemetry_path=str(tel))  # fmt: skip
            err = s.get("error") or {}
            rec.update(status=s["status"], guard=(err.get("detail") or {}).get("guard"),
                       guard_time_s=(err.get("detail") or {}).get("time_s"), error_message=err.get("message"),
                       mpjpe_l_mm=s.get("mpjpe_l_mm"), pelvis_drift_m=s.get("pelvis_drift_m"),
                       steps=s.get("steps"), duration_s=dur, telemetry=str(tel.relative_to(out)))  # fmt: skip
        except Exception as ex:  # noqa: BLE001 - infrastructure error recorded, the run counts as not survived
            rec.update(status="error", error_message=repr(ex)[:300])
        rec["wall_s"] = time.time() - t1
        done.append(rec)
        _jdump(tpath, {"config": cfg.model_dump(), "records": done})
        log(f"[track {n + 1}/{len(todo)}] p{rec['prompt_idx']:02d} s{rec['sample_idx']} valid={rec['valid']} "
            f"status={rec['status']} guard={rec.get('guard')} mpjpe_l={rec.get('mpjpe_l_mm')} {rec['wall_s']:.0f}s")
    tr.close()
    log(f"[track] done in {time.time() - t0:.0f}s")


# ------------------------------------------------------------------------------------------------------------ render
def stage_render(cfg: ProbeConfig, out: Path) -> None:
    """Contact sheet: one row per prompt, ``render.n_cols`` key frames of the reference of its first tracked sample."""
    from PIL import Image, ImageDraw

    from agentic_humanoids.render.core import MotionArrays, preview_frames as render_frames
    from agentic_humanoids.schemas.motion import load_npz

    gen = json.loads((out / "generate.json").read_text())["records"]
    tpath = out / "track.json"
    track = json.loads(tpath.read_text())["records"] if tpath.exists() else []
    w, h = cfg.render.size
    rows, captions = [], []
    for pi, prompt in enumerate(cfg.prompts):
        t = [r for r in track if r["prompt_idx"] == pi]
        g = [r for r in gen if r["prompt_idx"] == pi and r.get("motion_path")]
        pick = t[0] if t else (g[0] if g else None)
        nv = sum(bool(r.get("valid")) for r in gen if r["prompt_idx"] == pi)
        if pick is None:
            rows.append(np.zeros((cfg.render.n_cols, h, w, 3), np.uint8))
            captions.append(f"{pi:02d} {prompt} | no motion")
            continue
        m = load_npz(str(out / pick["motion_path"]))
        fr, _ = render_frames(MotionArrays(m.q, m.root_pos, m.root_quat, float(m.fps)), fps_out=cfg.render.fps_out,
                              size=(w, h), show_time=True)  # fmt: skip
        rows.append(fr[key_frames(len(fr), cfg.render.n_cols)])
        st = pick.get("status", "untracked")
        captions.append(f"{pi:02d} {prompt} | s{pick['sample_idx']} valid {nv}/{cfg.k} | SONIC: {st}")
        log(f"[render] {captions[-1]}")
    label_h = 16
    sheet = tile_sheet(rows, label_h=label_h)
    img = Image.fromarray(sheet)
    d = ImageDraw.Draw(img)
    for i, c in enumerate(captions):
        d.text((2, i * (label_h + h + 2) + 2), c, fill=(0, 0, 0))
    p = out / "contact_sheet.png"
    img.save(p, optimize=True)
    log(f"[render] wrote {p} {img.size} {p.stat().st_size // 1024} KiB")


# ------------------------------------------------------------------------------------------------------------ report
def stage_report(cfg: ProbeConfig, out: Path) -> None:
    """Aggregate generate.json + track.json into summary.json and print a markdown table."""
    gj = json.loads((out / "generate.json").read_text())
    tpath = out / "track.json"
    track = json.loads(tpath.read_text())["records"] if tpath.exists() else []
    s = summarize(gj["records"], track, cfg.prompts, cfg.decision.go_survival_min)
    s["timings"] = gj.get("timings")
    from agentic_humanoids.schemas.motion import load_npz

    details = []  # how far each adapter error is past its limit (from the saved CanonicalMotion.validation)
    for r in gj["records"]:
        if r.get("valid") or not r.get("motion_path"):
            continue
        v = load_npz(str(out / r["motion_path"])).validation or {}
        details.append({"prompt_idx": r["prompt_idx"], "sample_idx": r["sample_idx"],
                        "errors": [{"code": e.get("code"), "max_value": e.get("max_value"), "limit": e.get("limit"),
                                    "joints": (e.get("joints") or [])[:3]} for e in v.get("errors", [])]})  # fmt: skip
    s["error_details"] = details
    _jdump(out / "summary.json", s)
    for d in details:
        log(f"[report] invalid p{d['prompt_idx']:02d} s{d['sample_idx']}: " + "; ".join(
            f"{e['code']} {e['max_value']:.3f} (limit {e['limit']}) {','.join(e['joints'])}"
            if isinstance(e["max_value"], (int, float)) else str(e["code"]) for e in d["errors"]))
    log("| # | prompt | adapter-valid | SONIC ok | statuses |\n|---|---|---|---|---|")
    for r in s["per_prompt"]:
        log(f"| {r['prompt_idx']} | {r['prompt']} | {r['valid']} | {r['survived']} | {', '.join(map(str, r['statuses']))} |")
    log(json.dumps({k: v for k, v in s.items() if k not in ("per_prompt", "timings")}, indent=1))


def main(argv: list[str] | None = None) -> int:
    """CLI entry point (see module doc)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=["generate", "track", "render", "report"])
    ap.add_argument("--config", default=None, help="probe YAML (default configs/motiongen/free_motion_probe.yaml)")
    ap.add_argument("--out", default=None, help="output dir (default: out_dir from the config)")
    a = ap.parse_args(argv)
    cfg = load_probe_config(a.config)
    out = Path(a.out) if a.out else REPO / cfg.out_dir
    out.mkdir(parents=True, exist_ok=True)
    {"generate": stage_generate, "track": stage_track, "render": stage_render, "report": stage_report}[a.stage](cfg, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
