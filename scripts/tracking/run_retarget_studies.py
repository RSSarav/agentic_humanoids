#!/usr/bin/env python3
"""Run the E6 (SMPL encoder) and R153 (native 29-DOF retarget) tracking studies in SONIC (sonic env, one GPU per worker).

Arms (configs/tracking_studies.yaml): R27 = T0 (g1 encoder, pipeline reference 27 + zeros), R29 (g1 encoder, native
free-waist reference), T2 (SMPL encoder fed the human joints of the same sample; library robot reference = R27, which also
scores it). Every run: ``reset(seed=1000, reference=...)`` (robot spawned on frame 0, replay mode), track to the end,
metrics with the eval module (088/089/090: mpjpe_l, world and pelvis-relative hand error at the reference contact frame,
falls). One SONIC process per (DR condition, encoder); runs are resumable (finished run JSONs are skipped).

Usage (inputs from scripts/tracking/build_study_inputs.py):
    scripts/remote/clifford/run_job.sh 1 logs/retarget_studies_on_g1.log .envs/sonic/bin/python \
        scripts/tracking/run_retarget_studies.py worker --dr on --encoder g1
    scripts/remote/clifford/run_job.sh 1 logs/retarget_studies_on_smpl.log .envs/sonic/bin/python \
        scripts/tracking/run_retarget_studies.py worker --dr on --encoder smpl
    .envs/sonic/bin/python scripts/tracking/run_retarget_studies.py summarize      # CPU: summary.json + summary.md
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))


def load_cfg(name: str = "tracking_studies") -> dict:
    from agentic_humanoids.common.config import load_config_dict

    return load_config_dict(name)


def samples(cfg) -> list[dict]:
    inp = REPO / cfg["out_dir"] / "inputs"
    return [json.loads(p.read_text()) for p in sorted(inp.glob("s[0-9][0-9][0-9]/meta.json"))]


def plan(cfg, dr: str, encoder: str, only_arms=None, only_noise=None, limit=None) -> list[dict]:
    """Runs of one worker process: (arm, sample, noise) for every arm using ``encoder``."""
    out = []
    arms = [a for a, v in cfg["arms"].items() if v["encoder"] == encoder and a != "T0"]   # T0 == R27 (same run)
    from agentic_humanoids.adapter.native29 import is_aligned, load_native29_config

    n29 = load_native29_config()
    usable = [s for s in samples(cfg)                       # misaligned human motion: excluded (reported in the results)
              if is_aligned(s["layout"]["residual_rad"], "approach" if s["set"] == "dc14" else "stand", n29)]
    noisy = {s["sample_id"] for s in usable[: int(cfg.get("noise_samples") or len(usable))]}
    for s in usable[: limit or None]:
        for arm in arms:
            if only_arms and arm not in only_arms:
                continue
            if only_arms is None and cfg["arms"][arm].get("tracker_overrides"):
                continue                          # diagnostic arms only when asked for explicitly (--arms)
            levels = cfg["noise_levels"] if arm in ("R27", "R29") and s["sample_id"] in noisy else ["none"]
            for lv in levels:
                if only_noise and lv not in only_noise:
                    continue
                out.append({"arm": arm, "sample": s, "noise": lv, "dr": dr, "encoder": encoder})
    return out


def run_path(cfg, r) -> Path:
    tag = r["sample"]["sample_id"] + ("" if r["noise"] == "none" else f"__{r['noise']}")
    return REPO / cfg["out_dir"] / "runs" / r["dr"] / r["arm"] / f"{tag}.json"


def worker(cfg, dr: str, encoder: str, only_arms=None, only_noise=None, limit=None) -> None:
    from agentic_humanoids.adapter.smpl_converter import load_smpl_track
    from agentic_humanoids.eval.backends.track_motion import add_joint_noise
    from agentic_humanoids.eval.metrics import evaluate_run, flatten_metrics
    from agentic_humanoids.eval.telemetry import load_telemetry
    from agentic_humanoids.schemas.motion import load_npz
    from agentic_humanoids.tracking.config import TrackerConfig
    from agentic_humanoids.tracking.sonic_tracker import SonicTracker

    todo = [r for r in plan(cfg, dr, encoder, only_arms, only_noise, limit) if not run_path(cfg, r).exists()]
    print(f"[worker] dr={dr} encoder={encoder}: {len(todo)} runs to do", flush=True)
    if not todo:
        return
    extra = {json.dumps(cfg["arms"][r["arm"]].get("tracker_overrides") or {}, sort_keys=True) for r in todo}
    if len(extra) > 1:
        raise SystemExit(f"arms with different tracker_overrides in one worker ({extra}); select them with --arms")
    seed = int(cfg["sim_seed"])
    t0 = time.time()
    tr = SonicTracker(TrackerConfig.load(overrides={"domain_randomization": dr == "on", "push_events": False,
                                                    "use_encoder": encoder, "seed": seed, **json.loads(extra.pop())}))
    print(f"[worker] SONIC up in {time.time() - t0:.0f}s", flush=True)
    inp = REPO / cfg["out_dir"] / "inputs"
    groups = {k: list(v) for k, v in cfg["joint_groups"].items()}
    for n, r in enumerate(todo):
        t1 = time.time()
        s = r["sample"]
        sid = s["sample_id"]
        m = load_npz(str(inp / sid / ("r29.npz" if cfg["arms"][r["arm"]]["reference"] == "r29" else "r27.npz")))
        rng = np.random.default_rng([seed, zlib.crc32(str(r["noise"]).encode())])  # == eval track_motion backend
        q = add_joint_noise(m.q, r["noise"], groups, rng)
        ref = {"q": q, "root_pos": m.root_pos, "root_quat": m.root_quat, "fps": m.fps, "ground_fix_m": 0.0,
               "name": f"{r['arm']}:{sid}:{r['noise']}", "source": f"{s['source']}:{r['arm']}"}
        if encoder == "smpl":
            ref["smpl"] = load_smpl_track(inp / sid / "smpl.npz")
        rec = {"arm": r["arm"], "sample_id": sid, "set": s["set"], "source": s["source"], "noise": r["noise"],
               "dr": dr, "encoder": encoder, "sim_seed": seed,
               "tracker_overrides": cfg["arms"][r["arm"]].get("tracker_overrides") or {}}
        try:
            tr.reset(seed=seed, reference=ref)
            st = tr.run_until_ref_done(max_s=float(cfg["max_s"]))
            outp = run_path(cfg, r)
            tel_path = outp.parent / "telemetry" / f"{outp.stem}.npz"
            tr.save_telemetry(str(tel_path), meta={"study": "retarget_studies", **{k: v for k, v in rec.items()}})
            tel = load_telemetry(tel_path)
            ee = m.end_effector or ""
            side = "left" if "left" in ee else "right"
            cf = tr.segment_frame(m.contact_frame, m.fps) if m.contact_frame is not None else None
            ev = evaluate_run(tel, contact_frame=cf, side=side)
            row = flatten_metrics(ev)
            arr = tr.telemetry_arrays()
            rq = np.asarray(arr["robot_q"])
            fell = bool(row.get("fell_int")) or bool(st.get("terminated"))
            e = ev.get("ee") or {}
            k = e.get("contact_row")
            hand_link = f"{side}_wrist_yaw_link"
            rec.update(
                status=st.get("status"), guard=(st.get("guard") or {}).get("guard") if isinstance(st.get("guard"), dict) else st.get("guard"),
                terminated=bool(st.get("terminated")), fell=fell, fell_int=int(fell), success=not fell, side=side,
                end_effector=ee, contact_frame_lib=cf, steps=int(len(rq)), sim_time_s=float(len(rq) * 0.02),
                mpjpe_l_mm=row.get("mpjpe_l_mm"), mpjpe_g_mm=row.get("mpjpe_g_mm"),
                ee_err_world_at_contact_mm=e.get("ee_err_world_at_contact_mm"),
                ee_err_pelvis_at_contact_mm=e.get("ee_err_pelvis_at_contact_mm"),
                local_err_at_contact_mm=e.get("local_err_at_contact_mm"),
                root_drift_at_contact_mm=e.get("root_drift_at_contact_mm"),
                reached_contact=bool(e.get("reached_contact", False)),
                robot_hand_at_contact=(tel.body(hand_link)[k].tolist() if k is not None else None),
                ref_hand_at_contact=(tel.body(hand_link, ref=True)[k].tolist() if k is not None else None),
                robot_waist_rp_max_abs_rad=[float(np.abs(rq[:, 13]).max()), float(np.abs(rq[:, 14]).max())],
                ref_waist_rp_max_abs_rad=[float(np.abs(q[:, 13]).max()), float(np.abs(q[:, 14]).max())],
                dr_draw_hash=(tr.dr_draw() or {}).get("draw_hash"), wall_s=time.time() - t1, error=None)  # fmt: skip
            if cfg.get("keep_telemetry", "none_only") == "none_only" and r["noise"] != "none":
                tel_path.unlink(missing_ok=True)
                Path(str(tel_path) + ".meta.json").unlink(missing_ok=True)
                Path(str(tel_path).replace(".npz", ".meta.json")).unlink(missing_ok=True)
        except Exception as ex:  # noqa: BLE001 - an infrastructure error is recorded, never hidden
            from agentic_humanoids.common.errors import AHError

            info = ex.info.model_dump(mode="json") if isinstance(ex, AHError) else {"message": repr(ex)}
            rec.update(status="error", error=info, wall_s=time.time() - t1)
        p = run_path(cfg, r)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rec, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
        print(f"[{n + 1}/{len(todo)}] {r['arm']} {sid} {r['noise']} status={rec.get('status')} fell={rec.get('fell')} "
              f"mpjpe_l={rec.get('mpjpe_l_mm')} ee_w={rec.get('ee_err_world_at_contact_mm')} "
              f"ee_p={rec.get('ee_err_pelvis_at_contact_mm')} {rec['wall_s']:.1f}s", flush=True)  # fmt: skip
    tr.close()
    print(f"[worker] done in {time.time() - t0:.0f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("worker")
    w.add_argument("--dr", choices=["on", "off"], required=True)
    w.add_argument("--encoder", choices=["g1", "smpl"], required=True)
    w.add_argument("--arms", nargs="*")
    w.add_argument("--noise", nargs="*")
    w.add_argument("--limit", type=int, default=None, help="first N samples only (smoke)")
    p = sub.add_parser("plan")
    p.add_argument("--dr", default="on")
    p.add_argument("--encoder", default="g1")
    sub.add_parser("summarize")
    a = ap.parse_args()
    cfg = load_cfg()
    if a.cmd == "worker":
        worker(cfg, a.dr, a.encoder, a.arms, a.noise, a.limit)
    elif a.cmd == "plan":
        rs = plan(cfg, a.dr, a.encoder)
        done = sum(run_path(cfg, r).exists() for r in rs)
        print(json.dumps({"runs": len(rs), "done": done}))
    else:
        from agentic_humanoids.tracking.studies import summarize

        out = summarize(REPO / cfg["out_dir"], cfg)
        print(json.dumps(out["headline"], indent=1, default=str))


if __name__ == "__main__":
    main()
