#!/usr/bin/env python3
"""Two ways of putting a generated stand press on the requested target (``configs/motiongen/shift_vs_ik.yaml``):

* ``ik``: DreamControl's stand refine as API-1 runs it (wrist shift 0), then our arm-IK post-pass (``motiongen/ik``);
* ``shift``: DreamControl's stand refine with its own wrist shift pointed at the target (shift = target - the contact
  point the shift-0 refine produced), no IK. ``shift2`` repeats it once with the error the first pass left.

Both start from the same sampled + retargeted candidates. Stages:

    generate (trajgen env, one GPU): per candidate the contact error, solve time, which joint groups changed against
        the shift-0 clip, waist-yaw use, arm speed, validation; the clips are saved as CanonicalMotion .npz.
    com (sonic env, CPU, MuJoCo): centre of mass over the feet at the contact frame for every saved clip.
    track (sonic env, one GPU): SONIC in Isaac Lab plays the saved clips as they are through API-2 (its own arm IK and
        online arm servo off), same button, same spawn: contact error, press success, pelvis drift per method.
    report (any env): <out>/summary.md from the above.

Run:
    scripts/remote/clifford/run_job.sh 9 logs/shift_vs_ik.log .envs/trajgen/bin/python \
        scripts/motiongen/shift_vs_ik.py generate --out runs/motiongen/shift_vs_ik/v1
    CUDA_VISIBLE_DEVICES= .envs/sonic/bin/python scripts/motiongen/shift_vs_ik.py com --out runs/motiongen/shift_vs_ik/v1
    scripts/remote/clifford/run_job.sh 6 logs/shift_vs_ik_track.log .envs/sonic/bin/python \
        scripts/motiongen/shift_vs_ik.py track --out runs/motiongen/shift_vs_ik/v1
    .envs/sonic/bin/python scripts/motiongen/shift_vs_ik.py report --out runs/motiongen/shift_vs_ik/v1
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
GROUPS = {"legs": slice(0, 12), "waist": slice(12, 15), "left_arm": slice(15, 22), "right_arm": slice(22, 29)}


def clip_metrics(m, base, target: np.ndarray) -> dict:
    """Contact error of ``m`` and how it differs from ``base`` (the shift-0 refined clip of the same candidate)."""
    from agentic_humanoids.adapter.validate import validate
    from agentic_humanoids.motiongen.convert import adapter_config, ee_contact_point

    q, q0 = np.asarray(m.q, dtype=np.float64), np.asarray(base.q, dtype=np.float64)
    n = min(len(q), len(q0))
    rep, _ = validate(m, adapter_config(), contact=True, attach=True)
    return {"contact_error_mm": round(1000 * float(np.linalg.norm(ee_contact_point(m) - target)), 3),
            "max_dq_rad": {g: round(float(np.abs(q[:n, s] - q0[:n, s]).max()), 4) for g, s in GROUPS.items()},
            "max_root_shift_mm": round(1000 * float(np.abs(np.asarray(m.root_pos)[:n] - np.asarray(base.root_pos)[:n]).max()), 3),
            "waist_yaw_max_rad": round(float(np.abs(q[:, 12]).max()), 4),
            "right_arm_peak_speed_rad_s": round(float(np.abs(np.diff(q[:, GROUPS["right_arm"]], axis=0)).max() * m.fps), 2),
            "validation_passed": bool(rep.passed), "validation_errors": sorted(rep.codes("error"))}  # fmt: skip


def stage_generate(cfg: dict, out: Path) -> None:
    """Sample + retarget once per target, then correct every candidate both ways."""
    import torch

    from agentic_humanoids.motiongen.config import load_config
    from agentic_humanoids.motiongen.convert import candidate_to_motion, ee_contact_point
    from agentic_humanoids.motiongen.ik.correct import correct_motion, world_to_pelvis
    from agentic_humanoids.motiongen.pipelines.button import get_engine
    from agentic_humanoids.motiongen.upstream_adapted.button_refine import refine_stand
    from agentic_humanoids.schemas.motion import save_npz

    mcfg = load_config()
    eng = get_engine(mcfg)
    rt = eng.retargeter
    kept: dict = {}
    inner = rt.retarget

    def retarget(*a, **k):
        kept["outs"] = inner(*a, **k)
        return kept["outs"]

    rt.retarget = retarget
    sc = cfg["shift"]
    torch.set_num_threads(int(mcfg["refine"]["stand"].get("omp_threads", 8)))

    def shifted(i: int, c: dict, shift: np.ndarray, iters: int):
        rc = copy.deepcopy(mcfg)
        rc["refine"]["stand"]["max_iters"] = int(iters)
        t1 = time.time()
        r = refine_stand(rt.chain, kept["outs"][i].joints, kept["outs"][i].grab_idx, rc, shift=tuple(float(v) for v in shift))
        if "reject" in r:
            return None, {"reject": r["reject"]}
        cand = dict(c, q27=r["joints"], root_pos=r["root_pos"], root_quat_wxyz=r["root_quat"], contact_frame=int(r["grab_idx"]))
        info = {"solve_s": round(time.time() - t1, 2), "n_iters": int(r["n_iters"]), "final_cost": round(float(r["final_cost"]), 5),
                "shift_m": [round(float(v), 4) for v in shift]}  # fmt: skip
        try:
            return candidate_to_motion(cand, run_validation=True), info
        except Exception as e:  # noqa: BLE001 - the importer's refusal is a result here
            return None, info | {"import_failed": f"{type(e).__name__}: {str(e)[:160]}"}

    for ti, target in enumerate(cfg["targets_robot_base"]):
        tgt = np.asarray(target, dtype=np.float64)
        t0 = time.time()
        run = eng.run(target, "robot_base", "stand", int(cfg["seed"]), int(cfg["num_candidates"]))
        print(json.dumps({"event": "generated", "target": target, "s": round(time.time() - t0, 1),
                          "timings": {k: round(v, 1) for k, v in run["timings"].items() if isinstance(v, float)}}), flush=True)  # fmt: skip
        for c in run["candidates"]:
            i = int(c["candidate_index"])
            row: dict = {"target": target, "target_index": ti, "candidate": i, "refined": bool(c["refined"]),
                         "reject_reasons": list(c["reject_reasons"])}  # fmt: skip
            try:
                if not c["refined"]:
                    raise ValueError("candidate was not refined")
                base = candidate_to_motion(c, run_validation=True)
            except Exception as e:  # noqa: BLE001
                row["skipped"] = f"{type(e).__name__}: {str(e)[:160]}"
                _write(out, row)
                continue
            d = out / f"t{ti}_c{i}"
            d.mkdir(parents=True, exist_ok=True)
            save_npz(base, d / "base.npz")
            p0 = ee_contact_point(base)
            row["base"] = clip_metrics(base, base, tgt)
            t1 = time.time()
            res = correct_motion(base, world_to_pelvis(base, tgt))
            row["ik"] = {"solve_s": round(time.time() - t1, 3), "error": None if res.error is None else res.error.detail.get("reason", res.error.code.value)}
            if res.error is None:
                row["ik"] |= clip_metrics(res.motion, base, tgt)
                save_npz(res.motion, d / "ik.npz")
            variants = [("shift", tgt - p0, int(sc["max_iters"]))]
            if ti == 0 and i < int(sc["upstream_candidates"]):
                variants.append(("shift_upstream_iters", tgt - p0, int(sc["upstream_max_iters"])))
            for name, sh, iters in variants:
                m, info = shifted(i, c, sh, iters)
                row[name] = info | ({} if m is None else clip_metrics(m, base, tgt))
                if m is not None:
                    save_npz(m, d / f"{name}.npz")
                if name == "shift" and m is not None and sc.get("second_pass", True):
                    sh2 = sh + (tgt - ee_contact_point(m))
                    m2, info2 = shifted(i, c, sh2, iters)
                    row["shift2"] = info2 | ({} if m2 is None else clip_metrics(m2, base, tgt))
                    row["shift2"]["solve_s"] = round(info["solve_s"] + info2.get("solve_s", 0.0), 2)  # both passes
                    if m2 is not None:
                        save_npz(m2, d / "shift2.npz")
            _write(out, row)
    print(json.dumps({"event": "done"}), flush=True)


def _write(out: Path, row: dict) -> None:
    print(json.dumps(row), flush=True)
    with (out / "rows.jsonl").open("a") as fh:
        fh.write(json.dumps(row) + "\n")


def stage_com(cfg: dict, out: Path) -> None:
    """Centre of mass over the feet at the contact frame of every saved clip (MuJoCo model of the G1)."""
    import mujoco

    from agentic_humanoids.schemas.motion import load_npz

    path = next(REPO / p for p in cfg["com"]["mjcf_candidates"] if (REPO / p).is_file())
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    feet = [model.body(n).id for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
    rows = []
    for f in sorted(out.glob("t*_c*/*.npz")):
        m = load_npz(f)
        k = int(m.contact_frame)

        def com_at(frame: int) -> dict:
            data.qpos[:] = model.qpos0
            data.qpos[0:3], data.qpos[3:7] = m.root_pos[frame], m.root_quat[frame]
            for j, name in enumerate(m.joint_names):
                data.qpos[model.joint(name).qposadr[0]] = m.q[frame, j]
            mujoco.mj_forward(model, data)
            com = np.array(data.subtree_com[0])
            pts = []  # corners of the foot collision geoms -> support rectangle
            for g in range(model.ngeom):
                if model.geom_bodyid[g] in feet and model.geom_contype[g] + model.geom_conaffinity[g] > 0:
                    pts.append(np.array(data.geom_xpos[g][:2]))
            pts = np.asarray(pts)
            lo, hi = pts.min(axis=0), pts.max(axis=0)
            margin = float(min(com[0] - lo[0], hi[0] - com[0], com[1] - lo[1], hi[1] - com[1]))
            return {"com": com, "lo": lo, "hi": hi, "margin": margin}

        a, s = com_at(k), com_at(0)
        rows.append({"clip": f"{f.parent.name}/{f.stem}", "contact_frame": k,
                     "com_xy_mm": [round(1000 * float(v), 1) for v in a["com"][:2]],
                     "com_move_from_frame0_mm": [round(1000 * float(v), 1) for v in (a["com"] - s["com"])[:2]],
                     "support_x_mm": [round(1000 * float(a["lo"][0]), 1), round(1000 * float(a["hi"][0]), 1)],
                     "support_y_mm": [round(1000 * float(a["lo"][1]), 1), round(1000 * float(a["hi"][1]), 1)],
                     "margin_to_support_edge_mm": round(1000 * a["margin"], 1)})  # fmt: skip
    (out / "com.json").write_text(json.dumps({"mjcf": str(path.relative_to(REPO)), "rows": rows}, indent=1))
    print(json.dumps({"event": "com", "n": len(rows), "mjcf": str(path.relative_to(REPO))}))


def stage_track(cfg: dict, out: Path, fake: bool = False) -> None:
    """SONIC tracks each saved clip as it is (API-2 with its arm IK and arm servo off); rows in ``track.jsonl``."""
    from agentic_humanoids.common.config import load_config_dict
    from agentic_humanoids.orchestrator.config import OrchestratorConfig
    from agentic_humanoids.orchestrator.execute_skill import OrchestratorRuntime, execute_skill
    from agentic_humanoids.orchestrator.geometry import robot_base_pose
    from agentic_humanoids.orchestrator.regrounding import ListSource
    from agentic_humanoids.schemas import SkillRequest
    from agentic_humanoids.schemas.motion import load_npz

    tc = cfg["track"]
    ocfg = OrchestratorConfig.model_validate(load_config_dict("orchestrator", list(tc["set"])))
    sim = None
    if fake:
        from agentic_humanoids.orchestrator.fakes import KinematicRuntime

        sim = KinematicRuntime()
    rt = OrchestratorRuntime.from_config(ocfg, sim=sim, runs_dir=out / "track", tracker_overrides={"domain_randomization": False, "push_events": False})
    print(json.dumps({"event": "launched"}), flush=True)
    rows = [json.loads(line) for line in (out / "rows.jsonl").read_text().splitlines()]
    methods = list(tc["methods"])
    for ti in sorted({r["target_index"] for r in rows}):
        ok = [r for r in rows if r["target_index"] == ti and all((out / f"t{ti}_c{r['candidate']}" / f"{m}.npz").is_file() for m in methods)]
        for r in ok[: int(tc["candidates_per_target"])]:
            for method in methods:
                rt.press_source = ListSource([load_npz(out / f"t{ti}_c{r['candidate']}" / f"{method}.npz")])
                rt.sim.reset(seed=0)
                rt.sim.hold(rt.cfg.regrounding.settle_s, name="settle")
                rb = robot_base_pose(rt.sim.pelvis_pose())
                face = rb.apply(np.asarray(r["target"], dtype=np.float64) + np.array([ocfg.api1.palm_to_patch_m, 0.0, 0.0]))
                fwd = rb.apply(np.array([1.0, 0.0, 0.0])) - rb.apply(np.zeros(3))
                req = SkillRequest(skill_id="press_button_stand", seed=0, request_id=f"t{ti}_c{r['candidate']}_{method}",
                                   target={"position": [float(v) for v in face], "frame": "world",
                                           "approach_normal": [-float(fwd[0]), -float(fwd[1]), 0.0]}, options={"place_button": True})  # fmt: skip
                res = execute_skill(req, rt)
                m, pe = res.metrics, res.provenance.extra
                row = {"target_index": ti, "target": r["target"], "candidate": r["candidate"], "method": method,
                       "reference_contact_error_mm": r[method]["contact_error_mm"], "status": res.status.value,
                       "error": None if res.error is None else res.error.code.value,
                       "error_reason": None if res.error is None else (res.error.detail or {}).get("reason"),
                       **{k: m.get(k) for k in ("success", "fell", "ee_err_world_mm_at_contact", "depth_err_mm", "lateral_err_mm",
                                                "tracking_err_mm", "drift_mm", "predicted_error_mm", "max_travel_mm")},
                       "source": pe.get("motion_source"), "run_dir": res.run_dir}  # fmt: skip
                print(json.dumps(row, default=str), flush=True)
                with (out / "track.jsonl").open("a") as fh:
                    fh.write(json.dumps(row, default=str) + "\n")
    if hasattr(rt.sim, "close"):
        rt.sim.close()
    print(json.dumps({"event": "done"}), flush=True)


def stage_report(out: Path) -> None:
    """``summary.md``: per method the medians over the candidates."""
    rows = [json.loads(line) for line in (out / "rows.jsonl").read_text().splitlines()]
    com = {r["clip"]: r for r in json.loads((out / "com.json").read_text())["rows"]} if (out / "com.json").is_file() else {}
    names = ["base", "ik", "shift", "shift2", "shift_upstream_iters"]
    md = ["| method | clips | contact error mm (median / max) | solve s (median) | max change rad: legs / waist / left arm / right arm "
          "| waist yaw max rad | right-arm peak speed rad/s | validation passed | CoM move vs base mm (median / max) "
          "| CoM margin to support edge mm (min) |", "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for n in names:
        rs = [(r, r[n]) for r in rows if isinstance(r.get(n), dict) and "contact_error_mm" in r[n]]
        if not rs:
            continue
        v = lambda key: [x[key] for _, x in rs if x.get(key) is not None]  # noqa: E731
        dq = {g: max(x["max_dq_rad"][g] for _, x in rs) for g in GROUPS}
        moves, margins = [], []
        for r, _ in rs:
            a, b = com.get(f"t{r['target_index']}_c{r['candidate']}/{n}"), com.get(f"t{r['target_index']}_c{r['candidate']}/base")
            if a and b:
                moves.append(float(np.hypot(a["com_xy_mm"][0] - b["com_xy_mm"][0], a["com_xy_mm"][1] - b["com_xy_mm"][1])))
                margins.append(a["margin_to_support_edge_mm"])
        e, s = v("contact_error_mm"), v("solve_s")
        md.append(f"| {n} | {len(rs)} | {np.median(e):.2f} / {max(e):.2f} | {'-' if not s else f'{np.median(s):.2f}'} "
                  f"| {dq['legs']:.3f} / {dq['waist']:.3f} / {dq['left_arm']:.3f} / {dq['right_arm']:.3f} | {max(v('waist_yaw_max_rad')):.3f} "
                  f"| {max(v('right_arm_peak_speed_rad_s')):.2f} | {sum(v('validation_passed'))}/{len(rs)} "
                  f"| {'-' if not moves else f'{np.median(moves):.1f} / {max(moves):.1f}'} | {'-' if not margins else f'{min(margins):.1f}'} |")  # fmt: skip
    if (out / "track.jsonl").is_file():
        tr = [json.loads(line) for line in (out / "track.jsonl").read_text().splitlines()]
        md += ["", "SONIC in Isaac Lab, clips played as they are (API-2 arm IK and arm servo off):", "",
               "| method | runs | pressed | fell | tracked contact error mm (median / max) | SONIC arm tracking error mm (median) | pelvis drift mm (median / max) |",
               "|---|---|---|---|---|---|---|"]  # fmt: skip
        for n in dict.fromkeys(r["method"] for r in tr):
            rs = [r for r in tr if r["method"] == n]
            g = lambda key: [r[key] for r in rs if r.get(key) is not None]  # noqa: E731
            f = lambda x, fn=np.median: "-" if not x else f"{fn(x):.1f}"  # noqa: E731
            md.append(f"| {n} | {len(rs)} | {sum(bool(r.get('success')) for r in rs)} | {sum(bool(r.get('fell')) for r in rs)} "
                      f"| {f(g('ee_err_world_mm_at_contact'))} / {f(g('ee_err_world_mm_at_contact'), max)} | {f(g('tracking_err_mm'))} "
                      f"| {f(g('drift_mm'))} / {f(g('drift_mm'), max)} |")  # fmt: skip
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["generate", "com", "track", "report"])
    ap.add_argument("--config", default="configs/motiongen/shift_vs_ik.yaml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fake", action="store_true", help="track: kinematic fake runtime (CPU smoke run, no Isaac)")
    a = ap.parse_args()
    cfg = yaml.safe_load((REPO / a.config).read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    {"generate": lambda: stage_generate(cfg, out), "com": lambda: stage_com(cfg, out),
     "track": lambda: stage_track(cfg, out, a.fake), "report": lambda: stage_report(out)}[a.stage]()


if __name__ == "__main__":
    main()
