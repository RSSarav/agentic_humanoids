#!/usr/bin/env python3
"""Build the paired inputs of the E6 (SMPL encoder) and R153 (native 29-DOF retarget) tracking studies (trajgen env, GPU).

Per sample (configs/tracking_studies.yaml): the pipeline reference R27 (CanonicalMotion, 27 + zeros), the human motion it
came from, the native free-waist reference R29 (adapter.native29: DreamControl's PyRoki objective solved with the 27- and
29-DOF G1, difference transferred onto R27) and the SMPL track for SONIC's SMPL encoder (adapter.smpl_converter), all on
R27's 20 Hz frame layout.

  * dc14: human = <Task>_sim/results.npy motion[i]; R27 = adapter importer of <Task>_sim2/<i>_n.pkl.
  * g2a: the human motions of the generated G2A references are not stored, so the motiongen pipeline is re-run for each
    cell with the stored seed / K / respacing (public API, sampler wrapped to keep its output). If the regenerated
    candidate equals the stored one, the stored G2A reference (post-IK) is used; otherwise the regenerated candidate is
    corrected with the same arm IK (radius 0.30) and the sample is marked ``regenerated``.

Outputs: <out_dir>/inputs/<sid>/{r27.npz, r29.npz, smpl.npz, meta.json}, inputs/manifest.json, and the eval-runner copies
(runs/E6_inputs/{g1,smpl}/<sid>.npz, runs/R153_inputs/{dc27,native29}/<sid>.npz).

Run (one GPU through run_job.sh; resumable, finished samples are skipped):
    scripts/remote/clifford/run_job.sh 1 logs/retarget_studies_inputs.log env OMP_NUM_THREADS=8 \
        .envs/trajgen/bin/python scripts/tracking/build_study_inputs.py --stage all
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o.tolist() if hasattr(o, "tolist") else str(o)


def arrays(m) -> dict:
    return {"q": np.asarray(m.q, np.float64), "root_pos": np.asarray(m.root_pos, np.float64),
            "root_quat": np.asarray(m.root_quat, np.float64)}


def reground_like(m29, m27, n: int):
    """Shift R29 vertically so its lowest foot sole over the first ``n`` frames equals R27's (adapter FK)."""
    from agentic_humanoids.adapter.root import min_sole_z

    dz = min_sole_z(m27, slice(0, n)) - min_sole_z(m29, slice(0, n))
    rp = np.array(m29.root_pos, dtype=np.float64)
    rp[:, 2] += dz
    return m29.copy(root_pos=rp), float(dz)


def hand_at_contact(m) -> np.ndarray:
    from agentic_humanoids.adapter.fk import effector_pos

    ee = m.end_effector or "right_rubber_hand"
    return effector_pos(m.q, m.root_pos, m.root_quat, ee)[m.contact_frame]


def waist_stats(q: np.ndarray) -> dict:
    return {"roll_max_abs_rad": float(np.abs(q[:, 13]).max()), "pitch_max_abs_rad": float(np.abs(q[:, 14]).max()),
            "roll_rms_rad": float(np.sqrt(np.mean(q[:, 13] ** 2))), "pitch_rms_rad": float(np.sqrt(np.mean(q[:, 14] ** 2)))}


def make_r29(r27, a27, a29, lay, kind, cfg, tag):
    from agentic_humanoids.adapter.native29 import transfer_delta

    tr = cfg["transfer"][kind]
    out = transfer_delta(arrays(r27), a27, a29, lay["s"], lay["w"], tr["joints"], bool(tr["root"]))
    prov = dict(r27.provenance or {})
    prov.update(native29={"kind": kind, "transfer_joints": tr["joints"], "transfer_root": bool(tr["root"]),
                          "freeze": lay["freeze"], "bt": lay["bt"], "start_from": lay["start_from"],
                          "alignment_residual_rad": lay["residual_rad"], "note": tag})
    m = r27.copy(q=out["q"], root_pos=out["root_pos"], root_quat=out["root_quat"], provenance=prov,
                 validation={"note": "native free-waist 29-DOF reference: not run through the strict adapter (adapter.md)"})
    return reground_like(m, r27, int(cfg["ground_match_frames"]))


def smpl_for(p_hml_frames: np.ndarray, fps: float, skel, mirror: bool):
    from agentic_humanoids.adapter.smpl_converter import hml_to_world, human_to_sonic_smpl, mirror_human_y

    pw = hml_to_world(p_hml_frames)
    if mirror:
        pw = mirror_human_y(pw)
    return human_to_sonic_smpl(pw, fps, skeleton=skel)


def save_sample(sdir: Path, r27, r29, track, meta: dict) -> None:
    from agentic_humanoids.adapter.smpl_converter import save_smpl_track
    from agentic_humanoids.schemas.motion import save_npz

    sdir.mkdir(parents=True, exist_ok=True)
    save_npz(r27, str(sdir / "r27.npz"))
    save_npz(r29, str(sdir / "r29.npz"))
    save_smpl_track(sdir / "smpl.npz", track, {"sample": meta["sample_id"], "source": meta["source"]})
    (sdir / "meta.json").write_text(json.dumps(meta, indent=1, default=_jsonable))


def stage_dc14(cfg, n29cfg, rt, skel, out: Path, sids: list[str]) -> list[dict]:
    from agentic_humanoids.adapter.import_dc import import_dc_pkl
    from agentic_humanoids.adapter.native29 import choose_layout

    base = REPO / cfg["samples"]["dc14"]["folder"]
    rows, cache = [], {}
    for sid, (task, i) in zip(sids, cfg["samples"]["dc14"]["clips"]):
        sdir = out / sid
        if (sdir / "meta.json").exists():
            rows.append(json.loads((sdir / "meta.json").read_text()))
            continue
        t0 = time.time()
        if task not in cache:
            cache[task] = np.load(base / f"{task}_sim" / "results.npy", allow_pickle=True).item()  # upstream file
        R = cache[task]
        motion, hint = np.asarray(R["motion"][i]), np.asarray(R["hint"][i])
        pkl = base / f"{task}_sim2" / f"{i}_n.pkl"
        r27 = import_dc_pkl(str(pkl))
        a27 = rt.solve(motion, hint, task, "27")
        a29 = rt.solve(motion, hint, task, "29")
        lay = choose_layout(r27.q, a27["q"], r27.contact_frame, "approach", n29cfg)
        r29, dz = make_r29(r27, a27, a29, lay, "approach", n29cfg, f"dc14:{task}:{i}")
        hf = lay["s"] + 1                                   # solver frame s = results.npy frame s + 1
        track = smpl_for(motion.transpose(2, 0, 1)[hf], r27.fps, skel, mirror=False)
        meta = {"sample_id": sid, "set": "dc14", "source": f"dc14:{task}:{i}", "task": task, "index": int(i),
                "r27_source": str(pkl.relative_to(REPO)), "human_source": f"{cfg['samples']['dc14']['folder']}/{task}_sim/results.npy[{i}]",
                "frames": int(r27.q.shape[0]), "fps": float(r27.fps), "contact_frame": int(r27.contact_frame),
                "end_effector": r27.end_effector, "layout": {k: v for k, v in lay.items() if k not in ("s", "w")},
                "human_frames": hf.tolist(), "r29_reground_dz_m": dz, "a29_waist": waist_stats(a29["q"]),
                "r29_waist": waist_stats(r29.q), "r29_minus_r27_hand_at_contact_mm": float(np.linalg.norm(hand_at_contact(r29) - hand_at_contact(r27)) * 1000),
                "a27_vs_shipped_note": "residual_rad = RMS leg-joint difference between our A27 solve and the shipped refine output",
                "solve_s": {"a27": a27["solve_s"], "a29": a29["solve_s"]}, "smpl_fit": track["fit"], "wall_s": time.time() - t0}  # fmt: skip
        save_sample(sdir, r27, r29, track, meta)
        print(f"[dc14] {sid} {task}:{i} residual {lay['residual_rad']:.4f} rad (F={lay['freeze']}) "
              f"waist29 max r/p {meta['a29_waist']['roll_max_abs_rad']:.3f}/{meta['a29_waist']['pitch_max_abs_rad']:.3f} "
              f"{time.time() - t0:.0f}s", flush=True)  # fmt: skip
        rows.append(meta)
    return rows


class CapturingSampler:
    """Wraps motiongen's sampler; keeps the last (motion, hints) so the human motion of each candidate is retained."""

    def __init__(self, inner):
        self._inner = inner
        self.last = None

    def sample(self, texts, hints, params=None, **kw):
        motion, tim = self._inner.sample(texts, hints, params, **kw)
        self.last = (np.array(motion, copy=True), np.array(hints, copy=True))
        return motion, tim

    def __getattr__(self, k):
        return getattr(self._inner, k)


def _which_candidate(ref_pre, cands: dict, left: bool):
    from agentic_humanoids.motiongen.ik.mirror import mirror_motion

    r = mirror_motion(ref_pre) if left else ref_pre
    best = min(cands.items(), key=lambda kv: float(np.abs(kv[1].q - r.q).max()) if kv[1].q.shape == r.q.shape else 9e9)
    return best[0], float(np.abs(best[1].q - r.q).max())


def stage_g2a(cfg, n29cfg, rt, skel, out: Path, sids: list[str]) -> list[dict]:
    sys.path.insert(0, str(REPO / "scripts" / "motiongen_ik"))
    from gen_reachable_grid import cand_to_motion  # the exact conversion used to write the stored candidates

    from agentic_humanoids.adapter.native29 import choose_layout
    from agentic_humanoids.motiongen.hints import denormalize_hint
    from agentic_humanoids.motiongen.ik.api import correct_to_target, kinematic_target_error, target_to_pelvis
    from agentic_humanoids.motiongen.ik.mirror import mirror_motion
    from agentic_humanoids.motiongen.pipelines.button import ButtonEngine, generate_button_candidates
    from agentic_humanoids.schemas.motion import load_npz

    g = cfg["samples"]["g2a"]
    rs = json.loads((REPO / g["reachable_set"]).read_text())
    cells = {c["cell_id"]: c for c in rs["cells"]}
    eng = None
    rows = []
    for sid, cid in zip(sids, rs["reachable_ids"]):
        sdir = out / sid
        if (sdir / "meta.json").exists():
            rows.append(json.loads((sdir / "meta.json").read_text()))
            continue
        t0 = time.time()
        if eng is None:
            eng = ButtonEngine()
            eng._sampler = CapturingSampler(eng.sampler)
        cell = cells[cid]
        left = cell["arm"] == "left"
        done = json.loads((REPO / g["gen_dir"] / cid / "done.json").read_text())
        tgt_gen = np.array(done["generated_target_robot_base"], dtype=np.float64)
        params = {"respacing": done["respacing"]} if done.get("respacing") not in (None, "none") else None
        run = generate_button_candidates(tgt_gen, "robot_base", g["variant"], seed=int(done["seed"]),
                                         num_candidates=int(done["k"]), params=params, engine=eng, return_run=True)
        motion_all, hints_n = eng._sampler.last
        hint_abs = denormalize_hint(hints_n)
        stored = {int(Path(f).stem.split("_")[1]): load_npz(f) for f in sorted(glob.glob(str(REPO / g["gen_dir"] / cid / "cand_*.npz")))}
        ref_pre_stored = load_npz(str(REPO / g["ref_dir"] / "refs" / f"{cid}.npz"))
        k_stored, sel_diff = _which_candidate(ref_pre_stored, stored, left)
        k = k_stored
        cand = next(c for c in run["candidates"] if int(c["candidate_index"]) == k)
        try:
            regen = cand_to_motion(cand, f"generated:{cid}:seed{done['seed']}:cand{k}")
            rep_diff = float(np.abs(regen.q - stored[k].q).max()) if regen.q.shape == stored[k].q.shape else float("inf")
        except Exception:  # noqa: BLE001 - e.g. the importer rejects a contact frame < 20 (adapter.md request): not reproduced
            regen, rep_diff = None, float("inf")
        reproduced = rep_diff <= float(g["reproduce_tol_rad"])
        tgt = np.array([cell["x"], cell["y"], cell["z"]], dtype=np.float64)
        if reproduced:
            r27_pre_r = stored[k]                                   # right-hand (unmirrored) pre-IK reference
            r27 = load_npz(str(REPO / g["ref_dir"] / f"{cid}.npz"))
            ik27 = {"status": "stored"}
        else:
            # the stored sample is not reproduced by today's motiongen code: re-run the G2A selection on the regenerated
            # candidates exactly as scripts/motiongen_ik/eval_reachable_grid.py does (arm IK at the G2A radius, best of K
            # by kinematic error with no new joint-limit violation)
            best = None
            for c in run["candidates"]:
                try:
                    m_c = cand_to_motion(c, f"generated:{cid}:seed{done['seed']}:cand{c['candidate_index']}")
                except Exception:  # noqa: BLE001 - importer rejects (e.g. contact frame < 20), as in G2A
                    continue
                res_c = correct_to_target(mirror_motion(m_c) if left else m_c, tgt, "robot_base", max_correction_m=float(g["radius_m"]))
                rp = res_c.report
                tp = target_to_pelvis(m_c, tgt, "robot_base")
                pre = kinematic_target_error(mirror_motion(m_c) if left else m_c, tp)
                err = rp.get("kinematic_err_m", pre)
                score = (err if bool(rp.get("limits_ok", True)) else 1e9, err)
                if best is None or score < best[0]:
                    best = (score, int(c["candidate_index"]), m_c, res_c)
            _, k, r27_pre_r, res = best
            r27 = res.motion
            ik27 = {"status": res.report.get("status"), "error": None if res.error is None else res.error.code.value,
                    "selection": "best_of_k_regenerated", "stored_candidate_index": int(k_stored)}
        motion, hint = motion_all[k], hint_abs[k]
        a27 = rt.solve(motion, hint, "stand", "27")
        a29 = rt.solve(motion, hint, "stand", "29")
        lay = choose_layout(r27_pre_r.q, a27["q"], r27_pre_r.contact_frame, "stand", n29cfg)
        r29_pre_r, dz = make_r29(r27_pre_r, a27, a29, lay, "stand", n29cfg, f"g2a:{cid}")
        res29 = correct_to_target(mirror_motion(r29_pre_r) if left else r29_pre_r, tgt, "robot_base",
                                  max_correction_m=float(g["radius_m"]))
        r29 = res29.motion
        hf = lay["s"] + 1
        track = smpl_for(motion.transpose(2, 0, 1)[hf], r27.fps, skel, mirror=left)

        meta = {"sample_id": sid, "set": "g2a", "source": f"g2a:{cid}", "cell_id": cid, "arm": cell["arm"],
                "target_robot_base": tgt.tolist(), "seed": int(done["seed"]), "candidate_index": int(k),
                "selected_vs_stored_candidate_max_dq_rad": sel_diff, "reproduced": bool(reproduced),
                "regen_vs_stored_max_dq_rad": rep_diff, "r27_ik": ik27,
                "r29_ik": {"status": res29.report.get("status"), "error": None if res29.error is None else res29.error.code.value,
                           "delta_m": res29.report.get("delta_m")},
                "r27_target_err_mm": float(kinematic_target_error(r27, target_to_pelvis(r27, tgt, "robot_base")) * 1000),
                "r29_target_err_mm": float(kinematic_target_error(r29, target_to_pelvis(r29, tgt, "robot_base")) * 1000),
                "frames": int(r27.q.shape[0]), "fps": float(r27.fps), "contact_frame": int(r27.contact_frame),
                "end_effector": r27.end_effector, "layout": {k2: v for k2, v in lay.items() if k2 not in ("s", "w")},
                "human_frames": hf.tolist(), "r29_reground_dz_m": dz, "a29_waist": waist_stats(a29["q"]),
                "r29_waist": waist_stats(r29.q), "solve_s": {"a27": a27["solve_s"], "a29": a29["solve_s"]},
                "smpl_fit": track["fit"], "pipeline_timings_s": {k2: v for k2, v in run["timings"].items() if isinstance(v, (int, float))},
                "wall_s": time.time() - t0}  # fmt: skip
        save_sample(sdir, r27, r29, track, meta)
        print(f"[g2a] {sid} {cid} cand {k} reproduced={reproduced} (max dq {rep_diff:.2e}) layout residual "
              f"{lay['residual_rad']:.4f} waist29 r/p {meta['a29_waist']['roll_max_abs_rad']:.3f}/"
              f"{meta['a29_waist']['pitch_max_abs_rad']:.3f} ik29 {meta['r29_ik']['status']} {time.time() - t0:.0f}s", flush=True)  # fmt: skip
        rows.append(meta)
    return rows


def write_eval_inputs(cfg, out: Path, rows: list[dict]) -> None:
    ei = cfg["eval_inputs"]
    for r in rows:
        sid = r["sample_id"]
        src = out / sid
        for key, fname in (("E6_g1", "r27.npz"), ("R153_dc27", "r27.npz"), ("R153_native29", "r29.npz")):
            d = REPO / ei[key]
            d.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src / fname, d / f"{sid}.npz")
        d = REPO / ei["E6_smpl"]                 # SMPL track beside the reference (the eval backend does not pass it yet)
        d.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / "smpl.npz", d / f"{sid}.smpl.npz")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", choices=["dc14", "g2a", "all"], default="all")
    ap.add_argument("--config", default="tracking_studies")
    a = ap.parse_args()
    from agentic_humanoids.adapter.native29 import DualRetargeter, load_native29_config
    from agentic_humanoids.adapter.smpl_converter import load_skeleton
    from agentic_humanoids.common.config import load_config_dict

    cfg = load_config_dict(a.config)
    n29 = load_native29_config()
    out = REPO / cfg["out_dir"] / "inputs"
    out.mkdir(parents=True, exist_ok=True)
    n_dc = len(cfg["samples"]["dc14"]["clips"])
    n_g = len(json.loads((REPO / cfg["samples"]["g2a"]["reachable_set"]).read_text())["reachable_ids"])
    sids = [f"s{i:03d}" for i in range(n_dc + n_g)]
    t0 = time.time()
    rt = DualRetargeter(n29)
    skel = load_skeleton()
    print(f"retargeter ready {time.time() - t0:.0f}s", flush=True)
    rows = []
    if a.stage in ("dc14", "all"):
        rows += stage_dc14(cfg, n29, rt, skel, out, sids[:n_dc])
    if a.stage in ("g2a", "all"):
        rows += stage_g2a(cfg, n29, rt, skel, out, sids[n_dc:])
    allrows = [json.loads((out / s / "meta.json").read_text()) for s in sids if (out / s / "meta.json").exists()]
    (out / "manifest.json").write_text(json.dumps({"samples": [{k: r[k] for k in ("sample_id", "set", "source")} for r in allrows],
                                                    "n": len(allrows)}, indent=1))  # fmt: skip
    write_eval_inputs(cfg, out, allrows)
    print(f"done: {len(allrows)} samples in {time.time() - t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
