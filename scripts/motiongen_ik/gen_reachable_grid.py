#!/usr/bin/env python3
"""Generate stand-in-place button references for every reachable benchmark cell (G2A input). Trajgen env, one GPU.

For each cell of the 037 reachable set (``configs/motiongen/ik.yaml`` ``benchmark``), call the 032.3 pipeline
``generate_button_candidates(target, "robot_base", "stand", seed, K)`` and save every candidate as a CanonicalMotion
``.npz`` (adapter importer: 27->29 + the single +0.035 m ground fix). DreamControl only makes right-hand presses, so a
cell with y > 0 (left hand) is generated at its mirror (x, -y, z); ``eval_reachable_grid.py`` mirrors the clip back.
Resumable: a cell whose ``<out>/<cell_id>/done.json`` exists is skipped.

Run (GPU job, log under logs/):
    scripts/remote/clifford/run_job.sh 2 logs/ik_gen_reachable_grid.log \
        env JAX_COMPILATION_CACHE_DIR=runs/motiongen/jax_cache .envs/trajgen/bin/python \
        scripts/motiongen_ik/gen_reachable_grid.py --k 4 --respacing ddim50 --out runs/ik/gen
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]


def _jsonable(o):
    return o.tolist() if hasattr(o, "tolist") else str(o)


def cand_to_motion(c: dict, path_tag: str):
    """Pipeline candidate dict -> CanonicalMotion via the adapter importer (27->29, +0.035 m, FK target)."""
    from agentic_humanoids.adapter.import_dc import import_dc_dict

    gp = np.concatenate([np.asarray(c["root_quat_wxyz"], np.float64), np.asarray(c["root_pos"], np.float64)], axis=1)
    d = {"global_pose": gp, "joints": np.asarray(c["q27"], np.float64), "global_position": np.asarray(c["root_pos"], np.float64),
         "grab_idx": int(c["contact_frame"]), "hit_pos": np.asarray(c["hand_pos_dc"], np.float64)}  # fmt: skip
    m = import_dc_dict(d, "Button_Press", "real", path_tag, run_validation=False)
    prov = dict(m.provenance)
    prov["generator"] = json.loads(json.dumps(c["provenance"], default=_jsonable))
    prov["generator"].update(accepted=bool(c["accepted"]), reject_reasons=list(c["reject_reasons"]),
                             hand_error_m=float(c["hand_error_m"]), candidate_index=int(c["candidate_index"]))  # fmt: skip
    prov = json.loads(json.dumps(prov, default=_jsonable))
    try:  # the generator's phase heuristics (reach start etc.); fall back to the importer's phases if they overlap
        return m.copy(provenance=prov, phases=[tuple(p) for p in c["phases"]])
    except Exception as e:  # noqa: BLE001  (MotionValidationError)
        prov["phases_note"] = f"generator phases rejected ({e}); importer phases kept"
        return m.copy(provenance=prov)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--respacing", default="ddim50")
    ap.add_argument("--seed-base", type=int, default=0)
    ap.add_argument("--out", default="runs/ik/gen")
    ap.add_argument("--limit", type=int, default=0, help="only the first N reachable cells (smoke test)")
    a = ap.parse_args()
    from agentic_humanoids.motiongen.ik.reachable_set import compute_reachable_set
    from agentic_humanoids.motiongen.pipelines.button import generate_button_candidates, get_engine
    from agentic_humanoids.schemas import save_npz

    out = REPO / a.out
    out.mkdir(parents=True, exist_ok=True)
    rs = compute_reachable_set()
    cells = rs.reachable[: a.limit] if a.limit else rs.reachable
    print(f"{len(cells)} reachable cells; K={a.k} respacing={a.respacing}", flush=True)
    t0 = time.time()
    get_engine()
    print(f"engine ready in {time.time() - t0:.1f}s", flush=True)
    for i, cell in enumerate(cells):
        cdir = out / cell.cell_id
        if (cdir / "done.json").exists():
            continue
        cdir.mkdir(parents=True, exist_ok=True)
        tgt = cell.target_robot_base.copy()
        if cell.arm == "left":
            tgt[1] = -tgt[1]  # right-hand generation at the mirrored target
        seed = a.seed_base + i
        t = time.time()
        params = {"respacing": a.respacing} if a.respacing and a.respacing != "none" else None
        run = generate_button_candidates(tgt, "robot_base", "stand", seed=seed, num_candidates=a.k, params=params,
                                         return_run=True)  # fmt: skip
        recs = []
        for c in run["candidates"]:
            try:
                m = cand_to_motion(c, f"generated:{cell.cell_id}:seed{seed}:cand{c['candidate_index']}")
            except Exception as e:  # noqa: BLE001  adapter importer rejects e.g. contact_frame < hold+blend (20)
                recs.append(dict(i=int(c["candidate_index"]), import_failed=str(e), contact_frame=int(c["contact_frame"]),
                                 hand_error_m=float(c["hand_error_m"])))  # fmt: skip
                continue
            save_npz(m, str(cdir / f"cand_{c['candidate_index']}.npz"))
            recs.append(dict(i=int(c["candidate_index"]), accepted=bool(c["accepted"]), hand_error_m=float(c["hand_error_m"]),
                             reject_reasons=list(c["reject_reasons"]), hand_robot_base=np.asarray(c["hand_pos_robot_base"]).round(4).tolist()))  # fmt: skip
        info = dict(cell=cell.to_json(), generated_target_robot_base=tgt.tolist(), mirrored_for_left=cell.arm == "left", seed=seed,
                    k=a.k, respacing=a.respacing, wall_s=round(time.time() - t, 1),
                    timings={k: v for k, v in run["timings"].items() if isinstance(v, (int, float))}, candidates=recs)  # fmt: skip
        (cdir / "done.json").write_text(json.dumps(info, indent=1, default=_jsonable))
        print(f"[{i + 1}/{len(cells)}] {cell.cell_id} {time.time() - t:.0f}s hand_err="
              f"{[round(r['hand_error_m'], 3) for r in recs]}", flush=True)  # fmt: skip
    print(f"done in {time.time() - t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
