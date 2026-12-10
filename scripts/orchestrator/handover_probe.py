#!/usr/bin/env python3
"""Press from any pose SONIC holds: API-2 ``press_button_stand`` after SONIC was put into a pose (joint offsets from
standing, or the end of an example clip), per motion source (``configs/handover_probe.yaml``: bank + arm IK, DreamControl
generated live by API-1, live with a text prompt). Sonic env, one GPU; the live arms need the API-1 service.

Each run: reset, settle, hold the pose, place the button at a robot_base point of the pose's pelvis, ``execute_skill``.
Row: contact error, press success, fall, the hand-over (``reach_leadin``, pose gap, pre-pose blend length), and over the
hand-over + reach the peak measured joint speed and the largest reference-vs-measured joint error.

Run (rows on stdout and in <out>/rows.jsonl, table in <out>/summary.md):
    scripts/remote/clifford/run_job.sh 3 logs/handover_probe.log .envs/sonic/bin/python \
        scripts/orchestrator/handover_probe.py --out runs/orchestrator/handover_probe/v1
    .envs/sonic/bin/python scripts/orchestrator/handover_probe.py --fake --arms bank --out /tmp/hp   # CPU smoke
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))


def pose_motion(offsets: dict, q_now, root_pos_now, root_quat_now, blend_s: float, hold_s: float):
    """Reference that takes SONIC from its measured state to standing + ``offsets`` (soles on the floor) and holds it."""
    from agentic_humanoids.adapter.root import min_sole_z
    from agentic_humanoids.orchestrator.motion_ops import body_leadin_motion
    from agentic_humanoids.schemas import CanonicalMotion

    m = CanonicalMotion.standing(2)
    q = np.array(m.q, dtype=np.float32)
    for j, v in offsets.items():
        q[:, int(j)] += float(v)
    m = m.copy(q=q)
    rp = np.array(m.root_pos, dtype=np.float32)
    rp[:, 2] -= min_sole_z(m)  # a crouch lowers the pelvis
    return body_leadin_motion(m.copy(root_pos=rp), q_now, root_pos_now, root_quat_now, blend_s, hold_s)


def hold_pose(rt, spec: dict, cfg: dict, seed: int) -> dict:
    """Put SONIC into the pose of ``spec``; returns what happened (``fell``, the held joints)."""
    from agentic_humanoids.orchestrator.execute_skill import execute_skill
    from agentic_humanoids.schemas import SkillRequest

    sim = rt.sim
    if spec.get("clip"):
        res = execute_skill(SkillRequest(skill_id="play_motion", options={"clip": spec["clip"]}, seed=seed), rt)
        fell = bool(res.metrics.get("fell")) or res.status.value != "SUCCEEDED"
    elif spec.get("offsets"):
        last = sim.recorder.last()
        seg = sim.execute(pose_motion(spec["offsets"], last["q"], last["root_pos"], last["root_quat"],
                                      float(cfg["pose_blend_s"]), float(cfg["pose_hold_s"])),
                          name="held_pose", align=True, lead_in_s=0.0, extra_hold_s=0.0)  # fmt: skip
        fell = bool(seg.terminated)
    else:
        fell = False
    last = sim.recorder.last()
    return {"fell": fell, "q": None if last is None else np.asarray(last["q"], dtype=np.float64)}


def run_one(rt, cfg_for, probe: dict, arm: str, pose: str, pi: int, seed: int) -> dict:
    """One probe run; returns its row."""
    from agentic_humanoids.orchestrator.execute_skill import execute_skill
    from agentic_humanoids.orchestrator.geometry import robot_base_pose
    from agentic_humanoids.schemas import CanonicalMotion, SkillRequest

    point = probe["points_robot_base"][pi]
    rt.cfg = cfg_for(arm)
    if hasattr(rt.sim, "cfg"):
        rt.sim.cfg = rt.cfg
    if rt.api1_source is not None:  # the source was built for the first arm: follow this arm's api1 block
        from agentic_humanoids.orchestrator.sources import make_api1_source

        rt.api1_source = make_api1_source(rt.cfg)
    rt.sim.reset(seed=seed)
    rt.sim.hold(rt.cfg.regrounding.settle_s, name="settle")
    row = {"arm": arm, "pose": pose, "point": point, "seed": seed}
    held = hold_pose(rt, probe["poses"][pose], probe, seed)
    if held["fell"]:
        return row | {"status": "POSE_FAILED", "success": False, "fell": True}
    stand_q = np.asarray(CanonicalMotion.standing(1).q[0], dtype=np.float64)
    row["pose_gap_from_stand_rad"] = None if held["q"] is None else round(float(np.abs(held["q"] - stand_q).max()), 3)
    n0 = len(rt.sim.recorder.arrays().get("q", [])) if getattr(rt.sim, "recorder", None) is not None else 0
    rb = robot_base_pose(rt.sim.pelvis_pose())
    face = rb.apply(np.asarray(point, dtype=np.float64))
    yaw = float(np.arctan2(*(rb.apply(np.array([1.0, 0, 0])) - rb.apply(np.zeros(3)))[[1, 0]]))
    opts = {"place_button": True} | ({"motion_prompt": probe["arms"][arm]["prompt"]} if probe["arms"][arm].get("prompt") else {})
    req = SkillRequest(skill_id=probe["skill_id"], seed=seed, request_id=f"{arm}_{pose}_p{pi}_s{seed}",
                       target={"position": [float(v) for v in face], "frame": "world",
                               "approach_normal": [-np.cos(yaw), -np.sin(yaw), 0.0]}, options=opts)  # fmt: skip
    t1 = time.time()
    res = execute_skill(req, rt)
    m, pe = res.metrics, res.provenance.extra
    arr = rt.sim.recorder.arrays() if getattr(rt.sim, "recorder", None) is not None else {}
    track = speed = None
    if "q" in arr and len(arr["q"]) > n0 + 2:
        q = np.asarray(arr["q"], dtype=np.float64)[n0:]
        speed = round(float(np.abs(np.diff(q, axis=0)).max() / float(getattr(rt.sim, "step_s", 0.02))), 2)
        if "q_ref" in arr:
            track = round(float(np.abs(q - np.asarray(arr["q_ref"], dtype=np.float64)[n0:]).max()), 3)
    lead = pe.get("reach_body_leadin") or {}
    return row | {
        "status": res.status.value, "error": None if res.error is None else res.error.code.value,
        "error_reason": None if res.error is None else (res.error.detail or {}).get("reason"),
        **{k: m.get(k) for k in ("success", "fell", "ee_err_world_mm_at_contact", "depth_err_mm", "lateral_err_mm",
                                 "tracking_err_mm", "predicted_error_mm", "pre_ik_error_mm", "max_travel_mm", "mpjpe_l_mm")},
        "source": pe.get("motion_source"), "motion_prompt": pe.get("motion_prompt"), "reach_leadin": pe.get("reach_leadin"),
        "gap": pe.get("reach_leadin_gap"), "prepose_blend_s": (lead.get("prepose") or {}).get("blend_s"),
        "prepose_pelvis_shift_mm": lead.get("pelvis_shift_mm"), "peak_joint_speed_rad_s": speed,
        "max_joint_tracking_err_rad": track, "plan_wall_s": res.timings.generation_s, "wall_s": round(time.time() - t1, 1),
        "run_dir": res.run_dir}  # fmt: skip


def summary_md(rows: list[dict]) -> str:
    """Markdown table of the rows (one line per run)."""
    cols = ["arm", "pose", "point", "status", "success", "fell", "ee_err_world_mm_at_contact", "pre_ik_error_mm",
            "reach_leadin", "prepose_blend_s", "peak_joint_speed_rad_s", "max_joint_tracking_err_rad", "plan_wall_s"]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join("-" if r.get(c) is None else (f"{r[c]:.1f}" if isinstance(r[c], float) else str(r[c])) for c in cols) + " |")
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/handover_probe.yaml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", nargs="+", default=None)
    ap.add_argument("--poses", nargs="+", default=None)
    ap.add_argument("--runs", nargs="+", default=None, help="explicit arm:pose pairs instead of the arms x poses grid")
    ap.add_argument("--points", type=int, nargs="+", default=None, help="indices into points_robot_base")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--set", nargs="*", default=[], help="extra orchestrator overrides a.b=v for every arm")
    ap.add_argument("--api1-url", default=None)
    ap.add_argument("--fake", action="store_true", help="CPU smoke run on the kinematic fake runtime (no Isaac)")
    a = ap.parse_args()

    from agentic_humanoids.common.config import apply_overrides, load_config_dict
    from agentic_humanoids.orchestrator.config import OrchestratorConfig
    from agentic_humanoids.orchestrator.execute_skill import OrchestratorRuntime

    probe = yaml.safe_load((REPO / a.config).read_text())
    arms = a.arms or list(probe["arms"])
    poses = a.poses or list(probe["poses"])
    points = list(a.points if a.points is not None else range(len(probe["points_robot_base"])))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    base = load_config_dict("orchestrator", a.set)
    url = a.api1_url or probe["api1_url"]

    def cfg_for(arm: str) -> OrchestratorConfig:
        over = list(probe["arms"][arm]["set"])
        if any(o.startswith("api1.transport=http") for o in over):
            over.append(f"api1.url={url}")
        return OrchestratorConfig.model_validate(apply_overrides(copy.deepcopy(base), over))

    sim = None
    if a.fake:
        from agentic_humanoids.orchestrator.fakes import KinematicRuntime

        sim = KinematicRuntime()
    t0 = time.time()
    first = a.runs[0].split(":", 1)[0] if a.runs else arms[0]
    rt = OrchestratorRuntime.from_config(cfg_for(first), sim=sim, runs_dir=out, tracker_overrides={"domain_randomization": False, "push_events": False})
    print(json.dumps({"event": "launched", "s": round(time.time() - t0, 1)}), flush=True)
    rows = []
    pairs = [tuple(r.split(":", 1)) for r in a.runs] if a.runs else list(itertools.product(arms, poses))
    arms = list(dict.fromkeys(p[0] for p in pairs))
    for (arm, pose), point, seed in itertools.product(pairs, points, a.seeds):
        try:
            row = run_one(rt, cfg_for, probe, arm, pose, point, seed)
        except Exception as e:  # noqa: BLE001 - one failed run must not end the grid
            row = {"arm": arm, "pose": pose, "point": probe["points_robot_base"][point], "seed": seed, "status": "EXCEPTION", "success": False,
                   "error": f"{type(e).__name__}: {str(e)[:300]}"}  # fmt: skip
        rows.append(row)
        print(json.dumps(row, default=str), flush=True)
        with (out / "rows.jsonl").open("a") as fh:
            fh.write(json.dumps(row, default=str) + "\n")
    (out / "summary.md").write_text(summary_md(rows))
    if hasattr(rt.sim, "close"):
        rt.sim.close()
    print(json.dumps({"event": "done", "n": len(rows), "s": round(time.time() - t0, 1)}), flush=True)


if __name__ == "__main__":
    main()
