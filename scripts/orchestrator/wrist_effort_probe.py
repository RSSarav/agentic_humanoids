#!/usr/bin/env python
"""Why does a wrist joint stop short in Isaac? Per-step q_ref / policy action / PD target / q_measured / torque log.

The wave2 ``rotate_wrist`` validation measured the right wrist pitch stopping near +23 deg whatever was commanded
(orchestrator README). This probe separates the candidate causes for one standing robot (``t_sort_probe`` scene,
``IsaacPickRuntime``, physics only, no camera). For each ``rotate_wrist`` call of the ``probe`` block of
``configs/orchestrator_rotate_wrist.yaml`` (API-2, closed loop as
configured) a tracker step callback logs, for the six wrist joints:

* ``ref`` -- the reference joint angle SONIC is asked to track (telemetry ``ref_q``);
* ``action`` -- SONIC's raw policy output for that joint and ``pd_target`` -- the joint position target the env's
  action term sends to the PD drive (``processed_actions``: default pose + scale x action);
* ``q`` -- the measured joint angle;
* ``tau_computed`` / ``tau_applied`` -- the PD torque before and after the actuator's effort clip.

and once per run the asset's limits as Isaac sees them (``joint_pos_limits``, ``soft_joint_pos_limits``,
``joint_effort_limits`` / PhysX max force, stiffness, damping, action scale) next to the G1 MJCF limits
(``schemas.g1``). :func:`classify` turns the end of each call into a verdict:

* ``policy_target`` -- the PD target itself stops short of the reference (the policy does not command the angle);
* ``effort_limit`` -- the PD target is beyond q but the applied torque sits at the effort limit;
* ``joint_limit`` -- q sits at an Isaac position limit;
* ``tracking`` -- none of the above (small residual).

Usage (GPU, sonic env, physics only: any cluster):
    scripts/remote/clifford/run_job.sh <gpu> logs/<name>.log env PYTHONPATH=src \\
        .envs/sonic/bin/python scripts/orchestrator/wrist_effort_probe.py --out runs/orchestrator/wrist/<name> --hard-exit

Writes ``<out>/steps.jsonl`` (one row per control step during each call), ``<out>/asset.json`` and
``<out>/summary.json`` (per call: end-of-call ref / pd_target / q / torques and the verdict).

Example output line (one per call):
    {"call": "right_pitch_to_40", "verdict": "policy_target", "ref_deg": 70.0, "pd_target_deg": 20.535, "q_deg": 24.053, ...}
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(os.environ.get("AH_ROOT") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(REPO / "src"))

WRISTS = [f"{s}_wrist_{a}_joint" for s in ("left", "right") for a in ("roll", "pitch", "yaw")]


def log(**kw) -> None:
    print(json.dumps(kw, default=str), flush=True)


def classify(ref: float, pd_target: float, q: float, tau_applied: float, effort_limit: float,
             pos_limits: tuple[float, float], *, tol_deg: float, effort_frac: float, short_deg: float) -> str:
    """Verdict for the end of one call (angles in deg, torques in N m); see the module docstring. A joint within
    ``short_deg`` of the reference is ``tracking``. The probe passes ``tol_deg`` / ``effort_frac`` from the ``probe``
    block of ``configs/orchestrator_rotate_wrist.yaml`` and ``short_deg`` = the skill's ``success_tol_deg``.

    Example:
        >>> k = dict(tol_deg=3.0, effort_frac=0.9, short_deg=10.0)
        >>> classify(70.0, 24.0, 23.2, 0.4, 5.0, (-83.0, 83.0), **k)
        'policy_target'
        >>> classify(70.0, 69.0, 23.2, 4.9, 5.0, (-83.0, 83.0), **k)
        'effort_limit'
        >>> classify(70.0, 69.0, 24.0, 1.0, 5.0, (-24.0, 24.0), **k)
        'joint_limit'
        >>> classify(40.0, 41.0, 39.0, 0.3, 5.0, (-83.0, 83.0), **k), classify(43.9, 38.9, 38.8, 0.05, 25.0, (-101.0, 101.0), **k)
        ('tracking', 'tracking')
    """
    if abs(ref - q) <= short_deg:
        return "tracking"
    if min(abs(q - pos_limits[0]), abs(q - pos_limits[1])) <= tol_deg and abs(ref - q) > tol_deg:
        return "joint_limit"
    if abs(tau_applied) >= effort_frac * effort_limit and abs(pd_target - q) > tol_deg:
        return "effort_limit"
    if abs(ref - pd_target) > tol_deg and abs(pd_target - q) <= abs(ref - q) / 2:
        return "policy_target"
    return "tracking"


def _np(x) -> np.ndarray:
    return x.detach().float().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def asset_limits(tr, names: list[str]) -> dict:
    """Isaac-side joint limits / gains / action scale for ``names`` (deg, N m), plus the MJCF limits (GPU only)."""
    from agentic_humanoids.schemas.g1 import G1_JOINT_NAMES, JOINT_LOWER, JOINT_UPPER

    robot = tr.robot
    d = robot.data
    idx = {n: robot.joint_names.index(n) for n in names}
    out: dict = {}

    def get(attr):
        try:
            return _np(getattr(d, attr))[0]
        except Exception:  # noqa: BLE001  (attribute names differ between Isaac Lab versions)
            return None

    pos_lim, soft_lim = get("joint_pos_limits"), get("soft_joint_pos_limits")
    eff, kp, kd = get("joint_effort_limits"), get("joint_stiffness"), get("joint_damping")
    default = get("default_joint_pos")
    try:
        max_force = _np(robot.root_physx_view.get_dof_max_forces())[0]
    except Exception:  # noqa: BLE001
        max_force = None
    term = _action_term(tr)
    scale = None
    if term is not None:
        sc = getattr(term, "_scale", None)
        scale = _np(sc)[0] if sc is not None and hasattr(sc, "shape") and len(sc.shape) == 2 else (
            np.full(len(robot.joint_names), float(sc)) if isinstance(sc, (int, float)) else None)
    for n, i in idx.items():
        j = G1_JOINT_NAMES.index(n)
        out[n] = {
            "mjcf_limits_deg": [round(math.degrees(JOINT_LOWER[j]), 2), round(math.degrees(JOINT_UPPER[j]), 2)],
            "isaac_pos_limits_deg": None if pos_lim is None else [round(math.degrees(v), 2) for v in pos_lim[i]],
            "isaac_soft_limits_deg": None if soft_lim is None else [round(math.degrees(v), 2) for v in soft_lim[i]],
            "effort_limit_nm": None if eff is None else round(float(eff[i]), 3),
            "physx_max_force_nm": None if max_force is None else round(float(max_force[i]), 3),
            "stiffness_nm_per_rad": None if kp is None else round(float(kp[i]), 4),
            "damping": None if kd is None else round(float(kd[i]), 5),
            "default_deg": None if default is None else round(math.degrees(float(default[i])), 2),
            "action_scale_rad": None if scale is None else round(float(scale[i]), 5),
        }
    return out


def _action_term(tr):
    env = tr.mc._env
    am = getattr(env, "action_manager", None) or getattr(getattr(env, "unwrapped", None), "action_manager", None)
    if am is None:
        return None
    for name in am.active_terms:
        t = am.get_term(name)
        if getattr(t, "processed_actions", None) is not None and t.processed_actions.shape[-1] == len(tr.robot.joint_names):
            return t
    return None


class StepLog:
    """Tracker step callback: wrist ``ref`` / ``action`` / ``pd_target`` / ``q`` (deg) and torques (N m) per step."""

    def __init__(self, tr, path: Path) -> None:
        from agentic_humanoids.schemas.g1 import G1_JOINT_NAMES

        self.tr, self.f = tr, path.open("w")
        self.il = {n: tr.robot.joint_names.index(n) for n in WRISTS}
        self.mj = {n: G1_JOINT_NAMES.index(n) for n in WRISTS}
        self.term = _action_term(tr)
        self.call: str | None = None
        self.last: dict = {}

    def __call__(self, tracker, row) -> None:
        if self.call is None:
            return
        d = self.tr.robot.data
        pd = _np(self.term.processed_actions)[0] if self.term is not None else None
        tc = _np(d.computed_torque)[0] if hasattr(d, "computed_torque") else None
        ta = _np(d.applied_torque)[0] if hasattr(d, "applied_torque") else None
        deg = lambda v: round(math.degrees(float(v)), 3)  # noqa: E731
        r = {"call": self.call, "t": round(float(row["time_s"]), 3)}
        for n in WRISTS:
            i, j = self.il[n], self.mj[n]
            r[n] = {"ref": deg(row["ref_q"][j]), "q": deg(row["robot_q"][j]), "action": round(float(row["actions"][j]), 4),
                    "pd_target": None if pd is None else deg(pd[i]), "tau_computed": None if tc is None else round(float(tc[i]), 4),
                    "tau_applied": None if ta is None else round(float(ta[i]), 4)}  # fmt: skip
        self.last = r
        self.f.write(json.dumps(r) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set", nargs="*", default=[], help="orchestrator_rotate_wrist.yaml overrides a.b=v")
    ap.add_argument("--hard-exit", action="store_true")
    a = ap.parse_args()
    os.chdir(REPO)
    if os.environ.get("AH_ISOLATE") == "bwrap" or "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"

    sys.path.insert(0, str(REPO / "scripts" / "orchestrator"))
    from pick_run import grid_cfg

    from agentic_humanoids.orchestrator.config import load_orchestrator_config
    from agentic_humanoids.orchestrator.execute_skill import execute_skill
    from agentic_humanoids.orchestrator.pick.config import load_pick_config
    from agentic_humanoids.orchestrator.pick.execute import PickRuntime
    from agentic_humanoids.orchestrator.pick.runtime import IsaacPickRuntime
    from agentic_humanoids.orchestrator.pick.scenes import spawn_for_seed, task_scene, task_spawn_xy_yaw
    from agentic_humanoids.orchestrator.wrist import load_rotate_wrist_config
    from agentic_humanoids.schemas import SkillRequest

    wcfg = load_rotate_wrist_config(a.set)
    if wcfg.probe is None:
        raise SystemExit("configs/orchestrator_rotate_wrist.yaml has no probe block: nothing to run")
    vc = wcfg.validation
    pcfg = load_pick_config(vc.pick_set)
    spec = task_scene(grid_cfg(pcfg, vc.task), vc.task, layout=0)
    out = REPO / a.out
    out.mkdir(parents=True, exist_ok=True)
    sim = IsaacPickRuntime(load_orchestrator_config(), pcfg, spec, tracker_overrides={"gpu": 0})
    rt = PickRuntime.from_config(sim, pcfg=pcfg, ocfg=load_orchestrator_config(), walk=False)
    sim.reset(a.seed, spawn_for_seed(pcfg, task_spawn_xy_yaw(pcfg, vc.task), a.seed))
    sim.hold(vc.settle_s, name="settle")
    asset = asset_limits(sim.tr, WRISTS)
    (out / "asset.json").write_text(json.dumps(asset, indent=1))
    log(event="asset", **asset)
    steps = StepLog(sim.tr, out / "steps.jsonl")
    sim.tr.add_step_callback(steps)
    summary = []
    try:
        for call in wcfg.probe.calls:
            name, opts = call.name, dict(call.options)
            joint = f"{opts['side']}_wrist_{opts['axis']}_joint"
            steps.call = name
            res = execute_skill(SkillRequest(skill_id="rotate_wrist", options=opts, seed=0, request_id=name), rt)
            e = steps.last.get(joint, {})
            lim = asset[joint]
            verdict = classify(e.get("ref", math.nan), e.get("pd_target") if e.get("pd_target") is not None else e.get("ref", math.nan),
                               e.get("q", math.nan), e.get("tau_applied") or 0.0, lim.get("effort_limit_nm") or math.inf,
                               tuple(lim.get("isaac_soft_limits_deg") or lim["mjcf_limits_deg"]),
                               tol_deg=wcfg.probe.tol_deg, effort_frac=wcfg.probe.effort_frac,
                               short_deg=wcfg.success_tol_deg)  # fmt: skip
            row = {"call": name, "joint": joint, "status": res.status.value, "verdict": verdict, "ref_deg": e.get("ref"),
                   "action": e.get("action"), "pd_target_deg": e.get("pd_target"), "q_deg": e.get("q"),
                   "tau_computed_nm": e.get("tau_computed"), "tau_applied_nm": e.get("tau_applied"),
                   "metrics": {k: res.metrics.get(k) for k in ("start_deg", "requested_target_deg", "measured_final_deg",
                                                                "final_command_deg", "corrections", "fell")}}  # fmt: skip
            summary.append(row)
            log(**row)
            steps.call = f"{name}/back"
            execute_skill(SkillRequest(skill_id="rotate_wrist", options={**{k: opts[k] for k in ("side", "axis")}, "target_deg": 0.0},
                                       seed=0, request_id=f"{name}_back"), rt)  # fmt: skip
            if res.metrics.get("fell"):
                break
    finally:
        steps.f.close()
        (out / "summary.json").write_text(json.dumps({"asset": asset, "calls": summary, "seed": a.seed}, indent=1, default=str))
        log(event="done", n=len(summary))
        sim.close()
    if a.hard_exit:
        sys.stdout.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
