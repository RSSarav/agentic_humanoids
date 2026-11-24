"""Offline analysis of scene smoke runs (``scene_runner`` outputs) -> acceptance numbers (pure numpy, any env).

``analyze_env(env_dir)`` reads ``telemetry.npz`` + ``plan.json`` + ``events.json`` + ``gt_step0000.json`` of one env
and returns the numbers of its scene/script: settle statistics (065/066), attachment follow error and pick result
(141/086), basket result (066/087), kick result (067.1), seated result (067.2), the GT frame round trip, and the
verdict against the env's ``expect`` label. ``analyze_probe_env`` does the same for a button-tier probe env.
Settle step and verdict thresholds: ``acceptance`` block of ``configs/sim/m3a_smoke.yaml``
(:class:`~agentic_humanoids.sim.smoke_config.AcceptanceConfig`); detector thresholds: ``configs/sim/detectors.yaml``.
The kick is always measured with the scene's kick direction, horizontally (``KickDetector``), for the scripted
pushes, the open-loop demo and closed-loop runs alike.

Example:
    >>> import numpy as np
    >>> settle_stats(np.array([[0.5, 0, 0.911], [0.5, 0, 0.9101]]), np.array([0.5, 0, 0.911]), 0.86, 0.05, 1)
    {'disp_m': 0.0009, 'dz_m': -0.0009, 'penetration_m': -0.0001}
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from agentic_humanoids.frames import FrameContext, Pose, transform_point

from .detectors import BasketDetector, BasketState, DetectorsConfig, KickDetector, PickDetector, PickState, SeatedDetector
from .ground_truth import SceneGroundTruth
from .scenes.base import SceneSpec
from .paths import resolve
from .smoke_config import AcceptanceConfig, SmokeConfig


def settle_stats(pos: np.ndarray, spawn: np.ndarray, top_z: float | None, half_h: float, k: int) -> dict:
    """Displacement from spawn, z change, and penetration into the support (top - bottom) at record ``k``.

    Example:
        >>> settle_stats(np.array([[0, 0, 0.1]]), np.array([0, 0, 0.1]), None, 0.05, 0)
        {'disp_m': 0.0, 'dz_m': 0.0, 'penetration_m': None}
    """
    p = pos[k]
    out = {"disp_m": round(float(np.linalg.norm(p - spawn)), 6), "dz_m": round(float(p[2] - spawn[2]), 6)}
    out["penetration_m"] = None if top_z is None else round(float(top_z - (p[2] - half_h)), 6)
    return out


def gt_roundtrip_err(gt: SceneGroundTruth) -> float:
    """Max |world -> robot_base -> world| error over object centroids, via the ``frames`` (006) helpers.

    Example:
        >>> from agentic_humanoids.sim.scenes import build_scene
        >>> from agentic_humanoids.sim.ground_truth import compute_ground_truth
        >>> s = build_scene("tabletop"); gt = compute_ground_truth(s, {}, Pose([0.1, 0.2, 0.79]))
        >>> gt_roundtrip_err(gt) < 1e-9
        True
    """
    ctx = FrameContext(pelvis_w=Pose.from_dict(gt.pelvis_w))
    err = 0.0
    for o in gt.objects:
        w = transform_point(o.centroid_rb, "robot_base", "world", ctx)
        err = max(err, float(np.linalg.norm(np.asarray(w) - np.asarray(o.centroid_w))))
    return err


def _load(env_dir: Path) -> tuple[dict, dict, list, SceneSpec]:
    tel = dict(np.load(env_dir / "telemetry.npz", allow_pickle=False))
    plan = json.loads((env_dir / "plan.json").read_text())
    events = json.loads((env_dir / "events.json").read_text())
    return tel, plan, events, SceneSpec(**plan["spec"])


def _follow_err(tel: dict, events: list, oid: str, idx: int) -> float | None:
    att = [e for e in events if e["kind"] == "attach" and e["object_id"] == oid]
    if not att:
        return None
    a = int(att[0]["step"])
    obj, probe = tel[f"prop_{oid}_pos"].astype(np.float64), tel["prop_probe_pos"].astype(np.float64)
    off = obj[a] - probe[a + 1]
    held = np.nonzero(tel["attached"].astype(int) == idx)[0]
    held = held[held > a + 1]
    return float(np.linalg.norm(obj[held] - probe[held] - off, axis=1).max()) if len(held) else None


def analyze_env(env_dir: str | Path, cfg: DetectorsConfig | None = None, acc: AcceptanceConfig | None = None) -> dict:
    """All numbers for one scene env (see module docstring).

    Example (needs the ``scripts/sim/run_m3a_smoke.sh`` outputs; run by ``tests/unit/test_sim_doctest_data.py``):
        >>> r = analyze_env(resolve('runs/sim/scenes_m3a/tabletop/env0'))  # doctest: +SKIP
        >>> r['verdict'], r['pick']['success'], r['pick']['grasp_mode']  # doctest: +SKIP
        (True, True, 'attach')
    """
    cfg = cfg or DetectorsConfig.from_yaml()
    acc = acc or SmokeConfig.from_yaml().acceptance
    DT = cfg.dt_s
    env_dir = Path(env_dir)
    tel, plan, events, spec = _load(env_dir)
    T = len(tel["t"])
    k = min(acc.settle_step, T - 1)
    idx_map = json.loads(str(tel["object_index_json"]))
    top = spec.extras.get("table_top_z")
    out: dict = {"env": env_dir.name, "scene": plan["scene"], "expect": plan["meta"].get("expect"),
                 "script": plan.get("env_rc", {}).get("script", {}).get("type", plan["script"]["kind"]), "steps": T, "terminated": bool(tel["terminated"].any()),
                 "events": [(e["kind"], e.get("object_id"), e["step"]) for e in events], "settle": {}}
    for o in spec.objects:
        if o.static or f"prop_{o.object_id}_pos" not in tel:
            continue
        pos = tel[f"prop_{o.object_id}_pos"].astype(np.float64)
        st = settle_stats(pos, np.asarray(o.pos), top, o.extents()[2] / 2, k)
        if o.shape == "sphere":
            sp = np.linalg.norm(tel[f"prop_{o.object_id}_vel"][acc.ball_speed_from_step:k + 1], axis=1)
            st["max_speed_1to2s_mps"] = round(float(sp.max()), 5)
        out["settle"][o.object_id] = st
    gt0 = env_dir / "gt_step0000.json"
    if gt0.exists():
        out["gt_roundtrip_m"] = gt_roundtrip_err(SceneGroundTruth.load_json(gt0))
    kind, meta = plan.get("env_rc", {}).get("script", {}).get("type", plan["script"]["kind"]), plan["meta"]
    oid = meta.get("object")
    if kind in ("grasp_lift", "pass_by", "carry_drop") and oid:
        idx = idx_map.get(oid, -1)
        out["follow_err_m"] = _follow_err(tel, events, oid, idx)
        out["attached_any"] = any(e["kind"] == "attach" for e in events)
    if kind in ("grasp_lift", "pass_by"):
        o = spec.get(oid)
        det = PickDetector(cfg.pick, rest_z=float(tel[f"prop_{oid}_pos"][k, 2]), table_top_z=top, dt_s=DT)
        att = tel["attached"].astype(int)
        for s in range(k, T):
            z = float(tel[f"prop_{oid}_pos"][s, 2])
            det.update(PickState(s, tel[f"prop_{oid}_pos"][s], z - o.extents()[2] / 2, False, bool(att[s] == idx)))
        out["pick"] = det.result()
        if kind == "pass_by":
            from .grasp import surface_distance

            win = [i for i in range(T) if tel["grasp_active"][i]]
            out["pass_by_min_surface_dist_m"] = float(min(
                surface_distance(tel["prop_probe_pos"][i], o.shape, o.size, Pose(tel[f"prop_{oid}_pos"][i],
                                                                                tel[f"prop_{oid}_quat"][i]))
                for i in win)) if win else None
    if kind == "carry_drop":
        aabb, r = spec.extras["basket_inner_aabb"], spec.extras["ball_radius_m"]
        att = tel["attached"].astype(int) == idx_map[oid]
        res = {}
        for w in (cfg.basket.window_s, acc.basket_stay_s):
            det = BasketDetector(aabb, r, cfg.basket.model_copy(update={"window_s": w}), DT)
            for s in range(T):
                det.update(BasketState(s, tel[f"prop_{oid}_pos"][s], tel[f"prop_{oid}_vel"][s], bool(att[s])))
            res[f"window_{w:g}s"] = det.result()
        out["basket"] = res[f"window_{cfg.basket.window_s:g}s"]
        out["basket_stays_3s"] = res[f"window_{acc.basket_stay_s:g}s"]["success"]
    if plan["scene"] == "kick":
        bid = spec.objects[0].object_id
        det = KickDetector(spec.extras["kick_direction"], cfg.kick, DT)      # horizontal part (same rule everywhere)
        for s in range(T):
            det.update(s, tel[f"prop_{bid}_pos"][s], tel[f"prop_{bid}_vel"][s])
        out["kick"] = det.result()
        out["kick"]["max_disp_any_m"] = float(np.linalg.norm(tel[f"prop_{bid}_pos"] - tel[f"prop_{bid}_pos"][0],
                                                             axis=1).max())
        out["floating"] = bool(spec.extras.get("floating"))
        if "foot_gap_m" in meta:
            out["placement_foot_gap_m"] = meta["foot_gap_m"]
    if plan["scene"] == "sit":
        det = SeatedDetector.from_spec(spec, cfg.sit, DT)
        src = tel["prop_pelvis_proxy_pos"] if kind == "drop_proxy" else tel["root_pos"]
        for s in range(T):
            det.update(s, src[s])
        out["sit"] = det.result()
        out["sit"]["source"] = "pelvis_proxy" if kind == "drop_proxy" else "robot_pelvis"
        if "pelvis_low_z" in meta:
            out["placement_pelvis_above_seat_m"] = round(meta["pelvis_low_z"] - meta["seat_top_z"], 6)
    if out["expect"] == "demo":
        out["demo"] = demo_numbers(tel, plan, spec)
    out["verdict"] = verdict(out, acc)
    return out


def demo_numbers(tel: dict, plan: dict, spec: SceneSpec) -> dict:
    """Open-loop demo numbers (robot tracks the reference motion the scene was placed from).

    kick: closest right-ankle-link-origin to ball-surface distance and its time, robot-vs-reference pelvis xy error at
    the kick frame; sit: lowest robot pelvis, its horizontal distance to the seat centre, pelvis xy error at the sit frame.

    Example (needs the ``kick_demo`` run outputs; run by ``tests/unit/test_sim_doctest_data.py``):
        >>> d = analyze_env(resolve('runs/sim/scenes_m3a/kick_demo/env0'))['demo']  # doctest: +SKIP
        >>> sorted(d), d['pelvis_xy_err_at_kick_frame_m'] > 0.05  # doctest: +SKIP
        (['at_t_s', 'kick_frame_t_s', 'min_ankle_to_ball_surface_m', 'pelvis_xy_err_at_kick_frame_m'], True)
    """
    from .kinematics import load_canonical_npz

    ref = load_canonical_npz(resolve(plan["env_rc"]["placement"]))
    names = [str(b) for b in tel["body_names"]]
    root = tel["root_pos"].astype(np.float64)
    t = tel["t"].astype(np.float64)

    def ref_xy_err(frame: int) -> float:
        k = int(np.argmin(np.abs(t - frame / ref["fps"])))
        return float(np.linalg.norm(root[k, :2] - ref["root_pos"][frame, :2]))

    if plan["scene"] == "kick":
        ball = tel[f"prop_{spec.objects[0].object_id}_pos"].astype(np.float64)
        foot = tel["bodies_pos"][:, names.index("right_ankle_roll_link")].astype(np.float64)
        gap = np.linalg.norm(foot - ball, axis=1) - spec.extras["ball_radius_m"]
        k = int(np.argmin(gap))
        kf = int(plan["meta"]["kick_frame"])
        return {"min_ankle_to_ball_surface_m": float(gap[k]), "at_t_s": float(t[k]),
                "pelvis_xy_err_at_kick_frame_m": ref_xy_err(kf), "kick_frame_t_s": kf / ref["fps"]}
    seat_c = SeatedDetector.from_spec(spec).center
    k = int(np.argmin(root[:, 2]))
    sf = int(plan["meta"]["sit_frame"])
    return {"min_pelvis_z_m": float(root[k, 2]), "at_t_s": float(t[k]),
            "pelvis_to_seat_centre_xy_m": float(np.linalg.norm(root[k, :2] - seat_c)),
            "pelvis_xy_err_at_sit_frame_m": ref_xy_err(sf), "sit_frame_t_s": sf / ref["fps"]}


def verdict(r: dict, acc: AcceptanceConfig | None = None) -> bool | None:
    """Did the env meet its ``expect`` label? (None for demos / unknown labels; thresholds from ``acc``).

    Example:
        >>> verdict({"expect": "kicked", "kick": {"kicked": True}})
        True
        >>> verdict({"expect": "settle", "settle": {"box": {"disp_m": 0.006, "penetration_m": 0.0}}})
        False
    """
    acc = acc or SmokeConfig.from_yaml().acceptance
    e = r.get("expect")
    st = r.get("settle", {})
    settle_ok = all(abs(v["disp_m"]) < acc.settle_max_disp_m
                    and (v["penetration_m"] is None or v["penetration_m"] < acc.settle_max_penetration_m)
                    for v in st.values())
    if e == "pick_success":
        return bool(r["pick"]["success"] and r["pick"]["grasp_mode"] == "attach"
                    and r["follow_err_m"] is not None and r["follow_err_m"] < acc.max_follow_err_m)
    if e == "no_attach":
        return not r["attached_any"]
    if e == "settle":
        return settle_ok and all(v.get("max_speed_1to2s_mps", 0) < acc.settle_max_ball_speed_mps for v in st.values())
    if e == "basket_success":
        return bool(r["basket"]["success"] and r["basket_stays_3s"])
    if e in ("kicked", "not_kicked"):
        return r["kick"]["kicked"] == (e == "kicked")
    if e in ("seated", "not_seated"):
        return r["sit"]["seated"] == (e == "seated")
    return None


def analyze_probe_env(env_dir: str | Path, threshold_m: float, settle: int) -> dict:
    """Button-tier probe env: gravity / press / return checks (``probe_check``) + spring + force.

    Two force numbers: ``est_spring_force_peak_n`` is k*x + c*v computed in Python from the stiffness stored in the
    handle (an ESTIMATE; it cannot show that PhysX uses that stiffness); ``physx_joint_force_peak_n`` is the peak |force|
    PhysX reports along the cap's slide joint (``get_dof_projected_joint_forces``: drive + limit force), None for runs
    recorded before it was logged. The return-time trend over stiffness is the second physical check.

    Example (needs the ``button_main`` run outputs; run by ``tests/unit/test_sim_doctest_data.py``):
        >>> r = analyze_probe_env(resolve("runs/sim/scenes_m3a/button_main/stand_env0"), 0.005, 100)  # doctest: +SKIP
        >>> r["passed"], r["stiffness_n_per_m"], round(r["est_spring_force_peak_n"], 2)  # doctest: +SKIP
        (True, 150.0, 1.35)
    """
    from .config import DetectorConfig
    from .probe_check import check_probe_run

    tel = dict(np.load(Path(env_dir) / "telemetry.npz", allow_pickle=False))
    r = check_probe_run(tel, settle=settle, cfg=DetectorConfig(press_threshold_m=threshold_m))
    phx = tel.get("button_force_physx")
    phx_peak = None if phx is None or not np.isfinite(phx).any() else float(np.nanmax(np.abs(phx)))
    r.update(stiffness_n_per_m=float(tel["button_stiffness"]), damping_ns_per_m=float(tel["button_damping"]),
             est_spring_force_peak_n=float(np.max(tel["button_force"])), physx_joint_force_peak_n=phx_peak,
             threshold_m=threshold_m, press_depth_m=float(np.max(tel["probe_front"])))
    if phx_peak is not None:
        k = int(np.argmax(tel["button_travel"]))
        r["physx_force_at_max_travel_n"] = float(abs(phx[k]))
        r["k_times_max_travel_n"] = float(tel["button_stiffness"]) * float(tel["button_travel"][k])
    return r
