"""Touch bench helpers (``scripts/real/touch_sim.py``): virtual scenes, re-expressing them after a walk, the sim's
true-state log, plan geometry and summary statistics. Pure numpy; the driver owns the processes.

A **scene spec** places a box on a table relative to the robot's stance (motion frame of ``real.touch_eval``):
``box_center`` [x, y, z of the centre], ``box_extents`` [depth, width, height], ``yaw``, ``table_near_x`` (the table's
edge toward the robot), ``table_z`` (its top; default: the box's bottom) and ``press_offset`` [left, up] of the
press point from the near face's default point (centre in y, ``perception.press_below_top_m`` under the top). The
virtual world is fixed once placed: after a walk the same box is re-expressed in the new stance's frame
(:func:`rebase_scene`), which is what a perfect re-perception would report.

Example:
    >>> from agentic_humanoids.real.config import load_real_config
    >>> sc = scene_from_spec({"box_center": [0.40, -0.15, 0.95], "box_extents": [0.1, 0.1, 0.1], "table_near_x": 0.25},
    ...                      load_real_config())
    >>> sc.press_point, round(sc.table_z, 3)
    ([0.35, -0.15, 0.97], 0.9)
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from agentic_humanoids.real.touch_eval import TouchScene

__all__ = ["score_deploy_logs", "check_reference", "touch_error", "scene_from_spec", "scene_from_plan", "rebase_scene", "plan_geometry", "load_state", "scene_grid", "summarize",
           "score_run"]


def scene_from_spec(spec: dict[str, Any], cfg: Any) -> TouchScene:
    """Scene spec (module doc) -> :class:`~agentic_humanoids.real.touch_eval.TouchScene` in the motion frame.

    ``yaw`` must stay within +-45 deg: the box's local -x face is the one toward the robot.

    Example (press point 2 cm left of and 1 cm below the default one):
        >>> from agentic_humanoids.real.config import load_real_config
        >>> sc = scene_from_spec({"box_center": [0.4, 0.0, 0.95], "box_extents": [0.1, 0.2, 0.1],
        ...                       "table_near_x": 0.3, "press_offset": [0.02, -0.01]}, load_real_config())
        >>> np.round(sc.press_point, 3).tolist()
        [0.35, 0.02, 0.96]
    """
    c = np.asarray(spec["box_center"], float)
    ext = [float(v) for v in spec["box_extents"]]
    yaw = float(spec.get("yaw", 0.0))
    R = np.array([[np.cos(yaw), -np.sin(yaw), 0.0], [np.sin(yaw), np.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
    top = c[2] + 0.5 * ext[2]
    drop = cfg.perception.press_below_top_m
    z = c[2] if ext[2] < 2.0 * drop else top - drop
    face = c + R @ np.array([-0.5 * ext[0], 0.0, 0.0])
    off = np.asarray(spec.get("press_offset", [0.0, 0.0]), float)
    press = np.array([face[0], face[1], z]) + R @ np.array([0.0, off[0], 0.0]) + np.array([0.0, 0.0, off[1]])
    tz = float(spec.get("table_z", c[2] - 0.5 * ext[2]))
    return TouchScene(box_center=np.round(c, 4).tolist(), box_extents=ext, table_z=round(tz, 4),
                      table_near_x=float(spec["table_near_x"]), press_point=np.round(press, 4).tolist(), box_yaw=yaw,
                      table_y=list(spec.get("table_y", [-1.0, 1.0])), table_thickness=float(spec.get("table_thickness", 0.04)))  # fmt: skip


def scene_from_plan(plan: dict[str, Any], cfg: Any) -> TouchScene | None:
    """The touch scene a press ``plan.json`` was made for (``real.executor.plan_press``). The table's near edge is not
    perceived: the plan's ``table_edge_x_m`` (``executor.approach``: perceived or assumed), else
    ``gripper.table_edge_margin_m`` in front of the press point, as the export's table check assumes. None for a plan
    without box geometry.

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> p = {"box_center": [0.4, -0.15, 0.95], "box_extents_m": [0.1, 0.1, 0.1], "box_yaw_rad": 0.0,
        ...      "table_z_m": 0.9, "press_point": [0.35, -0.15, 0.97]}
        >>> s = scene_from_plan(p, load_real_config()); s.table_near_x, s.press_point
        (0.33, [0.35, -0.15, 0.97])
    """
    if not plan.get("box_center") or not plan.get("press_point"):
        return None
    press = [float(v) for v in plan["press_point"]]
    tz = plan.get("table_z_m")
    ext = [float(v) for v in plan["box_extents_m"]]
    c = [float(v) for v in plan["box_center"]]
    edge = plan.get("table_edge_x_m")  # the approach's table edge (perceived, or assumed), else the export's assumption
    return TouchScene(box_center=c, box_extents=ext, table_z=float(c[2] - 0.5 * ext[2]) if tz is None else float(tz),
                      table_near_x=round(press[0] - cfg.gripper.table_edge_margin_m, 4) if edge is None else float(edge),
                      press_point=press,
                      box_yaw=float(plan.get("box_yaw_rad") or 0.0))  # fmt: skip


def score_deploy_logs(deploy_dir: str | Path, scene: TouchScene, cfg: Any, side: str = "right",
                      start_edge: str = "first", every: int = 2, t0_wall: float | None = None,
                      frame: str = "start") -> dict[str, Any]:  # fmt: skip
    """Touch score of a run ON THE ROBOT from the deploy's own CSV logs (``q.csv``, ``base_quat.csv``,
    ``motion_playing.csv``; 50 Hz rows): no camera, no ground truth. Each row's pelvis pose comes from the feet and the
    IMU exactly as at capture (``real.capture.pelvis_pose_from_state``: feet-anchored, levelled), so the hand path is
    in the same motion frame as the plan, and :func:`touch_eval.evaluate_trajectory` scores it against the plan's box
    (``scene``, e.g. :func:`scene_from_plan`). Assumes the feet did not slip and the box did not move; the hand's
    compliance (a fist stopped by a real box) shows up as a shallower press depth. ``t0_wall`` (s): use the first
    playback that starts after this wall time (a log holding several motions). The feet are the fixed reference
    (the pelvis may turn during the reach): ``frame="start"`` = the stance at the playback start, levelled with the
    pelvis heading (the plan's frame, as capture makes it); ``"feet"`` = the feet's own frame
    (``touch_eval.motion_frame``, as the touch bench places its box).

    Example (a deploy log folder of a robot run is needed)::

        score_deploy_logs("runs/real/<run>/step0/robot_logs", scene_from_plan(plan, cfg), cfg)["tool_center_err_face_m"]
    """
    from agentic_humanoids.real.capture import pelvis_pose_from_state
    from agentic_humanoids.real.sim_gate import load_deploy_csv
    from agentic_humanoids.real.touch_eval import evaluate_trajectory

    d = Path(deploy_dir)
    q = load_deploy_csv(d / "q.csv")
    playing = load_deploy_csv(d / "motion_playing.csv")[:, 0]
    bq = load_deploy_csv(d / "base_quat.csv")[:, :4] if (d / "base_quat.csv").exists() else np.tile([1.0, 0, 0, 0], (len(q), 1))
    n = min(len(q), len(playing), len(bq))
    on = np.flatnonzero(np.diff((playing[:n] > 0.5).astype(int)) == 1) + 1
    if len(on) == 0:
        return {"touched": False, "error": "the motion never started playing (motion_playing stayed 0)"}
    if t0_wall is not None:
        wall = np.atleast_2d(np.genfromtxt(d / "q.csv", delimiter=",", skip_header=1))[:n, 2] / 1000.0
        on = on[wall[on] >= t0_wall - 0.5]
        if len(on) == 0:
            return {"touched": False, "error": f"no playback starts after {t0_wall}"}
        on = on[:1]
    s = int(on[-1] if start_edge == "last" else on[0])
    off = np.flatnonzero(playing[s:n] < 0.5)
    e = s + int(off[0]) if len(off) else n
    from agentic_humanoids.frames import mat_to_quat, quat_to_mat
    from agentic_humanoids.real.touch_eval import motion_frame

    k = np.arange(s, e, every)
    rz = lambda y: np.array([[np.cos(y), -np.sin(y), 0.0], [np.sin(y), np.cos(y), 0.0], [0.0, 0.0, 1.0]])
    rp, rq, ref = [], [], None
    for i in k:  # pelvis in the frame of the feet at this row (they do not move), then in the reference frame
        pose, _ = pelvis_pose_from_state(q[i], bq[i])
        o, y = motion_frame(q[i], pose.pos, pose.quat)
        p_f, R_f = rz(-y) @ (np.asarray(pose.pos) - o), rz(-y) @ quat_to_mat(np.asarray(pose.quat))
        if ref is None:
            ref = (o, y) if frame == "start" else (np.zeros(3), 0.0)
        rp.append(rz(ref[1]) @ p_f + ref[0])
        rq.append(mat_to_quat(rz(ref[1]) @ R_f))
    t = (k - s) / 50.0
    r = evaluate_trajectory(t, q[k], np.asarray(rp, float), np.asarray(rq, float), (np.zeros(3), 0.0), scene, cfg, side)
    return {**r, "source": "robot logs: feet-anchored FK + IMU (feet assumed fixed)", "played_s": round((e - s) / 50.0, 2)}


def check_reference(motion: Any, scene: TouchScene, aim_shift: Any, cfg: Any, side: str = "right") -> dict[str, Any]:
    """Score a planned reference motion (``CanonicalMotion`` in the plan's motion frame) as if played perfectly,
    against ``scene`` moved by ``aim_shift`` (the plan's aim minus its hand target: the reference is solved to the
    shifted box on purpose, so its geometry is checked there). Returns the ``touch_eval.score_touch`` result plus
    ``ok`` = no hand / forearm contact with the table or the box before the tool.

    Example (standing still: no touch, nothing hit):
        >>> from agentic_humanoids.real.config import load_real_config
        >>> from agentic_humanoids.schemas import CanonicalMotion
        >>> sc = TouchScene([0.45, -0.15, 0.95], [0.1, 0.1, 0.1], 0.90, 0.35, [0.40, -0.15, 0.97])
        >>> r = check_reference(CanonicalMotion.standing(5, pelvis_height_m=0.78), sc, [0, 0, 0], load_real_config())
        >>> r["ok"], r["touched"]
        (True, False)
    """
    from agentic_humanoids.real.touch_eval import evaluate_trajectory

    d = np.asarray(aim_shift, float)
    sh = replace(scene, box_center=(np.asarray(scene.box_center) + d).tolist(), table_z=float(scene.table_z + d[2]),
                 table_near_x=float(scene.table_near_x + d[0]), press_point=(np.asarray(scene.press_point) + d).tolist())
    q = np.asarray(motion.q, float)
    t = np.arange(len(q)) / float(motion.fps)
    r = evaluate_trajectory(t, q, np.asarray(motion.root_pos, float), np.asarray(motion.root_quat, float),
                            (np.zeros(3), 0.0), sh, cfg, side)  # fmt: skip
    return {**r, "ok": not r["collisions"]}


def score_run(state_csv: str | Path, t0: float, scene: TouchScene, cfg: Any, side: str = "right",
              t1: float | None = None) -> dict[str, Any]:  # fmt: skip
    """Score the touch of one played motion from the sim's true-state log: the motion frame is taken from the feet at
    ``t0`` (wall clock of the play start), the trajectory from ``t0`` to ``t1`` (default: the end of the log).

    Example (needs a sim state log)::

        score_run("runs/real/x/step0/sim_gate/state.csv", 1765400000.0, scene, cfg)["err_m"]
    """
    from agentic_humanoids.real.touch_eval import evaluate_trajectory, motion_frame

    s = load_state(state_csv, t0 - 0.5, t1)
    if len(s["q"]) < 2:
        return {"touched": False, "error": "no state rows in the play window"}
    k = int(np.argmin(np.abs(s["wall"] - t0)))
    frame = motion_frame(s["q"][k], s["root_pos"][k], s["root_quat"][k])
    return evaluate_trajectory(s["wall"] - t0, s["q"], s["root_pos"], s["root_quat"], frame, scene, cfg, side=side)


def touch_error(res: dict[str, Any], depth_target_m: float, yaw: float = 0.0) -> np.ndarray | None:
    """Error of one scored touch (``touch_eval.score_touch`` result) as a motion-frame vector: along the face's inward
    normal how much deeper than ``depth_target_m`` the tool went (without a touch: minus the shortfall and that depth),
    and the tool centre's [left, up] offset on the face. The aim moves the hand about one to one, so subtracting this
    from the aim (``executor.target_bias_m`` / ``aim_model``) cancels it. None when there is nothing to measure.

    Example (pressed 3 cm deeper than wanted, 1 cm left, 2 cm low; square box):
        >>> touch_error({"touched": True, "press_depth_m": 0.05, "tool_center_err_face_m": [0.01, -0.02]}, 0.02).round(3).tolist()
        [0.03, 0.01, -0.02]
    """
    lat = res.get("tool_center_err_face_m")
    if lat is None or (not res.get("touched") and res.get("shortfall_m") is None):
        return None
    fwd = float(res["press_depth_m"]) - depth_target_m if res.get("touched") else -(float(res["shortfall_m"]) + depth_target_m)
    c, s_ = np.cos(yaw), np.sin(yaw)
    return np.array([c, s_, 0.0]) * fwd + np.array([-s_, c, 0.0]) * float(lat[0]) + np.array([0.0, 0.0, float(lat[1])])


def _T(origin: np.ndarray, yaw: float) -> tuple[np.ndarray, np.ndarray]:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]), np.asarray(origin, float)


def rebase_scene(scene: TouchScene, old: tuple[np.ndarray, float], new: tuple[np.ndarray, float]) -> TouchScene:
    """The same world box expressed in another motion frame (``(origin, yaw)`` pairs of ``touch_eval.motion_frame``).
    The table is kept axis-aligned with the box's heading in the new frame (its near edge moves with the box).

    Example (the robot walked 0.5 m forward: the box is 0.5 m closer):
        >>> sc = TouchScene([1.0, -0.1, 0.95], [0.1, 0.1, 0.1], 0.9, 0.8, [0.95, -0.1, 0.97])
        >>> r = rebase_scene(sc, (np.zeros(3), 0.0), (np.array([0.5, 0.0, 0.0]), 0.0))
        >>> r.box_center, r.press_point, r.table_near_x
        ([0.5, -0.1, 0.95], [0.45, -0.1, 0.97], 0.3)
    """
    Ro, oo = _T(*old)
    Rn, on = _T(*new)
    f = lambda p: ((Ro @ np.asarray(p, float) + oo) - on) @ Rn  # old frame -> world -> new frame
    c, p = f(scene.box_center), f(scene.press_point)
    dyaw = float(old[1] - new[1])
    edge = f([scene.table_near_x, scene.box_center[1], scene.table_z])
    return TouchScene(box_center=np.round(c, 4).tolist(), box_extents=list(scene.box_extents),
                      table_z=round(float(scene.table_z + oo[2] - on[2]), 4), table_near_x=round(float(edge[0]), 4),
                      press_point=np.round(p, 4).tolist(), box_yaw=round(scene.box_yaw + dyaw, 5),
                      table_y=[round(float(v + edge[1] - scene.box_center[1]), 4) for v in scene.table_y],
                      table_thickness=scene.table_thickness)  # fmt: skip


def plan_geometry(scene: TouchScene, cfg: Any, edge_known: bool = True) -> dict[str, Any]:
    """``geo`` for ``real.executor.plan_press``: the scene's press point and the hand target for it, and the table's
    near edge when ``edge_known`` (else the planner assumes ``executor.approach.table_edge_x_m``, as on the robot).

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> sc = TouchScene([0.40, -0.15, 0.95], [0.1, 0.1, 0.1], 0.9, 0.3, [0.35, -0.15, 0.97])
        >>> g = plan_geometry(sc, load_real_config(overrides={"gripper": {"enabled": False}}))
        >>> np.round(g["hand_target"], 3).tolist(), g["top_z"]
        ([0.335, -0.15, 0.97], 1.0)
    """
    from agentic_humanoids.real.executor import hand_target

    press = np.asarray(scene.press_point, float)
    return {"center": np.asarray(scene.box_center, float), "extents": list(scene.box_extents), "press_point": press,
            "hand_target": hand_target(press, cfg, scene.box_yaw), "yaw_rad": scene.box_yaw,
            "top_z": float(scene.box_center[2] + 0.5 * scene.box_extents[2]), "table_z": scene.table_z,
            "object_id": "bench_box", "table_edge_x": scene.table_near_x if edge_known else None}  # fmt: skip


def load_state(path: str | Path, t0: float | None = None, t1: float | None = None) -> dict[str, np.ndarray]:
    """``headless_sim.py --state-log`` rows with wall time in ``[t0, t1]``: ``wall``, ``t`` (sim s), ``root_pos``,
    ``root_quat`` (wxyz), ``q`` (T, 29, MuJoCo order). A partly written last line is dropped.

    Example (a two-row log):
        >>> import tempfile, os
        >>> d = tempfile.mkdtemp(); p = os.path.join(d, "s.csv")
        >>> hdr = "wall_s,sim_s,px,py,pz,qw,qx,qy,qz," + ",".join(f"j{i}" for i in range(29))
        >>> row = lambda w: ",".join(str(v) for v in [w, w - 100, 0, 0, 0.78, 1, 0, 0, 0] + [0.0] * 29)
        >>> _ = open(p, "w").write(hdr + "\\n" + row(100.0) + "\\n" + row(100.02) + "\\n1,2")
        >>> s = load_state(p); s["q"].shape, s["root_pos"][0].tolist()
        ((2, 29), [0.0, 0.0, 0.78])
    """
    rows = []
    with open(path) as f:
        next(f)
        for line in f:
            v = line.strip().split(",")
            if len(v) != 38:
                continue
            w = float(v[0])
            if (t0 is None or w >= t0) and (t1 is None or w <= t1):
                rows.append([float(x) for x in v])
    a = np.asarray(rows, float).reshape(-1, 38)
    return {"wall": a[:, 0], "t": a[:, 1], "root_pos": a[:, 2:5], "root_quat": a[:, 5:9], "q": a[:, 9:38]}


def scene_grid(n: int, seed: int, ranges: dict[str, Any]) -> list[dict[str, Any]]:
    """``n`` scene specs drawn uniformly from ``ranges`` (each value a ``[lo, hi]`` pair, or a fixed value):
    ``face_x`` (near face), ``y``, ``top_z``, ``depth``, ``width``, ``height``, ``yaw``, ``table_gap`` (box face to
    table edge, >= 0 = the box sits that far in from the edge), ``press_dy``, ``press_dz``.

    Example:
        >>> g = scene_grid(2, 0, {"face_x": [0.30, 0.34], "y": [-0.2, -0.1], "top_z": 1.0, "depth": 0.1, "width": 0.1,
        ...                       "height": 0.1, "table_gap": 0.0})
        >>> len(g), g[0]["box_extents"], g[0]["table_near_x"] == round(g[0]["box_center"][0] - 0.05, 4)
        (2, [0.1, 0.1, 0.1], True)
    """
    rng = np.random.default_rng(seed)
    pick = lambda k, d=0.0: (float(rng.uniform(*ranges[k])) if isinstance(ranges.get(k, d), (list, tuple))
                             else float(ranges.get(k, d)))  # fmt: skip
    out = []
    for _ in range(n):
        fx, y, top = pick("face_x"), pick("y"), pick("top_z")
        dep, wid, hei = pick("depth", 0.1), pick("width", 0.1), pick("height", 0.1)
        yaw, gap = pick("yaw"), pick("table_gap")
        cx = fx + 0.5 * dep
        out.append({"box_center": [round(cx, 4), round(y, 4), round(top - 0.5 * hei, 4)],
                    "box_extents": [round(dep, 4), round(wid, 4), round(hei, 4)], "yaw": round(yaw, 4),
                    "table_near_x": round(fx - gap, 4), "press_offset": [round(pick("press_dy"), 4), round(pick("press_dz"), 4)]})  # fmt: skip
    return out


def summarize(trials: list[dict[str, Any]]) -> dict[str, Any]:
    """Bench statistics over trial results (``score_touch`` dicts, optionally with ``"planned": False`` for a plan
    that was refused): counts, valid rate, and error statistics (m) of the contact point and the tool centre.

    Example:
        >>> s = summarize([{"touched": True, "valid": True, "err_m": 0.01, "tool_center_err_face_m": [0.01, 0.0],
        ...                 "press_depth_m": 0.03, "collisions": []},
        ...                {"touched": True, "valid": False, "err_m": 0.03, "tool_center_err_face_m": [0.0, -0.02],
        ...                 "press_depth_m": 0.05, "collisions": [{"what": "table"}]}])
        >>> s["n"], s["valid"], s["collisions"], s["err_m"]["mean"], s["aim_err_m"]["max"]
        (2, 1, 1, 0.02, 0.02)
    """
    planned = [r for r in trials if r.get("planned", True)]
    touched = [r for r in planned if r.get("touched")]
    stat = lambda v: ({} if not v else {"mean": round(float(np.mean(v)), 4), "median": round(float(np.median(v)), 4),
                                        "p90": round(float(np.percentile(v, 90)), 4), "max": round(float(np.max(v)), 4)})  # fmt: skip
    errs = [float(r["err_m"]) for r in touched if r.get("err_m") is not None]
    aims = [float(np.linalg.norm(r["tool_center_err_face_m"])) for r in touched if r.get("tool_center_err_face_m")]
    bias = np.mean([r["tool_center_err_face_m"] for r in touched if r.get("tool_center_err_face_m")], axis=0) if aims else None
    return {"n": len(trials), "planned": len(planned), "touched": len(touched), "valid": sum(bool(r.get("valid")) for r in planned),
            "collisions": sum(1 for r in planned if r.get("collisions")), "err_m": stat(errs), "aim_err_m": stat(aims),
            "aim_bias_face_m": None if bias is None else np.round(bias, 4).tolist(),
            "press_depth_m": stat([float(r["press_depth_m"]) for r in touched if r.get("press_depth_m") is not None]),
            "shortfall_m": stat([float(r["shortfall_m"]) for r in planned if r.get("shortfall_m") is not None])}  # fmt: skip
