"""Per-cell API-1 table (ticket P2): request -> refusal or valid reference -> SONIC tracking in Isaac -> contact outcome.

One **record** per API-1 request (a grid cell at one seed). Every record says what API-1 did with the request
(``request``: ``refused`` with a code and reason, ``reference`` = a valid reference came back, ``failed`` = no reference),
how API-1 served it (``source``: ``live`` diffusion, ``cache`` hit, ``bank`` hit, ``refusal``) and how long it took
(``gen_s``), and, when the reference was tracked by SONIC in Isaac, whether the robot fell and whether the hand made the
task contact (press: the button detector's contact rule; pick: attach, lift, hold).

Sources of the records (``configs/experiments/per_cell_table.yaml``):

* **press grid**: the API-1 press generation benchmark rows (``motiongen.bench`` ``results.csv``); each valid reference is
  tracked open loop by :func:`track_press_reference` (the reference exactly as API-1 returned it, no re-grounding, no IK
  correction) with the button face placed ``button_face_offset_m`` ahead of the requested palm point;
* **pick grids, tracked**: ``scripts/orchestrator/pick_run.py`` rows (API-2 pick: API-1 bank reference -> SONIC -> pick
  detector; attachment grasp, disclosed);
* **pick grid, generation only**: the live pick generation benchmark rows (kinematic; not tracked);
* **gaps**: skills API-1 refuses (sit, reach, ...), requested once each (:func:`gap_record`).

:func:`cell_summary` aggregates records per cell, :func:`timing_split` separates fresh generation from cache / bank hits
and refusals, and :func:`markdown_report` renders both.

Example:
    >>> gen = [{"cell_id": "main_x0.30_y-0.20_z1.00", "group": "main", "skill_id": "press_button_stand", "seed": "0",
    ...         "x": "0.3", "y": "-0.2", "z": "1.0", "arm": "right", "state": "SUCCEEDED", "error_code": "", "error_reason": "",
    ...         "source": "live", "total_s": "133.1", "n_valid": "8", "k": "8", "request_id": "main_x0.30_y-0.20_z1.00_s0"}]
    >>> trk = [{"request_id": "main_x0.30_y-0.20_z1.00_s0", "status": "ok", "fell": False, "contact": True,
    ...         "max_travel_mm": 9.1, "tip_face_min_mm": 12.0}]
    >>> r = press_records(gen, trk)[0]
    >>> r["request"], r["source"], r["tracked"], r["contact"], r["outcome"]
    ('reference', 'live', True, True, 'contact')
    >>> cell_summary([r])[0]["contact"]
    1
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from agentic_humanoids.common.config import ConfigModel, load_config

__all__ = ["PerCellConfig", "load_per_cell_config", "press_face_robot_base", "motion_to_world", "track_press_reference",
           "press_records", "pick_tracked_records", "pick_bench_records", "gap_record", "cell_summary", "timing_split",
           "markdown_report", "read_jsonl", "OUTCOMES"]

#: outcome labels, in table order
OUTCOMES = ("refused", "no_reference", "not_tracked", "fell", "contact", "no_contact", "picked", "attached_not_picked",
            "no_attach", "timeout")


class PressCfg(ConfigModel):
    """``press`` block of ``configs/experiments/per_cell_table.yaml``.

    Example:
        >>> load_per_cell_config().press.button_face_offset_m
        0.1545
    """

    config_version: int = 1
    bench_dirs: list[str] = []
    button_face_offset_m: float = 0.1545
    settle_s: float = 1.0
    spawn_seed: int = 0
    domain_randomization: bool = False
    run_timeout_s: float = 600.0


class PickCfg(ConfigModel):
    """``pick`` block.

    Example:
        >>> sorted(load_per_cell_config().pick.tracked_dirs)
        ['t061', 't062']
    """

    config_version: int = 1
    tracked_dirs: dict[str, str] = {}
    bench_rows: str | None = None
    lift_min_m: float = 0.05


class GapsCfg(ConfigModel):
    """``gaps`` block.

    Example:
        >>> load_per_cell_config().gaps.skills[:2]
        ['sit', 'reach']
    """

    config_version: int = 1
    skills: list[str] = []
    target_robot_base: list[float] = [0.3, -0.2, 1.0]
    mode: str = "live"


class TimingCfg(ConfigModel):
    """``timing`` block.

    Example:
        >>> load_per_cell_config().timing.sources
        ['live', 'cache', 'bank', 'refusal']
    """

    config_version: int = 1
    sources: list[str] = ["live", "cache", "bank", "refusal"]


class PerCellConfig(ConfigModel):
    """``configs/experiments/per_cell_table.yaml`` (sub-blocks carry no ``config_version`` of their own).

    Example:
        >>> c = load_per_cell_config(); c.press.settle_s, c.pick.lift_min_m
        (1.0, 0.05)
    """

    press: PressCfg
    pick: PickCfg
    gaps: GapsCfg
    timing: TimingCfg


def load_per_cell_config(name: str = "experiments/per_cell_table", overrides: list[str] | None = None) -> PerCellConfig:
    """Load and validate the per-cell table settings.

    Example:
        >>> load_per_cell_config(overrides=["press.settle_s=2.0"]).press.settle_s
        2.0
    """
    raw = load_config(name, overrides)
    for k in ("press", "pick", "gaps", "timing"):
        raw[k] = {"config_version": raw.get("config_version", 1)} | dict(raw.get(k) or {})
    return PerCellConfig.model_validate(raw)


# ----------------------------------------------------------------------------------------------- press tracking (any sim)
def press_face_robot_base(target_rb: Iterable[float], offset_m: float) -> np.ndarray:
    """Button face centre for a press request: the requested palm point moved ``offset_m`` along the press direction
    (+x of robot_base).

    Example:
        >>> press_face_robot_base([0.30, -0.20, 1.00], 0.1545).round(4).tolist()
        [0.4545, -0.2, 1.0]
    """
    p = np.asarray(list(target_rb), dtype=np.float64).reshape(3)
    return p + np.array([offset_m, 0.0, 0.0])


def motion_to_world(m: Any, frame: Any) -> Any:
    """Rigidly move a robot_base-frame ``CanonicalMotion`` into the world: ``frame`` (a ``Pose``) is the robot_base pose.

    Example:
        >>> from agentic_humanoids.frames import Pose, quat_from_yaw
        >>> from agentic_humanoids.schemas import CanonicalMotion
        >>> w = motion_to_world(CanonicalMotion.standing(2), Pose([1.0, 0.0, 0.0], quat_from_yaw(np.pi / 2)))
        >>> w.root_pos[0].round(3).tolist()[:2]
        [1.0, 0.0]
    """
    from agentic_humanoids.frames import quat_mul

    rp = frame.apply(np.asarray(m.root_pos, dtype=np.float64))
    rq = np.stack([quat_mul(frame.quat, q) for q in np.asarray(m.root_quat, dtype=np.float64)])
    return m.copy(root_pos=rp.astype(np.float32), root_quat=rq.astype(np.float32))


def track_press_reference(sim: Any, motion_rb: Any, target_rb: Iterable[float], arm: str, cfg: PressCfg) -> dict[str, Any]:
    """Track one API-1 press reference open loop and score the contact.

    Reset at the nominal spawn (``cfg.spawn_seed``), stand ``cfg.settle_s``, place the button face at
    :func:`press_face_robot_base` in the measured robot_base frame, then hand the reference (moved into that frame by
    :func:`motion_to_world`) to the tracker as it is (``align=False``). ``sim`` is any ``SimRuntime``
    (``orchestrator.isaac_runtime.IsaacButtonRuntime`` on the GPU, ``orchestrator.fakes.KinematicRuntime`` on CPU).

    Returns ``fell``, ``contact`` (the button detector's success), ``max_travel_mm``, ``activating_link``,
    ``hand_contact_steps``, ``contact_data``, ``tip_face_min_mm`` / ``tip_face_at_contact_mm`` (pressing hand's contact
    patch to the face centre: minimum over the reference and at its contact frame), ``steps``, ``face_world``.

    Example:
        >>> from agentic_humanoids.orchestrator.fakes import KinematicRuntime, synthetic_press_clip, STAND_Z
        >>> c = load_per_cell_config().press
        >>> m = synthetic_press_clip((0.45, -0.18, 0.15))                    # patch reaches (0.45, -0.18, STAND_Z + 0.15)
        >>> tgt = [0.45 - c.button_face_offset_m - 0.012, -0.18, STAND_Z + 0.15]   # face 12 mm before the patch
        >>> r = track_press_reference(KinematicRuntime(walk_gain=1.0), m, tgt, "right", c)
        >>> r["fell"], r["contact"], r["max_travel_mm"] > 5.0
        (False, True, True)
    """
    from agentic_humanoids.frames import quat_yaw
    from agentic_humanoids.orchestrator.geometry import robot_base_pose

    sim.reset(seed=int(cfg.spawn_seed))
    seg0 = sim.hold(float(cfg.settle_s), name="settle")
    rb = robot_base_pose(sim.pelvis_pose())
    face = rb.apply(press_face_robot_base(target_rb, cfg.button_face_offset_m))
    sim.place_button(face, float(quat_yaw(rb.quat)))
    out: dict[str, Any] = {"face_world": [round(float(v), 4) for v in face]}
    if getattr(seg0, "terminated", False):
        return out | {"fell": True, "contact": False, "fell_in": "settle"}
    seg = sim.execute(motion_to_world(motion_rb, rb), name="reference", align=False)
    det = sim.detector_result()
    arr = sim.recorder.arrays()
    steps = np.asarray(arr.get("step", []))
    k = 0 if arm == "left" else 1
    tips = np.asarray(arr.get("hand_tip", np.zeros((0, 2, 3))))
    sel = steps >= seg.start_step
    dist = np.linalg.norm(tips[sel, k] - face, axis=-1) if tips.size else np.zeros(0)
    at_c = None
    if seg.contact_step is not None and tips.size:
        idx = np.nonzero(steps == seg.contact_step)[0]
        at_c = None if not len(idx) else round(1000.0 * float(np.linalg.norm(tips[idx[0], k] - face)), 1)
    mt = det.get("max_depression_m")
    return out | {"fell": bool(seg.terminated), "contact": bool(det.get("success")),
                  "max_travel_mm": None if mt is None else round(1000.0 * float(mt), 2),
                  "activating_link": det.get("activating_link") or det.get("activating_body"),
                  "hand_contact_steps": det.get("hand_contact_steps"), "contact_data": det.get("contact_data"),
                  "tip_face_min_mm": round(1000.0 * float(dist.min()), 1) if dist.size else None,
                  "tip_face_at_contact_mm": at_c, "steps": int(seg.steps),
                  "guard": (seg.info or {}).get("guard") if hasattr(seg, "info") else None}  # fmt: skip


# ----------------------------------------------------------------------------------------------- records
def _f(x: Any) -> float | None:
    try:
        return None if x in (None, "") else float(x)
    except (TypeError, ValueError):
        return None


def _outcome_press(req: str, tr: dict | None) -> str:
    if req == "refused":
        return "refused"
    if req != "reference":
        return "no_reference"
    if tr is None:
        return "not_tracked"
    if tr.get("status") == "TIMEOUT":
        return "timeout"
    if tr.get("fell"):
        return "fell"
    return "contact" if tr.get("contact") else "no_contact"


def press_records(gen_rows: list[dict[str, Any]], track_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Join press generation rows (``motiongen.bench`` ``results.csv``) with the tracking rows (by ``request_id``).

    A ``TARGET_UNREACHABLE`` row is ``refused`` (API-1's 037 workspace gate, never generated); any other non-SUCCEEDED
    row is ``failed``.

    Example:
        >>> g = [{"cell_id": "c", "group": "main", "skill_id": "press_button_stand", "seed": "1", "x": "0.3", "y": "-0.4",
        ...       "z": "0.9", "arm": "right", "state": "FAILED", "error_code": "TARGET_UNREACHABLE",
        ...       "error_reason": "out_of_reach", "source": "none", "total_s": "", "wall_s": "0.33", "request_id": "c_s1"}]
        >>> r = press_records(g, [])[0]; r["request"], r["refusal"], r["source"], r["gen_s"], r["outcome"]
        ('refused', 'TARGET_UNREACHABLE: out_of_reach', 'refusal', 0.33, 'refused')
    """
    tr = {t["request_id"]: t for t in track_rows}
    out = []
    for g in gen_rows:
        ok = g.get("state") == "SUCCEEDED"
        code = g.get("error_code") or ""
        req = "reference" if ok else ("refused" if code in ("TARGET_UNREACHABLE", "INVALID_REQUEST", "UNKNOWN_SKILL") else "failed")
        t = tr.get(g.get("request_id")) if ok else None
        src = g.get("source") if ok else "refusal" if req == "refused" else "none"
        out.append({
            "grid": f"press/{g.get('group')}", "cell_id": g["cell_id"], "seed": int(g["seed"]), "skill_id": g.get("skill_id"),
            "target": [_f(g.get(a)) for a in ("x", "y", "z")], "arm": g.get("arm"), "request": req,
            "refusal": f"{code}: {g.get('error_reason')}" if code else None, "source": src,
            "gen_s": _f(g.get("total_s")) if ok else _f(g.get("wall_s")),
            "n_valid": _f(g.get("n_valid")), "k": _f(g.get("k")), "tracked": t is not None and t.get("status") == "ok",
            "fell": None if t is None else t.get("fell"), "contact": None if t is None else t.get("contact"),
            "max_travel_mm": None if t is None else t.get("max_travel_mm"),
            "tip_face_min_mm": None if t is None else t.get("tip_face_min_mm"),
            "outcome": _outcome_press(req, t), "request_id": g.get("request_id"),
        })  # fmt: skip
    return out


def pick_tracked_records(task: str, rows: list[dict[str, Any]], lift_min_m: float = 0.05) -> list[dict[str, Any]]:
    """Records from ``pick_run.py`` rows (``<out>/rows.jsonl``): API-2 pick through an API-1 reference, tracked by SONIC.

    ``contact`` = the object was attached (attachment-grasp abstraction: fixed Dex3 fingers); ``lifted`` = max lift
    >= ``lift_min_m``; ``picked`` = the pick detector's success (lift and hold).

    Example:
        >>> row = {"run_id": "t061_L0_s0", "layout": 0, "seed": 0, "skill_id": "pick_side_table", "status": "SUCCEEDED",
        ...        "executed": True, "fell": False, "attached": True, "dropped": False, "max_lift_m": 0.2, "hold_time_s": 3.0,
        ...        "success": True, "object_id": "mug_red", "api1": {"source": "bank"}, "timings": {"generation_s": 1.2}}
        >>> r = pick_tracked_records("t061", [row])[0]; r["cell_id"], r["source"], r["contact"], r["lifted"], r["outcome"]
        ('t061_L0', 'bank', True, True, 'picked')
    """
    out = []
    for x in rows:
        api1 = x.get("api1") or {}
        err = x.get("error")
        executed = bool(x.get("executed"))
        timeout = x.get("status") == "TIMEOUT"
        refused = not executed and not timeout and err in ("TARGET_UNREACHABLE", "INVALID_REQUEST", "UNKNOWN_SKILL")
        req = "refused" if refused else ("reference" if executed or api1.get("source") else "failed")
        lift = _f(x.get("max_lift_m"))
        if timeout:
            oc = "timeout"
        elif refused:
            oc = "refused"
        elif not executed:
            oc = "no_reference" if req == "failed" else "not_tracked"
        elif x.get("fell"):
            oc = "fell"
        elif x.get("success"):
            oc = "picked"
        else:
            oc = "attached_not_picked" if x.get("attached") else "no_attach"
        out.append({
            "grid": f"pick/{task}", "cell_id": re.sub(r"_s\d+$", "", str(x.get("run_id"))),
            "seed": int(x.get("seed") or 0), "skill_id": x.get("skill_id"), "target": x.get("object_xy") or x.get("object_id"),
            "arm": x.get("side"), "request": req, "refusal": f"{err}: {x.get('error_reason')}" if refused else None,
            "source": "refusal" if refused else (api1.get("source") or "none"),
            "gen_s": _f((x.get("timings") or {}).get("generation_s")), "tracked": executed, "fell": x.get("fell") if executed else None,
            "contact": x.get("attached") if executed else None, "lifted": None if lift is None or not executed else lift >= lift_min_m,
            "max_lift_m": lift, "hold_time_s": _f(x.get("hold_time_s")), "dropped": x.get("dropped"),
            "picked": x.get("success") if executed else None, "failure_mode": x.get("failure_mode"), "outcome": oc,
            "request_id": x.get("run_id"), "object_id": x.get("object_id"),
        })  # fmt: skip
    return out


def pick_bench_records(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Records from the live pick generation benchmark (``runs/motiongen/pick/v1/bench/rows.jsonl``; kinematic only).

    Example:
        >>> r = pick_bench_records([{"group": "ground", "skill": "pick_ground", "target": [0.7, -0.15, 0.1], "state": "FAILED",
        ...     "error": "TARGET_UNREACHABLE", "error_detail": {"reason": "out_of_reach"}, "kind": "unreachable", "total_s": 0.07,
        ...     "arm": "right", "candidates": []}])[0]
        >>> r["request"], r["refusal"], r["outcome"]
        ('refused', 'TARGET_UNREACHABLE: out_of_reach', 'refused')
    """
    out = []
    for i, x in enumerate(rows):
        ok = x.get("state") == "SUCCEEDED"
        err = x.get("error")
        det = x.get("error_detail") or {}
        code = err if isinstance(err, str) else (err or {}).get("code") if isinstance(err, dict) else None
        if not code and not ok:
            code = "NO_FEASIBLE_CANDIDATE" if x.get("candidates") else "FAILED"
        refused = code in ("TARGET_UNREACHABLE", "INVALID_REQUEST", "UNKNOWN_SKILL")
        cands = x.get("candidates") or []
        per_cand = det.get("reasons") if isinstance(det, dict) and isinstance(det.get("reasons"), dict) else {}
        reasons = sorted({r for c in cands for r in (c.get("reasons") or [])} | {r for v in per_cand.values() for r in (v or [])})
        reason = det.get("reason") if isinstance(det, dict) and det.get("reason") else (", ".join(reasons[:3]) or None)
        t = x.get("target") or [None, None, None]
        out.append({
            "grid": f"pick_gen/{x.get('group')}", "cell_id": f"{x.get('group')}_x{t[0]}_y{t[1]}_z{t[2]}", "seed": 0,
            "skill_id": x.get("skill"), "target": t, "arm": x.get("arm"),
            "request": "reference" if ok else ("refused" if refused else "failed"),
            "refusal": None if ok else f"{code}: {reason}", "source": "refusal" if refused else (x.get("source") or "live"),
            "gen_s": _f(x.get("total_s")), "n_valid": sum(1 for c in cands if c.get("valid")), "k": len(cands) or None,
            "tracked": False, "fell": None, "contact": None,
            "outcome": "refused" if refused else ("not_tracked" if ok else "no_reference"), "request_id": f"pick_gen_{i}",
        })  # fmt: skip
    return out


def gap_record(skill_id: str, result: Any, seconds: float, target: list[float]) -> dict[str, Any]:
    """Record of one gap-skill request (an API-1 ``MotionResult`` or its dict).

    Example:
        >>> res = {"state": "FAILED", "error": {"code": "INVALID_REQUEST", "message": "skill 'sit' has no generation pipeline",
        ...        "detail": {"reason": "no_pipeline", "why": "status unsupported"}}}
        >>> r = gap_record("sit", res, 0.7, [0.3, -0.2, 1.0]); r["request"], r["refusal"]
        ('refused', 'INVALID_REQUEST: no_pipeline (status unsupported)')
    """
    d = result if isinstance(result, dict) else json.loads(result.model_dump_json())
    ok = d.get("state") == "SUCCEEDED"
    e = d.get("error") or {}
    det = e.get("detail") or {}
    why = det.get("why")
    reason = det.get("reason") or e.get("message")
    ref = None if ok else f"{e.get('code')}: {reason}" + (f" ({why})" if why else "")
    return {"grid": "gaps", "cell_id": f"gap_{skill_id}", "seed": 0, "skill_id": skill_id, "target": target, "arm": None,
            "request": "reference" if ok else "refused", "refusal": ref, "source": "live" if ok else "refusal",
            "gen_s": round(float(seconds), 3), "tracked": False, "fell": None, "contact": None,
            "outcome": "not_tracked" if ok else "refused", "request_id": f"gap_{skill_id}",
            "resolved_skill": det.get("skill_id")}  # fmt: skip


# ----------------------------------------------------------------------------------------------- aggregation
def _stats(v: list[float]) -> dict[str, float | int | None]:
    v = [float(x) for x in v if x is not None]
    if not v:
        return {"n": 0, "median": None, "p90": None, "max": None}
    a = np.asarray(v)
    return {"n": len(v), "median": round(float(np.median(a)), 3), "p90": round(float(np.percentile(a, 90)), 3),
            "max": round(float(a.max()), 3)}


def cell_summary(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per (grid, cell): requests, refusals (reasons), references by source, tracked, fell, contact (and, for
    picks, lifted / picked), median generation seconds.

    Example:
        >>> recs = [{"grid": "g", "cell_id": "c", "skill_id": "s", "target": [1, 2, 3], "request": "reference", "source": "live",
        ...          "gen_s": 10.0, "tracked": True, "fell": False, "contact": True, "outcome": "contact"},
        ...         {"grid": "g", "cell_id": "c", "skill_id": "s", "target": [1, 2, 3], "request": "reference", "source": "cache",
        ...          "gen_s": 0.1, "tracked": True, "fell": True, "contact": False, "outcome": "fell"}]
        >>> s = cell_summary(recs)[0]; s["requests"], s["references"], s["sources"], s["fell"], s["contact"]
        (2, 2, 'cache 1, live 1', 1, 1)
    """
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in records:
        groups[(r["grid"], r["cell_id"])].append(r)
    out = []
    for (grid, cid), rs in groups.items():
        srcs = defaultdict(int)
        for r in rs:
            if r["request"] == "reference":
                srcs[r["source"]] += 1
        live = [r["gen_s"] for r in rs if r["source"] == "live"]
        refusals = sorted({r["refusal"] for r in rs if r["request"] != "reference" and r.get("refusal")})
        row = {"grid": grid, "cell_id": cid, "skill_id": rs[0].get("skill_id"), "target": rs[0].get("target"),
               "requests": len(rs), "refused": sum(r["request"] == "refused" for r in rs),
               "failed": sum(r["request"] == "failed" for r in rs), "refusal_reasons": refusals,
               "references": sum(r["request"] == "reference" for r in rs),
               "sources": ", ".join(f"{k} {v}" for k, v in sorted(srcs.items())),
               "tracked": sum(bool(r.get("tracked")) for r in rs), "fell": sum(bool(r.get("fell")) for r in rs),
               "contact": sum(bool(r.get("contact")) for r in rs),
               "gen_s_live_median": _stats(live)["median"]}  # fmt: skip
        if any("picked" in r for r in rs):
            row |= {"lifted": sum(bool(r.get("lifted")) for r in rs), "picked": sum(bool(r.get("picked")) for r in rs)}
        out.append(row)
    return out


def timing_split(records: list[dict[str, Any]]) -> dict[str, Any]:
    """API-1 seconds per request, split by how the request was served (``live`` / ``cache`` / ``bank`` / ``refusal``),
    overall and per skill.

    Example:
        >>> t = timing_split([{"skill_id": "s", "source": "live", "gen_s": 120.0}, {"skill_id": "s", "source": "cache", "gen_s": 0.1}])
        >>> t["by_source"]["live"]["median"], t["by_source"]["cache"]["n"]
        (120.0, 1)
    """
    by_src: dict[str, list] = defaultdict(list)
    by_skill: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        s = r.get("source") or "none"
        if s == "none":
            continue
        by_src[s].append(r.get("gen_s"))
        by_skill[r.get("skill_id") or "?"][s].append(r.get("gen_s"))
    return {"by_source": {k: _stats(v) for k, v in sorted(by_src.items())},
            "by_skill": {sk: {k: _stats(v) for k, v in sorted(d.items())} for sk, d in sorted(by_skill.items())}}


def _fmt(x: Any) -> str:
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:g}"
    if isinstance(x, list):
        return "(" + ", ".join(_fmt(v) for v in x) + ")"
    return str(x)


def markdown_report(records: list[dict[str, Any]], title: str = "Per-cell API-1 table") -> str:
    """Markdown: outcome counts per grid, the per-cell table, and the timing split.

    Example:
        >>> md = markdown_report([{"grid": "g", "cell_id": "c", "skill_id": "s", "target": [1.0, 2.0, 3.0], "request": "refused",
        ...     "refusal": "TARGET_UNREACHABLE: out_of_reach", "source": "refusal", "gen_s": 0.05, "outcome": "refused"}])
        >>> "| g | c | s |" in md and "## Timing" in md
        True
    """
    lines = [f"# {title}", "", "## Outcomes per grid (one count per request)", "",
             "| grid | requests | " + " | ".join(OUTCOMES) + " |", "|---|---|" + "---|" * len(OUTCOMES)]
    grids: dict[str, list] = defaultdict(list)
    for r in records:
        grids[r["grid"]].append(r)
    for g, rs in grids.items():
        lines.append(f"| {g} | {len(rs)} | " + " | ".join(str(sum(r['outcome'] == o for r in rs)) for o in OUTCOMES) + " |")
    lines += ["", "## Per cell", "",
              "| grid | cell | skill | target | requests | refused or failed (reason) | references (source) | tracked | fell | contact | "
              "lifted | picked | live gen s (median) |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in cell_summary(records):
        ref = str(c["refused"] + c["failed"]) + (f" ({'; '.join(c['refusal_reasons'])})" if c["refusal_reasons"] else "")
        lines.append(f"| {c['grid']} | {c['cell_id']} | {c['skill_id']} | {_fmt(c['target'])} | {c['requests']} | {ref} | "
                     f"{c['references']}" + (f" ({c['sources']})" if c["sources"] else "") + f" | {c['tracked']} | {c['fell']} | "
                     f"{c['contact']} | {_fmt(c.get('lifted'))} | {_fmt(c.get('picked'))} | {_fmt(c['gen_s_live_median'])} |")
    t = timing_split(records)
    lines += ["", "## Timing: API-1 seconds per request by how it was served", "", "| skill | source | n | median | p90 | max |",
              "|---|---|---|---|---|---|"]
    for k, s in t["by_source"].items():
        lines.append(f"| all | {k} | {s['n']} | {_fmt(s['median'])} | {_fmt(s['p90'])} | {_fmt(s['max'])} |")
    for sk, d in t["by_skill"].items():
        for k, s in d.items():
            lines.append(f"| {sk} | {k} | {s['n']} | {_fmt(s['median'])} | {_fmt(s['p90'])} | {_fmt(s['max'])} |")
    return "\n".join(lines) + "\n"


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Rows of a JSON-lines file (missing file -> ``[]``).

    Example:
        >>> read_jsonl("does/not/exist.jsonl")
        []
    """
    p = Path(path)
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []
