"""What each run tried, as a graph: the agent's plan for a robot run (``runs/real/<run>/summary.json``) or the touch
bench harness's steps for a sim trial (``runs/real/touch_bench/<bench>/trial_<k>/result.json``).

A graph is a row of **steps** (the agent's skills in order, with their ``depends_on``; for a bench trial: place the
box, walk, re-perceive, plan, stream, score), and under each step the **stages** it went through (perception and
grounding, the target and aim shifts, the DreamControl motion, approach shaping, collision check, export checks, sim
gate), each with a status (``ok``, ``warn``, ``fail``, ``skip``) and its numbers. ``real.plan_graph_html.render``
draws it; ``scripts/real/make_plan_graph.py`` builds the page for every run.

Example (a two-step agent plan; ``walk_to`` then the press):
    >>> s = {"instruction": "touch the box", "status": "SUCCEEDED", "ready": True, "errors": [],
    ...      "decisions": [{"skill_id": "walk_to", "object_id": "box_1"}, {"skill_id": "press_button_stand", "object_id": "box_1"}],
    ...      "walk": [{"needed": True, "displacement_m": [0.25, 0.12]}], "press_step": "step1",
    ...      "plan": {"press_point": [0.3, -0.15, 0.9], "safety": {"passed": True, "failures": []}}}
    >>> g = run_graph(s, "runs/real/demo")
    >>> [st["label"] for st in g["steps"]], g["steps"][2]["depends_on"], g["status"]
    (['agent', 'walk_to', 'press_button_stand'], ['s1'], 'ok')
    >>> [(t["label"], [u["k"] for u in t["uses"]]) for t in g["steps"][2]["stages"]][-1]   # SONIC plays it on the robot
    ('on the robot', ['sonic'])
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

__all__ = ["generation", "run_graph", "trial_graph", "collect"]

_RANK = {"fail": 3, "warn": 2, "ok": 1, "skip": 0}


def _f(v: Any) -> Any:
    """Readable value: floats to 4 digits, short lists inline."""
    if isinstance(v, float):
        return round(v, 4)
    if isinstance(v, (list, tuple)) and len(v) <= 6 and all(isinstance(x, (int, float)) for x in v):
        return [round(float(x), 4) for x in v]
    return v


def _kv(d: dict[str, Any] | None, keys: list[str] | None = None) -> list[list[Any]]:
    d = d or {}
    return [[k, _f(d[k])] for k in (keys or list(d)) if k in d and d[k] not in (None, [], {})]


# What does the work in a stage ("uses" tags): k = component, t = how exactly
PERCEPTION_REAL = "head D435i RGB-D: HSV colour mask finds the object, table-plane rules give its box (perception.localize_tabletop)"
PERCEPTION_GT = "none: the box is virtual, its exact pose is given (ground truth)"
SONIC_POLICY = "SONIC whole-body policy tracks the reference (gear_sonic_deploy binary, g1_deploy_onnx_ref)"
SONIC_PLANNER = "SONIC kinematic planner walks (planner_sonic.onnx in the deploy, driven by sonic_planner.py)"
SONIC_FORMAT = "reference written in SONIC's format (the deploy's convert_motions.py)"


def _u(k: str, t: str) -> dict[str, str]:
    return {"k": k, "t": t}


def generation(a: dict[str, Any], approach: dict[str, Any] | None = None) -> dict[str, Any]:
    """How the trajectory was made, from what API-1 recorded (``plan["api1"]``): ``method`` = ``new`` (DreamControl
    diffusion sampled now), ``saved`` (a stored DreamControl clip from the bank, moved onto the target by arm IK),
    ``cache`` (an earlier generation reused), ``none`` (nothing was produced) or ``unknown``; ``label`` (short),
    ``text`` (one sentence) and ``rows`` (its numbers). ``approach``: ``plan["approach"]``, an IK reshaping on top.

    Example:
        >>> g = generation({"state": "SUCCEEDED", "source": "bank", "bank_entry": "press_button_stand_266_-204_903",
        ...                 "bank_distance_m": 0.0071, "ik": {"status": "corrected", "delta_m": 0.0071, "residual_m": 4e-08}})
        >>> g["method"], g["label"]
        ('saved', 'saved trajectory + IK')
        >>> generation({"state": "SUCCEEDED", "mode": "live", "source": "live", "valid_candidates": 4})["label"]
        'new diffusion generation'
    """
    src = a.get("source") or ("live" if a.get("mode") == "live" else "bank" if a.get("bank_entry") else None)
    ik = a.get("ik") if isinstance(a.get("ik"), dict) else {}
    rows: list[list[Any]] = []
    if a.get("state") not in (None, "SUCCEEDED") or src == "none":
        m, label, text = "none", "nothing generated", "API-1 produced no motion" + (f" ({a.get('mode')} mode)" if a.get("mode") else "")
    elif src == "live":
        m, label = "new", "new diffusion generation"
        text = ("NEW: DreamControl generated this trajectory now for this target: OmniControl diffusion sampling, PyRoki "
                "retarget to the G1, then arm IK refines the hand onto the target (API-1 GPU service)")
        rows = [["candidates sampled / valid", f"{a.get('num_candidates') or '?'} / {a.get('valid_candidates')}"],
                ["hand error before the IK refine", None if a.get("pre_ik_error_mm") is None else f"{a['pre_ik_error_mm']} mm"],
                ["generation time", None if a.get("generation_s") is None else f"{a['generation_s']} s"], ["prompt", a.get("prompt")],
                ["sampling", a.get("sampling")], ["hint", a.get("hint")]]
    elif src == "cache":
        m, label = "cache", "reused earlier generation"
        text = "REUSED: the same request was generated before; that trajectory was taken from the cache, nothing was sampled"
        rows = [["cache", a.get("cache")]]
    elif src == "bank":
        m, label = "saved", "saved trajectory + IK"
        text = ("SAVED + IK: no diffusion ran. The nearest of 501 stored DreamControl real-G1 press clips (made offline by "
                "DreamControl: one diffusion + retarget motion re-optimised for 501 hand offsets) was taken from the bank, and "
                "the repo's arm IK moved its hand onto this target")
        rows = [["clip", a.get("bank_entry")],
                ["clip's hand to the target", None if a.get("bank_distance_m") is None else f"{1000 * float(a['bank_distance_m']):.1f} mm"],
                ["IK", ik.get("status")], ["IK moved the hand", None if ik.get("delta_m") is None else f"{1000 * float(ik['delta_m']):.1f} mm"],
                ["IK residual", None if ik.get("residual_m") is None else f"{1000 * float(ik['residual_m']):.3f} mm"]]
    else:
        m, label, text = "unknown", "generation not recorded", "this run did not record how its trajectory was made"
    if approach and approach.get("ok"):
        text += ("; then reshaped: the last approach was re-solved by arm IK into a straight line along the face normal "
                 "(real.approach)")
        rows.append(["afterwards", "straight final approach re-solved by arm IK (real.approach)"])
    return {"method": m, "label": label, "text": text, "rows": [r for r in rows if r[1] is not None]}


def _stage(label: str, status: str, sub: str = "", detail: list | None = None, uses: list | None = None) -> dict[str, Any]:
    return {"label": label, "status": status, "sub": sub, "detail": detail or [], "uses": uses or []}


def _union(items: list[dict[str, Any]], extra: list | None = None) -> list[dict[str, str]]:
    out, seen = [], set()
    for u in (extra or []) + [u for i in items for u in i.get("uses") or []]:
        if (u["k"], u["t"]) not in seen:
            seen.add((u["k"], u["t"]))
            out.append(u)
    return out


def _worst(items: list[dict[str, Any]]) -> str:
    st = [i["status"] for i in items if i["status"] != "skip"]
    return max(st, key=_RANK.get) if st else "skip"


def _mm(v: Any) -> str:
    return "" if v is None else f"{1000 * float(v):.0f} mm"


def _press_stages(p: dict[str, Any], err: str | None, gate: dict[str, Any] | None, robot: bool = True) -> list[dict[str, Any]]:
    """Stages of one press plan (``executor.plan_press``'s plan.json / summary ``plan``); ``robot``: a robot run (a
    last, unrecorded "on the robot" stage) rather than a bench trial."""
    out = []
    out.append(_stage("target", "ok", f"press {p.get('press_point')}", _kv(p, ["object_id", "box_center", "box_extents_m", "box_yaw_rad",
                      "table_z_m", "press_point", "hand_target", "aim", "aim_shift_m", "target_bias_m", "pelvis_xy_from_feet_m", "after_walk_m"]),
                      [_u("ours", "press point on the near face, hand target, aim shifts (real.executor)")]))
    if p.get("lean"):
        out.append(_stage("lean compensation", "ok" if not p["lean"].get("error") else "warn",
                          f"aim +{p['lean'].get('aim_shift_m')}", _kv(p["lean"]),
                          [_u("ours", "aim moved by the reach's CoM shift (real.balance FK)")]))
    a = p.get("api1") or {}
    if a or err or not robot:
        bad = a.get("state") not in (None, "SUCCEEDED") or (err and not p.get("safety"))
        gen = generation(a | ({"state": "FAILED"} if bad else {}), p.get("approach"))
        out.append(_stage("motion (API-1)", "fail" if bad else "ok",
                          " · ".join(str(x) for x in (a.get("mode"), a.get("source"), a.get("bank_entry"), a.get("arm") and a["arm"] + " arm",
                                                     a.get("pre_ik_error_mm") is not None and f"pre-IK {a['pre_ik_error_mm']} mm") if x)
                          or (err or "")[:60],
                          gen["rows"] + _kv(a, ["state", "mode", "source", "arm"])
                          + ([["error", err]] if bad and err else []),
                          [_u("dc", gen["text"])]) | {"gen": gen["method"], "gen_label": gen["label"]})
    if p.get("approach"):
        ap = p["approach"]
        out.append(_stage("approach shaping", "ok" if ap.get("ok") else "warn",
                          f"standoff {ap.get('standoff_m')} m, tip err {_mm(ap.get('max_tip_err_m'))}" if ap.get("ok") else str(ap.get("error"))[:70],
                          _kv(ap), [_u("ours", "last cm along the face normal: arm IK on the DreamControl clip (real.approach)")]))
    if p.get("touch_check"):
        tc = p["touch_check"]
        out.append(_stage("reference collision check", "ok" if tc.get("ok") else "fail",
                          "clean" if tc.get("ok") else f"hits {[c.get('what') + ':' + c.get('set', '') for c in tc.get('collisions') or []]}",
                          _kv(tc), [_u("ours", "the reference played kinematically against box + table (real.touch_eval)")]))
    sf = p.get("safety")
    if sf:
        out.append(_stage("export checks", "ok" if sf.get("passed") else "fail",
                          "passed" if sf.get("passed") else "; ".join(sf.get("failures") or [])[:90],
                          [["failures", sf.get("failures")]] + _kv(sf.get("metrics")),
                          [_u("ours", "gantry safety checks: speeds, table clearance, balance (real.export)"), _u("sonic", SONIC_FORMAT)]))
    if gate is not None:
        t = gate.get("touch") or {}
        sub = "passed" if gate.get("passed") else "; ".join(str(x) for x in gate.get("failures") or [])[:90]
        if t.get("err_m") is not None:
            sub += f" · touch err {_mm(t['err_m'])}"
        out.append(_stage("sim gate", "ok" if gate.get("passed") else "fail", sub,
                          [["failures", gate.get("failures")]] + _kv(t, ["valid", "err_m", "err_face_m", "press_depth_m", "collisions"])
                          + _kv(gate.get("metrics")), [_u("sonic", SONIC_POLICY), _u("sim", "MuJoCo sim2sim (gear_sonic sim, scripts/real/sim_gate.sh)")]))
    if robot and (p.get("safety") or {}).get("passed") and (gate is None or gate.get("passed")):  # push refuses a failed gate
        out.append(_stage("on the robot", "skip", "played with g1_task.sh run (not recorded in the plan)", [],
                          [_u("sonic", SONIC_POLICY.replace("tracks the reference", "tracks the reference on the real G1"))]))
    return out


def _gen_of(steps: list[dict[str, Any]]) -> dict[str, Any]:
    """Steps get the generation badge of their motion stage; the graph gets the last one (for the run list)."""
    last = None
    for st in steps:
        for t in st.get("stages") or []:
            if t.get("gen"):
                st["gen"], st["gen_label"] = t["gen"], t["gen_label"]
                last = t
    return {"gen": last["gen"], "gen_label": last["gen_label"]} if last else {}


def run_graph(s: dict[str, Any], run_dir: str | Path, gate: dict[str, Any] | None = None) -> dict[str, Any]:
    """Graph of one robot run's ``summary.json`` ``s`` (``gate``: its fetched ``gate.json``, if any). Steps are the
    agent's decisions; ``depends_on`` from the agent's raw plan when it has one, else each step after the previous.
    Example: see the module doc."""
    ag = s.get("agent") or {}
    raw = (ag.get("raw") or {}).get("steps") or []
    dec = s.get("decisions") or [{"skill_id": r.get("skill_id"), "object_id": r.get("object_id")} for r in raw]
    perc = {o.get("object_id"): o for o in (s.get("perception") or {}).get("objects") or []}
    reach = s.get("reachability") or {}
    plan = s.get("plan") or {}
    perr = plan.get("error") if isinstance(plan.get("plan"), dict) else None
    plan = plan["plan"] if isinstance(plan.get("plan"), dict) else plan
    walks = list(s.get("walk") or [])
    steps, wi = [], 0
    for i, d in enumerate(dec):
        r = raw[i] if i < len(raw) else {}
        sid = r.get("step_id") or f"s{i + 1}"
        dep = r.get("depends_on") if raw else ([f"s{i}"] if i else [])
        sk, obj = d.get("skill_id"), d.get("object_id")
        stages = []
        o = perc.get(obj)
        if obj and perc:
            stages.append(_stage("perceive + ground", "ok" if o else "fail",
                                 f"{obj} at {_f(o.get('distance_m'))} m" if o else f"{obj} not seen",
                                 _kv(o, ["class_name", "color_name", "centroid", "extents", "distance_m", "bearing_deg",
                                         "visible_fraction"]) + _kv(reach.get(obj)) + [["perception", PERCEPTION_REAL]],
                                 [_u("perc", PERCEPTION_REAL)]))  # fmt: skip
        if sk == "walk_to":
            w = walks[wi] if wi < len(walks) else None
            wi += 1
            if w is None:
                stages.append(_stage("walk plan", "skip", "not planned", [], [_u("sonic", SONIC_PLANNER)]))
            else:
                stages.append(_stage("walk plan", "fail" if w.get("error") else ("ok" if w.get("needed") else "skip"),
                                     str(w.get("error"))[:80] if w.get("error") else (f"{_f(w.get('displacement_m'))} m" if w.get("needed") else "no walk needed"),
                                     _kv(w, ["displacement_m", "distance_m", "goal_xy_m", "point_before_m", "point_after_m", "needed", "error"]),
                                     [_u("ours", "walk goal from the press's hand target (orchestrator.walk.plan_walk)"), _u("sonic", SONIC_PLANNER)]))
        elif plan and (plan.get("object_id") in (None, obj)) and i == len(dec) - 1 - [x.get("skill_id") for x in dec][::-1].index(sk):
            stages += _press_stages(plan, perr, gate)
        steps.append({"id": sid, "label": sk, "sub": obj or "", "depends_on": dep or ["agent"], "stages": stages, "uses": _union(stages),
                      "detail": [["rationale", r.get("rationale") or d.get("rationale")], ["object", obj],
                                 ["slow_down_factor", d.get("slow_down_factor")]],
                      "status": _worst(stages) if stages else "ok"})
    if not dec and plan:  # planned by a script, not by the agent (e.g. scripts/real/plan_ground_pick.py)
        stages = _press_stages(plan, perr, gate)
        steps.append({"id": "s1", "label": "scripted (no agent)", "sub": str(plan.get("object_id") or ""), "depends_on": [],
                      "stages": stages, "uses": _union(stages), "detail": _kv(s, ["locate"]), "status": _worst(stages) if stages else "ok"})
    if dec:  # the agent itself: the first box of the row
        llm = ag.get("provider") == "claude_code"
        who = f"Claude ({ag.get('model') or 'claude -p'}, headless claude -p)" if llm else "keyword agent (no LLM: MockProvider)"
        steps.insert(0, {"id": "agent", "label": "agent", "sub": who.split(" (")[0] + f" · {len(dec)} step{'s' * (len(dec) > 1)}",
                         "depends_on": [], "stages": [], "uses": [_u("agent", who)],
                         "detail": [["agent", who], ["reasoning", ag.get("reasoning")], ["assumptions", (ag.get("raw") or {}).get("assumptions")],
                                    ["fallback reason", ag.get("fallback_reason")], ["time s", ag.get("duration_s")], ["cost usd", ag.get("cost_usd")]],
                         "status": "ok" if llm or not ag else "warn" if ag.get("fallback_reason") else "ok"})
    errs = s.get("errors") or []
    if errs and steps and all(st["status"] != "fail" for st in steps):
        steps[-1]["stages"].append(_stage("error", "fail", errs[0][:90], [["errors", errs]], []))
        steps[-1]["status"] = "fail"
    status = "fail" if errs or s.get("status") not in ("SUCCEEDED", None) else (_worst(steps) if steps else "skip")
    meta = [["instruction typed", s.get("instruction")], ["instruction the agent read", s.get("instruction_used")],
            ["agent", " · ".join(str(x) for x in (ag.get("provider"), ag.get("model")) if x) or "keyword fallback"],
            ["reasoning", ag.get("reasoning")], ["assumptions", (ag.get("raw") or {}).get("assumptions")],
            ["fallback reason", ag.get("fallback_reason")], ["agent time / cost", f"{ag.get('duration_s')} s / ${ag.get('cost_usd')}" if ag.get("duration_s") else None],
            ["status", s.get("status")], ["ready for the robot", s.get("ready")], ["errors", errs], ["robot state", s.get("robot_state")]]  # fmt: skip
    return _gen_of(steps) | {"id": Path(run_dir).name, "kind": "agent", "title": s.get("instruction") or Path(run_dir).name,
            "subtitle": f"run {Path(run_dir).name} · {s.get('status')}", "status": status,
            "meta": [m for m in meta if m[1] not in (None, [], {}, "")], "steps": steps,
            "image": s.get("check_image")}


def _plan_failure_stage(err: str) -> str:
    e = err.lower()
    if "reference meets" in e:
        return "reference collision check"
    if "api-1" in e or "workspace" in e or "generation" in e:
        return "motion (API-1)"
    return "export checks"


def trial_graph(r: dict[str, Any], bench: str = "", sets: list[str] | None = None) -> dict[str, Any]:
    """Graph of one touch-bench trial (``touch_sim.py``'s ``result.json`` ``r``): the harness's steps.

    Example (a trial whose export checks refused the plan):
        >>> r = {"trial": 0, "suite": "stand", "scene": {"press_point": [0.33, -0.2, 0.9]}, "planned": False,
        ...      "plan_status": "ABORTED", "plan_error": ["right hand -0.06 m above the table"], "walk": None}
        >>> g = trial_graph(r, "s1_base")
        >>> [s["label"] for s in g["steps"]], g["steps"][1]["stages"][-1]["label"], g["status"]
        (['place box', 'plan press', 'stream to sim', 'score'], 'export checks', 'fail')
    """
    sc = r.get("scene") or {}
    steps: list[dict[str, Any]] = []

    def add(label: str, sub: str, stages: list, detail: list | None = None, status: str | None = None, uses: list | None = None) -> None:
        sid = f"s{len(steps) + 1}"
        steps.append({"id": sid, "label": label, "sub": sub, "depends_on": [steps[-1]["id"]] if steps else [],
                      "stages": stages, "detail": detail or [], "status": status or (_worst(stages) if stages else "ok"),
                      "uses": _union(stages, uses)})

    add("place box", f"press {sc.get('press_point')}", [], _kv(sc) + _kv(r, ["spec"]) + [["perception", PERCEPTION_GT]], None,
        [_u("perc_gt", PERCEPTION_GT), _u("ours", "bench script picks the placement (scripts/real/touch_sim.py, no agent)")])
    w = r.get("walk")
    if w:
        err = None
        if w.get("measured_m") is not None and w.get("commanded_m") is not None:
            err = sum((float(a) - float(b)) ** 2 for a, b in zip(w["measured_m"], w["commanded_m"])) ** 0.5
        st = "fail" if w.get("error") else ("ok" if err is None or err < 0.05 else "warn")
        add("walk", f"cmd {_f(w.get('commanded_m'))} → meas {_f(w.get('measured_m'))}", [],
            _kv(w) + ([["walk error m", round(err, 4)]] if err is not None else []), st,
            [_u("sonic", SONIC_PLANNER + ", stopped by leg odometry"), _u("sim", "MuJoCo (gear_sonic sim)")])
        add("re-perceive", "same box, new stance (perfect camera)", [], [["note", "scene re-expressed in the new stance's frame"]], None,
            [_u("perc_gt", "none: the same virtual box re-expressed in the new stance's frame (a perfect camera)")])
    p = dict(r.get("plan") or {})
    p.setdefault("press_point", sc.get("press_point"))
    p["target_bias_m"] = r.get("target_bias_m")
    p["pelvis_xy_from_feet_m"] = r.get("pelvis_xy_at_plan_m")
    stages = _press_stages(p, None, None, robot=False)
    if not r.get("planned"):
        err = r.get("plan_error")
        msg = "; ".join(err) if isinstance(err, list) else str(err)
        where = _plan_failure_stage(msg)
        old = next((s_ for s_ in stages if s_["label"] == where), None)
        stages = [s_ for s_ in stages if s_["label"] != where] + [_stage(where, "fail", msg[:90], [["error", err], ["status", r.get("plan_status")]],
                                                                       old["uses"] if old else [])]
    elif not any(s_["label"] == "export checks" for s_ in stages):
        stages.append(_stage("export checks", "ok", "passed", [], [_u("ours", "gantry safety checks: speeds, table clearance, balance (real.export)"),
                                                                    _u("sonic", SONIC_FORMAT)]))
    aim = p.get("aim") or p.get("hand_target")
    add("plan press", f"aim {aim}" if aim else "refused before export" if not r.get("planned") else "", stages)
    planned = bool(r.get("planned"))
    add("stream to sim", "deploy binary, zmq_manager" if planned else "not streamed", [],
        _kv(r, ["pelvis_max_shift_m", "min_pelvis_z_m", "fell"]) + [["press time s", p.get("press_time_s")]],
        ("fail" if r.get("fell") else "ok") if planned else "skip",
        [_u("sonic", SONIC_POLICY + ", streamed in zmq_manager mode"), _u("sim", "MuJoCo (gear_sonic sim), robot free-standing")])
    if not planned:
        add("score", "nothing to score", [], [], "skip", [_u("ours", "touch score (real.touch_eval)")])
    else:
        col = r.get("collisions") or []
        if r.get("touched"):
            st = "ok" if r.get("valid") else "warn" if not col else "fail"
            sub = f"err {_mm(r.get('err_m'))} {_f(r.get('err_face_m'))} · depth {_mm(r.get('press_depth_m'))}"
        else:
            st, sub = "fail", f"no touch, {_mm(r.get('shortfall_m'))} short"
        if col:
            sub += " · hit " + ", ".join(f"{c.get('what')}:{c.get('set')}" for c in col)
        add("score", sub, [], _kv(r, ["touched", "valid", "err_m", "err_face_m", "tool_center_err_face_m", "press_depth_m",
                                      "press_depth_target_m", "shortfall_m", "first_entry", "collisions", "t_touch_s", "contact"]), st,
            [_u("sim", "the sim's true state (headless_sim.py --state-log)"), _u("ours", "touch score: contact error, collisions, depth (real.touch_eval)")])
    name = f"trial {r.get('trial')}"
    return _gen_of(steps) | {"id": f"{bench}/{r.get('trial')}", "kind": "bench", "title": f"{bench} · {name}", "status": _worst(steps),
            "subtitle": f"suite {r.get('suite')}" + (f" · iteration {r.get('iteration')}" if r.get("iteration") else "")
            + (f" · {' '.join(sets)}" if sets else ""),
            "meta": [["suite", r.get("suite")], ["config overrides", sets or "none"], ["iteration", r.get("iteration")]],
            "steps": steps, "metric": r.get("err_m")}


def _with_plan(result_file: Path) -> dict[str, Any]:
    """A trial's result.json plus what its plan.json adds (DreamControl provenance, export check results)."""
    r = json.loads(result_file.read_text())
    pf = result_file.parent / "plan.json"
    if pf.exists():
        try:
            pl = json.loads(pf.read_text())
        except ValueError:
            return r
        r["plan"] = {k: v for k, v in pl.items() if k in ("api1", "safety", "approach", "touch_check", "lean", "press_point",
                                                         "hand_target", "aim", "aim_shift_m")} | (r.get("plan") or {})  # fmt: skip
    return r


def collect(runs_root: str | Path, bench_root: str | Path | None = None) -> list[dict[str, Any]]:
    """Every graph under ``runs_root`` (robot runs with a ``summary.json``) and ``bench_root`` (touch bench runs),
    grouped: ``[{"group", "summary", "graphs": [...], "time"}, ...]``; the group with the newest file first (robot runs
    newest first inside it, bench trials in trial order); ``time`` = file modification time (s since the epoch)."""
    groups: list[dict[str, Any]] = []
    runs = []
    for f in sorted(Path(runs_root).glob("*/summary.json"), key=lambda f: f.stat().st_mtime, reverse=True):
        try:
            s = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        g = f.parent / "gate.json"
        runs.append(run_graph(s, f.parent, json.loads(g.read_text()) if g.exists() else None) | {"time": f.stat().st_mtime})
    if runs:
        groups.append({"group": "Robot runs (agent plans)", "summary": None, "graphs": runs, "time": runs[0]["time"]})
    if bench_root and Path(bench_root).exists():
        for b in sorted((d for d in Path(bench_root).iterdir() if d.is_dir()), key=lambda d: d.stat().st_mtime, reverse=True):
            files = sorted(b.glob("trial_*/result.json"), key=lambda f: [int(x) if x.isdigit() else x for x in f.parent.name.replace("_it", "_").split("_")[1:]])
            if not files:
                continue
            cfg = json.loads((b / "config.json").read_text()) if (b / "config.json").exists() else {}
            summ = json.loads((b / "summary.json").read_text()) if (b / "summary.json").exists() else None
            gs = [trial_graph(_with_plan(f), b.name, cfg.get("set")) | {"time": f.stat().st_mtime} for f in files]
            groups.append({"group": f"Touch bench · {b.name}", "summary": summ, "sets": cfg.get("set"), "graphs": gs,
                           "time": max(g_["time"] for g_ in gs)})
    return sorted(groups, key=lambda g_: -g_["time"])  # the group that changed last first
