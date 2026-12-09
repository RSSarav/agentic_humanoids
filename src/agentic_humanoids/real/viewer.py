"""Run viewer: one self-contained ``viewer.html`` per real run (agent -> perception -> DreamControl -> sim gate -> robot).

Images, plots and MuJoCo videos are embedded as ``data:`` URIs, so the file opens offline on any machine.

Example:
    >>> import tempfile
    >>> p = build_viewer(tempfile.mkdtemp(), video=False)
    >>> p.name, "Perception" in p.read_text()
    ('viewer.html', True)
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

__all__ = ["build_viewer"]

_CSS = """body{font:14px/1.45 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:0;background:#f4f5f7;color:#1d2330}
header{background:#1d2330;color:#fff;padding:18px 28px}header h1{margin:0 0 4px;font-size:20px}header .sub{opacity:.75}
.flow{display:flex;gap:6px;flex-wrap:wrap;padding:14px 28px;background:#fff;border-bottom:1px solid #dde}
.flow a{text-decoration:none;color:inherit;padding:6px 12px;border-radius:16px;font-weight:600;font-size:13px}
.ok{background:#d9f5e1;color:#14632f}.bad{background:#fde0de;color:#8a1c12}.na{background:#eceef2;color:#666}
main{padding:10px 28px 40px;max-width:1300px}section{background:#fff;border-radius:10px;padding:16px 20px;margin:16px 0;
box-shadow:0 1px 3px rgba(0,0,0,.06)}h2{margin:0 0 10px;font-size:17px}.grid{display:grid;
grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px}figure{margin:0}figure img,figure video{width:100%;
border-radius:6px;border:1px solid #dde}figcaption{font-size:12px;color:#555;margin-top:4px}table{border-collapse:collapse;
font-size:13px}td,th{padding:3px 10px 3px 0;text-align:left;vertical-align:top}th{color:#555;font-weight:600}
code{background:#eef0f4;padding:1px 5px;border-radius:4px}.note{font-size:12px;color:#666}.fail{color:#8a1c12}"""


def _e(v: Any) -> str:
    return html.escape(v if isinstance(v, str) else json.dumps(v, default=str))


def _kv(rows: list[tuple[str, Any]]) -> str:
    return "<table>" + "".join(f"<tr><th>{_e(k)}</th><td>{_e(v)}</td></tr>" for k, v in rows if v is not None) + "</table>"


def _fig(uri: str | None, cap: str, err: str | None = None) -> str:
    if uri is None:
        return f"<figure><p class=note>{_e(cap)}: not available{(' (' + _e(err) + ')') if err else ''}</p></figure>"
    tag = (f'<video src="{uri}" controls loop muted playsinline></video>' if uri.startswith("data:video")
           else f'<img src="{uri}">')  # fmt: skip
    return f"<figure>{tag}<figcaption>{_e(cap)}</figcaption></figure>"


def _agent_label(info: dict, skill: str) -> str:
    p = info.get("provider") or "mock"
    who = {"claude_code": f"LLM via Claude Code (claude -p, {info.get('model')})", "mock": "keyword parser (MockProvider)",
           "mock (fallback)": "keyword parser (fallback: Claude Code failed)"}.get(p, p)  # fmt: skip
    extra = f", {info['duration_s']} s" if info.get("duration_s") is not None else ""
    extra += f", {info['cost_usd']:.3f} USD" if info.get("cost_usd") is not None else ""
    return f"{who}{extra}; only {skill} is enabled"


def _chip(label: str, state: bool | None, anchor: str) -> str:
    cls = "na" if state is None else ("ok" if state else "bad")
    return f'<a class="{cls}" href="#{anchor}">{_e(label)} {"·" if state is None else ("✓" if state else "✗")}</a>'


def _run_section(title: str, anchor: str, verdict: dict | None, logs: Path | None, ref: dict | None, scene: list,
                 vcfg: Any, mjcf: str | None, video: bool, arm: str, empty: str) -> str:  # fmt: skip
    from agentic_humanoids.real import viewer_data as vd
    from agentic_humanoids.real import viewer_media as vm

    if logs is None or ref is None:
        return f'<section id="{anchor}"><h2>{_e(title)}</h2><p class=note>{_e(empty)}</p></section>'
    al = vd.logged_motion(logs, ref, vcfg.pre_start_s)
    body = ""
    if verdict:
        m = verdict.get("metrics", {})
        st = m.get("start_transition") or {}
        body += f"<p><b class={'' if verdict.get('passed') else 'fail'}>{'PASS' if verdict.get('passed') else 'FAIL'}</b> "
        body += _e("; ".join(verdict.get("failures") or [])) + "</p>"
        body += _kv([("arm tracking error, mean (rad)", m.get("arm_err_mean_rad")),
                     ("fist past the plan (m, negative = past)", m.get("reach_shortfall_m")),
                     ("aim error at the box face (m)", m.get("aim_err_m")), ("legs drift (rad)", m.get("leg_drift_rad")),
                     ("min pelvis height (m)", m.get("min_pelvis_z_m")),
                     ("after ]: max joint speed (rad/s)", st.get("after_max_dq_rad_s")),
                     ("after ]: max torque (Nm)", st.get("after_max_tau_nm"))])  # fmt: skip
    if al is None:
        return f'<section id="{anchor}"><h2>{_e(title)}</h2>{body}<p class=note>the motion never started playing in these logs</p></section>'
    uri, err = vm.video_compare(al, scene, vcfg, mjcf, title) if video else (None, "videos off")
    body += '<div class=grid>' + _fig(uri, "solid robot: measured joints + IMU orientation; green ghost: reference. "
                                          "Pelvis position is not logged and is drawn at the plan's.", err)
    body += _fig(vm.plot_tracking(al, logs, arm), "tracking over time") + "</div>"
    return f'<section id="{anchor}"><h2>{_e(title)}</h2>{body}</section>'


def build_viewer(run_dir: str | Path, out: str | Path | None = None, *, video: bool | None = None,
                 mjcf: str | None = None, cfg: Any = None) -> Path:  # fmt: skip
    """Write ``<run_dir>/viewer.html`` (or ``out``) and return its path. ``video=None`` uses ``cfg.viewer.video``.

    ``mjcf``: the G1 MJCF for the videos (default: the render config's, under ``submodules/``).

    Example: see the module doc.
    """
    from agentic_humanoids.real import viewer_data as vd
    from agentic_humanoids.real import viewer_media as vm
    from agentic_humanoids.real.config import load_real_config

    cfg = cfg or load_real_config()
    vcfg = cfg.viewer
    video = vcfg.video if video is None else video
    r = vd.load_run(run_dir)
    if r["summary"] and r["summary"].get("press_step") not in (None, "step0"):  # a walk_to step came first
        r = vd.load_run(run_dir, r["summary"]["press_step"])
    s, plan, res = r["summary"] or {}, r["plan"] or {}, r["result"] or {}
    api1, exp = plan.get("api1") or {}, plan.get("export") or {}
    arm = api1.get("arm") or "right"
    scene = vd.scene_objects(plan, tuple(vcfg.table_size_m))
    ref = vd.reference_motion(r["arrays"]) if r["arrays"] is not None else None
    per = s.get("perception") or {}
    dec = (res.get("decisions") or s.get("decisions") or [{}])[0] or {}
    states = ((res.get("provenance") or {}).get("extra") or {}).get("state_durations") or {}

    # agent
    agent = _kv([("instruction typed", s.get("instruction")), ("instruction the agent read", s.get("instruction_used")),
                 ("agent", _agent_label(s.get("agent") or {}, cfg.agent.skill_id)),
                 ("agent reasoning", (s.get("agent") or {}).get("reasoning")),
                 ("agent fallback reason", (s.get("agent") or {}).get("fallback_reason")),
                 ("skill chosen", dec.get("skill_id")), ("object chosen", dec.get("object_id")),
                 ("colour the detector searched", ", ".join(f"{k} = {v}" for k, v in cfg.perception.objects.items())
                  + "  (configs/real/g1_real.yaml perception.objects, fixed before the agent runs)"),
                 ("status", s.get("status")), ("errors", "; ".join(s.get("errors") or []) or None),
                 ("state machine (s)", " → ".join(f"{k} {v:.2f}" for k, v in states.items()) or None)])  # fmt: skip
    # perception
    figs = ""
    obs = r["observation"]
    if obs is not None and "rgb" in obs:
        figs += _fig(vm.png_uri(obs["rgb"]), "head camera (D435i colour)")
        if "depth" in obs:
            figs += _fig(vm.png_uri(vd.depth_image(obs["depth"])), "depth: red near → blue far, black = no data")
        for colour in dict.fromkeys(cfg.perception.objects.values()):
            img, dets = vd.segmentation_overlay(obs["rgb"], colour, cfg)
            figs += _fig(vm.png_uri(img), f"segmentation: HSV '{colour}' mask (magenta), components (green boxes): "
                                          + "; ".join(f"{d['pixels']} px" for d in dets) or "none")
    if r["check_image"] is not None:
        figs += _fig(vm.file_uri(r["check_image"]), "3D result: box outline (green), press point (yellow), hand target (blue)")
    objs = per.get("objects") or []
    otab = "<table><tr><th>id</th><th>class</th><th>colour</th><th>centre (m)</th><th>size (m)</th><th>distance (m)</th></tr>" + "".join(
        f"<tr><td>{_e(o.get('object_id'))}</td><td>{_e(o.get('class_name'))}</td><td>{_e(o.get('color_name'))}</td>"
        f"<td>{_e(o.get('centroid'))}</td><td>{_e(o.get('extents'))}</td><td>{_e(o.get('distance_m'))}</td></tr>" for o in objs) + "</table>"
    perc = (f"<div class=grid>{figs}</div><p>{otab}</p>" + _kv([("table height (m)", per.get("table_z_m")),
            ("notes", "; ".join(per.get("notes") or []) or None),
            ("robot state problems", "; ".join(s.get("robot_problems") or []) or None)]))  # fmt: skip
    # DreamControl motion
    ik = api1.get("ik") or {}
    mot = _kv([("source", "DreamControl press clip bank (diffusion + retarget, re-optimised per hand offset), API-1 bank_only"),
               ("clip used", api1.get("bank_entry")), ("clip hand → target distance (m)", api1.get("bank_distance_m")),
               ("arm IK", f"{ik.get('status')}: moved {ik.get('delta_m')} m, residual {ik.get('residual_m')} m" if ik else None),
               ("arm", arm), ("press point (m)", plan.get("press_point")), ("hand target (m)", plan.get("hand_target")),
               ("hand at press in the export (m)", exp.get("hand_at_press")),
               ("exported reference", f"{exp.get('duration_s')} s, press at {exp.get('press_time_s')} s, "
                                      f"{exp.get('slow_down_factor')}x slower, starts at {exp.get('start_pose')}" if exp else None),
               ("safety checks", None if not plan.get("safety") else ("passed" if plan["safety"].get("passed") else
                                 "FAILED: " + "; ".join(plan["safety"].get("failures") or [])))])  # fmt: skip
    walks, gw = s.get("walk") or [], (r["gate"] or {}).get("walk") or {}

    def _reach(v: Any) -> str:
        v = v if isinstance(v, dict) else {"reachable": v}
        m = v.get("margin_m")
        return f"{'yes' if v.get('reachable') else 'no'}" + (f" (margin {m:+.2f} m)" if isinstance(m, (int, float)) else "")

    walk = "" if not walks and not s.get("reachability") else _kv(
        [("reachable from the start (API-1 workspace check)", ", ".join(f"{k}: {_reach(v)}" for k, v in (s.get("reachability") or {}).items()) or None)]
        + [(f"walk {i + 1} ({w.get('object_id')})",
            f"{w.get('displacement_m')} m (x forward, y left) in {float(w.get('duration_s') or 0):.1f} s; "
            f"object after the walk at {w.get('point_after_m')} m" + (f"; ERROR {w['error']}" if w.get("error") else ""))
           for i, w in enumerate(walks)]
        + [("walk in the sim gate", f"commanded {gw.get('commanded_m')} m, measured {gw.get('measured_m')} m, "
                                    f"error {gw.get('error_m')} m, heading {gw.get('heading_change_deg')} deg" if gw else None),
           ("press after the walk", "re-captured and re-planned from the new stance (default; AH_REPLAN_AFTER_WALK=1)"
            if walks else None)])  # fmt: skip
    mfig = ""
    if r["motion"] is not None:
        m = r["motion"]
        uri, err = (vm.video_motion({"q": m.q, "root_pos": m.root_pos, "root_quat": m.root_quat, "fps": m.fps}, scene, vcfg,
                                    mjcf, "DreamControl clip after IK", plan.get("hand_target"))
                    if video else (None, "videos off"))  # fmt: skip
        mfig += _fig(uri, "API-1 output: the DreamControl clip after arm IK, real time (blue dot: hand target)", err)
    if ref is not None:
        uri, err = (vm.video_motion(ref, scene, vcfg, mjcf, "SONIC reference", plan.get("hand_target"))
                    if video else (None, "videos off"))  # fmt: skip
        mfig += _fig(uri, "exported reference SONIC tracks (start/end blends, slowed down)", err)
        mfig += _fig(vm.plot_motion(ref, exp, plan.get("hand_target"), arm), "reference joints and hand path")

    gate, rev = r["gate"], r["review"]
    flow = "".join([_chip("1 agent", bool(dec.get("skill_id")) if s else None, "agent"),
                    _chip("2 perception", bool(objs) if s else None, "perception"),
                    _chip("3 DreamControl (API-1)", api1.get("state") == "SUCCEEDED" if api1 else None, "motion"),
                    _chip("4 export + safety", (plan.get("safety") or {}).get("passed") if plan.get("safety") else None, "motion"),
                    _chip("5 sim gate (SONIC in MuJoCo)", gate.get("passed") if gate else None, "gate"),
                    _chip("6 real robot (SONIC)", rev.get("passed") if rev else None, "robot")])  # fmt: skip
    gsec = _run_section("5 · Sim gate: deploy binary + SONIC in MuJoCo", "gate", gate, r["gate_logs"], ref, scene, vcfg, mjcf,
                        video, arm, "not run (the plan stopped earlier, or the sim gate is disabled)")
    rsec = _run_section("6 · Real robot: SONIC on the G1", "robot", rev, r["real_logs"], ref, scene, vcfg, mjcf, video, arm,
                        "not run yet: after the run on the robot, scripts/real/g1_task.sh review <run> adds it here")
    page = f"""<!DOCTYPE html><html><head><meta charset=utf-8><title>{_e(Path(run_dir).name)} · agentic humanoids</title>
<style>{_CSS}</style></head><body><header><h1>{_e(s.get('instruction') or Path(run_dir).name)}</h1>
<div class=sub>run {_e(Path(run_dir).name)} · status {_e(s.get('status'))} · ready {_e(s.get('ready'))}</div></header>
<div class=flow>{flow}</div><main>
<section id=agent><h2>1 · Agent</h2>{agent}</section>
<section id=perception><h2>2 · Perception and segmentation</h2>{perc}</section>
{f'<section id=walk><h2>2b · Walk (SONIC planner)</h2>{walk}</section>' if walk else ''}
<section id=motion><h2>3–4 · DreamControl motion → SONIC reference</h2>{mot}<div class=grid style="margin-top:10px">{mfig}</div></section>
{gsec}{rsec}<p class=note>Coordinates: motion frame (x forward, y left, z up, z = 0 at the soles). The table's footprint is
drawn; only its height is measured.</p></main></body></html>"""
    p = Path(out) if out else Path(run_dir) / "viewer.html"
    p.write_text(page)
    return p
