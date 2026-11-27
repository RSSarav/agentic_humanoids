#!/usr/bin/env python3
"""Demo clip v2 of one recorded end-to-end run (``run_e2e.py`` output): replay + torso camera + 8-stage panel.

Layout (``configs/demo/clip_v2.yaml``; 1280x720, 25 fps), no title cards or slides:

* **main view** (900x720): kinematic MuJoCo EGL replay of the recorded Isaac telemetry with the Dex3 hand geometry
  (``render`` default), fixed third-person camera; the cap moves by the recorded travel. A banner names every press
  event while it happens: ``E<k> planned stroke`` / ``pre-stroke push (unplanned)`` / ``retract contact`` with its
  travel, force and contacting finger link.
* **torso-camera inset** (384x288, top right of the main view), the whole episode: the MuJoCo twin of the robot's
  torso camera rendered from the telemetry with the SAME camera config as perception (the run's ``camera.json``,
  i.e. the demo overlay), labelled ``torso camera``. During the perception stage it shows instead that pipeline's own
  steps on the REAL Isaac RTX capture (``perception/steps_001``: raw image, detection box / mask, depth, 3D points +
  plane, target; ``holds_s.perception_step`` each), with a zoom box around the target.
* **side panel** (380x720): the 8 stages in run order (Instruction, Perception, Agent decision, Approach walks,
  DreamControl generation, Re-ground + arm IK, Reach + press, Result); the current one highlighted with its detail
  lines (live cap travel / force and the contacting finger link during the reach, the press events so far by phase);
  footer ``Simulation; agent replayed; <overlay label>``.

Timeline: holds for the stages that were not robot motion (instruction, the perception steps, agent decision,
re-ground + arm IK, result) on the robot pose of that moment; approach walks, settles, the generation hold (the
simulator stood still while API-1 generated) and the reach play in real time. Press events come from
``scripts/orchestrator/analyze_approach_arm.py`` (``press_events`` + phase vs the exact stroke window); the contacting
link is the Dex3 link (Isaac wrist pose, ``main.urdf`` meshes) reaching deepest past the cap face inside its footprint.

Run (EGL needs one idle GPU, see ``nvidia-smi``; CPU for ``--timeline-only``):
    scripts/remote/clifford/run_job.sh <gpu> logs/demo_clip_v2.log .envs/sonic/bin/python \
        scripts/demo_e2e/build_stage_clip_v2.py --run runs/demo/e2e/<stamp> --out internal/results/demo_clip_<A|B>.mp4
    .envs/sonic/bin/python scripts/demo_e2e/build_stage_clip_v2.py --run runs/demo/e2e/20261123T193008Z --timeline-only
Layout check (<= 5 s): ``--window 33 37 --still runs/demo/v2_layout_check.png``.
Output (one JSON line): {"video": "...", "duration_s": 56.4, "frames": 1410, "timeline": [[0.0, "1 Instruction", ...], ...],
    "events": [...], "camera": {"fx": 420.0, ...}, "still": "..."}
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO / "scripts" / "orchestrator"))

from agentic_humanoids.common.config import ConfigModel, load_config  # noqa: E402

STAGES = ["Instruction", "Perception", "Agent decision", "Approach walks", "DreamControl generation",
          "Re-ground + arm IK", "Reach + press", "Result"]  # fmt: skip
SUBTITLES = {2: "replayed tool calls", 3: "SONIC in Isaac Lab", 4: "API-1, live diffusion", 5: "measured pelvis",
             6: "SONIC tracking, arm servo"}  # fmt: skip
INSTR, PERC, AGENT, WALK, GEN, REGROUND, REACH, RESULT = range(8)
LIVE = "<live>"  # reach line placeholder: resolved per frame from the telemetry (travel, force, contact link, events)
PHASE_LABEL = {"before_stroke": "pre-stroke push (unplanned)", "stroke": "planned stroke", "retract": "retract contact"}
PHASE_RGB = {"before_stroke": "#ffb347", "stroke": "#5cd17a", "retract": "#8fb8de"}
METHOD = {"hsv_ransac": "HSV colour -> lifter -> RANSAC plane -> locator",
          "hybrid": "OWLv2 box + SAM 2.1 mask + simulated depth", "oracle": "renderer ids mask + simulated depth",
          "learned": "OWLv2 + SAM 2.1 + monocular depth", "gt": "simulator state"}  # fmt: skip
STEP_TITLES = ["raw image", "detection", "depth", "3D points + plane", "target"]


# ------------------------------------------------------------------------------------------------ config
class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class InsetCfg(_Strict):
    """Torso-camera inset geometry.

    >>> InsetCfg().size
    [384, 288]
    """

    size: list[int] = Field(default_factory=lambda: [384, 288], min_length=2, max_length=2)
    corner: str = Field("top_right", pattern="^(top_left|top_right)$")
    margin: int = 14
    magnifier_px: int = Field(104, ge=0)
    magnifier_src_px: int = Field(40, ge=8)


class HoldsCfg(_Strict):
    """Hold durations (s).

    >>> HoldsCfg().perception_step
    1.5
    """

    instruction: float = 2.0
    perception_step: float = 1.5
    agent: float = 2.4
    reground: float = 2.4
    result: float = 3.0


class ClipConfig(ConfigModel):
    """``configs/demo/clip_v2.yaml``.

    >>> c = load_clip_config(); c.size, c.panel_width, c.fps, c.hand, c.inset.size
    ([1280, 720], 380, 25, 'dex3', [384, 288])
    """

    size: list[int] = Field(default_factory=lambda: [1280, 720], min_length=2, max_length=2)
    panel_width: int = 380
    fps: int = 25
    crf: int = 26
    main_camera: dict[str, float] = Field(default_factory=lambda: {"distance": 3.2, "azimuth": 60.0, "elevation": -12.0,
                                                                    "lookat_z": 0.8})
    hand: str = "dex3"
    inset: InsetCfg = Field(default_factory=InsetCfg)
    holds_s: HoldsCfg = Field(default_factory=HoldsCfg)
    event_linger_s: float = 0.6
    push_min_mm: float = 5.0
    contact_min_mm: float = 0.5
    footer_prefix: str = "Simulation; agent replayed"


def load_clip_config(overrides: list[str] | None = None) -> ClipConfig:
    """Load ``configs/demo/clip_v2.yaml`` (dotted overrides).

    >>> load_clip_config(["fps=10"]).fps
    10
    """
    return load_config("demo/clip_v2", overrides, model=ClipConfig)  # type: ignore[return-value]


# ------------------------------------------------------------------------------------------------ timeline (pure, CPU)
@dataclass(frozen=True)
class Shot:
    """One piece of the clip: ``stage`` (index into STAGES), panel ``line``, source (telemetry) times ``t0..t1``,
    ``hold_s`` (> 0: repeat the pose at ``t0``), ``sub`` (perception step index shown in the inset, -1 = none).

    >>> Shot(PERC, "x", 1.7, 1.7, 1.5, 2).sub
    2
    """

    stage: int
    line: str
    t0: float
    t1: float
    hold_s: float = 0.0
    sub: int = -1


def plan_shots(runs: list[tuple[str, float, float]], info: dict[str, Any], steps: list[dict], holds: HoldsCfg) -> list[Shot]:
    """The clip as shots (module doc). ``runs`` = [(segment name, t0, t1)] of the telemetry; ``steps`` = perception step
    records (``caption``) shown one per hold; ``info`` lines: instruction, perception_line, decision_line, n_walks,
    generation_line, reground_line, status.

    >>> info = {"instruction": "Press the elevator button", "perception_line": "button at (1.60, -0.10, 1.00) m",
    ...         "decision_line": "press_button(button_1)", "n_walks": 1, "generation_line": "8 candidates",
    ...         "reground_line": "re-planned", "status": "SUCCEEDED"}
    >>> runs = [("start", 0.0, 1.7), ("approach0", 1.7, 9.3), ("settle0", 9.3, 10.6), ("generation_hold", 10.6, 12.9),
    ...         ("reach", 12.9, 20.0)]
    >>> for s in plan_shots(runs, info, [{"caption": "raw"}, {"caption": "mask"}], HoldsCfg()):
    ...     print(s.stage + 1, repr(s.line), s.t0, s.t1, s.hold_s, s.sub)
    1 '"Press the elevator button"' 1.7 1.7 2.0 -1
    2 'raw' 1.7 1.7 1.5 0
    2 'mask' 1.7 1.7 1.5 1
    3 'press_button(button_1)' 1.7 1.7 2.4 -1
    4 'walk 1 of 1' 1.7 9.3 0.0 -1
    4 'stopped, pelvis re-measured' 9.3 10.6 0.0 -1
    5 '8 candidates' 10.6 12.9 0.0 -1
    6 're-planned' 12.9 12.9 2.4 -1
    7 '<live>' 12.9 20.0 0.0 -1
    8 'SUCCEEDED' 20.0 20.0 3.0 -1
    """
    first = next((r for r in runs if r[0] != "start"), runs[0])
    th = first[1]
    shots = [Shot(INSTR, f'"{info["instruction"]}"', th, th, holds.instruction)]
    if steps:
        shots += [Shot(PERC, s["caption"], th, th, holds.perception_step, k) for k, s in enumerate(steps)]
    else:
        shots.append(Shot(PERC, info["perception_line"], th, th, 2 * holds.perception_step))
    shots.append(Shot(AGENT, info["decision_line"], th, th, holds.agent))
    for name, a, b in runs:
        if name == "start":
            continue
        if name.startswith("approach"):
            shots.append(Shot(WALK, f"walk {int(name[len('approach'):]) + 1} of {info['n_walks']}", a, b))
        elif name.startswith("settle"):
            shots.append(Shot(WALK, "stopped, pelvis re-measured", a, b))
        elif name == "generation_hold":
            shots.append(Shot(GEN, info["generation_line"], a, b))
        elif name == "reach":
            shots.append(Shot(REGROUND, info["reground_line"], a, a, holds.reground))
            shots.append(Shot(REACH, LIVE, a, b))
        else:
            shots.append(Shot(shots[-1].stage, name, a, b))
    shots.append(Shot(RESULT, str(info["status"]), runs[-1][2], runs[-1][2], holds.result))
    return shots


def expand(shots: list[Shot], fps: float) -> list[tuple[float, int, str, int]]:
    """Per output frame (source time, stage, line, sub). A play shot covers [t0, t1) in real time; a hold repeats t0.

    >>> expand([Shot(0, "a", 1.0, 1.0, 0.2), Shot(3, "w", 1.0, 1.3)], fps=10)
    [(1.0, 0, 'a', -1), (1.0, 0, 'a', -1), (1.0, 3, 'w', -1), (1.1, 3, 'w', -1), (1.2, 3, 'w', -1)]
    """
    out: list[tuple[float, int, str, int]] = []
    for s in shots:
        if s.hold_s > 0:
            out += [(s.t0, s.stage, s.line, s.sub)] * max(1, int(s.hold_s * fps + 0.5))
        else:
            n = max(1, int((s.t1 - s.t0) * fps + 0.5))
            out += [(round(s.t0 + k / fps, 4), s.stage, s.line, s.sub) for k in range(n)]
    return out


def timeline(frames: list[tuple[float, int, str, int]], fps: float) -> list[list[Any]]:
    """[video start s, "<n> <stage>", line] whenever the stage, the perception step or the line changes (live reach
    lines are one entry).

    >>> timeline([(0.0, 0, "a", -1), (0.0, 1, "raw", 0), (0.0, 1, "mask", 1), (1.0, 6, LIVE, -1), (1.1, 6, LIVE, -1)], 10)
    [[0.0, '1 Instruction', 'a'], [0.1, '2 Perception', 'raw'], [0.2, '2 Perception', 'mask'], [0.3, '7 Reach + press', '<live>']]
    """
    out, prev = [], None
    for i, (_, s, line, sub) in enumerate(frames):
        key = (s, sub, line)
        if key != prev:
            out.append([round(i / fps, 2), f"{s + 1} {STAGES[s]}", line])
            prev = key
    return out


def label_events(events: list[dict], t: np.ndarray, push_min_mm: float) -> list[dict]:
    """Press events (``analyze_approach_arm.press_events`` + phase) with clip labels: ``E<k>``, phase label (exact
    stroke window when available), times, and whether the push counts (max travel >= ``push_min_mm``).

    >>> ev = [{"start": 10, "end": 14, "max_mm": 10.0, "max_n": 3.1, "phase": "stroke", "phase_exact": "before_stroke"},
    ...       {"start": 30, "end": 31, "max_mm": 2.0, "max_n": 0.4, "phase": "retract"}]
    >>> [(e["name"], e["label"], e["counts"], e["t_s"]) for e in label_events(ev, np.arange(40) * 0.02, 5.0)]
    [('E1', 'pre-stroke push (unplanned)', True, [0.2, 0.28]), ('E2', 'retract contact', False, [0.6, 0.62])]
    """
    out = []
    for k, e in enumerate(sorted(events, key=lambda e: e["start"]), 1):
        ph = e.get("phase_exact") or e.get("phase") or "stroke"
        out.append({**e, "name": f"E{k}", "phase_used": ph, "label": PHASE_LABEL.get(ph, ph),
                    "counts": bool(e["max_mm"] >= push_min_mm),
                    "t_s": [round(float(t[e["start"]]), 2), round(float(t[min(e["end"], len(t) - 1)]), 2)]})
    return out


def running_events(row: int, events: list[dict], travel_mm: np.ndarray, force_n: np.ndarray) -> list[dict]:
    """Events as known at telemetry ``row``: started ones only, an active event's maxima up to ``row`` (no look-ahead).

    >>> ev = [{"name": "E1", "start": 1, "end": 3, "max_mm": 9.0, "max_n": 3.0}, {"name": "E2", "start": 8, "end": 9, "max_mm": 5.0, "max_n": 1.0}]
    >>> [(e["name"], e["max_mm"], e["max_n"]) for e in running_events(2, ev, np.array([0, 4, 6, 9, 0, 0, 0, 0, 5, 1.0]), np.arange(10.0))]
    [('E1', 6.0, 2.0)]
    """
    out = []
    for e in events:
        if e["start"] > row:
            continue
        if row < e["end"]:
            e = {**e, "max_mm": float(np.max(travel_mm[e["start"]:row + 1])), "max_n": float(np.max(force_n[e["start"]:row + 1]))}
        out.append(e)
    return out


def event_at(row: int, events: list[dict], linger_rows: int) -> dict | None:
    """The press event shown at telemetry ``row`` (active, or ended at most ``linger_rows`` ago; latest wins).

    >>> ev = [{"name": "E1", "start": 10, "end": 14}, {"name": "E2", "start": 20, "end": 22}]
    >>> [None if event_at(r, ev, 3) is None else event_at(r, ev, 3)["name"] for r in (9, 12, 16, 18, 21)]
    [None, 'E1', 'E1', None, 'E2']
    """
    cur = None
    for e in events:
        if e["start"] <= row <= e["end"] + linger_rows:
            cur = e
    return cur


def reach_lines(row: int, travel_mm: float, force_n: float, link: str | None, events: list[dict],
                contact_min_mm: float) -> list[tuple[str, str]]:
    """Panel lines of the reach stage at telemetry ``row``: live cap travel / force, contacting link, events so far.

    >>> ev = [{"name": "E1", "start": 5, "label": "pre-stroke push (unplanned)", "max_mm": 10.0, "max_n": 3.11,
    ...        "phase_used": "before_stroke", "link": "index_1"}]
    >>> reach_lines(7, 6.04, 2.0, "index_1", ev, 0.5)
    [('cap travel 6.0 mm, force 2.0 N', 'live'), ('contact: index_1 link', 'live'), ('E1 pre-stroke push (unplanned): 10.0 mm, 3.1 N, index_1', 'before_stroke')]
    >>> reach_lines(2, 0.0, 0.0, None, ev, 0.5)[:2]
    [('cap travel 0.0 mm, force 0.0 N', 'live'), ('contact: none', 'live')]
    """
    out = [(f"cap travel {travel_mm:.1f} mm, force {force_n:.1f} N", "live"),
           (f"contact: {link} link" if link and travel_mm > contact_min_mm else "contact: none", "live")]
    for e in events:
        if e["start"] <= row:
            out.append((f"{e['name']} {e['label']}: {e['max_mm']:.1f} mm, {e['max_n']:.1f} N"
                        + (f", {e['link']}" if e.get("link") else ""), e["phase_used"]))
    return out


def result_lines(status: str, events: list[dict], max_mm: float, max_n: float, first_row: int | None) -> list[str]:
    """Panel lines of the result: status, maxima, counted pushes by phase, which event first triggered success.

    >>> ev = [{"name": "E1", "start": 5, "end": 9, "counts": True, "phase_used": "before_stroke", "label": "pre-stroke push (unplanned)"},
    ...       {"name": "E2", "start": 20, "end": 30, "counts": True, "phase_used": "stroke", "label": "planned stroke"}]
    >>> result_lines("SUCCEEDED", ev, 10.0, 3.59, 6)
    ['SUCCEEDED', 'max cap travel 10.0 mm, max force 3.6 N', 'pushes >= 5 mm: 1 planned, 1 pre-stroke (unplanned), 0 retract', 'success first triggered by E1, pre-stroke push (unplanned)']
    """
    n = {ph: sum(1 for e in events if e["counts"] and e["phase_used"] == ph) for ph in PHASE_LABEL}
    out = [status, f"max cap travel {max_mm:.1f} mm, max force {max_n:.1f} N",
           f"pushes >= 5 mm: {n['stroke']} planned, {n['before_stroke']} pre-stroke (unplanned), {n['retract']} retract"]
    if first_row is not None:
        e = next((e for e in events if e["start"] <= first_row <= e["end"]), None)
        if e is not None:
            out.append(f"success first triggered by {e['name']}, {e['label']}")
    return out


def footer_text(prefix: str, overlay_label: str | None) -> str:
    """Clip footer: prefix + the demo camera disclosure when the run used an overlay.

    >>> footer_text("Simulation; agent replayed", "demo camera lens f = 420")
    'Simulation; agent replayed; demo camera lens f = 420'
    >>> footer_text("Simulation; agent replayed", None)
    'Simulation; agent replayed'
    """
    return f"{prefix}; {overlay_label}" if overlay_label else prefix


def inset_box(size: list[int], inset: list[int], panel_w: int, margin: int, corner: str = "top_right") -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) of the torso-camera inset inside the main view (``top_right`` or ``top_left``).

    >>> inset_box([1280, 720], [384, 288], 380, 14), inset_box([1280, 720], [384, 288], 380, 14, "top_left")
    ((502, 14, 886, 302), (14, 14, 398, 302))
    """
    main_w = size[0] - panel_w
    x0 = margin if corner == "top_left" else main_w - inset[0] - margin
    return x0, margin, x0 + inset[0], margin + inset[1]


# ------------------------------------------------------------------------------------------------ run data (CPU)
def contact_links(z, side: str, radius: float, contact_min_mm: float, every: int = 1) -> dict[int, tuple[str, float]]:
    """Per telemetry row with cap travel > ``contact_min_mm``: the Dex3 link reaching deepest past the cap's rest face
    inside its footprint (Isaac wrist pose, ``main.urdf`` meshes) and that depth (mm)."""
    from contact_check_analyze import cap_stats, dex3_links, quat_mat

    links = {n.replace(f"{side}_hand_", "").replace(f"{side}_", "").removesuffix("_link"): v[::every]
             for n, v in dex3_links(side).items()}
    i = 0 if side == "left" else 1
    face, yaw = np.asarray(z["button_pos"], float), float(z["button_yaw"])
    d = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    out = {}
    for r in np.flatnonzero(np.asarray(z["button_travel"]) * 1000.0 > contact_min_mm):
        R = quat_mat(z["wrist_quat"][r, i])
        best = max(((n, cap_stats(z["wrist_pos"][r, i] + v @ R.T, face, d, radius)["depth_in_footprint_m"])
                    for n, v in links.items()), key=lambda x: x[1])
        out[int(r)] = (best[0], round(1000.0 * best[1], 1))
    return out


def _mode(xs: list[str]) -> str | None:
    return max(set(xs), key=xs.count) if xs else None


def load_steps(ad: Path, backend: str, cache: Path) -> tuple[list[dict], Path | None]:
    """Perception step records of the run's first capture: ``perception/steps_001`` (saved by ``run_e2e --save-steps``),
    else generated now from ``perception/frame_001.npz`` with the run's own backend into ``cache``."""
    sd = ad / "perception" / "steps_001"
    if not (sd / "steps.json").exists():
        fr = ad / "perception" / "frame_001.npz"
        if not fr.exists():
            return [], None
        from agentic_humanoids.perception.backends import make_backend
        from agentic_humanoids.perception.config import load_perception_config
        from agentic_humanoids.perception.steps import StepRecorder, save_steps
        from agentic_humanoids.perception.types import PerceptionFrame

        f = PerceptionFrame.load(fr)
        be = make_backend(load_perception_config(), backend)
        rec = StepRecorder(be)
        save_steps(cache, f, be.observe_detailed(f, "button"), rec, tier=be.describe())
        sd = cache
    info = json.loads((sd / "steps.json").read_text())
    for s in info["steps"]:
        s["path"] = str(sd / s["file"])
    return info["steps"], sd


def load_facts(run: Path, cfg: ClipConfig, overlay: str | None = None) -> dict[str, Any]:
    """Everything the clip shows, read from the run directory (telemetry, segments, events, panel lines, steps, camera)."""
    import build_stage_clip as v1
    import render_stages as rs
    from analyze_approach_arm import analyze_run
    from demo_camera import load_overlay

    from agentic_humanoids.sim.config import ButtonSceneConfig

    data = v1.load_run(run)
    ad = rs.attempt_dir(run)
    sd = ad / "step0_press_button"
    summ = rs.load_json(run / "summary.json")
    att = rs.load_json(ad / "attempt.json")
    res = rs.load_json(sd / "result.json")
    z, t = data["z"], data["t"]
    cam_path = run / "camera.json"
    if cam_path.exists():
        cam = rs.load_json(cam_path)
        cam_src = "run camera.json"
    else:
        ov = load_overlay(overlay)
        cam = {"overlay": ov["name"], "label": ov["label"], "perception_overrides": ov["overrides"]}
        cam_src = f"--camera-overlay {overlay}" if overlay else "configs/perception.yaml"
    backend = str(summ.get("perception_backend") or "oracle")
    try:  # phases need the reach clip's press-stroke provenance; without it the events are shown unclassified
        ar, ev_err = analyze_run(sd), None
    except Exception as exc:  # noqa: BLE001
        from analyze_approach_arm import press_events

        ar = {"events": [{**e, "phase": "unclassified"} for e in press_events(z["button_travel"], z["button_force"])]}
        ev_err = f"{type(exc).__name__}: {exc}"
    radius = float(ButtonSceneConfig.from_yaml().button.radius_m)
    side = rs.load_json(sd / "plan.json").get("side", "right") if (sd / "plan.json").exists() else "right"
    links = contact_links(z, side, radius, cfg.contact_min_mm, every=4)
    events = label_events(ar["events"], t, cfg.push_min_mm)
    for e in events:
        e["link"] = _mode([links[r][0] for r in range(e["start"], e["end"] + 1) if r in links])
    steps, steps_dir = load_steps(ad, backend, run / "stages" / "steps_v2")
    pres = rs.load_json(sorted((ad / "perception").glob("result_*.json"))[0]) if list((ad / "perception").glob("result_*.json")) else {}
    est = ((pres.get("result") or {}).get("objects") or {}).get("button_1", {})
    p = est.get("position_w") or summ["button_world"]
    m = att.get("metrics") or {}
    gdir = ad / "generation"
    calls = sorted(gdir.glob("api1_call*_result.json"))
    if summ.get("fallback_bank") or not calls:
        gen = "motion bank fallback (live API-1 generation failed)" if summ.get("fallback_bank") else "motion clip selected"
    else:
        g = rs.load_json(calls[-1])
        cands = (g.get("result") or {}).get("candidates") or []
        sel = (g.get("result") or {}).get("selected_index")
        gen = (f"DreamControl via API-1: {len(cands)} candidates, {sum(1 for c in cands if c.get('valid'))} valid, "
               f"#{sel} selected ({float(g.get('client_wall_s') or 0):.1f} s wall, sim held)")
    det = (res.get("provenance", {}).get("extra", {}) or {}).get("detector") or {}
    fa = det.get("first_activation_step")
    first_row = None if fa is None or int(fa) < 0 else int(fa) - 1
    info = {"instruction": summ["instruction"], "status": res.get("status") or att["status"],
            "perception_line": f"button at ({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f}) m",
            "decision_line": f"{att['decisions'][0]}, replayed; target grounded + validated",
            "n_walks": sum(1 for n, _, _ in data["runs"] if n.startswith("approach")), "generation_line": gen,
            "reground_line": (f"pelvis re-measured, reach re-planned ({float(m.get('pre_ik_error_mm') or 0):.0f} mm -> "
                              f"{float(m.get('predicted_error_mm') or 0):.0f} mm predicted)")}  # fmt: skip
    trav = 1000.0 * np.clip(np.asarray(z["button_travel"], float), 0.0, None)
    force = np.asarray(z["button_force"], float)
    return {**data, "info": info, "events": events, "links": links, "steps": steps, "steps_dir": steps_dir,
            "camera": cam, "camera_source": cam_src, "backend": backend, "travel_mm": trav, "force": force,
            "contact_min_mm": cfg.contact_min_mm, "events_error": ev_err,
            "result_lines": result_lines(info["status"], events, float(trav.max()), float(force.max()), first_row),
            "frame_path": ad / "perception" / "frame_001.npz", "target_w": p}


# ------------------------------------------------------------------------------------------------ drawing
def _wrap(s: str, f: Any, width: int, d: Any) -> list[str]:
    out, cur = [], ""
    for w in s.split():
        nxt = f"{cur} {w}".strip()
        if cur and d.textlength(nxt, font=f) > width:
            out.append(cur)
            cur = w
        else:
            cur = nxt
    return out + ([cur] if cur else [])


def draw_panel(stage: int, lines: list[tuple[str, str]], subtitle: str, footer: str, size: tuple[int, int]) -> np.ndarray:
    """(H, W, 3) side panel: the 8 stages, done ones ticked, the current one boxed with ``subtitle`` and ``lines``
    (``(text, kind)``; kind = ``live`` / a press phase / ``good`` / ``bad`` / ``text``), footer at the bottom.

    >>> draw_panel(REACH, [("cap travel 1.0 mm, force 0.2 N", "live")], "SONIC", "Simulation", (380, 720)).shape
    (720, 380, 3)
    """
    from PIL import Image, ImageDraw

    import render_stages as rs

    W, H = size
    img = Image.new("RGB", (W, H), rs.BG)
    d = ImageDraw.Draw(img)
    f_row, f_cur, f_sub, f_line = rs.font(20), rs.font(23, bold=True), rs.font(15), rs.font(17, bold=True)
    d.text((22, 18), "PIPELINE STAGE", font=rs.font(15), fill=rs.DIM)
    colours = {"live": rs.CMD, "text": rs.CMD, "good": rs.GOOD, "bad": rs.BAD, **PHASE_RGB}
    wrapped = [(ln, colours.get(kind, rs.CMD)) for text, kind in lines for ln in _wrap(text, f_line, W - 56, d)]
    sub = _wrap(subtitle, f_sub, W - 72, d) if subtitle else []
    y = 48
    for i, name in enumerate(STAGES):
        if i != stage:
            col = "#a9b6c3" if i < stage else "#55616d"
            d.text((22, y + 8), f"{i + 1}", font=f_row, fill=col)
            d.text((50, y + 8), name + ("  ✓" if i < stage else ""), font=f_row, fill=col)
            y += 42
            continue
        h = 44 + 20 * len(sub) + 24 * len(wrapped) + 10
        d.rectangle([10, y, W - 10, y + h], fill="#1d3447", outline=rs.ACC, width=2)
        px = 23
        while px > 16 and d.textlength(name, font=rs.font(px, bold=True)) > W - 68:  # long names shrink to fit
            px -= 1
        d.text((22, y + 8), f"{i + 1}", font=f_cur, fill=rs.ACC)
        d.text((50, y + 8 + (23 - px) // 2), name, font=rs.font(px, bold=True), fill=rs.FG)
        yy = y + 42
        for s in sub:
            d.text((50, yy), s, font=f_sub, fill=rs.DIM)
            yy += 20
        for ln, col in wrapped:
            d.text((28, yy), ln, font=f_line, fill=col)
            yy += 24
        y += h + 6
    fl, cur = [], ""
    for part in footer.split("; "):  # wrap at "; " so no disclosure is split mid-phrase
        nxt = f"{cur}; {part}" if cur else part
        if cur and d.textlength(nxt + ";", font=rs.font(14)) > W - 40:
            fl.append(cur + ";")
            cur = part
        else:
            cur = nxt
    fl.append(cur)
    for k, ln in enumerate(fl):
        d.text((22, H - 14 - 18 * (len(fl) - k)), ln, font=rs.font(14), fill=rs.DIM)
    return np.asarray(img)


def compose_inset(view: np.ndarray, label: str, caption: str | None, size: list[int],
                  zoom_uv: tuple[float, float] | None = None, zoom_px: int = 0, zoom_src: int = 40) -> np.ndarray:
    """Inset image: ``view`` resized to ``size``, a label bar on top, an optional caption bar at the bottom and an
    optional zoom box (``zoom_src`` camera pixels around ``zoom_uv``, drawn ``zoom_px`` wide, bottom right).

    >>> compose_inset(np.zeros((480, 640, 3), np.uint8), "torso camera", "1/5 raw image", [384, 288], (320.0, 240.0), 96).shape
    (288, 384, 3)
    """
    from PIL import Image, ImageDraw

    import render_stages as rs

    W, H = size
    src = Image.fromarray(np.ascontiguousarray(view, np.uint8))
    im = src.resize((W, H), Image.BILINEAR)
    d = ImageDraw.Draw(im)
    if zoom_uv is not None and zoom_px > 0 and np.all(np.isfinite(zoom_uv)):
        h0, w0 = view.shape[:2]
        u, v = int(round(zoom_uv[0])), int(round(zoom_uv[1]))
        x0, y0 = max(0, min(w0 - zoom_src, u - zoom_src // 2)), max(0, min(h0 - zoom_src, v - zoom_src // 2))
        crop = src.crop((x0, y0, x0 + zoom_src, y0 + zoom_src)).resize((zoom_px, zoom_px), Image.NEAREST)
        zx, zy = W - zoom_px - 6, H - zoom_px - (30 if caption else 6)
        im.paste(crop, (zx, zy))
        d.rectangle([zx - 1, zy - 1, zx + zoom_px, zy + zoom_px], outline="#ffffff", width=1)
        sx, sy = W / w0, H / h0
        d.rectangle([x0 * sx, y0 * sy, (x0 + zoom_src) * sx, (y0 + zoom_src) * sy], outline="#ffffff", width=1)
    f = rs.font(15)
    d.rectangle([0, 0, int(d.textlength(label, font=f)) + 12, 22], fill=rs.BG)
    d.text((6, 3), label, font=f, fill=rs.FG)
    if caption:
        d.rectangle([0, H - 24, W, H], fill=rs.BG)
        d.text((6, H - 21), caption, font=f, fill=rs.CMD)
    return np.asarray(im)


def draw_banner(img: np.ndarray, e: dict, active: bool) -> np.ndarray:
    """Press-event banner at the bottom left of the main view.

    >>> e = {"name": "E1", "label": "planned stroke", "max_mm": 10.0, "max_n": 3.6, "link": "middle_1", "phase_used": "stroke"}
    >>> draw_banner(np.zeros((720, 900, 3), np.uint8), e, True).shape
    (720, 900, 3)
    """
    from PIL import Image, ImageDraw

    import render_stages as rs

    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    f = rs.font(21, bold=True)
    s = f"{e['name']}  {e['label']}: {e['max_mm']:.1f} mm, {e['max_n']:.1f} N" + (f", {e['link']}" if e.get("link") else "")
    col = PHASE_RGB.get(e["phase_used"], rs.FG)
    w = int(d.textlength(s, font=f)) + 24
    H = img.shape[0]
    d.rectangle([14, H - 56, 14 + w, H - 18], fill=rs.BG, outline=col if active else "#55616d", width=2)
    d.text((26, H - 50), s, font=f, fill=col if active else "#a9b6c3")
    return np.asarray(im)


class Renderer:
    """MuJoCo EGL: main third-person scene (Dex3 hand) + the torso-camera twin (same camera config as perception)."""

    def __init__(self, facts: dict, cfg: ClipConfig) -> None:
        import render_stages as rs

        from agentic_humanoids.perception.config import load_perception_config
        from agentic_humanoids.perception.render_twin import MujocoTwin
        from agentic_humanoids.render.config import load_config
        from agentic_humanoids.render.core import MotionArrays
        from agentic_humanoids.render.scene import Scene
        from agentic_humanoids.sim.config import ButtonSceneConfig

        z, t = facts["z"], facts["t"]
        self.z, self.t, self.cfg = z, t, cfg
        self.motion = MotionArrays(z["q"], z["root_pos"], z["root_quat"], fps=0.0, t=t)
        self.travel = np.asarray(z["button_travel"], float)
        self.objs = rs._button_objects(facts["face"], facts["yaw"])
        face, r0 = facts["face"], np.asarray(z["root_pos"][0], float)
        self.look = [float(r0[0] + face[0]) / 2, float(r0[1] + face[1]) / 2, float(cfg.main_camera.get("lookat_z", 0.8))]
        main_w = cfg.size[0] - cfg.panel_width
        cam = {"track": False, **cfg.main_camera}
        self.main = Scene(load_config({"size": [main_w, cfg.size[1]], "camera": cam, "hand": cfg.hand}), self.objs)
        self.pcfg = load_perception_config(list(facts["camera"].get("perception_overrides") or []))
        self.twin = MujocoTwin(self.pcfg, ButtonSceneConfig.from_yaml(), hand=cfg.hand)
        self.face, self.yaw = np.asarray(facts["face"], float), float(facts["yaw"])

    def main_view(self, ts: float) -> np.ndarray:
        m = self.motion.resample(np.array([ts]))
        tr = float(np.interp(ts, self.t, self.travel))
        self.main.set_robot(0, m.root_pos[0], m.root_quat[0], m.q[0])
        for o in self.objs:
            self.main.set_object(o["name"], np.asarray(o["pos"]) + (tr * np.asarray(o["travel_axis"]) if "travel_axis" in o else 0.0))
        return self.main.render(self.look)

    def torso_view(self, ts: float) -> np.ndarray:
        from agentic_humanoids.frames import Pose
        from agentic_humanoids.perception.camera import camera_pose_world

        m = self.motion.resample(np.array([ts]))
        T = camera_pose_world(Pose(m.root_pos[0], m.root_quat[0]), m.q[0], self.pcfg.camera)
        tr = float(np.interp(ts, self.t, self.travel))
        return self.twin.render_state(m.root_pos[0], m.root_quat[0], m.q[0], T, self.face, self.yaw, tr)

    def close(self) -> None:
        self.main.close()
        self.twin.close()


def encode(frames, out: Path, fps: float, size: list[int], crf: int) -> None:
    """Stream (H, W, 3) uint8 frames into an H.264 / yuv420p mp4."""
    from agentic_humanoids.render.video import _ffmpeg_exe

    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [_ffmpeg_exe() or "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}",
           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), "-preset", "slow",
           "-movflags", "+faststart", str(out)]  # fmt: skip
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for fr in frames:
            p.stdin.write(np.ascontiguousarray(fr, dtype=np.uint8).tobytes())  # type: ignore[union-attr]
    finally:
        p.stdin.close()  # type: ignore[union-attr]
        if p.wait() != 0:
            raise RuntimeError(f"ffmpeg failed ({p.returncode})")


def panel_content(frame: tuple[float, int, str, int], facts: dict, row: int, n_steps: int) -> tuple[list[tuple[str, str]], str]:
    """(lines, subtitle) of the panel for one output frame.

    >>> facts = {"backend": "hsv_ransac", "steps": [{"title": "raw image"}], "events": [], "links": {},
    ...          "travel_mm": np.zeros(3), "force": np.zeros(3), "result_lines": ["SUCCEEDED", "x"]}
    >>> panel_content((0.0, PERC, "torso camera 640x480", 0), facts, 0, 1)
    ([('step 1/1: raw image', 'text'), ('torso camera 640x480', 'text')], 'HSV colour -> lifter -> RANSAC plane -> locator')
    >>> panel_content((0.0, RESULT, "SUCCEEDED", -1), facts, 0, 1)[0]
    [('SUCCEEDED', 'good'), ('x', 'text')]
    """
    _, s, line, sub = frame
    if s == PERC:
        lines = ([(f"step {sub + 1}/{n_steps}: {facts['steps'][sub]['title']}", "text")] if sub >= 0 else []) + [(line, "text")]
        return lines, METHOD.get(facts["backend"], facts["backend"])
    if s == REACH:
        link = facts["links"].get(row, (None, 0.0))[0]
        evs = running_events(row, facts["events"], facts["travel_mm"], facts["force"])
        return (reach_lines(row, float(facts["travel_mm"][row]), float(facts["force"][row]), link, evs,
                            float(facts.get("contact_min_mm", 0.5))), SUBTITLES[REACH])
    if s == RESULT:
        rl = facts["result_lines"]
        return [(rl[0], "good" if rl[0] == "SUCCEEDED" else "bad")] + [(x, "text") for x in rl[1:]], ""
    return [(line, "text")], SUBTITLES.get(s, "")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--run", default="runs/demo/e2e/20261123T193008Z")
    ap.add_argument("--out", default="runs/demo/clip_v2.mp4")
    ap.add_argument("--camera-overlay", default=None, help="only when the run has no camera.json (older runs)")
    ap.add_argument("--window", nargs=2, type=float, default=None, help="render only this video-time window [a, b) s")
    ap.add_argument("--still", default=None, help="save one frame (default: deepest cap travel in the planned stroke)")
    ap.add_argument("--still-at", type=float, default=None, help="video time (s) of the still")
    ap.add_argument("--timeline-only", action="store_true", help="print the timeline + events, render nothing (CPU)")
    ap.add_argument("--stills-at", nargs="*", type=float, default=[], help="only save frames at these video times (s)")
    ap.add_argument("--stills-dir", default="runs/demo/clip_v2_stills")
    ap.add_argument("--set", nargs="*", default=[], help="configs/demo/clip_v2.yaml overrides a.b=v")
    a = ap.parse_args(argv)
    cfg = load_clip_config(a.set)
    run = Path(a.run) if Path(a.run).is_absolute() else REPO / a.run
    facts = load_facts(run, cfg, a.camera_overlay)
    fps = cfg.fps
    frames = expand(plan_shots(facts["runs"], facts["info"], facts["steps"], cfg.holds_s), fps)
    t = facts["t"]
    rows = [int(np.clip(np.searchsorted(t, ts - 1e-9), 0, len(t) - 1)) for ts, *_ in frames]
    footer = footer_text(cfg.footer_prefix, facts["camera"].get("label"))
    ev_brief = [{k: e[k] for k in ("name", "label", "t_s", "max_mm", "max_n", "link", "counts")} for e in facts["events"]]
    rec: dict[str, Any] = {"duration_s": round(len(frames) / fps, 2), "frames": len(frames), "footer": footer,
                           "camera": {k: facts["camera"].get(k) for k in ("overlay", "label", "perception_overrides")},
                           "camera_source": facts["camera_source"], "backend": facts["backend"],
                           "steps_dir": None if facts["steps_dir"] is None else str(Path(facts["steps_dir"]).relative_to(REPO)),
                           "events": ev_brief, "events_error": facts["events_error"], "result": facts["result_lines"],
                           "timeline": timeline(frames, fps)}  # fmt: skip
    if a.timeline_only:
        print(json.dumps(rec))
        return 0
    os.environ.setdefault("MUJOCO_GL", "egl")
    from PIL import Image

    from agentic_humanoids.perception.steps import project
    from agentic_humanoids.perception.types import PerceptionFrame

    i0, i1 = (0, len(frames)) if a.window is None else (max(0, int(a.window[0] * fps)), min(len(frames), int(a.window[1] * fps)))
    stroke = [i for i in range(i0, i1) if frames[i][1] == REACH and any(
        e["phase_used"] == "stroke" and e["start"] <= rows[i] <= e["end"] for e in facts["events"])]  # fmt: skip
    pool = stroke or list(range(i0, i1))
    i_still = int(a.still_at * fps) if a.still_at is not None else max(pool, key=lambda i: facts["travel_mm"][rows[i]])
    step_imgs = [np.asarray(Image.open(s["path"]).convert("RGB")) for s in facts["steps"]]
    zoom_uv = None
    if facts["frame_path"].exists() and facts["target_w"] is not None:
        zoom_uv = tuple(project(PerceptionFrame.load(facts["frame_path"]), [facts["target_w"]])[0])
    ic = cfg.inset
    box = inset_box(cfg.size, ic.size, cfg.panel_width, ic.margin, ic.corner)
    linger = int(round(cfg.event_linger_s * 50))
    rp = Renderer(facts, cfg)
    panels: dict[Any, np.ndarray] = {}
    still_path = None if a.still is None else REPO / a.still

    def compose(i: int) -> np.ndarray:
        fr = frames[i]
        ts, s, _, sub = fr
        m = rp.main_view(ts).copy()
        if s == PERC and 0 <= sub < len(step_imgs):
            z_uv = zoom_uv if facts["steps"][sub]["name"] in ("rgb", "detection", "depth", "target") else None
            ins = compose_inset(step_imgs[sub], "torso camera: Isaac RTX capture",
                                f"{sub + 1}/{len(step_imgs)} {facts['steps'][sub]['title']}", ic.size, z_uv, ic.magnifier_px,
                                ic.magnifier_src_px)
        else:
            ins = compose_inset(rp.torso_view(ts), "torso camera", None, ic.size)
        x0, y0, x1, y1 = box
        m[max(0, y0 - 2):y1 + 2, max(0, x0 - 2):x1 + 2] = 169  # 2 px frame
        m[y0:y1, x0:x1] = ins
        if s == REACH:
            e = event_at(rows[i], facts["events"], linger)
            if e is not None:
                live = rows[i] <= e["end"]
                if live:
                    e = running_events(rows[i], [e], facts["travel_mm"], facts["force"])[0]
                m = draw_banner(m, e, live)
        lines, subtitle = panel_content(fr, facts, rows[i], len(step_imgs))
        key = (s, tuple(lines), subtitle)
        if key not in panels:
            if len(panels) > 256:
                panels.clear()
            panels[key] = draw_panel(s, lines, subtitle, footer, (cfg.panel_width, cfg.size[1]))
        return np.concatenate([m, panels[key]], axis=1)

    if a.stills_at:
        sd = REPO / a.stills_dir
        sd.mkdir(parents=True, exist_ok=True)
        try:
            paths = []
            for ts in a.stills_at:
                p = sd / f"still_{ts:06.2f}s.png"
                Image.fromarray(compose(min(len(frames) - 1, int(ts * fps)))).save(p)
                paths.append(str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p))
        finally:
            rp.close()
        print(json.dumps({**{k: rec[k] for k in ("duration_s", "frames", "footer")}, "stills": paths}), flush=True)
        return 0

    def gen():
        for i in range(i0, i1):
            out = compose(i)
            if still_path is not None and i == i_still:
                still_path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(out).save(still_path)
            yield out

    out = REPO / a.out
    try:
        encode(gen(), out, fps, cfg.size, cfg.crf)
    finally:
        rp.close()
    rec.update(video=str(out.relative_to(REPO)), rendered_window_s=[round(i0 / fps, 2), round(i1 / fps, 2)],
               mb=round(out.stat().st_size / 1e6, 2), still=None if still_path is None else str(still_path.relative_to(REPO)),
               still_t_video_s=round(i_still / fps, 2))
    print(json.dumps(rec), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
