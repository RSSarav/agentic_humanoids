#!/usr/bin/env python3
"""One demo clip of a recorded end-to-end run: the simulated robot + button, with a side panel naming the pipeline stage.

Left (900x720): kinematic MuJoCo EGL replay of the run's recorded Isaac telemetry (``step0_press_button/telemetry.npz``)
from a fixed third-person camera; the button cap moves by the recorded travel; a small button close-up sits bottom right.
Right (380x720): the 8 pipeline stages in the order the run executed them, the current one highlighted, one short line
under it. Nothing else (no title cards, diagrams or tables).

Timeline: stages 1-3 (instruction, perception, agent decision) are short holds on the robot standing at its spawn pose.
Execution plays the recorded motion in real time; the label switches at the logged telemetry segment boundaries
(approach walks and their settles, then ``generation_hold``: the simulator stood still while API-1 generated the reach).
Re-grounding + arm IK (computed while the simulator was paused) is a short hold at the start of the reach; the clip ends
on a hold of the result.

Run (one idle GPU for MuJoCo EGL; check ``nvidia-smi``):
    scripts/remote/clifford/run_job.sh <gpu> logs/demo_clip.log .envs/sonic/bin/python \
        scripts/demo_e2e/build_stage_clip.py --run runs/demo/e2e/20261123T193008Z
    .envs/sonic/bin/python scripts/demo_e2e/build_stage_clip.py --run runs/demo/e2e/20261123T193008Z --timeline-only   # CPU
Output (one JSON line): {"video": "internal/results/demo_e2e_clip.mp4", "duration_s": 51.96, "mb": 2.3, "frames": 1299,
    "still": "runs/demo/e2e_clip_still.png", "timeline": [[0.0, "1 Instruction", "\"Press the elevator button\""], ...]}
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

STAGES = [("Instruction", ""), ("Perception", "Isaac RTX camera"), ("Agent decision", "replayed"),
          ("Approach walk(s)", "SONIC in Isaac Lab"), ("Motion generation", "DreamControl via API-1"),
          ("Re-ground + arm IK", "measured pelvis"), ("Reach + press", "SONIC tracking, arm servo"), ("Result", "")]  # fmt: skip
INSTR, PERC, AGENT, WALK, GEN, REGROUND, REACH, RESULT = range(8)
PRESS = "<press>"  # placeholder line of the reach shot: resolved per frame from the recorded cap travel (press_line)
FOOTER = "simulation; agent replayed (no live LLM)"
MAIN_W, PANEL_W, H, FPS = 900, 380, 720, 25


# ------------------------------------------------------------------------------------------------ timeline (pure, CPU)
@dataclass(frozen=True)
class Shot:
    """One piece of the clip: ``stage`` index into STAGES, panel ``line``, source (telemetry) times ``t0..t1``.

    A hold (``hold_s > 0``) repeats the frame at ``t0`` for ``hold_s`` seconds; otherwise ``t0..t1`` plays in real time.

    >>> Shot(INSTR, "x", 1.0, 1.0, 2.5).hold_s
    2.5
    """

    stage: int
    line: str
    t0: float
    t1: float
    hold_s: float = 0.0


def segment_runs(seg_ids: np.ndarray, t: np.ndarray, steps: np.ndarray) -> list[tuple[int, int, float, float]]:
    """Contiguous runs of the telemetry ``segment`` id: (id, first step, start time, end time = next run's start).

    >>> segment_runs(np.array([0, 0, 1, 1, 1, 2]), np.arange(6) * 0.5, np.arange(1, 7))
    [(0, 1, 0.0, 1.0), (1, 3, 1.0, 2.5), (2, 6, 2.5, 2.5)]
    """
    seg_ids = np.asarray(seg_ids)
    starts = [0, *(np.flatnonzero(np.diff(seg_ids)) + 1).tolist()]
    ends = [*starts[1:], len(seg_ids) - 1]
    return [(int(seg_ids[a]), int(steps[a]), round(float(t[a]), 4), round(float(t[b]), 4)) for a, b in zip(starts, ends)]


def name_runs(first_steps: list[int], logged: dict[int, str], tol: int = 2) -> list[str]:
    """Name each segment run from its first step.

    A logged segment (``approach.json`` / ``result.json`` ``segment``: ``start_step -> name``) within ``tol`` steps names
    it; otherwise it is one of the holds ``execute_skill`` puts there: ``settle<k>`` after ``approach<k>``,
    ``generation_hold`` right before ``reach``, ``start`` (spawn settle + perception capture) before the first walk.

    >>> name_runs([1, 67, 88, 466, 532, 798, 864, 1080, 1146, 1262],
    ...           {87: "approach0", 531: "approach1", 863: "approach2", 1261: "reach"})
    ['start', 'start', 'approach0', 'settle0', 'approach1', 'settle1', 'approach2', 'settle2', 'generation_hold', 'reach']
    """
    names = [next((n for s0, n in logged.items() if abs(s - s0) <= tol), "") for s in first_steps]
    for i, n in enumerate(names):
        if n:
            continue
        prev, nxt = (names[i - 1] if i else ""), (names[i + 1] if i + 1 < len(names) else "")
        if nxt == "reach":
            names[i] = "generation_hold"
        elif prev.startswith("approach"):
            names[i] = "settle" + prev[len("approach"):]
        elif prev.startswith("settle") or prev == "generation_hold":
            names[i] = prev
        else:
            names[i] = "start"
    return names


def plan_shots(runs: list[tuple[str, float, float]], info: dict[str, Any], hold_s: float = 2.4,
               result_s: float = 2.0) -> list[Shot]:
    """The clip as shots: holds for stages 1-3, the recorded segments in real time, re-ground hold, result hold.

    ``runs`` = [(name, t0, t1)] (``name_runs`` + ``segment_runs``); the ``start`` run is skipped (the opening holds show
    the robot standing at spawn at the first walk's start). ``info`` keys: instruction, button_w, decision, k, n_walks,
    closed_loop, status.

    >>> info = {"instruction": "Press the elevator button", "button_w": [1.6, -0.0996, 1.0002], "k": 8, "n_walks": 1,
    ...         "decision": "press_button(button_1)", "closed_loop": True, "status": "SUCCEEDED"}
    >>> runs = [("start", 0.0, 1.7), ("approach0", 1.7, 9.3), ("settle0", 9.3, 10.6), ("generation_hold", 10.6, 12.9),
    ...         ("reach", 12.9, 20.0)]
    >>> for s in plan_shots(runs, info): print(s.stage + 1, repr(s.line), s.t0, s.t1, s.hold_s)
    1 '"Press the elevator button"' 1.7 1.7 2.4
    2 'button found at (1.60, -0.10, 1.00) m' 1.7 1.7 2.4
    3 'agent: press_button(button_1)' 1.7 1.7 2.4
    4 'walk 1 of 1' 1.7 9.3 0.0
    4 'stopped, pelvis re-measured' 9.3 10.6 0.0
    5 'DreamControl: 8 candidates, best selected' 10.6 12.9 0.0
    6 'pelvis re-measured, reach re-planned' 12.9 12.9 2.4
    7 '<press>' 12.9 20.0 0.0
    8 'SUCCEEDED' 20.0 20.0 2.0
    """
    first = next((r for r in runs if r[0] != "start"), runs[0])
    th = first[1]
    x, y, z = info["button_w"]
    shots = [Shot(INSTR, f'"{info["instruction"]}"', th, th, hold_s),
             Shot(PERC, f"button found at ({x:.2f}, {y:.2f}, {z:.2f}) m", th, th, hold_s),
             Shot(AGENT, f"agent: {info['decision']}", th, th, hold_s)]  # fmt: skip
    for name, a, b in runs:
        if name == "start":
            continue
        if name.startswith("approach"):
            shots.append(Shot(WALK, f"walk {int(name[len('approach'):]) + 1} of {info['n_walks']}", a, b))
        elif name.startswith("settle"):
            shots.append(Shot(WALK, "stopped, pelvis re-measured" if info.get("closed_loop") else "stopped", a, b))
        elif name == "generation_hold":
            shots.append(Shot(GEN, f"DreamControl: {info['k']} candidates, best selected", a, b))
        elif name == "reach":
            shots.append(Shot(REGROUND, "pelvis re-measured, reach re-planned", a, a, hold_s))
            shots.append(Shot(REACH, PRESS, a, b))
        else:
            shots.append(Shot(shots[-1].stage, name, a, b))
    shots.append(Shot(RESULT, str(info["status"]), runs[-1][2], runs[-1][2], result_s))
    return shots


def expand(shots: list[Shot], fps: float = FPS) -> list[tuple[float, int, str]]:
    """Per output frame (source time, stage, line). A play shot covers [t0, t1) in real time; a hold repeats t0.

    >>> expand([Shot(0, "a", 1.0, 1.0, 0.2), Shot(3, "w", 1.0, 1.3)], fps=10)
    [(1.0, 0, 'a'), (1.0, 0, 'a'), (1.0, 3, 'w'), (1.1, 3, 'w'), (1.2, 3, 'w')]
    """
    out: list[tuple[float, int, str]] = []
    for s in shots:
        if s.hold_s > 0:
            out += [(s.t0, s.stage, s.line)] * max(1, int(s.hold_s * fps + 0.5))
        else:
            n = max(1, int((s.t1 - s.t0) * fps + 0.5))
            out += [(round(s.t0 + k / fps, 4), s.stage, s.line) for k in range(n)]
    return out


def press_line(max_mm: float, thresh_mm: float = 0.5) -> str:
    """Panel line of the reach shot from the deepest recorded cap travel so far (stable text, no flicker on small re-contacts).

    >>> press_line(0.0), press_line(8.5), press_line(10.0)
    ('reaching for the button', 'pressed: cap travel 8 mm', 'pressed: cap travel 10 mm')
    """
    return "reaching for the button" if max_mm < thresh_mm else f"pressed: cap travel {max_mm:.0f} mm"


def resolve(frames: list[tuple[float, int, str]], max_travel_at: Callable[[float], float]) -> list[tuple[float, int, str]]:
    """Replace the ``PRESS`` placeholder by ``press_line(max_travel_at(t))`` (deepest cap travel so far, mm).

    >>> resolve([(0.0, REACH, PRESS), (1.0, REACH, PRESS), (1.0, RESULT, "SUCCEEDED")], lambda t: 9.6 * t)
    [(0.0, 6, 'reaching for the button'), (1.0, 6, 'pressed: cap travel 10 mm'), (1.0, 7, 'SUCCEEDED')]
    """
    return [(t, s, press_line(max_travel_at(t)) if line == PRESS else line) for t, s, line in frames]


def timeline(frames: list[tuple[float, int, str]], fps: float = FPS) -> list[list[Any]]:
    """[video start s, "<n> <stage>", line] whenever the stage or the line's kind (text before ':') changes.

    >>> timeline([(0.0, 0, "a"), (0.0, 0, "a"), (1.0, 6, "pressed: cap travel 3 mm"), (1.1, 6, "pressed: cap travel 9 mm")], 10)
    [[0.0, '1 Instruction', 'a'], [0.2, '7 Reach + press', 'pressed: cap travel 3 mm']]
    """
    out, prev = [], None
    for i, (_, s, line) in enumerate(frames):
        key = (s, line.split(":")[0])
        if key != prev:
            out.append([round(i / fps, 2), f"{s + 1} {STAGES[s][0]}", line])
            prev = key
    return out


# ------------------------------------------------------------------------------------------------ run data (CPU)
def load_run(run: Path) -> dict[str, Any]:
    """Telemetry arrays, segment runs and panel facts of one ``run_e2e`` run directory."""
    import render_stages as rs

    ad = rs.attempt_dir(run)
    sd = ad / "step0_press_button"
    summ = rs.load_json(run / "summary.json")
    z = np.load(sd / "telemetry.npz", allow_pickle=False)
    t = np.asarray(z["time_s"], float)
    t = t - t[0]
    steps = np.asarray(z["step"], int)
    res = rs.load_json(sd / "result.json")
    appr = rs.load_json(sd / "approach.json") if (sd / "approach.json").exists() else []
    logged = {int(a["segment"]["start_step"]): a["segment"]["name"] for a in appr if isinstance(a, dict) and a.get("segment")}
    seg = res["provenance"]["extra"].get("segment") or {}
    if seg:
        logged[int(seg["start_step"])] = seg["name"]
    sr = segment_runs(z["segment"], t, steps)
    names = name_runs([r[1] for r in sr], logged)
    per = run / "stages" / "perception.json"
    button_w = rs.load_json(per)["estimate_w"] if per.exists() else summ["button_world"]
    att = rs.load_json(ad / "attempt.json")
    info = {"instruction": summ["instruction"], "button_w": button_w, "decision": att["decisions"][0],
            "k": (summ.get("api1") or {}).get("k", "K"), "n_walks": sum(1 for n in names if n.startswith("approach")),
            "closed_loop": bool(res["provenance"]["extra"].get("closed_loop")), "status": rs.load_json(ad / "result.json")["status"]}  # fmt: skip
    travel = np.asarray(z["button_travel"], float)
    side = rs.load_json(sd / "plan.json").get("side", "right") if (sd / "plan.json").exists() else "right"
    tip = np.asarray(z["hand_tip"], float)[:, 0 if side == "left" else 1]  # Isaac press-tip marker of the pressing hand
    return {"z": z, "t": t, "travel": travel, "tip": tip, "runs": [(n, r[2], r[3]) for n, r in zip(names, sr)], "info": info,
            "face": np.asarray(z["button_pos"], float), "yaw": float(z["button_yaw"])}  # fmt: skip


def max_travel_fn(t: np.ndarray, travel_m: np.ndarray) -> Callable[[float], float]:
    """t -> deepest cap travel so far (mm), interpolated from the telemetry.

    >>> f = max_travel_fn(np.array([0.0, 1.0, 2.0]), np.array([0.0, 0.01, 0.0])); f(0.5), f(2.0)
    (5.0, 10.0)
    """
    cm = np.maximum.accumulate(1000.0 * np.clip(travel_m, 0.0, None))
    return lambda x: float(np.interp(x, t, cm))


# ------------------------------------------------------------------------------------------------ drawing
def draw_panel(stage: int, line: str) -> np.ndarray:
    """(H, PANEL_W, 3) side panel: stages listed, done ones ticked, the current one highlighted with ``line`` under it."""
    from PIL import Image, ImageDraw

    import render_stages as rs

    img = Image.new("RGB", (PANEL_W, H), rs.BG)
    d = ImageDraw.Draw(img)
    f_row, f_cur, f_sub, f_line, f_hdr = rs.font(22), rs.font(25, bold=True), rs.font(16), rs.font(21, bold=True), rs.font(16)
    d.text((22, 20), "PIPELINE STAGE", font=f_hdr, fill=rs.DIM)
    y = 56
    for i, (name, sub) in enumerate(STAGES):
        if i != stage:
            col = "#a9b6c3" if i < stage else "#55616d"
            d.text((22, y + 10), f"{i + 1}", font=f_row, fill=col)
            d.text((54, y + 10), name + ("  ✓" if i < stage else ""), font=f_row, fill=col)
            y += 50
            continue
        lines = _wrap_px(line, f_line, PANEL_W - 60, d)
        h = 50 + (24 if sub else 0) + 30 * len(lines) + 8
        d.rectangle([10, y, PANEL_W - 10, y + h], fill="#1d3447", outline=rs.ACC, width=2)
        d.text((22, y + 9), f"{i + 1}", font=f_cur, fill=rs.ACC)
        d.text((54, y + 9), name, font=f_cur, fill=rs.FG)
        yy = y + 46
        if sub:
            d.text((54, yy), sub, font=f_sub, fill=rs.DIM)
            yy += 24
        colour = rs.GOOD if stage == RESULT and line.startswith("SUCCEEDED") else (rs.BAD if stage == RESULT else rs.CMD)
        for ln in lines:
            d.text((32, yy), ln, font=f_line, fill=colour)
            yy += 30
        y += h + 6
    d.text((22, H - 34), FOOTER, font=rs.font(15), fill=rs.DIM)
    return np.asarray(img)


def _wrap_px(s: str, f: Any, width: int, d: Any) -> list[str]:
    """Greedy word wrap of ``s`` to ``width`` pixels in font ``f``."""
    out, cur = [], ""
    for w in s.split():
        nxt = f"{cur} {w}".strip()
        if cur and d.textlength(nxt, font=f) > width:
            out.append(cur)
            cur = w
        else:
            cur = nxt
    return out + ([cur] if cur else [])


class Replay:
    """MuJoCo EGL scenes: the main fixed third-person view and the button close-up, posed from the telemetry.

    The MuJoCo G1 hand mesh is shorter than the Isaac hand, so during the reach a yellow dot marks the recorded Isaac
    press tip (``hand_tip``, the point that touches the cap) to make the contact visible.
    """

    def __init__(self, data: dict[str, Any], inset=(280, 210)):
        import render_stages as rs
        from agentic_humanoids.render.config import load_config
        from agentic_humanoids.render.core import MotionArrays
        from agentic_humanoids.render.scene import Scene

        z, t = data["z"], data["t"]
        self.motion = MotionArrays(z["q"], z["root_pos"], z["root_quat"], fps=0.0, t=t)
        self.t, self.travel = t, data["travel"]
        self.tip = data["tip"]
        self.objs = [*rs._button_objects(data["face"], data["yaw"]),
                     {"name": "tip", "type": "sphere", "size": [0.012], "rgba": [1.0, 0.82, 0.2, 1.0], "pos": [0.0, 0.0, -5.0]}]
        face, r0 = data["face"], np.asarray(z["root_pos"][0], float)
        self.look = [float(r0[0] + face[0]) / 2, float(r0[1] + face[1]) / 2, 0.8]
        self.look_in = [float(face[0]) - 0.06, float(face[1]), float(face[2])]
        cam = {"track": False, "distance": 3.2, "azimuth": 60.0, "elevation": -12.0, "lookat_z": 0.8}
        cam_in = {"track": False, "distance": 0.5, "azimuth": 65.0, "elevation": -6.0, "lookat_z": float(face[2])}
        self.main = Scene(load_config({"size": [MAIN_W, H], "camera": cam}), self.objs)
        self.inset = Scene(load_config({"size": list(inset), "camera": cam_in}), self.objs)

    def frame(self, ts: float, tip: bool = False) -> np.ndarray:
        """(H, MAIN_W, 3) main view at source time ``ts`` with the button close-up inset (``tip``: show the press tip)."""
        from PIL import Image, ImageDraw

        import render_stages as rs

        m = self.motion.resample(np.array([ts]))
        tr = float(np.interp(ts, self.t, self.travel))
        imgs = []
        for sc, look in ((self.main, self.look), (self.inset, self.look_in)):
            sc.set_robot(0, m.root_pos[0], m.root_quat[0], m.q[0])
            for o in self.objs:
                if o["name"] == "tip":
                    pos = np.array([np.interp(ts, self.t, self.tip[:, j]) for j in range(3)]) if tip else np.asarray(o["pos"])
                else:
                    pos = np.asarray(o["pos"]) + (tr * np.asarray(o["travel_axis"]) if "travel_axis" in o else 0.0)
                sc.set_object(o["name"], pos)
            imgs.append(sc.render(look))
        main, ins = imgs
        im = Image.fromarray(main)
        ih, iw = ins.shape[:2]
        x0, y0 = MAIN_W - iw - 14, H - ih - 14
        im.paste(Image.fromarray(ins), (x0, y0))
        d = ImageDraw.Draw(im)
        d.rectangle([x0 - 2, y0 - 2, x0 + iw + 1, y0 + ih + 1], outline="#a9b6c3", width=2)
        d.rectangle([x0, y0, x0 + 128, y0 + 22], fill=rs.BG)
        d.text((x0 + 6, y0 + 3), "button close-up", font=rs.font(14), fill=rs.FG)
        if tip:
            d.rectangle([x0, y0 + ih - 22, x0 + 166, y0 + ih - 1], fill=rs.BG)
            d.text((x0 + 6, y0 + ih - 19), "dot = Isaac fingertip", font=rs.font(14), fill="#ffd133")
        return np.asarray(im)

    def close(self) -> None:
        self.main.close()
        self.inset.close()


def encode(frames, out: Path, fps: float, crf: int = 26) -> None:
    """Stream (H, W, 3) uint8 frames into an H.264 / yuv420p mp4 (no frame stack in memory)."""
    from agentic_humanoids.render.video import _ffmpeg_exe

    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [_ffmpeg_exe() or "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{MAIN_W + PANEL_W}x{H}",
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--run", default="runs/demo/e2e/20261123T193008Z")
    ap.add_argument("--out", default="internal/results/demo_e2e_clip.mp4")
    ap.add_argument("--still", default="runs/demo/e2e_clip_still.png", help="frame at the deepest cap travel")
    ap.add_argument("--timeline-only", action="store_true", help="print the stage timeline, render nothing (CPU)")
    a = ap.parse_args(argv)
    run = Path(a.run) if Path(a.run).is_absolute() else REPO / a.run
    data = load_run(run)
    frames = resolve(expand(plan_shots(data["runs"], data["info"]), FPS), max_travel_fn(data["t"], data["travel"]))
    tl = timeline(frames, FPS)
    rec: dict[str, Any] = {"duration_s": round(len(frames) / FPS, 2), "frames": len(frames), "timeline": tl}
    if a.timeline_only:
        print(json.dumps(rec))
        return 0
    os.environ.setdefault("MUJOCO_GL", "egl")
    from PIL import Image

    out = REPO / a.out
    still = REPO / a.still
    reach = [i for i, (_, s, _) in enumerate(frames) if s == REACH]
    i_still = max(reach, key=lambda i: data["travel"][np.searchsorted(data["t"], frames[i][0])]) if reach else len(frames) // 2
    rp = Replay(data)
    panels: dict[tuple[int, str], np.ndarray] = {}
    cache: dict[tuple[float, bool], np.ndarray] = {}

    def gen():
        for i, (ts, s, line) in enumerate(frames):
            key = (ts, s in (REACH, RESULT))
            if key not in cache:
                cache.clear()
                cache[key] = rp.frame(*key)
            if (s, line) not in panels:
                panels[(s, line)] = draw_panel(s, line)
            fr = np.concatenate([cache[key], panels[(s, line)]], axis=1)
            if i == i_still:
                still.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(fr).save(still)
            yield fr

    try:
        encode(gen(), out, FPS)
    finally:
        rp.close()
    rec = {"video": str(out.relative_to(REPO)), **rec, "mb": round(out.stat().st_size / 1e6, 2),
           "still": str(still.relative_to(REPO)), "still_t_video_s": round(i_still / FPS, 2)}  # fmt: skip
    print(json.dumps(rec), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
