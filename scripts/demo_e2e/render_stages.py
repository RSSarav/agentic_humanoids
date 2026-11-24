#!/usr/bin/env python3
"""Render the per-stage visuals of one end-to-end demo run (``scripts/demo_e2e/run_e2e.py`` output) into ``<run>/stages/``.

Everything is drawn from the run's saved files (no new simulation): camera frames + perception results, the replayed
agent's tool call, API-1's candidate clips and ranking, the executed reference and the Isaac telemetry.

Parts (``--parts``; default all):
  perception  (CPU)  s2_perception.png: Isaac RTX torso-camera RGB with the configured backend's mask / box / 3D point,
                     depth, instance segmentation; + the hybrid OWLv2 + SAM 2.1 result on the SAME frame (``--hybrid``)
  agent       (CPU)  s3_agent.png: the replayed tool call (golden case), validation, grounded numeric target, state log
  ranking     (CPU)  s4_ranking.png: API-1 per-candidate scores, contact error before / after API-1's IK, the selection
  result      (CPU)  s6_result.png: TaskResult summary + per-stage wall times
  candidates  (EGL)  s4_candidates.mp4: the K diffusion candidates (MuJoCo EGL, target sphere), the selected one marked
  ik          (EGL)  s4_ik.mp4: API-1's selected clip (as generated, nominal standing frame) | the executed reach after the
                     re-grounding arm IK + press stroke (world frame, button)
  execution   (EGL)  s5_execution.mp4: kinematic MuJoCo replay of the recorded Isaac telemetry (approach walks + reach +
                     press), green ghost = SONIC's reference joints at the measured root, button travel bar

Run (EGL parts need one GPU; CPU parts run anywhere):
    .envs/sonic/bin/python scripts/demo_e2e/render_stages.py --run runs/demo/e2e/<stamp> --parts perception agent ranking result
    AH_GPU_SHARE=2 scripts/remote/clifford/run_job.sh 3 logs/demo_e2e_render.log .envs/sonic/bin/python \
        scripts/demo_e2e/render_stages.py --run runs/demo/e2e/<stamp> --parts candidates ik execution
Output (one JSON line per part): {"part": "perception", "out": "runs/demo/e2e/<stamp>/stages/s2_perception.png", ...}
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "orchestrator"))

BG, PANEL, FG, DIM, ACC, GOOD, BAD, CMD = "#0f1419", "#18212b", "#e6edf3", "#8b98a5", "#4fb3ff", "#5cd17a", "#ff6b6b", "#f0c674"


def font(px: int, mono: bool = False, bold: bool = False):
    """DejaVu font (mono / bold variants), falling back to Pillow's default.

    >>> font(14).size
    14
    """
    from PIL import ImageFont

    name = "DejaVuSansMono.ttf" if mono else ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
    try:
        return ImageFont.truetype(name, px)
    except OSError:
        return ImageFont.load_default(size=px)


def attempt_dir(run: Path) -> Path:
    """The attempt directory the run's ``summary.json`` names as final.

    >>> import tempfile; d = Path(tempfile.mkdtemp()); _ = (d / "summary.json").write_text('{"final": "attempt0_seed0"}')
    >>> attempt_dir(d).name
    'attempt0_seed0'
    """
    return run / json.loads((run / "summary.json").read_text())["final"]


def load_json(p: Path) -> Any:
    """Read a JSON file.

    >>> import tempfile; p = Path(tempfile.mkdtemp()) / "a.json"; _ = p.write_text('{"a": 1}'); load_json(p)
    {'a': 1}
    """
    return json.loads(Path(p).read_text())


def text_image(blocks: list[tuple[str, list[tuple[str, str]]]], width: int, height: int, px: int = 15) -> Any:
    """Panels of monospace text: ``[(title, [(line, colour), ...]), ...]`` stacked vertically on a dark background.

    >>> text_image([("Tool call", [("plan_sequence", "#e6edf3")])], 400, 120).size
    (400, 120)
    """
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (width, height), BG)
    d = ImageDraw.Draw(img)
    f, ft = font(px, mono=True), font(px + 2, bold=True)
    y = 10
    for title, lines in blocks:
        d.text((14, y), title, font=ft, fill=ACC)
        y += int((px + 2) * 1.5)
        for ln, col in lines:
            d.text((24, y), ln, font=f, fill=col)
            y += int(px * 1.35)
        y += 10
    return img


def json_lines(obj: Any, max_lines: int = 30, width: int = 78) -> list[str]:
    """Pretty JSON lines, long lines cut with an ellipsis, at most ``max_lines``.

    >>> json_lines({"a": [1, 2], "b": "x"}, width=20)
    ['{', '  "a": [', '    1,', '    2', '  ],', '  "b": "x"', '}']
    """
    lines = json.dumps(obj, indent=2).splitlines()
    lines = [ln if len(ln) <= width else ln[: width - 1] + "…" for ln in lines]
    return lines if len(lines) <= max_lines else lines[: max_lines - 1] + ["  …"]


def cjson(obj: Any, max_lines: int = 30, width: int = 78, nd: int = 4, _ind: int = 0) -> list[str]:
    """Compact pretty JSON: one key per line, lists of scalars inline, floats rounded to ``nd`` decimals.

    >>> cjson({"a": [1.23456, 2], "b": {"c": "x"}})
    ['{', '  "a": [1.2346, 2],', '  "b": {', '    "c": "x"', '  }', '}']
    """

    def sc(v):
        return json.dumps(round(v, nd) if isinstance(v, float) else v)

    def lines(o, ind):
        pad = "  " * ind
        if isinstance(o, dict):
            out = ["{"]
            items = list(o.items())
            for i, (k, v) in enumerate(items):
                sub = lines(v, ind + 1)
                comma = "," if i < len(items) - 1 else ""
                out.append(f"{pad}  {json.dumps(k)}: {sub[0]}")
                out += sub[1:]
                out[-1] += comma
            out.append(pad + "}")
            return out
        if isinstance(o, list) and all(not isinstance(v, (dict, list)) for v in o):
            return ["[" + ", ".join(sc(v) for v in o) + "]"]
        if isinstance(o, list):
            out = ["["]
            for i, v in enumerate(o):
                sub = lines(v, ind + 1)
                out.append(pad + "  " + sub[0])
                out += sub[1:]
                out[-1] += "," if i < len(o) - 1 else ""
            out.append(pad + "]")
            return out
        return [sc(o)]

    ls = [ln if len(ln) <= width else ln[: width - 1] + "…" for ln in lines(obj, _ind)]
    return ls if len(ls) <= max_lines else ls[: max_lines - 1] + ["  …"]


def inset(img: np.ndarray, center_uv, half: int = 40, scale: int = 3) -> np.ndarray:
    """Paste a ``scale``x zoom of the ``2*half`` px square around ``center_uv`` into the top-right corner (white frame).

    >>> inset(np.zeros((100, 100, 3), np.uint8), (50, 50), half=5, scale=2).shape
    (100, 100, 3)
    """
    from PIL import Image

    h, w = img.shape[:2]
    if center_uv is None or not np.all(np.isfinite(center_uv)):
        return img
    u, v = int(round(center_uv[0])), int(round(center_uv[1]))
    x0, y0 = max(0, min(w - 2 * half, u - half)), max(0, min(h - 2 * half, v - half))
    crop = Image.fromarray(img[y0:y0 + 2 * half, x0:x0 + 2 * half]).resize((2 * half * scale, 2 * half * scale), Image.NEAREST)
    out = img.copy()
    sz = 2 * half * scale
    out[4:4 + sz + 4, w - sz - 8:w - 4] = 255
    out[6:6 + sz, w - sz - 6:w - 6] = np.asarray(crop)
    return out


# ------------------------------------------------------------------------------------------------------------- perception
def colorize_depth(depth: np.ndarray, lo: float | None = None, hi: float | None = None) -> np.ndarray:
    """Depth (m) -> uint8 RGB with a perceptual colour map (no-hit pixels black).

    >>> colorize_depth(np.array([[1.0, 2.0], [np.inf, 1.5]])).shape
    (2, 2, 3)
    """
    import matplotlib

    d = np.asarray(depth, float)
    ok = np.isfinite(d) & (d > 0)
    lo = float(np.percentile(d[ok], 1)) if lo is None and ok.any() else (lo or 0.0)
    hi = float(np.percentile(d[ok], 99)) if hi is None and ok.any() else (hi or 1.0)
    x = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)
    rgb = (matplotlib.colormaps["viridis"](x)[..., :3] * 255).astype(np.uint8)
    rgb[~ok] = 0
    return rgb


def colorize_ids(ids: np.ndarray) -> np.ndarray:
    """Instance-id image -> distinct colours per id (id 0 dark).

    >>> colorize_ids(np.array([[0, 1], [2, 2]]))[1, 1].tolist() == colorize_ids(np.array([[2]]))[0, 0].tolist()
    True
    """
    ids = np.asarray(ids).astype(np.int64)
    rng = np.random.default_rng(7)
    lut = rng.integers(60, 255, size=(int(ids.max()) + 1 if ids.size else 1, 3)).astype(np.uint8)
    lut[0] = (25, 25, 25)
    return lut[np.clip(ids, 0, None)]


def overlay_mask(rgb: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float = 0.45) -> np.ndarray:
    """Blend a boolean mask in ``color`` over an RGB image.

    >>> overlay_mask(np.zeros((2, 2, 3), np.uint8), np.array([[1, 0], [0, 0]], bool), (200, 0, 0))[0, 0].tolist()
    [90, 0, 0]
    """
    out = rgb.astype(np.float32).copy()
    m = np.asarray(mask, bool)
    out[m] = (1 - alpha) * out[m] + alpha * np.asarray(color, np.float32)
    return out.clip(0, 255).astype(np.uint8)


def mask_bbox(mask: np.ndarray) -> list[float] | None:
    """Pixel box [x0, y0, x1, y1] of a boolean mask (None if empty).

    >>> mask_bbox(np.array([[0, 0, 0], [0, 1, 1], [0, 0, 0]], bool))
    [1.0, 1.0, 3.0, 2.0]
    """
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def part_perception(run: Path, out: Path, hybrid: bool = True) -> dict:
    """Perception figure of the first captured frame (see module docstring)."""
    from PIL import Image, ImageDraw

    from agentic_humanoids.perception.types import PerceptionFrame
    from agentic_humanoids.perception.visualize import draw_markers, project_world

    ad = attempt_dir(run)
    fpath = sorted((ad / "perception").glob("frame_*.npz"))[0]
    rpath = sorted((ad / "perception").glob("result_*.json"))[0]
    fr = PerceptionFrame.load(fpath)
    res = load_json(rpath)
    o = fr.obs
    rgb = np.asarray(o.rgb)[..., :3].astype(np.uint8)
    lab = fr.label_index("button_1")
    ids = np.asarray(o.instance_ids)
    oracle_mask = (ids == lab) if lab is not None else np.zeros(ids.shape, bool)
    est = (res["result"] or {}).get("objects", {}).get("button_1", {})
    gt = [g for g in fr.gt_objects if g.object_id == "button_1"]
    p_est = est.get("position_w")
    p_gt = gt[0].position_w if gt else None
    err_mm = float(np.linalg.norm(np.subtract(p_est, p_gt)) * 1000) if p_est and p_gt else None
    a = overlay_mask(rgb, oracle_mask, (60, 140, 255))
    marks = []
    if p_est:
        marks.append((project_world(fr, [p_est])[0], (60, 140, 255), "estimate"))
    if p_gt:
        marks.append((project_world(fr, [p_gt])[0], (40, 220, 60), None))
    bb = est.get("bbox") or mask_bbox(oracle_mask)
    a = draw_markers(a, marks, boxes=[(bb, (60, 140, 255))] if bb else None, size=9)
    uv_gt = project_world(fr, [p_gt])[0] if p_gt else (marks[0][0] if marks else None)
    a = inset(a, uv_gt)
    dep = colorize_depth(o.depth)
    seg = colorize_ids(ids)
    W, H = 400, 300
    panels = [(a, f"RGB + {res['result']['backend'] if res.get('result') else 'backend'} mask / box / 3D point"),
              (dep, "depth (distance to image plane)"), (seg, "instance segmentation ids")]  # fmt: skip
    hyb_info: dict = {}
    if hybrid:
        try:
            from agentic_humanoids.perception import load_perception_config, make_backend

            cfg = load_perception_config(["backend=hybrid"])
            be = make_backend(cfg, "hybrid")
            errs: list = []
            cands = be.candidates(fr, "button", errs)
            det = be.observe_detailed(fr, query="button")
            hb = det.objects.get("button_1", {})
            h = rgb.copy()
            boxes = []
            for c in cands:
                h = overlay_mask(h, c.mask, (255, 200, 0))
                if c.bbox is not None:
                    boxes.append((c.bbox, (255, 200, 0)))
            hm = [(project_world(fr, [hb["position_w"]])[0], (255, 200, 0), "hybrid")] if hb.get("position_w") else []
            if p_gt:
                hm.append((project_world(fr, [p_gt])[0], (40, 220, 60), None))
            h = draw_markers(h, hm, boxes=boxes, size=9)
            h = inset(h, uv_gt)
            herr = float(np.linalg.norm(np.subtract(hb["position_w"], p_gt)) * 1000) if hb.get("position_w") and p_gt else None
            hyb_info = {"tier": be.describe(), "err_mm": None if herr is None else round(herr, 1), "latency_ms": round(det.latency_ms, 1),
                        "n_candidates": len(cands), "position_w": hb.get("position_w")}  # fmt: skip
            panels.append((h, "hybrid: OWLv2 box + SAM 2.1 mask (same frame)"))
        except Exception as e:  # noqa: BLE001 - optional panel
            hyb_info = {"error": f"{type(e).__name__}: {e}"}
    cols = 2
    rows = (len(panels) + cols - 1) // cols
    img = Image.new("RGB", (cols * W + (cols + 1) * 10, rows * (H + 30) + 10), BG)
    d = ImageDraw.Draw(img)
    f = font(15)
    for i, (arr, title) in enumerate(panels):
        x, y = 10 + (i % cols) * (W + 10), 10 + (i // cols) * (H + 30)
        img.paste(Image.fromarray(arr).resize((W, H), Image.BILINEAR), (x, y + 22))
        d.text((x, y), title, font=f, fill=FG)
    sg = res.get("scene_graph") or {}
    side = text_image([("Scene graph (robot_base) -> agent", [(ln, FG) for ln in cjson(sg, 34, 52)])], 470, img.size[1], px=13)
    full = Image.new("RGB", (img.size[0] + side.size[0], img.size[1]), BG)
    full.paste(img, (0, 0))
    full.paste(side, (img.size[0], 0))
    p = out / "s2_perception.png"
    full.save(p)
    info = {"frame": str(fpath.relative_to(REPO)), "backend": (res.get("result") or {}).get("backend"), "tier": res.get("tier"),
            "estimate_w": p_est, "gt_w": p_gt, "err_mm": None if err_mm is None else round(err_mm, 1),
            "latency_ms": (res.get("result") or {}).get("latency_ms"), "perceive_wall_s": res.get("perceive_wall_s"),
            "mask_px": est.get("mask_px"), "visible_fraction": est.get("visible_fraction"), "hybrid": hyb_info,
            "extrinsics_dev": (fr.extra or {}).get("extrinsics_dev")}  # fmt: skip
    (out / "perception.json").write_text(json.dumps(info, indent=1))
    return {"part": "perception", "out": str(p.relative_to(REPO)), **{k: info[k] for k in ("err_mm", "backend")}, "hybrid_err_mm": hyb_info.get("err_mm")}


# --------------------------------------------------------------------------------------------------------- agent / result
def part_agent(run: Path, out: Path) -> dict:
    """Replayed tool call + grounded target + state log panel."""
    ad = attempt_dir(run)
    summ = load_json(run / "summary.json")
    res = load_json(ad / "result.json")
    case = load_json(REPO / "tests/data/agent_golden/cases" / f"{summ['case_id']}.json")
    states = [json.loads(ln) for ln in (ad / "state_log.jsonl").read_text().splitlines() if ln.strip()]
    chain = " -> ".join([states[0]["from"]] + [s["to"] for s in states if "to" in s]) if states else ""
    tgt = res["grounded_targets"][0] if res.get("grounded_targets") else {}
    from PIL import Image

    left = text_image([(f"Instruction: \"{summ['instruction']}\"", [(f"replayed case {summ['case_id']} (pre-built, no live LLM)", DIM)]),
                       ("Tool call (replayed agent output)", [(ln, FG) for ln in cjson(case["replay_response"], 16, 60)])], 610, 440, px=16)
    right = text_image([("Grounded target (from the scene graph,", [("never from the LLM)", ACC)] + [(ln, GOOD) for ln in cjson(tgt, 16, 60, nd=3)])],
                       610, 440, px=16)  # fmt: skip
    bottom = text_image([("API-3 state machine (this run)", [(ln, FG) for ln in _wrap(chain, 130)])], 1230, 90, px=15)
    img = Image.new("RGB", (1230, 530), BG)
    img.paste(left, (0, 0))
    img.paste(right, (620, 0))
    img.paste(bottom, (0, 440))
    p = out / "s3_agent.png"
    img.save(p)
    return {"part": "agent", "out": str(p.relative_to(REPO)), "states": len(states)}


def _wrap(s: str, n: int) -> list[str]:
    out, cur = [], ""
    for tok in s.split(" "):
        if len(cur) + len(tok) + 1 > n:
            out.append(cur)
            cur = tok
        else:
            cur = (cur + " " + tok).strip()
    return out + ([cur] if cur else [])


def api1_call(run: Path) -> tuple[dict, dict, Path]:
    """(request, MotionResult dict, generation dir) of the last API-1 call of the final attempt.

    Example (needs a run dir)::

        req, res, gdir = api1_call(Path("runs/demo/e2e/<stamp>"))
    """
    gdir = attempt_dir(run) / "generation"
    k = max(int(p.name.split("_")[1].replace("call", "")) for p in gdir.glob("api1_call*_result.json"))
    return load_json(gdir / f"api1_call{k}_request.json"), load_json(gdir / f"api1_call{k}_result.json"), gdir


def part_ranking(run: Path, out: Path) -> dict:
    """API-1 ranking table (+ stage timings) as a PNG; also writes ``generation.json`` with the numbers."""
    from PIL import Image, ImageDraw

    req, rr, gdir = api1_call(run)
    res = rr["result"]
    sel = res.get("selected_index")
    rows = []
    for c in res.get("candidates") or []:
        m = c.get("metrics") or {}
        pre = m.get("contact_error_pre_ik_m")
        rows.append({"i": c["index"], "valid": c["valid"], "score": c.get("score"), "pre_ik_mm": None if pre is None else round(1000 * pre, 1),
                     "post_ik_mm": c.get("ee_error_mm"), "reasons": c.get("rejection_reasons") or [], "selected": c["index"] == sel})  # fmt: skip
    st = (res.get("provenance") or {}).get("extra", {}).get("stage_timings") or {}
    W, H = 1100, 560
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    f, fb, fs = font(18, mono=True), font(19, bold=True), font(15)
    d.text((20, 14), f"API-1 live generation: K = {len(rows)} DreamControl candidates, ranked (lower score = better)", font=fb, fill=ACC)
    d.text((20, 44), f"request target (hand hint, robot_base): {req['target']['position']}   seed {req.get('seed')}   mode {req.get('options', {}).get('mode')}",
           font=fs, fill=DIM)  # fmt: skip
    hdr = f"{'cand':>4}  {'feasible':>8}  {'score':>8}  {'contact err before IK':>22}  {'after IK':>9}  gate"
    d.text((20, 80), hdr, font=f, fill=DIM)
    y = 110
    for r in rows:
        col = GOOD if r["selected"] else (FG if r["valid"] else BAD)
        sc = "-" if r["score"] is None else f"{r['score']:.3f}"
        pre = "-" if r["pre_ik_mm"] is None else f"{r['pre_ik_mm']:.1f} mm"
        post = "-" if r["post_ik_mm"] is None else f"{r['post_ik_mm']:.2f} mm"
        gate = ", ".join(r["reasons"])[:28] or "ok"
        line = f"{r['i']:>4}  {'yes' if r['valid'] else 'no':>8}  {sc:>8}  {pre:>22}  {post:>9}  {gate}" + ("   <- SELECTED" if r["selected"] else "")
        d.text((20, y), line, font=f, fill=col)
        y += 28
    y += 14
    keys = [("sample_s", "diffusion sampling"), ("retarget_s", "PyRoki retarget"), ("refine_s", "refine"), ("ik_s", "arm IK post-pass"),
            ("validate_s", "validation"), ("total_s", "total (server)")]  # fmt: skip
    tl = "   ".join(f"{lab} {float(st[k]):.1f} s" for k, lab in keys if isinstance(st.get(k), (int, float)))
    d.text((20, y), "Stage times: " + tl, font=fs, fill=FG)
    d.text((20, y + 26), f"client wall time (submit -> motion downloaded): {rr.get('client_wall_s')} s", font=fs, fill=FG)
    p = out / "s4_ranking.png"
    img.save(p)
    info = {"k": len(rows), "selected_index": sel, "rows": rows, "stage_timings_s": {k: st.get(k) for k, _ in keys},
            "client_wall_s": rr.get("client_wall_s"), "request_target_rb": req["target"]["position"], "seed": req.get("seed"),
            "n_valid": sum(1 for r in rows if r["valid"]),
            "selected_pre_ik_mm": next((r["pre_ik_mm"] for r in rows if r["selected"]), None),
            "selected_post_ik_mm": next((r["post_ik_mm"] for r in rows if r["selected"]), None),
            "job_dir": None}  # fmt: skip
    (out / "generation.json").write_text(json.dumps(info, indent=1))
    return {"part": "ranking", "out": str(p.relative_to(REPO)), "k": len(rows), "selected": sel}


def part_result(run: Path, out: Path) -> dict:
    """TaskResult summary + per-stage wall-time bar; writes ``numbers.json`` (every number the video shows for this run)."""
    from PIL import Image, ImageDraw

    summ = load_json(run / "summary.json")
    ad = attempt_dir(run)
    res = load_json(ad / "result.json")
    step = load_json(ad / "step0_press_button" / "result.json")
    att = load_json(ad / "attempt.json")
    plan = load_json(ad / "step0_press_button" / "plan.json")
    appr = load_json(ad / "step0_press_button" / "approach.json")
    m = step["metrics"]
    walks = [a for a in appr if isinstance(a, dict) and a.get("walk") and a.get("segment")]
    tim = res["timings"]
    gen = load_json(out / "generation.json") if (out / "generation.json").exists() else {}
    per = load_json(out / "perception.json") if (out / "perception.json").exists() else {}
    warm = load_json(run / "api1_warmup.json")["summary"] if (run / "api1_warmup.json").exists() else {}
    seg = step["provenance"]["extra"].get("segment") or {}
    nums = {"status": res["status"], "success": m.get("success"), "max_travel_mm": round(float(m["max_travel_mm"]), 1) if m.get("max_travel_mm") is not None else None,
            "hand_err_contact_mm": round(float(m["ee_err_world_mm_at_contact"]), 1) if m.get("ee_err_world_mm_at_contact") is not None else None,
            "tracking_err_mm": _r(m.get("tracking_err_mm")), "drift_mm": _r(m.get("drift_mm")), "predicted_err_mm": _r(plan.get("predicted_error_mm")),
            "pre_ik_err_mm": _r(plan.get("pre_ik_error_mm")), "walks": len(walks), "walk_moved_m": [round(float(a.get("moved_m", 0)), 2) for a in walks],
            "approach_iterations": m.get("approach_iterations"), "fell": m.get("fell"), "condition": att.get("condition"),
            "motion_source": att.get("motion_source"), "decision": att["decisions"], "perception_tier": res["provenance"]["extra"].get("perception_tier"),
            "pelvis_at_plan_w": [round(float(v), 3) for v in plan.get("pelvis_pos", [])], "target_pelvis": plan.get("target_pelvis"),
            "button_world": summ["button_world"], "fallback_bank": summ["fallback_bank"], "attempts": len(summ["attempts"]),
            "t_perception_s": _r(tim.get("perception_s"), 2), "t_agent_s": _r(tim.get("llm_s"), 2), "t_generation_s": _r(tim.get("generation_s"), 1),
            "t_execution_s": _r(tim.get("execution_s"), 1), "t_total_s": _r(tim.get("total_s"), 1), "isaac_launch_s": summ.get("isaac_launch_s"),
            "api1_client_wall_s": gen.get("client_wall_s"), "api1_k": gen.get("k"), "api1_valid": gen.get("n_valid"), "api1_selected": gen.get("selected_index"),
            "api1_sel_pre_ik_mm": gen.get("selected_pre_ik_mm"), "api1_sel_post_ik_mm": gen.get("selected_post_ik_mm"),
            "api1_sample_s": _r((gen.get("stage_timings_s") or {}).get("sample_s"), 1), "api1_server_total_s": _r((gen.get("stage_timings_s") or {}).get("total_s"), 1),
            "warmup_wall_s": warm.get("wall_s"), "perception_err_mm": per.get("err_mm"), "perception_backend": per.get("backend"),
            "hybrid_err_mm": (per.get("hybrid") or {}).get("err_mm"), "hybrid_latency_ms": (per.get("hybrid") or {}).get("latency_ms"),
            "perceived_button_rb": (res["grounded_targets"][0]["target"]["position"] if res.get("grounded_targets") else None),
            "reach_contact_step": seg.get("contact_step"), "servo_updates": len(step["provenance"]["extra"].get("online_correction_log") or []),
            "total_wall_s": summ.get("total_wall_s")}  # fmt: skip
    (out / "numbers.json").write_text(json.dumps(nums, indent=1))
    W, H = 1100, 660
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    fb, f, fm = font(22, bold=True), font(17), font(15, mono=True)
    ok = res["status"] == "SUCCEEDED"
    d.text((24, 16), f"TaskResult: {res['status']}", font=font(30, bold=True), fill=GOOD if ok else BAD)
    lines = [f"decision {', '.join(att['decisions'])}   condition {att.get('condition')}   clip source {att.get('motion_source')}",
             f"button cap travel {nums['max_travel_mm']} mm (detector threshold 5 mm)   hand error at contact {nums['hand_err_contact_mm']} mm",
             f"approach walks {nums['walks']} (moved {', '.join(str(x) for x in nums['walk_moved_m'])} m)   predicted contact error of the plan {nums['predicted_err_mm']} mm",
             f"perception: {nums['perception_tier']}"]  # fmt: skip
    y = 64
    for ln in lines:
        d.text((24, y), ln, font=f, fill=FG)
        y += 28
    y += 10
    d.text((24, y), "Wall time per API-3 stage (s, this run; shared host)", font=fb, fill=ACC)
    y += 36
    bars = [("perception (RTX frame + backend)", tim.get("perception_s") or 0.0), ("agent (replay)", tim.get("llm_s") or 0.0),
            ("generation (API-1 live, K=8)", tim.get("generation_s") or 0.0), ("execution (SONIC in Isaac Lab)", tim.get("execution_s") or 0.0)]  # fmt: skip
    total = float(tim.get("total_s") or sum(v for _, v in bars))
    scale = 640 / max(total, 1e-6)
    for lab, v in bars:
        d.text((24, y + 2), lab, font=f, fill=FG)
        x0 = 330
        d.rectangle([x0, y + 4, x0 + max(2, int(v * scale)), y + 24], fill=ACC)
        d.text((x0 + max(2, int(v * scale)) + 8, y + 2), f"{v:.2f}" if v < 10 else f"{v:.1f}", font=f, fill=FG)
        y += 34
    d.text((24, y + 6), f"total {total:.1f} s (includes planning, holds and VERIFY; Isaac launch {summ.get('isaac_launch_s')} s not included)", font=f, fill=DIM)
    y += 44
    tr = {k: res["timings"][k] for k in ("perception_s", "llm_s", "generation_s", "execution_s", "total_s")}
    for ln in cjson({"status": res["status"], "decisions": [f"{x['skill_id']}({x['object_id']})" for x in res["decisions"]], "timings": {k: round(v, 2) for k, v in tr.items()}}, 12, 120):
        d.text((24, y), ln, font=fm, fill=DIM)
        y += 19
    p = out / "s6_result.png"
    img.save(p)
    return {"part": "result", "out": str(p.relative_to(REPO)), "status": res["status"]}


def _r(v: Any, n: int = 1) -> Any:
    return None if v is None else round(float(v), n)


# ------------------------------------------------------------------------------------------------------------ EGL renders
def part_candidates(run: Path, out: Path, size=(320, 240)) -> dict:
    """K candidate clips in a 4-column grid with the target sphere; selected candidate labelled."""
    from agentic_humanoids.render.core import MotionArrays, render_frames, side_by_side
    from agentic_humanoids.schemas import load_npz

    req, rr, gdir = api1_call(run)
    res = rr["result"]
    sel = res.get("selected_index")
    info = {int(c["index"]): c for c in res.get("candidates") or []}
    files = sorted(gdir.glob("call*_cand_*.npz"), key=lambda f: int(f.stem.split("_")[-1]))
    tgt = [float(v) for v in req["target"]["position"]]
    sphere = {"name": "target", "type": "sphere", "size": [0.035], "rgba": [0.9, 0.1, 0.1, 1.0], "pos": tgt}
    clips, titles = [], []
    for fpath in files:
        i = int(fpath.stem.split("_")[-1])
        m = load_npz(fpath)
        c = info.get(i, {})
        pre = (c.get("metrics") or {}).get("contact_error_pre_ik_m")
        sc = c.get("score")
        lab = f"#{i}{' SELECTED' if i == sel else ''}  pre-IK {1000 * pre:.0f} mm" if pre is not None else f"#{i}"
        if sc is not None:
            lab += f"  score {sc:.2f}"
        if not c.get("valid", True):
            lab += "  (gated)"
        ma = MotionArrays(m.q, m.root_pos, m.root_quat, float(m.fps))
        cam = {"track": False, "distance": 1.9, "azimuth": 300.0, "elevation": -10.0, "lookat_z": 0.9}
        fr, fps = render_frames(ma, scene_objects=[sphere], label=lab, fps_out=25, size=size, camera=cam, lookat=[0.12, -0.15, 0.9])
        clips.append(fr)
        titles.append(lab)
    n = max(len(c) for c in clips)
    clips = [np.concatenate([c, np.repeat(c[-1:], n - len(c), 0)]) if len(c) < n else c for c in clips]
    rows = [np.concatenate(clips[r * 4:(r + 1) * 4] + [np.zeros_like(clips[0])] * (4 - len(clips[r * 4:(r + 1) * 4])), axis=2)
            for r in range((len(clips) + 3) // 4)]  # fmt: skip
    grid = np.concatenate(rows, axis=1)
    p = out / "s4_candidates.mp4"
    side_by_side([grid], str(p), 25)
    return {"part": "candidates", "out": str(p.relative_to(REPO)), "n": len(clips), "frames": int(n)}


def _button_objects(face, yaw):
    """Wall + cap render objects (``scripts/orchestrator/render_press_clip.button_objects``)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("render_press_clip", REPO / "scripts/orchestrator/render_press_clip.py")
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod.button_objects(np.asarray(face, float), float(yaw))


def part_ik(run: Path, out: Path, size=(560, 420)) -> dict:
    """Left: API-1's selected clip as generated (nominal standing frame; red sphere = the hand hint sent to API-1). Right: the
    executed reach reference after re-grounding (measured pelvis frame) + target-correcting arm IK + press stroke (world, button)."""
    from agentic_humanoids.render.core import MotionArrays, render_frames, side_by_side
    from agentic_humanoids.schemas import load_npz

    req, rr, gdir = api1_call(run)
    sel_files = sorted(gdir.glob("call*_motion.npz"))
    ad = attempt_dir(run)
    sd = ad / "step0_press_button"
    z = np.load(sd / "telemetry.npz", allow_pickle=False)
    face, yaw = np.asarray(z["button_pos"], float), float(z["button_yaw"])
    plan = load_json(sd / "plan.json")
    a = load_npz(sel_files[-1])
    b = load_npz(sd / "motion_reach.npz")
    tgt = [float(v) for v in req["target"]["position"]]
    sphere = {"name": "target", "type": "sphere", "size": [0.03], "rgba": [0.9, 0.1, 0.1, 1.0], "pos": tgt}
    cam = {"track": False, "distance": 2.0, "azimuth": 300.0, "elevation": -10.0, "lookat_z": 0.9}
    fa, fps = render_frames(MotionArrays(a.q, a.root_pos, a.root_quat, float(a.fps)), scene_objects=[sphere], size=size, fps_out=25,
                            label="API-1 output (best of 8, after API-1's own IK): hand meets its hint (red), nominal standing frame",
                            camera=cam, lookat=[0.12, -0.15, 0.9])  # fmt: skip
    pel = np.asarray(plan["pelvis_pos"], float)
    fb, _ = render_frames(MotionArrays(b.q, b.root_pos, b.root_quat, float(b.fps)), scene_objects=_button_objects(face, yaw), size=size,
                          fps_out=25, label=(f"at the measured pelvis: {plan.get('pre_ik_error_mm'):.1f} mm off -> arm IK + press stroke -> "
                                             f"{plan.get('predicted_error_mm'):.1f} mm predicted"),
                          camera=cam, lookat=[(float(pel[0]) + float(face[0])) / 2 - 0.1, (float(pel[1]) + float(face[1])) / 2, 0.9])  # fmt: skip
    n = max(len(fa), len(fb))
    pad = lambda c: np.concatenate([c, np.repeat(c[-1:], n - len(c), 0)]) if len(c) < n else c  # noqa: E731
    p = out / "s4_ik.mp4"
    side_by_side([pad(fa), pad(fb)], str(p), 25)
    return {"part": "ik", "out": str(p.relative_to(REPO)), "frames": int(n)}


def part_execution(run: Path, out: Path, size=(960, 540)) -> dict:
    """Whole executed episode from telemetry: robot = measured state, green ghost = SONIC's reference joints placed at the
    measured root (shows joint tracking), button cap displaced by the recorded travel, travel bar, segment label."""
    from agentic_humanoids.render.core import MotionArrays, render_frames, side_by_side

    ad = attempt_dir(run)
    sd = ad / "step0_press_button"
    z = np.load(sd / "telemetry.npz", allow_pickle=False)
    res = load_json(sd / "result.json")
    appr = load_json(sd / "approach.json")
    t = np.asarray(z["time_s"], float)
    t = t - t[0]
    ex = MotionArrays(z["q"], z["root_pos"], z["root_quat"], fps=0.0, t=t)
    gh = MotionArrays(np.asarray(z["q_ref"], float), z["root_pos"], z["root_quat"], fps=0.0, t=t)
    face, yaw = np.asarray(z["button_pos"], float), float(z["button_yaw"])
    travel = np.asarray(z["button_travel"], float)
    seg_names = {}
    for a in appr:
        if isinstance(a, dict) and a.get("segment"):
            seg_names[int(a["segment"]["start_step"])] = a["segment"]["name"]
    s = res["provenance"]["extra"].get("segment") or {}
    if s:
        seg_names[int(s["start_step"])] = s["name"]
    ok = res["metrics"].get("success")
    lab = f"SONIC in Isaac Lab (replay of recorded states): {'PRESSED' if ok else 'missed'}, cap travel {1000 * travel.max():.1f} mm"
    cam = {"track": True, "distance": 3.0, "azimuth": 300.0, "elevation": -15.0, "lookat_z": 0.9, "smooth_s": 0.6}
    frames, fps = render_frames(ex, gh, scene_objects=_button_objects(face, yaw), object_travel={"button": travel}, label=lab,
                                bar=(np.clip(travel / 0.01, 0, 1), "button travel (10 mm = full)"), size=size, fps_out=25, camera=cam)  # fmt: skip
    # segment caption per output frame (approach0 / approach1 / reach / hold)
    from PIL import Image, ImageDraw

    steps = np.asarray(z["step"], int)
    t_out = np.linspace(0, t[-1], len(frames))
    starts = sorted(seg_names)
    f = font(22, bold=True)
    for k in range(len(frames)):
        st = int(np.interp(t_out[k], t, steps))
        name = "settle / perceive"
        for s0 in starts:
            if st >= s0:
                name = seg_names[s0]
        name = {"reach": "reach + arm servo + press"}.get(name, name.replace("approach", "approach walk "))
        im = Image.fromarray(frames[k])
        d = ImageDraw.Draw(im)
        tw = int(f.getlength(name))
        d.rectangle([size[0] - tw - 30, 8, size[0] - 8, 44], fill=(15, 20, 25))
        d.text((size[0] - tw - 20, 13), name, font=f, fill=(240, 198, 116))
        frames[k] = np.asarray(im)
    p = out / "s5_execution.mp4"
    side_by_side([frames], str(p), fps)
    return {"part": "execution", "out": str(p.relative_to(REPO)), "frames": len(frames), "fps": fps, "sim_s": round(float(t[-1]), 2),
            "segments": [seg_names[k] for k in starts]}  # fmt: skip


PARTS = {"perception": part_perception, "agent": part_agent, "ranking": part_ranking, "result": part_result,
         "candidates": part_candidates, "ik": part_ik, "execution": part_execution}  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--parts", nargs="*", default=list(PARTS))
    ap.add_argument("--no-hybrid", action="store_true")
    a = ap.parse_args(argv)
    os.environ.setdefault("MUJOCO_GL", "egl")
    run = Path(a.run) if Path(a.run).is_absolute() else REPO / a.run
    out = run / "stages"
    out.mkdir(parents=True, exist_ok=True)
    rc = 0
    for name in a.parts:
        try:
            r = PARTS[name](run, out, hybrid=not a.no_hybrid) if name == "perception" else PARTS[name](run, out)
        except Exception as e:  # noqa: BLE001 - report and continue with the other parts
            import traceback

            traceback.print_exc()
            r, rc = {"part": name, "error": f"{type(e).__name__}: {e}"}, 1
        print(json.dumps(r), flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
