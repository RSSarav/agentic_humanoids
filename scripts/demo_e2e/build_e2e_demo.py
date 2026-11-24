#!/usr/bin/env python3
"""Build the end-to-end presentation video ``internal/results/demo_e2e.mp4`` from a storyboard YAML (``configs/demo_e2e.yaml``).

Reuses demo v1's builder (``scripts/demo/build_demo.py``: Pillow text layout, ffmpeg overlay/trim filters, H.264 encode, number
provenance checks, contact sheet) and adds what the end-to-end story needs:

* ``image`` segments: a still (PNG) in the same header / numbers / footer layout as a clip;
* ``diagram`` segments: the pipeline architecture drawn from the storyboard's ``diagram`` block (boxes, arrows, phase bands);
* a ``command`` line on every stage segment (the shell command that produced it, monospace, in the header);
* ``{run}`` in any ``source`` / ``clip.path`` / ``image`` = the fresh run directory (``run_dir`` in the YAML or ``--run``),
  so every number of the fresh run is READ from that run's JSON files at build time (``fields``), never typed in.

Run (sonic env, CPU only, about 2-3 min):
    .envs/sonic/bin/python scripts/demo_e2e/build_e2e_demo.py                         # -> internal/results/demo_e2e.mp4
    .envs/sonic/bin/python scripts/demo_e2e/build_e2e_demo.py --check                 # storyboard + provenance only
    .envs/sonic/bin/python scripts/demo_e2e/build_e2e_demo.py --plan                  # timeline JSON
    .envs/sonic/bin/python scripts/demo_e2e/build_e2e_demo.py --run runs/demo/e2e/<stamp>
Output (last stdout line, JSON):
    {"video": "internal/results/demo_e2e.mp4", "duration_s": 231.6, "mb": 14.2, "segments": 24, "checks": {"h264": true, ...}}
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import sys
import textwrap
from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("ah_build_demo", REPO / "scripts/demo/build_demo.py")
bd = importlib.util.module_from_spec(_spec)  # type: ignore[arg-type]
_spec.loader.exec_module(bd)  # type: ignore[union-attr]

KINDS = ("card", "clip", "image", "diagram")
MAX_MB = 60


# ------------------------------------------------------------------------------------------------------------- storyboard
def substitute_run(obj: Any, run: str) -> Any:
    """Replace ``{run}`` in every string of a nested storyboard (texts keep their own ``{field}`` placeholders).

    >>> substitute_run({"a": ["{run}/summary.json", {"source": "{run}/x.json", "text": "{s} ok"}]}, "runs/demo/e2e/T1")
    {'a': ['runs/demo/e2e/T1/summary.json', {'source': 'runs/demo/e2e/T1/x.json', 'text': '{s} ok'}]}
    """
    if isinstance(obj, str):
        return obj.replace("{run}", run)
    if isinstance(obj, list):
        return [substitute_run(v, run) for v in obj]
    if isinstance(obj, dict):
        return {k: substitute_run(v, run) for k, v in obj.items()}
    return obj


def validate_storyboard(sb: dict) -> list[str]:
    """Schema problems of an end-to-end storyboard (empty list = valid). Same rules as demo v1 plus: kinds image/diagram,
    ``max_mb`` <= 60, every ``stage`` segment names its ``module`` and ``command``.

    >>> ok = {"schema": "demo_e2e/1", "name": "x", "disclosure": "sim only", "run_dir": "runs/demo/e2e/T",
    ...       "output": {"video": "a.mp4", "width": 1280, "height": 720, "fps": 25, "max_mb": 60},
    ...       "segments": [{"id": "t", "kind": "card", "title": "T", "duration_s": 3},
    ...                    {"id": "p", "kind": "image", "title": "P", "image": "{run}/p.png", "duration_s": 4, "stage": 2,
    ...                     "module": "perception", "command": "run_e2e.sh 3"}]}
    >>> validate_storyboard(ok)
    []
    >>> bad = copy.deepcopy(ok); bad["output"]["max_mb"] = 80; _ = bad["segments"][1].pop("command")
    >>> validate_storyboard(bad)
    ['output.max_mb above 60', 'p: stage segment needs module and command']
    """
    errs: list[str] = []
    if sb.get("schema") != "demo_e2e/1":
        errs.append("schema must be demo_e2e/1")
    if not str(sb.get("disclosure", "")).strip():
        errs.append("disclosure text is empty")
    out = sb.get("output", {})
    for k in ("video", "width", "height", "fps", "max_mb"):
        if k not in out:
            errs.append(f"output.{k} missing")
    if out.get("width", 0) > 1280 or out.get("height", 0) > 720:
        errs.append("output larger than 1280x720")
    if out.get("max_mb", 0) > MAX_MB:
        errs.append(f"output.max_mb above {MAX_MB}")
    segs = sb.get("segments") or []
    if not segs:
        errs.append("no segments")
    ids = [s.get("id") for s in segs]
    if len(set(ids)) != len(ids):
        errs.append("duplicate segment ids")
    for s in segs:
        sid = s.get("id", "?")
        kind = s.get("kind")
        if kind not in KINDS:
            errs.append(f"{sid}: kind must be one of {KINDS}")
            continue
        if not s.get("title"):
            errs.append(f"{sid}: title missing")
        for key in ("lines", "numbers", "labels"):
            for e in s.get(key, []) or []:
                if isinstance(e, dict) and not (e.get("text") and e.get("source")):
                    errs.append(f"{sid}: {key} entry needs text and source: {e}")
                if isinstance(e, dict) and e.get("fields") and not str(e.get("source", "")).endswith(".json"):
                    errs.append(f"{sid}: fields need a .json source")
                if isinstance(e, dict) and Path(str(e.get("source", ""))).is_absolute():
                    errs.append(f"{sid}: source must be relative to the project root")
        if s.get("stage") is not None and not (s.get("module") and s.get("command")):
            errs.append(f"{sid}: stage segment needs module and command")
        if kind in ("card", "image", "diagram") and not s.get("duration_s", 0) > 0:
            errs.append(f"{sid}: {kind} needs duration_s > 0")
        if kind == "image" and not s.get("image"):
            errs.append(f"{sid}: image path missing")
        if kind == "diagram" and not sb.get("diagram"):
            errs.append(f"{sid}: diagram segment but no top-level diagram block")
        if kind == "clip":
            clip = s.get("clip") or {}
            if not clip.get("path"):
                errs.append(f"{sid}: clip.path missing")
            if not clip.get("speed", 1.0) > 0:
                errs.append(f"{sid}: clip.speed must be > 0")
            for cut in clip.get("cuts", [[0.0, None]]):
                if len(cut) != 2 or cut[0] < 0 or (cut[1] is not None and cut[1] <= cut[0]):
                    errs.append(f"{sid}: bad cut {cut}")
            if not any(isinstance(e, dict) and e.get("source") for e in s.get("numbers", []) or []):
                errs.append(f"{sid}: clip segment needs at least one sourced number line")
    return errs


def load_storyboard(path: str | Path, run: str | None = None) -> dict:
    """Load, substitute ``{run}`` and validate a storyboard; raises ``ValueError`` listing every problem.

    >>> sb = load_storyboard(REPO / "configs/demo_e2e.yaml")
    >>> sb["name"], sb["segments"][0]["kind"], "{run}" in json.dumps(sb)
    ('demo_e2e', 'card', False)
    """
    raw = yaml.safe_load(Path(path).read_text())
    run_dir = run or raw.get("run_dir", "")
    sb = substitute_run(raw, run_dir.rstrip("/"))
    sb["run_dir"] = run_dir
    errs = validate_storyboard(sb)
    if errs:
        raise ValueError("invalid storyboard:\n  " + "\n  ".join(errs))
    return sb


def total_planned_s(sb: dict, clip_durations: dict[str, float]) -> float:
    """Planned video length: card/image/diagram ``duration_s`` + clip durations (``clip_durations[id]``).

    >>> total_planned_s({"segments": [{"id": "a", "kind": "card", "duration_s": 5}, {"id": "b", "kind": "clip"}]}, {"b": 7.5})
    12.5
    """
    return round(sum(clip_durations[s["id"]] if s["kind"] == "clip" else float(s["duration_s"]) for s in sb["segments"]), 3)


# ------------------------------------------------------------------------------------------------------------------ paint
class E2EPainter(bd.Painter):
    """demo v1's painter + a monospace ``command`` line in the header, a stage chip, still images and the diagram.

    >>> p = E2EPainter({"fonts": ["DejaVuSans.ttf"], "fonts_bold": ["DejaVuSans-Bold.ttf"]}, 1280, 720)
    >>> img, box = p.clip_background({"title": "T", "command": "echo hi", "numbers": ["n"]}, (640, 480), "sim only")
    >>> img.size, box[2] <= 1280
    ((1280, 720), True)
    """

    def __init__(self, style: dict, width: int, height: int):
        super().__init__(style, width, height)
        self.mono = self._font(["DejaVuSansMono.ttf", "LiberationMono-Regular.ttf"], int(self.s.get("mono_px", 15)))
        self.mono_lh = int(self.s.get("mono_px", 15) * 1.35)

    def _cmd_rows(self, seg: dict) -> list[str]:
        cmd = seg.get("command")
        if not cmd:
            return []
        rows, cur = [], "$ "
        for tok in " ".join(str(cmd).split()).split(" "):
            trial = (cur + " " + tok) if cur.strip() != "$" else cur + tok
            if self.mono.getlength(trial) > self.w - 2 * self.m - 20 and cur.strip() != "$":
                rows.append(cur)
                cur = "    " + tok
            else:
                cur = trial
        return rows + [cur]

    def clip_background(self, seg: dict, src_wh: tuple[int, int], disclosure: str, root: Path = REPO):
        """Background with header (stage chip, title, subtitle, command), labels, numbers, footer; returns (image, box)."""
        from PIL import ImageDraw

        seg2 = dict(seg)
        stage = seg.get("stage")
        if stage is not None:
            seg2["title"] = f"Stage {stage} of 6 · {seg['title']}"
        if seg.get("module"):
            seg2["subtitle"] = f"[{seg['module']}]" + (f" {seg['subtitle']}" if seg.get("subtitle") else "")
        cmd = self._cmd_rows(seg)
        if not cmd:
            return super().clip_background(seg2, src_wh, disclosure, root)
        # reserve blank header rows for the command (monospace), then draw it into them
        n_blank = max(1, -(-(len(cmd) * self.mono_lh + 4) // self._lh("subtitle")))
        img, box = self._with_blank_rows(seg2, src_wh, disclosure, root, n_blank)
        d = ImageDraw.Draw(img)
        head_rows = self._block([(seg2["title"], "title", "accent")] + ([(seg2["subtitle"], "subtitle", "fg")] if seg2.get("subtitle") else []),
                                self.w - 2 * self.m)  # fmt: skip
        y = self.m // 2 + sum(self._lh(k) for _, k, _ in head_rows) + 2
        for r in cmd:
            d.text((self.m, y), r, font=self.mono, fill=self.s.get("cmd", "#f0c674"))
            y += self.mono_lh
        return img, box

    def _with_blank_rows(self, seg: dict, src_wh, disclosure: str, root: Path, n_blank: int):
        """Run the parent's layout with ``n_blank`` empty subtitle rows (space for the command)."""
        orig = self._block

        def block(items, width):
            rows = orig(items, width)
            if items and items[0][1] == "title":
                rows = rows + [("", "subtitle", "fg")] * n_blank
            return rows

        self._block = block  # type: ignore[method-assign]
        try:
            return super().clip_background(seg, src_wh, disclosure, root)
        finally:
            self._block = orig  # type: ignore[method-assign]

    def card(self, seg: dict, disclosure: str, root: Path = REPO):
        """demo v1 card + the command line (if any) under the bullets."""
        from PIL import ImageDraw

        if seg.get("module"):
            seg = dict(seg, subtitle=f"[{seg['module']}]" + (f" {seg['subtitle']}" if seg.get("subtitle") else ""))
        img = super().card(seg, disclosure, root)
        cmd = self._cmd_rows(seg)
        if cmd:
            d = ImageDraw.Draw(img)
            foot = self._footer([e["source"] for e in seg.get("lines", []) if isinstance(e, dict)], disclosure)
            y = self.h - self.m - sum(self._lh(k) for _, k, _ in foot) - len(cmd) * self.mono_lh - 14
            for r in cmd:
                d.text((80, y), r, font=self.mono, fill=self.s.get("cmd", "#f0c674"))
                y += self.mono_lh
        return img

    def diagram(self, seg: dict, dg: dict, disclosure: str):
        """Architecture diagram: phase bands, module boxes (label + API/sub-label), arrows between consecutive boxes and
        any extra ``edges``. Coordinates in ``dg["boxes"]`` are fractions of the drawing area.

        >>> p = E2EPainter({}, 640, 360)
        >>> dg = {"boxes": [{"id": "a", "label": "A", "xy": [0.05, 0.3], "wh": [0.2, 0.2]},
        ...                 {"id": "b", "label": "B", "xy": [0.6, 0.3], "wh": [0.2, 0.2]}], "edges": [["a", "b"]]}
        >>> p.diagram({"title": "Arch"}, dg, "sim only").size
        (640, 360)
        """
        from PIL import Image, ImageDraw

        img = Image.new("RGB", (self.w, self.h), self.s["bg"])
        d = ImageDraw.Draw(img)
        head = self._block([(seg["title"], "title", "accent")] + ([(seg["subtitle"], "subtitle", "fg")] if seg.get("subtitle") else []),
                           self.w - 2 * self.m)  # fmt: skip
        head_h = self.m // 2 + sum(self._lh(k) for _, k, _ in head) + 6
        d.rectangle([0, 0, self.w, head_h], fill=self.s["panel"])
        self._draw(d, head, self.m, self.m // 2)
        foot = self._footer([], disclosure)
        foot_h = sum(self._lh(k) for _, k, _ in foot) + self.m // 2
        self._draw(d, foot, self.m, self.h - foot_h)
        x0, y0, W, H = self.m, head_h + 10, self.w - 2 * self.m, self.h - head_h - foot_h - 20

        def R(xy, wh):
            return [x0 + xy[0] * W, y0 + xy[1] * H, x0 + (xy[0] + wh[0]) * W, y0 + (xy[1] + wh[1]) * H]

        for band in dg.get("bands", []):
            r = R(band["xy"], band["wh"])
            d.rounded_rectangle(r, radius=12, outline=band.get("color", "#2d3b4a"), width=2, fill=band.get("fill", None))
            d.text((r[0] + 10, r[1] + 6), band["label"], font=self.f["small"], fill=band.get("color", self.s["dim"]))
        boxes = {b["id"]: b for b in dg.get("boxes", [])}
        rects = {}
        for b in dg.get("boxes", []):
            r = R(b["xy"], b["wh"])
            rects[b["id"]] = r
            d.rounded_rectangle(r, radius=8, fill=b.get("fill", self.s["panel"]), outline=b.get("color", self.s["accent"]), width=2)
            lines = [(b["label"], "text", "fg")] + ([(b["sub"], "small", "dim")] if b.get("sub") else [])
            rows = self._block(lines, int(r[2] - r[0] - 12))
            th = sum(self._lh(k) for _, k, _ in rows)
            yy = (r[1] + r[3]) / 2 - th / 2
            for t, k, c in rows:
                tw = self.f[k].getlength(t)
                d.text(((r[0] + r[2]) / 2 - tw / 2, yy), t, font=self.f[k], fill=self.s.get(c, c))
                yy += self._lh(k)
        edges = dg.get("edges")
        if edges is None:
            ids = [b["id"] for b in dg.get("boxes", [])]
            edges = [[a, b] for a, b in zip(ids, ids[1:])]
        for e in edges:
            a, b = rects[e[0]], rects[e[1]]
            self._arrow(d, a, b, e[2] if len(e) > 2 else None)
        del boxes
        return img

    def _arrow(self, d, a, b, label: str | None) -> None:
        ax, ay = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
        bx, by = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        if abs(bx - ax) >= abs(by - ay):  # horizontal: right edge -> left edge
            p, q = ((a[2], ay), (b[0], by)) if bx > ax else ((a[0], ay), (b[2], by))
        else:  # vertical: bottom -> top
            p, q = ((ax, a[3]), (bx, b[1])) if by > ay else ((ax, a[1]), (bx, b[3]))
        col = self.s["dim"]
        d.line([p, q], fill=col, width=3)
        import math

        ang = math.atan2(q[1] - p[1], q[0] - p[0])
        h = 11
        pts = [q, (q[0] - h * math.cos(ang - 0.45), q[1] - h * math.sin(ang - 0.45)),
               (q[0] - h * math.cos(ang + 0.45), q[1] - h * math.sin(ang + 0.45))]  # fmt: skip
        d.polygon(pts, fill=col)
        if label:
            d.text(((p[0] + q[0]) / 2 + 4, (p[1] + q[1]) / 2 - 16), label, font=self.f["small"], fill=self.s["dim"])


# ------------------------------------------------------------------------------------------------------------------ build
def plan(sb: dict, root: Path = REPO, probe=None) -> list[dict]:
    """Timeline (one dict per segment) incl. still images and diagrams.

    >>> fake = lambda p: {"duration": 10.0, "width": 640, "height": 480, "fps": 25.0}
    >>> sb = {"segments": [{"id": "t", "kind": "card", "title": "T", "duration_s": 5},
    ...     {"id": "d", "kind": "diagram", "title": "D", "duration_s": 6},
    ...     {"id": "c", "kind": "clip", "title": "C", "clip": {"path": "internal/results/phase2_M2E_completed.mp4", "speed": 2.0}}]}
    >>> [(s["id"], s["start_s"], s["duration_s"]) for s in plan(sb, probe=fake)]
    [('t', 0.0, 5.0), ('d', 5.0, 6.0), ('c', 11.0, 5.0)]
    """
    probe = probe or bd.probe_video
    t, out = 0.0, []
    for seg in sb["segments"]:
        row = {"id": seg["id"], "kind": seg["kind"], "start_s": round(t, 3)}
        if seg["kind"] == "clip":
            path, which = bd.resolve_clip(seg["clip"], root)
            info = probe(path)
            row.update(clip=str(path.relative_to(root)), clip_used=which, clip_probe=info,
                       duration_s=bd.clip_duration(seg["clip"], info["duration"]))  # fmt: skip
        else:
            row["duration_s"] = float(seg["duration_s"])
            if seg["kind"] == "image":
                row["image"] = seg["image"]
        t += row["duration_s"]
        out.append(row)
    return out


def _image_size(path: Path) -> tuple[int, int]:
    from PIL import Image

    with Image.open(path) as im:
        return im.size


def build(sb: dict, root: Path = REPO, stills: bool = True) -> dict:
    """Render every segment, concatenate, check, write the manifest; returns the summary (see module docstring).

    Example (writes ``internal/results/demo_e2e.mp4`` + ``.manifest.json``):
        >>> build(load_storyboard(REPO / "configs/demo_e2e.yaml"))["checks"]["h264"]   # doctest: +SKIP
        True
    """
    out = sb["output"]
    ff = bd.find_ffmpeg()
    work = root / out.get("work_dir", "runs/demo/e2e_build")
    work.mkdir(parents=True, exist_ok=True)
    log = work / "ffmpeg.log"
    log.write_text("")
    painter = E2EPainter(sb.get("style", {}), out["width"], out["height"])
    fade = float(sb.get("style", {}).get("fade_s", 0.3))
    timeline = plan(sb, root, lambda p: bd.probe_video(p, ff))
    parts = []
    for seg, row in zip(sb["segments"], timeline):
        part = work / f"{len(parts):02d}_{seg['id']}.mp4"
        dur = row["duration_s"]
        vf_fade = f"fade=t=in:st=0:d={fade},fade=t=out:st={dur - fade:.3f}:d={fade},format=yuv420p"
        if seg["kind"] in ("card", "diagram"):
            png = work / f"{seg['id']}.png"
            img = painter.card(seg, sb["disclosure"], root) if seg["kind"] == "card" else painter.diagram(seg, sb["diagram"], sb["disclosure"])
            img.save(png)
            bd._run([ff, "-y", "-hide_banner", "-loop", "1", "-framerate", str(out["fps"]), "-t", str(dur), "-i", str(png),
                     "-vf", vf_fade, *bd._encode_args(out), str(part)], log)  # fmt: skip
        elif seg["kind"] == "image":
            src = root / seg["image"]
            wh = _image_size(src)
            img, (x, y, vw, vh) = painter.clip_background(seg, wh, sb["disclosure"], root)
            png = work / f"{seg['id']}_bg.png"
            img.save(png)
            row["video_box"] = [x, y, vw, vh]
            g = (f"[1:v]scale={vw}:{vh}:flags=lanczos,setsar=1[v];[0:v][v]overlay=x={x}:y={y},"
                 f"fade=t=in:st=0:d={fade},fade=t=out:st={dur - fade:.3f}:d={fade},format=yuv420p[out]")  # fmt: skip
            bd._run([ff, "-y", "-hide_banner", "-loop", "1", "-framerate", str(out["fps"]), "-t", str(dur), "-i", str(png),
                     "-loop", "1", "-framerate", str(out["fps"]), "-t", str(dur), "-i", str(src), "-filter_complex", g,
                     "-map", "[out]", "-t", str(dur), *bd._encode_args(out), str(part)], log)  # fmt: skip
            row["image_sha256"] = bd._sha256(src)
        else:
            info = row["clip_probe"]
            img, (x, y, vw, vh) = painter.clip_background(seg, (info["width"], info["height"]), sb["disclosure"], root)
            png = work / f"{seg['id']}_bg.png"
            img.save(png)
            row["video_box"] = [x, y, vw, vh]
            c = seg["clip"]
            g = bd.clip_filter(c.get("cuts", [[0.0, None]]), c.get("speed", 1.0), out["fps"], vw, vh, x, y, c.get("hold_s", 0.0), dur, fade)
            bd._run([ff, "-y", "-hide_banner", "-loop", "1", "-framerate", str(out["fps"]), "-i", str(png),
                     "-i", str(root / row["clip"]), "-filter_complex", g, "-map", "[out]", "-t", str(dur),
                     *bd._encode_args(out), str(part)], log)  # fmt: skip
            row["clip_sha256"] = bd._sha256(root / row["clip"])
        row["texts"] = bd._segment_texts(seg, sb["disclosure"], root) + ([seg["command"]] if seg.get("command") else [])
        parts.append(part)
    lst = work / "concat.txt"
    lst.write_text("".join(f"file '{p.name}'\n" for p in parts))
    video = root / out["video"]
    video.parent.mkdir(parents=True, exist_ok=True)
    bd._run([ff, "-y", "-hide_banner", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", "-movflags", "+faststart",
             str(video)], log)  # fmt: skip
    planned = round(sum(r["duration_s"] for r in timeline), 3)
    got = bd.probe_video(video, ff)
    mb = round(video.stat().st_size / 1e6, 2)
    stage_ids = sorted({s["stage"] for s in sb["segments"] if s.get("stage") is not None})
    checks = {"h264": got["codec"] == "h264", "yuv420p": got["pix_fmt"] == "yuv420p",
              "size_ok": got["width"] == out["width"] and got["height"] == out["height"],
              "duration_within_1s": abs(got["duration"] - planned) <= 1.0, "under_max_mb": mb <= out["max_mb"],
              "duration_in_range": out.get("min_s", 0) <= got["duration"] <= out.get("max_s", 1e9),
              "disclosure_on_every_segment": all(sb["disclosure"] in r["texts"] for r in timeline),
              "all_six_stages": stage_ids == [1, 2, 3, 4, 5, 6],
              "command_on_every_stage": all(s.get("command") for s in sb["segments"] if s.get("stage") is not None),
              "number_provenance": not bd.verify_numbers(sb, root)}  # fmt: skip
    if stills:
        bd.contact_sheet(video, [r["start_s"] + r["duration_s"] / 2 for r in timeline], work / "stills.png", ff, cols=4)
    manifest = {"schema": "demo_manifest/1", "name": sb["name"], "video": out["video"], "duration_s": got["duration"],
                "planned_s": planned, "mb": mb, "probe": got, "checks": checks, "run_dir": sb.get("run_dir"),
                "segments": timeline, "ffmpeg": Path(ff).name, "config": sb.get("_config_path")}  # fmt: skip
    if out.get("manifest"):
        (root / out["manifest"]).write_text(json.dumps(manifest, indent=1) + "\n")
    return {"video": out["video"], "duration_s": got["duration"], "mb": mb, "segments": len(timeline), "checks": checks}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=textwrap.dedent(__doc__ or "").splitlines()[0])
    ap.add_argument("--config", default="configs/demo_e2e.yaml")
    ap.add_argument("--run", default=None, help="fresh run dir (default: run_dir in the YAML)")
    ap.add_argument("--check", action="store_true", help="validate the storyboard and number provenance only")
    ap.add_argument("--plan", action="store_true", help="print the timeline and exit")
    ap.add_argument("--no-stills", action="store_true")
    a = ap.parse_args(argv)
    cfg = Path(a.config) if Path(a.config).is_absolute() else REPO / a.config
    sb = load_storyboard(cfg, a.run)
    sb["_config_path"] = str(cfg.relative_to(REPO)) if cfg.is_relative_to(REPO) else str(cfg)
    problems = bd.verify_numbers(sb)
    if a.check or problems:
        print(json.dumps({"config": sb["_config_path"], "run_dir": sb["run_dir"], "segments": len(sb["segments"]),
                          "provenance_problems": problems}))  # fmt: skip
        return 1 if problems else 0
    if a.plan:
        print(json.dumps(plan(sb), indent=1))
        return 0
    print(json.dumps(build(sb, stills=not a.no_stills)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
