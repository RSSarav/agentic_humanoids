#!/usr/bin/env python3
"""Assemble a demo video from EXISTING clips + title cards + measured numbers, driven by a storyboard YAML (issue 120).

No robot simulation happens here: the inputs are the per-milestone clips in ``internal/results/`` (and, optionally, a
higher-resolution MuJoCo EGL re-render of recorded telemetry made by ``scripts/demo/rerender_v1.sh``). Every measured number
in the video comes from a line with a ``source``: Markdown results files are checked token by token (every number of the
line must appear in the file), JSON run files are read through ``fields``. Text is drawn with Pillow onto background
images; ffmpeg (system binary or the sonic env's imageio-ffmpeg) scales/trims the clips, overlays them and encodes H.264.

Run (sonic env, CPU only, about a minute):
    .envs/sonic/bin/python scripts/demo/build_demo.py --config configs/demo_v1.yaml          # -> internal/results/demo_v1.mp4
    .envs/sonic/bin/python scripts/demo/build_demo.py --config configs/demo_v1.yaml --check  # config + number provenance only
    .envs/sonic/bin/python scripts/demo/build_demo.py --config configs/demo_v1.yaml --plan   # print the timeline as JSON
Output (last stdout line, JSON):
    {"video": "internal/results/demo_v1.mp4", "duration_s": 101.4, "mb": 3.1, "segments": 8, "checks": {"h264": true, ...}}
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any, Callable

import yaml

REPO = Path(__file__).resolve().parents[2]
KINDS = ("card", "clip")
_NUM = re.compile(r"(?<![\w./])\d+(?:\.\d+)?(?:/\d+)?(?![\w])(?!\.\d)(?!/\d)")


# ----------------------------------------------------------------------------------------------------------- provenance
def numeric_tokens(text: str) -> list[str]:
    """Numbers in ``text`` that stand alone; a fraction ``k/n`` is one token, digits glued to letters (``C3``, ``M2E``,
    ``bp_10``) are names, not numbers.

    >>> numeric_tokens("pressed C1 0/18, C3 15/18; drift 537.7 mm (bp_10, M2E, E1-E4)")
    ['0/18', '15/18', '537.7']
    """
    return _NUM.findall(text)


def missing_numbers(text: str, source_text: str) -> list[str]:
    """Numeric tokens of ``text`` that do not appear as numbers anywhere in ``source_text`` (empty list = all cited).

    >>> missing_numbers("C3 pressed 15/18, median 43.2 mm", "| C3 | **15/18** | 43.2 mm |")
    []
    >>> missing_numbers("C3 pressed 17/18", "| C3 | **15/18** | 17 runs |")
    ['17/18']
    """
    have = set(numeric_tokens(source_text))
    return [t for t in numeric_tokens(text) if t not in have]


def get_path(obj: Any, dotted: str) -> Any:
    """Value at a dotted path; integer parts index lists.

    >>> get_path({"decisions": [{"skill_id": "press_button"}], "m": {"err": 14.6}}, "decisions.0.skill_id")
    'press_button'
    >>> get_path({"m": {"err": 14.6}}, "m.err")
    14.6
    """
    cur = obj
    for part in dotted.split("."):
        cur = cur[int(part)] if isinstance(cur, list) else cur[part]
    return cur


def line_text(entry: str | dict, root: Path = REPO) -> str:
    """Final text of a storyboard line: a plain string, a sourced Markdown line, or a JSON line formatted from ``fields``.

    >>> line_text("Plain line, nothing measured.")
    'Plain line, nothing measured.'
    >>> import json, tempfile, pathlib
    >>> d = pathlib.Path(tempfile.mkdtemp()); _ = (d / "result.json").write_text(json.dumps({"status": "SUCCEEDED", "metrics": {"e": 14.6}}))
    >>> line_text({"text": "{s}, hand {e:.1f} mm", "source": "result.json", "fields": {"s": "status", "e": "metrics.e"}}, d)
    'SUCCEEDED, hand 14.6 mm'
    """
    if isinstance(entry, str):
        return entry
    fields = entry.get("fields")
    if not fields:
        return entry["text"]
    data = json.loads((root / entry["source"]).read_text())
    return entry["text"].format(**{k: get_path(data, p) for k, p in fields.items()})


def iter_sourced(sb: dict) -> list[tuple[str, dict]]:
    """Every sourced line of a storyboard as (segment id, entry).

    >>> iter_sourced({"segments": [{"id": "a", "lines": ["x", {"text": "1/6", "source": "f.md"}], "numbers": [], "labels": []}]})
    [('a', {'text': '1/6', 'source': 'f.md'})]
    """
    out = []
    for seg in sb["segments"]:
        for key in ("lines", "numbers", "labels"):
            out += [(seg["id"], e) for e in seg.get(key, []) or [] if isinstance(e, dict) and e.get("source")]
    return out


def verify_numbers(sb: dict, root: Path = REPO, skip_missing_runs: bool = False) -> list[str]:
    """Provenance problems of a storyboard (empty list = every shown number is traceable to its source file).

    Markdown sources: every numeric token of the line must appear in the file. JSON sources: the file must exist and every
    ``fields`` path must resolve. ``skip_missing_runs`` ignores absent JSON files under ``runs/`` (gitignored run dirs).

    >>> verify_numbers({"segments": [{"id": "a", "numbers": [{"text": "pressed 1/6", "source": "internal/results/phase2_M2E_first_sim.md"}]}]})
    []
    >>> verify_numbers({"segments": [{"id": "a", "numbers": [{"text": "pressed 4/6", "source": "internal/results/phase2_M2E_first_sim.md"}]}]})
    ["a: 'pressed 4/6' cites ['4/6'] not found in internal/results/phase2_M2E_first_sim.md"]
    """
    problems = []
    for sid, e in iter_sourced(sb):
        src = root / e["source"]
        if not src.is_file():
            if not (skip_missing_runs and e["source"].startswith("runs/")):
                problems.append(f"{sid}: source missing: {e['source']}")
            continue
        if e.get("fields"):
            try:
                line_text(e, root)
            except (KeyError, IndexError, ValueError, TypeError) as exc:
                problems.append(f"{sid}: cannot read fields of {e['source']}: {exc!r}")
        else:
            miss = missing_numbers(e["text"], src.read_text(errors="replace"))
            if miss:
                problems.append(f"{sid}: {e['text']!r} cites {miss} not found in {e['source']}")
    return problems


# ------------------------------------------------------------------------------------------------------------- storyboard
def load_storyboard(path: str | Path) -> dict:
    """Load and validate a storyboard YAML; raises ``ValueError`` listing every problem.

    >>> sb = load_storyboard(REPO / "configs/demo_v1.yaml")
    >>> sb["name"], sb["segments"][0]["kind"], len(sb["segments"]) >= 5
    ('demo_v1', 'card', True)
    """
    sb = yaml.safe_load(Path(path).read_text())
    errs = validate_storyboard(sb)
    if errs:
        raise ValueError("invalid storyboard:\n  " + "\n  ".join(errs))
    return sb


def validate_storyboard(sb: dict) -> list[str]:
    """Schema problems of a storyboard dict (empty list = valid).

    >>> validate_storyboard({"schema": "demo/1", "name": "x", "disclosure": "sim only", "output": {"video": "a.mp4",
    ...     "width": 1280, "height": 720, "fps": 25, "max_mb": 40}, "segments": [{"id": "t", "kind": "card", "title": "T", "duration_s": 3}]})
    []
    >>> validate_storyboard({"schema": "demo/1", "name": "x", "disclosure": "", "output": {"video": "a.mp4", "width": 1920,
    ...     "height": 1080, "fps": 25, "max_mb": 40}, "segments": [{"id": "c", "kind": "clip", "title": "C", "clip": {"path": "a.mp4"}}]})
    ['disclosure text is empty', 'output larger than 1280x720', 'c: clip segment needs at least one sourced number line']
    """
    errs: list[str] = []
    if sb.get("schema") != "demo/1":
        errs.append("schema must be demo/1")
    if not str(sb.get("disclosure", "")).strip():
        errs.append("disclosure text is empty")
    out = sb.get("output", {})
    for k in ("video", "width", "height", "fps", "max_mb"):
        if k not in out:
            errs.append(f"output.{k} missing")
    if out.get("width", 0) > 1280 or out.get("height", 0) > 720:
        errs.append("output larger than 1280x720")
    if out.get("max_mb", 0) > 40:
        errs.append("output.max_mb above 40")
    segs = sb.get("segments") or []
    if not segs:
        errs.append("no segments")
    ids = [s.get("id") for s in segs]
    if len(set(ids)) != len(ids):
        errs.append("duplicate segment ids")
    for s in segs:
        sid = s.get("id", "?")
        if s.get("kind") not in KINDS:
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
        if s["kind"] == "card":
            if not s.get("duration_s", 0) > 0:
                errs.append(f"{sid}: card needs duration_s > 0")
            continue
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


def resolve_clip(clip: dict, root: Path = REPO) -> tuple[Path, str]:
    """Clip file to use and which one it is (``path`` if it exists, else ``fallback``).

    >>> p, which = resolve_clip({"path": "runs/does/not/exist.mp4", "fallback": "internal/results/phase2_M2E_completed.mp4"})
    >>> p.name, which
    ('phase2_M2E_completed.mp4', 'fallback')
    """
    p = root / clip["path"]
    if p.is_file():
        return p, "path"
    fb = clip.get("fallback")
    if fb and (root / fb).is_file():
        return root / fb, "fallback"
    raise FileNotFoundError(f"clip not found: {clip['path']} (fallback {fb})")


def clip_duration(clip: dict, src_duration: float) -> float:
    """Seconds a clip segment lasts in the output: sum of cuts / speed + hold.

    >>> clip_duration({"cuts": [[0.0, 7.5], [15.3, 28.0]], "speed": 1.25}, 64.84)
    16.16
    >>> clip_duration({"cuts": [[0.0, None]], "speed": 1.0, "hold_s": 1.5}, 12.05)
    13.55
    """
    total = sum(min(b if b is not None else src_duration, src_duration) - a for a, b in clip.get("cuts", [[0.0, None]]))
    return round(total / clip.get("speed", 1.0) + clip.get("hold_s", 0.0), 3)


def fit_box(src_w: int, src_h: int, box_w: int, box_h: int) -> tuple[int, int]:
    """Largest even-sized (w, h) with the source aspect ratio that fits in the box.

    >>> fit_box(640, 240, 1240, 440)
    (1172, 440)
    >>> fit_box(320, 240, 1240, 440)
    (586, 440)
    """
    s = min(box_w / src_w, box_h / src_h)
    return int(src_w * s) // 2 * 2, int(src_h * s) // 2 * 2


# ----------------------------------------------------------------------------------------------------------------- ffmpeg
def find_ffmpeg() -> str:
    """ffmpeg binary: ``$AH_FFMPEG``, then ``ffmpeg`` on PATH, then imageio-ffmpeg's bundled binary.

    Example:
        >>> Path(find_ffmpeg()).name.startswith("ffmpeg")   # doctest: +SKIP
        True
    """
    if os.environ.get("AH_FFMPEG"):
        return os.environ["AH_FFMPEG"]
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg  # sonic / trajgen env

    return imageio_ffmpeg.get_ffmpeg_exe()


def parse_probe(stderr: str) -> dict:
    """Parse ``ffmpeg -i <file>`` stderr into duration, size, fps, codec and pixel format.

    >>> parse_probe("  Duration: 00:00:12.05, start: 0.000000, bitrate: 54 kb/s\\n"
    ...   "  Stream #0:0[0x1](und): Video: h264 (High) (avc1 / 0x31637661), yuv420p(progressive), 640x240, 51 kb/s, 20 fps, 20 tbr")
    {'duration': 12.05, 'codec': 'h264', 'pix_fmt': 'yuv420p', 'width': 640, 'height': 240, 'fps': 20.0}
    """
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", stderr)
    dur = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)) if m else 0.0
    v = re.search(r"Video: (\w+)[^,]*, (\w+)[^,]*(?:\([^)]*\))?, (\d+)x(\d+)", stderr)
    f = re.search(r"([\d.]+) fps", stderr)
    return {"duration": round(dur, 3), "codec": v.group(1) if v else None, "pix_fmt": v.group(2) if v else None,
            "width": int(v.group(3)) if v else 0, "height": int(v.group(4)) if v else 0, "fps": float(f.group(1)) if f else 0.0}  # fmt: skip


def probe_video(path: str | Path, ffmpeg: str | None = None) -> dict:
    """Probe a video with ffmpeg (no ffprobe needed).

    Example:
        >>> probe_video(REPO / "internal/results/phase2_M2E_completed.mp4")["width"]   # doctest: +SKIP
        640
    """
    r = subprocess.run([ffmpeg or find_ffmpeg(), "-hide_banner", "-i", str(path)], capture_output=True, text=True)
    return parse_probe(r.stderr)


def clip_filter(cuts: list, speed: float, fps: int, vw: int, vh: int, x: int, y: int, hold: float, dur: float,
                fade: float) -> str:  # fmt: skip
    """ffmpeg filter graph: input 0 = looped background image, input 1 = the clip; output label ``[out]``.

    >>> g = clip_filter([[0, 7.5], [15.3, None]], 1.25, 25, 586, 440, 347, 120, 0.0, 16.0, 0.3)
    >>> "split=2" in g and "trim=start=0:end=7.5," in g and "trim=start=15.3,setpts" in g and "overlay=x=347:y=120" in g
    True
    """
    n = len(cuts)
    parts = [f"[1:v]split={n}" + "".join(f"[s{i}]" for i in range(n)) if n > 1 else "[1:v]null[s0]"]
    for i, (a, b) in enumerate(cuts):
        end = f":end={b}" if b is not None else ""
        parts.append(f"[s{i}]trim=start={a}{end},setpts=PTS-STARTPTS[c{i}]")
    parts.append("".join(f"[c{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=0[cc]")
    hold_f = f",tpad=stop_mode=clone:stop_duration={hold}" if hold > 0 else ""
    parts.append(f"[cc]setpts=PTS/{speed},fps={fps},scale={vw}:{vh}:flags=lanczos,setsar=1{hold_f}[v]")
    fades = f"fade=t=in:st=0:d={fade},fade=t=out:st={max(dur - fade, 0):.3f}:d={fade}," if fade > 0 else ""
    parts.append(f"[0:v][v]overlay=x={x}:y={y}:shortest=1,{fades}format=yuv420p[out]")
    return ";".join(parts)


def _encode_args(out: dict) -> list[str]:
    return ["-c:v", "libx264", "-preset", str(out.get("preset", "medium")), "-crf", str(out.get("crf", 21)),
            "-pix_fmt", "yuv420p", "-r", str(out["fps"]), "-video_track_timescale", str(out["fps"] * 512),
            "-threads", str(out.get("threads", 4)),
            "-an", "-movflags", "+faststart"]  # fmt: skip


def _run(cmd: list[str], log: Path) -> None:
    with open(log, "a") as fh:
        fh.write("$ " + " ".join(cmd) + "\n")
        fh.flush()
        r = subprocess.run(cmd, stdout=fh, stderr=fh)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({r.returncode}); see {log}")


# ------------------------------------------------------------------------------------------------------------------ drawing
class Painter:
    """Pillow text layout on the output canvas (fonts and colours from the storyboard ``style``).

    >>> p = Painter({"fonts": ["DejaVuSans.ttf"], "fonts_bold": ["DejaVuSans-Bold.ttf"]}, 1280, 720)
    >>> p.card({"title": "Hello", "lines": ["one", "two"]}, "sim only").size
    (1280, 720)
    """

    DEFAULTS = {"bg": "#0f1419", "panel": "#18212b", "fg": "#e6edf3", "dim": "#8b98a5", "accent": "#4fb3ff",
                "good": "#5cd17a", "bad": "#ff6b6b", "title_px": 32, "subtitle_px": 19, "text_px": 19, "small_px": 14,
                "ctitle_px": 46, "csubtitle_px": 25, "ctext_px": 23}  # fmt: skip

    def __init__(self, style: dict, width: int, height: int):
        self.s = {**self.DEFAULTS, **(style or {})}
        self.w, self.h, self.m = width, height, 20
        self.f = {k: self._font(self.s.get("fonts_bold" if k.endswith("title") and "sub" not in k else "fonts", []),
                                self.s[f"{k}_px"])
                  for k in ("title", "subtitle", "text", "small", "ctitle", "csubtitle", "ctext")}  # fmt: skip

    @staticmethod
    def _font(names: list[str], px: int):
        from PIL import ImageFont

        for name in names:
            try:
                return ImageFont.truetype(name, px)
            except OSError:
                pass
        try:
            import matplotlib

            return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"), px)
        except (ImportError, OSError):
            return ImageFont.load_default(size=px)

    def wrap(self, text: str, font, width: int) -> list[str]:
        """Greedy word wrap to a pixel width."""
        words, lines, cur = " ".join(text.split()).split(" "), [], ""
        for w in words:
            trial = f"{cur} {w}".strip()
            if cur and font.getlength(trial) > width:
                lines.append(cur)
                cur = w
            else:
                cur = trial
        return lines + ([cur] if cur else [])

    def _block(self, items: list[tuple[str, str, str]], width: int) -> list[tuple[str, str, str]]:
        out = []
        for text, fkey, col in items:
            out += [(ln, fkey, col) for ln in self.wrap(text, self.f[fkey], width)]
        return out

    def _lh(self, fkey: str) -> int:
        return int(self.s[f"{fkey}_px"] * 1.35)

    def _draw(self, draw, rows, x: int, y: int) -> int:
        for text, fkey, col in rows:
            draw.text((x, y), text, font=self.f[fkey], fill=self.s.get(col, col))
            y += self._lh(fkey)
        return y

    def _footer(self, sources: list[str], disclosure: str) -> list[tuple[str, str, str]]:
        src = "Sources: " + ", ".join(dict.fromkeys(sources)) if sources else ""
        return self._block([(t, "small", "dim") for t in (src, disclosure) if t], self.w - 2 * self.m)

    def card(self, seg: dict, disclosure: str, root: Path = REPO):
        """Full-frame title/text card."""
        from PIL import Image, ImageDraw

        img = Image.new("RGB", (self.w, self.h), self.s["bg"])
        d = ImageDraw.Draw(img)
        tw = self.w - 160
        rows = self._block([(seg["title"], "ctitle", "accent")], tw)
        if seg.get("subtitle"):
            rows += self._block([(seg["subtitle"], "csubtitle", "dim")], tw)
        body = self._block([("• " + line_text(e, root), "ctext", e.get("color", "fg") if isinstance(e, dict) else "fg")
                            for e in seg.get("lines", [])], tw)  # fmt: skip
        foot = self._footer([e["source"] for e in seg.get("lines", []) if isinstance(e, dict)], disclosure)
        gap = 10  # extra space before each bullet (wrapped continuation lines get none)
        hb = sum(self._lh(k) for _, k, _ in rows) + 24 + sum(self._lh(k) + gap * r.startswith("• ") for r, k, _ in body)
        y = max(40, (self.h - hb) // 2 - 30)
        y = self._draw(d, rows, 80, y) + 24
        for r in body:
            y = self._draw(d, [r], 80, y + gap * r[0].startswith("• "))
        fy = self.h - self.m - sum(self._lh(k) for _, k, _ in foot)
        self._draw(d, foot, self.m, fy)
        return img

    def clip_background(self, seg: dict, src_wh: tuple[int, int], disclosure: str, root: Path = REPO):
        """Background with header, labels, numbers and footer; returns (image, (x, y, w, h) of the video box)."""
        from PIL import Image, ImageDraw

        img = Image.new("RGB", (self.w, self.h), self.s["bg"])
        d = ImageDraw.Draw(img)
        tw = self.w - 2 * self.m
        head = self._block([(seg["title"], "title", "accent")] + ([(seg["subtitle"], "subtitle", "fg")] if seg.get("subtitle") else []), tw)  # fmt: skip
        nums = self._block([("• " + line_text(e, root), "text", e.get("color", "fg") if isinstance(e, dict) else "fg")
                            for e in seg.get("numbers", [])], tw)  # fmt: skip
        extra = seg.get("disclosure_extra", "")
        srcs = [e["source"] for k in ("numbers", "labels") for e in seg.get(k, []) or [] if isinstance(e, dict)]
        foot = self._footer(srcs, f"{disclosure} {extra}".strip())
        head_h = self.m // 2 + sum(self._lh(k) for _, k, _ in head) + 6
        num_h = sum(self._lh(k) for _, k, _ in nums) + 8
        foot_h = sum(self._lh(k) for _, k, _ in foot) + self.m // 2
        d.rectangle([0, 0, self.w, head_h], fill=self.s["panel"])
        self._draw(d, head, self.m, self.m // 2)
        labs = [(line_text(e, root), e) for e in seg.get("labels", []) or []]
        f, n_lines, lab_rows = self.f["text"], 1, []
        for _ in range(3):  # labels wrap to their share of the video width; the box shrinks when they need more lines
            lab_h = (self._lh("text") * n_lines + 4) if labs else 0
            box_h = self.h - head_h - lab_h - num_h - foot_h - 12
            vw, vh = fit_box(src_wh[0], src_wh[1], tw, box_h)
            lab_rows = [self.wrap(t, f, vw / max(len(labs), 1) - 16) for t, _ in labs]
            if max((len(r) for r in lab_rows), default=1) <= n_lines:
                break
            n_lines = max(len(r) for r in lab_rows)
        vx, vy = (self.w - vw) // 2 // 2 * 2, (head_h + lab_h + 6 + (box_h - vh) // 2) // 2 * 2
        for (_, lab), rows in zip(labs, lab_rows):
            col = self.s.get(lab.get("color", "fg"), lab.get("color", "fg"))
            for i, t in enumerate(rows):
                lx = vx + lab.get("x", 0.5) * vw - f.getlength(t) / 2
                lx = min(max(lx, self.m), self.w - self.m - f.getlength(t))
                d.text((lx, vy - lab_h + i * self._lh("text")), t, font=f, fill=col)
        ny = self.h - foot_h - num_h + 4
        d.rectangle([0, ny - 6, self.w, self.h], fill=self.s["panel"])
        self._draw(d, nums, self.m, ny)
        self._draw(d, foot, self.m, self.h - foot_h)
        return img, (vx, vy, vw, vh)


# ------------------------------------------------------------------------------------------------------------------ build
def plan(sb: dict, root: Path = REPO, probe: Callable[[Path], dict] | None = None) -> list[dict]:
    """Timeline: one dict per segment with the resolved clip, its probe and the planned duration.

    >>> fake = lambda p: {"duration": 12.05, "width": 640, "height": 240, "fps": 20.0}
    >>> sb = {"segments": [{"id": "t", "kind": "card", "title": "T", "duration_s": 5},
    ...     {"id": "c", "kind": "clip", "title": "C", "clip": {"path": "internal/results/phase2_M2E_completed.mp4", "hold_s": 1.0}}]}
    >>> [(s["id"], s["duration_s"]) for s in plan(sb, probe=fake)]
    [('t', 5.0), ('c', 13.05)]
    """
    probe = probe or probe_video
    t, out = 0.0, []
    for seg in sb["segments"]:
        row = {"id": seg["id"], "kind": seg["kind"], "start_s": round(t, 3)}
        if seg["kind"] == "card":
            row["duration_s"] = float(seg["duration_s"])
        else:
            path, which = resolve_clip(seg["clip"], root)
            info = probe(path)
            row.update(clip=str(path.relative_to(root)), clip_used=which, clip_probe=info,
                       duration_s=clip_duration(seg["clip"], info["duration"]))  # fmt: skip
        t += row["duration_s"]
        out.append(row)
    return out


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def build(sb: dict, root: Path = REPO, stills: bool = True) -> dict:
    """Render every segment, concatenate, check the result and write the manifest; returns the manifest summary.

    Example (writes ``internal/results/demo_v1.mp4`` and ``.manifest.json``):
        >>> build(load_storyboard(REPO / "configs/demo_v1.yaml"))["checks"]["h264"]   # doctest: +SKIP
        True
    """
    out = sb["output"]
    ff = find_ffmpeg()
    work = root / out.get("work_dir", "runs/demo/build")
    work.mkdir(parents=True, exist_ok=True)
    log = work / "ffmpeg.log"
    log.write_text("")
    painter = Painter(sb.get("style", {}), out["width"], out["height"])
    fade = float(sb.get("style", {}).get("fade_s", 0.3))
    timeline = plan(sb, root, lambda p: probe_video(p, ff))
    parts = []
    for seg, row in zip(sb["segments"], timeline):
        part = work / f"{len(parts):02d}_{seg['id']}.mp4"
        dur = row["duration_s"]
        if seg["kind"] == "card":
            png = work / f"{seg['id']}.png"
            painter.card(seg, sb["disclosure"], root).save(png)
            vf = f"fade=t=in:st=0:d={fade},fade=t=out:st={dur - fade:.3f}:d={fade},format=yuv420p"
            _run([ff, "-y", "-hide_banner", "-loop", "1", "-framerate", str(out["fps"]), "-t", str(dur), "-i", str(png),
                  "-vf", vf, *_encode_args(out), str(part)], log)  # fmt: skip
        else:
            info = row["clip_probe"]
            img, (x, y, vw, vh) = painter.clip_background(seg, (info["width"], info["height"]), sb["disclosure"], root)
            png = work / f"{seg['id']}_bg.png"
            img.save(png)
            row["video_box"] = [x, y, vw, vh]
            c = seg["clip"]
            g = clip_filter(c.get("cuts", [[0.0, None]]), c.get("speed", 1.0), out["fps"], vw, vh, x, y,
                            c.get("hold_s", 0.0), dur, fade)  # fmt: skip
            _run([ff, "-y", "-hide_banner", "-loop", "1", "-framerate", str(out["fps"]), "-i", str(png),
                  "-i", str(root / row["clip"]), "-filter_complex", g, "-map", "[out]", "-t", str(dur),
                  *_encode_args(out), str(part)], log)  # fmt: skip
            row["clip_sha256"] = _sha256(root / row["clip"])
        row["texts"] = _segment_texts(seg, sb["disclosure"], root)
        parts.append(part)
    lst = work / "concat.txt"
    lst.write_text("".join(f"file '{p.name}'\n" for p in parts))
    video = root / out["video"]
    video.parent.mkdir(parents=True, exist_ok=True)
    _run([ff, "-y", "-hide_banner", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", "-movflags", "+faststart",
          str(video)], log)  # fmt: skip
    planned = round(sum(r["duration_s"] for r in timeline), 3)
    got = probe_video(video, ff)
    mb = round(video.stat().st_size / 1e6, 2)
    checks = {"h264": got["codec"] == "h264", "yuv420p": got["pix_fmt"] == "yuv420p",
              "size_ok": got["width"] <= out["width"] and got["height"] <= out["height"],
              "duration_within_0.5s": abs(got["duration"] - planned) <= 0.5, "under_max_mb": mb <= out["max_mb"],
              "disclosure_on_every_segment": all(sb["disclosure"] in r["texts"] for r in timeline),
              "number_provenance": not verify_numbers(sb, root)}  # fmt: skip
    if stills:
        sheet = work / "stills.png"
        contact_sheet(video, [r["start_s"] + r["duration_s"] / 2 for r in timeline], sheet, ff)
    manifest = {"schema": "demo_manifest/1", "name": sb["name"], "video": out["video"], "duration_s": got["duration"],
                "planned_s": planned, "mb": mb, "probe": got, "checks": checks, "segments": timeline,
                "ffmpeg": Path(ff).name, "config": sb.get("_config_path")}  # fmt: skip
    if out.get("manifest"):
        (root / out["manifest"]).write_text(json.dumps(manifest, indent=1) + "\n")
    return {"video": out["video"], "duration_s": got["duration"], "mb": mb, "segments": len(timeline), "checks": checks}


def _segment_texts(seg: dict, disclosure: str, root: Path) -> list[str]:
    keys = ("lines", "numbers", "labels")
    return [seg["title"], seg.get("subtitle", ""), *[line_text(e, root) for k in keys for e in seg.get(k, []) or []],
            disclosure, seg.get("disclosure_extra", "")]  # fmt: skip


def contact_sheet(video: Path, times: list[float], out: Path, ffmpeg: str | None = None, cols: int = 3) -> Path:
    """One still per time, tiled into a PNG at 1/3 scale (for reviewing the video without playing it).

    Example:
        >>> contact_sheet(REPO / "internal/results/demo_v1.mp4", [3.0, 15.0], Path("runs/demo/v1/build/stills.png"))  # doctest: +SKIP
        PosixPath('runs/demo/v1/build/stills.png')
    """
    from PIL import Image

    ff = ffmpeg or find_ffmpeg()
    tiles = []
    for i, t in enumerate(times):
        p = out.parent / f"_still_{i:02d}.png"
        subprocess.run([ff, "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", str(video), "-frames:v", "1",
                        "-vf", "scale=iw/3:-2", str(p)], check=True)  # fmt: skip
        tiles.append(Image.open(p).convert("RGB"))
        p.unlink()
    w, h = tiles[0].size
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (w * cols, h * rows), "black")
    for i, im in enumerate(tiles):
        sheet.paste(im, ((i % cols) * w, (i // cols) * h))
    sheet.save(out)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=textwrap.dedent(__doc__ or "").splitlines()[0])
    ap.add_argument("--config", default="configs/demo_v1.yaml")
    ap.add_argument("--check", action="store_true", help="validate the storyboard and number provenance only")
    ap.add_argument("--plan", action="store_true", help="print the timeline (probes the clips) and exit")
    ap.add_argument("--no-stills", action="store_true")
    a = ap.parse_args(argv)
    cfg = Path(a.config) if Path(a.config).is_absolute() else REPO / a.config
    sb = load_storyboard(cfg)
    sb["_config_path"] = str(cfg.relative_to(REPO)) if cfg.is_relative_to(REPO) else str(cfg)
    problems = verify_numbers(sb)
    if a.check or problems:
        print(json.dumps({"config": sb["_config_path"], "segments": len(sb["segments"]), "provenance_problems": problems}))
        return 1 if problems else 0
    if a.plan:
        print(json.dumps(plan(sb), indent=1))
        return 0
    print(json.dumps(build(sb, stills=not a.no_stills)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
