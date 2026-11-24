"""Build the M3B demo clip: per captured frame, the Isaac RTX torso-camera view and the MuJoCo twin view with the
ground-truth object centres and every backend's 3D estimate projected into the image, plus per-frame errors.
Frames: every ``--every``-th grid frame, every ``--every_proposal``-th proposal frame, and all capture cases (069/154).

  .envs/sonic/bin/python scripts/perception/make_m3b_clip.py --run runs/perception/m3b \
      --out internal/results/phase3_M3B_completed.mp4

Inputs under ``--run``: ``rtx/frames``, ``twin/frames``, ``results/{rtx,twin}/<variant>/<frame>.json`` and optionally
``twin/overview/*.png`` (third-person MuJoCo view). CPU only.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(os.environ.get("AH_ROOT") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(REPO / "src"))

SHOW = ["gt", "oracle", "hybrid", "hybrid_gdino", "learned"]


def _panel(frame, results: dict, title: str, w: int, h: int):
    from agentic_humanoids.perception.visualize import COLORS, draw_markers, project_world, resize

    scale = w / frame.obs.width
    markers, boxes = [], []
    for name in SHOW:
        r = results.get(name)
        if not r:
            continue
        for o in r["objects"].values():
            col = COLORS.get(name, (255, 255, 255))
            markers.append((project_world(frame, [o["position_w"]])[0], col, None))
            if o.get("bbox") and name in ("hybrid", "hybrid_gdino"):
                boxes.append((o["bbox"], col))
    for g in frame.gt_objects:
        markers.append((project_world(frame, [g.position_w])[0], COLORS["gt"], None))
    img = draw_markers(resize(frame.obs.rgb, w, h), markers, boxes, scale=scale)
    from PIL import Image, ImageDraw

    im = Image.fromarray(img)
    ImageDraw.Draw(im).text((6, 4), title, fill=(255, 255, 255))
    return np.asarray(im)


def _title(img, title: str):
    from PIL import Image, ImageDraw

    im = Image.fromarray(img)
    ImageDraw.Draw(im).text((6, 4), title, fill=(255, 255, 255))
    return np.asarray(im)


def _err(frame, r) -> str:
    """Per-GT-object 3D error of one result (same class, nearest estimate), e.g. ``button_1 0.4 mm``.

    Example:
        >>> from agentic_humanoids.perception.types import PerceptionFrame
        >>> f = PerceptionFrame.synthetic_example()
        >>> _err(f, {"objects": {"b": {"class_name": "button", "position_w": [0.99, 0.0, 1.001]}}}), _err(f, None)
        ('button_1 1.0 mm', 'button_1 miss')
    """
    out = []
    for g in frame.gt_objects:
        c = [o for o in (r or {}).get("objects", {}).values() if o["class_name"] == g.class_name]
        if not c:
            out.append(f"{g.object_id} miss")
            continue
        e = min(np.linalg.norm(np.asarray(o["position_w"]) - np.asarray(g.position_w)) for o in c)
        out.append(f"{g.object_id} {1000 * e:.1f} mm")
    return ", ".join(out)


def _warn(r) -> str:
    kinds = sorted({str(e.get("detail", {}).get("kind", e.get("code"))) for e in (r or {}).get("errors", [])})
    return f"  [{', '.join(kinds)}]" if kinds else ""


def main() -> int:
    """Compose and encode the clip.

    Example (shell, repo root)::

        .envs/sonic/bin/python scripts/perception/make_m3b_clip.py --run runs/perception/m3b \\
            --out internal/results/phase3_M3B_completed.mp4
        # -> "CLIP internal/results/phase3_M3B_completed.mp4 frames=<n> size=<bytes> B"
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", default="runs/perception/m3b")
    ap.add_argument("--out", default="internal/results/phase3_M3B_completed.mp4")
    ap.add_argument("--every", type=int, default=3, help="use every N-th grid frame")
    ap.add_argument("--every_proposal", type=int, default=5, help="use every N-th proposal frame")
    ap.add_argument("--hold", type=int, default=3, help="video frames per capture (at --fps)")
    ap.add_argument("--fps", type=int, default=4)
    args = ap.parse_args()
    os.chdir(REPO)
    from agentic_humanoids.perception.types import PerceptionFrame
    from agentic_humanoids.perception.visualize import COLORS, resize, text_panel
    from agentic_humanoids.render.video import write_video

    run = Path(args.run)
    W, H = 400, 300
    video = []
    allp = sorted(glob.glob(str(run / "rtx" / "frames" / "*.npz")))
    stem = lambda p: Path(p).stem  # noqa: E731
    paths = ([p for p in allp if stem(p).startswith("f")][:: args.every]
             + [p for p in allp if stem(p).startswith("p")][:: args.every_proposal]
             + [p for p in allp if stem(p).startswith("c_")])
    for p in paths:
        f = PerceptionFrame.load(p)
        fid = f.frame_id
        res = {src: {} for src in ("rtx", "twin")}
        for src in res:
            for v in SHOW:
                q = run / "results" / src / v / f"{fid}.json"
                if q.exists():
                    res[src][v] = json.loads(q.read_text())
        panels = []
        ov = run / "twin" / "overview" / f"{fid}.png"
        if ov.exists():
            import imageio.v2 as imageio

            panels.append(_title(resize(imageio.imread(ov)[..., :3], W, H), "MuJoCo twin, third person (state of this frame)"))
        panels.append(_panel(f, res["rtx"], "Isaac RTX torso camera", W, H))
        tw = run / "twin" / "frames" / f"{fid}.npz"
        if tw.exists():
            panels.append(_panel(PerceptionFrame.load(tw), res["twin"], "MuJoCo EGL twin (same camera)", W, H))
        top = np.concatenate(panels, axis=1)
        c = f.extra.get("cell", {})
        head = (f"case '{c['case']}'" if c.get("case") else f"set {c.get('set', 'grid')}")
        lines = [(f"{fid} ({head}): button {c.get('standoff_m')} m ahead, y {float(c.get('lateral_m', 0)):.2f} m, "
                  f"z {float(c.get('height_m', 0)):.2f} m, wall yaw {c.get('yaw_deg')} deg | 3D error vs GT, RTX / twin:",
                  (230, 230, 230))]
        for v in SHOW[1:]:
            lines.append((f"  {v:13s} RTX {_err(f, res['rtx'].get(v))}{_warn(res['rtx'].get(v))}   |   "
                          f"twin {_err(f, res['twin'].get(v))}", COLORS[v]))
        lines.append(("  + = estimate (colour per backend), green + = ground truth; boxes = learned detector",
                      COLORS["gt"]))
        frame_img = np.concatenate([top, text_panel(lines, top.shape[1], 150)], axis=0)
        video.extend([frame_img] * args.hold)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    write_video(np.stack(video), args.out, fps=args.fps)
    print(f"CLIP {args.out} frames={len(paths)} size={os.path.getsize(args.out)} B", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
