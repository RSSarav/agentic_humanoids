"""Render motions returned by API-1 into one small MuJoCo EGL clip (sonic env, one GPU via the repo's job runner).

Each input is a CanonicalMotion ``.npz`` (e.g. the client's downloaded copy); the requested target (``target['world']``) is
drawn as a red sphere and the label shows the source + contact error. Clips are concatenated in order.

Example::

    MUJOCO_GL=egl .envs/sonic/bin/python services/motiongen_server/render_result.py \
        --out internal/results/phase1_M2C_completed.mp4 runs/motiongen/server_smoke/<run_id>/client/<request_id>/motion.npz
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

import numpy as np  # noqa: E402

from agentic_humanoids.adapter.fk import effector_pos  # noqa: E402
from agentic_humanoids.schemas import load_npz  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Render each npz, then concatenate with ffmpeg (or keep the first clip when ffmpeg is missing). Returns 0.

    Needs MuJoCo EGL (a GPU), so the example is a command line, not a doctest.

    Example::

        main(["--out", "internal/results/phase1_M2C_completed.mp4", "--label", "stand seed 0",
              "runs/motiongen/server_smoke/<run_id>/client/<request_id>/motion.npz"])
        # stdout: "[render] runs/.../motion.npz: contact error 0.00 mm -> <tmp>/part0.mp4",
        #         "[render] wrote internal/results/phase1_M2C_completed.mp4 (0.41 MB)"; returns 0
    """
    p = argparse.ArgumentParser()
    p.add_argument("motions", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--label", action="append", default=None, help="one per motion, in order (repeatable)")
    a = p.parse_args(argv)
    from agentic_humanoids.render import render_canonical
    from agentic_humanoids.render.video import _ffmpeg_exe

    tmp = Path(tempfile.mkdtemp(dir=_ROOT / ".tmp" if (_ROOT / ".tmp").is_dir() else None))
    parts = []
    for i, path in enumerate(a.motions):
        m = load_npz(path)
        c = int(m.contact_frame or 0)
        ee = effector_pos(m.q[c:c + 1].astype(float), m.root_pos[c:c + 1], m.root_quat[c:c + 1], m.end_effector)[0]
        err_mm = 1000.0 * float(np.linalg.norm(ee - np.asarray(m.target["world"])))
        lab = a.label[i] if a.label and i < len(a.label) else Path(path).parent.name
        label = f"API-1 {lab} | hand-target {err_mm:.1f} mm"
        parts.append(render_canonical(m, str(tmp / f"part{i}.mp4"), label=label))
        print(f"[render] {path}: contact error {err_mm:.2f} mm -> {parts[-1]}", flush=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ff = _ffmpeg_exe()
    if len(parts) == 1 or ff is None:
        out.write_bytes(Path(parts[0]).read_bytes())
    else:
        lst = tmp / "list.txt"
        lst.write_text("".join(f"file '{q}'\n" for q in parts))
        os.system(f"'{ff}' -y -loglevel error -f concat -safe 0 -i '{lst}' -c copy '{out}'")
    print(f"[render] wrote {out} ({out.stat().st_size / 1e6:.2f} MB)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
