#!/usr/bin/env python3
"""Phase-1 / M2B demo clip (sonic env, MuJoCo EGL, headless): the adapter at work on one DreamControl Button_Press motion.

Panels (kinematic replay, same camera): 1) raw DC root (ankle origin on the floor: feet sink 35 mm) ;
2) adapted CanonicalMotion (042 +0.035 m grounding, phases, FK target in red) ; 3) 133 blend from a different
measured robot state (SONIC stance, moved + turned) joining the re-anchored motion ; 4) 046 slow_down_factor 2.

    CUDA_VISIBLE_DEVICES=8 CUDA_DEVICE_ORDER=PCI_BUS_ID MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 \\
      .envs/sonic/bin/python scripts/adapter/make_phase1_M2B_clip.py [npz] [out.mp4]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from agentic_humanoids.adapter.blend import blend_from_state  # noqa: E402
from agentic_humanoids.adapter.timescale import time_scale  # noqa: E402
from agentic_humanoids.frames import quat_from_yaw  # noqa: E402
from agentic_humanoids.render.core import MotionArrays, preview_frames as render_frames, side_by_side  # noqa: E402
from agentic_humanoids.schemas import load_npz  # noqa: E402


def _panel(m, label, target=None):
    obj = [{"name": "target", "type": "sphere", "pos": [float(x) for x in (target if target is not None else m.target["world"])],
            "size": [0.035], "rgba": [0.9, 0.1, 0.1, 1.0]}]  # fmt: skip
    ph = [(p.name, p.start, p.end) for p in m.phases]
    frames, fps = render_frames(MotionArrays(m.q, m.root_pos, m.root_quat, float(m.fps)), scene_objects=obj, label=label,
                                phases=ph, fps_out=25, size=(320, 240))  # fmt: skip
    return frames, fps


def main() -> int:
    src = sys.argv[1] if len(sys.argv) > 1 else str(REPO / "runs/import_dc/Button_Press/0_n.npz")
    out = (
        sys.argv[2]
        if len(sys.argv) > 2
        else str(REPO / "internal/results/phase1_M2B_completed.mp4")
    )
    m = load_npz(src)
    raw = m.copy(root_pos=m.root_pos - np.array([0, 0, 0.035], np.float32))
    q_now = np.zeros(29)
    q_now[[0, 3, 4, 6, 9, 10]] = [-0.31, 0.67, -0.35, -0.31, 0.67, -0.35]  # SONIC default stance
    blended = blend_from_state(m, q_now, (np.array([0.6, -0.4, 0.7919]), quat_from_yaw(0.6)))
    slow = time_scale(m, 2.0)
    clips, fps = [], 25.0
    for mo, lab in [
        (raw, "raw DC root (pre-042)"),
        (m, "adapted: sole at z=0"),
        (blended, "blend from robot state"),
        (slow, "slow_down x2"),
    ]:
        f, fps = _panel(mo, lab)
        clips.append(f)
    side_by_side(
        clips,
        out,
        fps,
        titles=[
            "DC raw (feet sunk)",
            "CanonicalMotion + phases",
            "133 blend (state -> ref)",
            "046 slow_down 2.0",
        ],
    )
    print("wrote", out, Path(out).stat().st_size, "bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
