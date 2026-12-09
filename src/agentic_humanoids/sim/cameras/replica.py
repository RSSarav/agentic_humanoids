"""MuJoCo EGL replica of the world camera (``video.source: mujoco_egl``): render recorded tracker state offline.

Uses the render module's ``render.scene.Scene`` (G1 + Dex3 hands + mocap boxes) with the free camera placed by
:func:`world_camera.mujoco_orbit` from the same ``eye_m`` / ``target_m`` as the Isaac world camera, so both sources
show the same view. It reads ``SonicTracker.telemetry_arrays()`` (``robot_q`` MuJoCo order, ``robot_root_pos``,
``robot_root_quat`` wxyz, env-local) and never touches Isaac: it can run in a separate process (the UI server) while
the sim runs. Needs ``mujoco`` (sonic env) and ``MUJOCO_GL=egl``.

Example (sonic env, EGL)::

    out = render_replica(tr.telemetry_arrays(), load_video_config(), "runs/ui/m0c/replica", every_n=5)
    out["frames"], out["render_ms_mean"]          # (295, ...) ; frames in runs/ui/m0c/replica/frames/*.jpg
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from agentic_humanoids.sim.cameras.recorder import frame_name
from agentic_humanoids.sim.cameras.world_camera import TableConfig, VideoConfig, mujoco_orbit

__all__ = ["replica_render_config", "replica_objects", "render_replica"]


def replica_render_config(vc: VideoConfig) -> dict:
    """``render.config.load_config`` overrides for the replica: image size and a fixed (non-tracking) camera.

    Example:
        >>> c = replica_render_config(VideoConfig())
        >>> c["size"], c["camera"]["track"], round(c["camera"]["elevation"], 1)
        ([640, 480], False, -18.3)
    """
    wc = vc.world_camera
    o = mujoco_orbit(wc.eye_m, wc.target_m)
    return {"size": [wc.width, wc.height],
            "camera": {"track": False, "distance": o["distance"], "azimuth": o["azimuth"],
                       "elevation": o["elevation"], "lookat_z": float(wc.target_m[2])}}


def replica_objects(table: TableConfig | None) -> list[dict]:
    """``render.scene.Scene`` objects of the probe scene (MuJoCo box ``size`` = half extents).

    Example:
        >>> replica_objects(TableConfig())[0]["size"]
        [0.3, 0.5, 0.375]
        >>> replica_objects(None)
        []
    """
    if table is None:
        return []
    return [{"name": "table", "type": "box", "pos": list(table.center_m), "size": [s / 2 for s in table.size_m],
             "rgba": [*table.rgb, 1.0]}]


def render_replica(tel: dict, vc: VideoConfig, out_dir: str | Path, every_n: int, jpeg_quality: int = 85,
                   table: TableConfig | None = None) -> dict:
    """Render every ``every_n``-th telemetry row with the world-camera view into ``<out_dir>/frames/*.jpg``.

    Returns ``{frames, render_ms_mean, render_ms_max, write_ms_mean}`` (wall-clock per frame).

    Example (sonic env, EGL)::

        render_replica(tel, load_video_config(), "runs/ui/m0c/replica", 5)["frames"]   # 295
    """
    from PIL import Image

    from agentic_humanoids.render.config import load_config
    from agentic_humanoids.render.scene import Scene

    out = Path(out_dir) / "frames"
    out.mkdir(parents=True, exist_ok=True)
    scene = Scene(load_config(replica_render_config(vc)), replica_objects(table))
    lookat = list(vc.world_camera.target_m)
    q, rp, rq = tel["robot_q"], tel["robot_root_pos"], tel["robot_root_quat"]
    r_ms, w_ms = [], []
    try:
        for i in range(every_n - 1, len(q), every_n):
            t0 = time.perf_counter()
            scene.set_robot(0, rp[i], rq[i], q[i])
            img = scene.render(lookat)
            t1 = time.perf_counter()
            Image.fromarray(img).save(out / frame_name(i + 1), quality=jpeg_quality)
            r_ms.append(1000 * (t1 - t0))
            w_ms.append(1000 * (time.perf_counter() - t1))
    finally:
        scene.close()
    return {"frames": len(r_ms), "render_ms_mean": round(float(np.mean(r_ms)), 3) if r_ms else None,
            "render_ms_max": round(float(np.max(r_ms)), 3) if r_ms else None,
            "write_ms_mean": round(float(np.mean(w_ms)), 3) if w_ms else None}
