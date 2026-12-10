"""``sensor_call`` events: every sensor an agent tool reads, shown inline in that tool's chat card.

One event type for every sensor (schema: :class:`agentic_humanoids.schemas.ui_events.SensorCall`). A camera call
writes its image once into the run folder (``<run>/<subdir>/s<NNN>/rgb.jpg``, plus one PNG per object mask when the
perception exposes masks) and describes what the perception found as **overlays** (box / mask / point / text, in
image pixels) that the page draws over the image, so they can be toggled and nothing is baked into the picture.
Any other sensor (IMU, joint states, tactile, the simulator's scene graph) is a ``values`` table.

Builders:

* :func:`sensor_call_fields` - the generic fields (any sensor);
* :func:`camera_sensor_call` - a camera frame (``perception.types.PerceptionFrame``) + the objects found in it;
* :func:`scene_graph_sensor_call` - the simulator's privileged scene graph (no pixels; marked ``privileged``);
* :func:`perceiver_sensor_call` - what a perceiver just did (camera frame + tabletop targets, else its scene graph);
* :func:`emit_sensor_call` - emit one (never raises: a UI event must not break a tool).

Where an overlay's box comes from is stated in ``source``: ``mask bbox`` (the perception's own mask) or
``3D estimate projected`` (the corners of the estimated object box, projected with the frame's camera; used when
the backend does not expose its masks).

Example (a synthetic camera frame; one object; image + mask written to a temporary run folder):
    >>> import tempfile
    >>> import numpy as np
    >>> from agentic_humanoids.perception.types import PerceptionFrame
    >>> f = PerceptionFrame.synthetic_example(); run = Path(tempfile.mkdtemp())
    >>> obj = {"object_id": "button_1", "class_name": "button", "color_name": "red", "position_w": [0.99, 0.0, 1.0],
    ...        "xyz": [1.07, 0.0, 1.0]}
    >>> ev = camera_sensor_call(f, "perceive", [obj], run, backend="oracle", masks={"button_1": f.obs.instance_ids == 1})
    >>> [o["type"] for o in ev["media"][0]["overlays"]], ev["media"][0]["path"], (run / ev["media"][0]["path"]).is_file()
    (['mask', 'box', 'point', 'text'], 'sensors/s000/rgb.jpg', True)
    >>> ev["media"][0]["overlays"][1]["box"], ev["media"][0]["overlays"][1]["source"]
    ([29.0, 21.0, 35.0, 27.0], 'mask bbox')
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

__all__ = ["SensorCallsConfig", "load_sensor_calls_config", "sensor_call_fields", "camera_sensor_call", "scene_graph_sensor_call",
           "perceiver_sensor_call", "tabletop_objects", "reading_sensor_call", "emit_sensor_call", "run_folder_of", "box_of_mask", "projected_box",
           "next_sensor_dir"]  # fmt: skip


class SensorCallsConfig(BaseModel):
    """``sensor_calls`` block of ``configs/ui.yaml``.

    Example:
        >>> c = SensorCallsConfig(); c.subdir, c.camera_sensor, c.max_image_px
        ('sensors', 'head_rgbd', 960)
    """

    enabled: bool = True
    subdir: str = "sensors"
    camera_sensor: str = "head_rgbd"
    jpeg_quality: int = Field(default=85, ge=1, le=100)
    max_image_px: int = Field(default=960, ge=16)
    max_objects: int = Field(default=24, ge=1)
    box_half_m: float = Field(default=0.03, gt=0.0)
    colors: dict[str, str] = Field(default_factory=lambda: {"red": "#dc2626", "green": "#16a34a", "blue": "#2563eb",
                                                            "yellow": "#ca8a04", "default": "#f59e0b"})  # fmt: skip


def load_sensor_calls_config(overrides: list[str] | None = None) -> SensorCallsConfig:
    """Validated ``sensor_calls`` block of ``configs/ui.yaml`` (overrides like ``sensor_calls.max_image_px=640``).

    Example:
        >>> load_sensor_calls_config(["sensor_calls.max_image_px=640"]).max_image_px
        640
    """
    from agentic_humanoids.common.config import load_config_dict

    return SensorCallsConfig(**(load_config_dict("ui", overrides).get("sensor_calls") or {}))


@functools.lru_cache(maxsize=1)
def _default_cfg() -> SensorCallsConfig:
    return load_sensor_calls_config()


def sensor_call_fields(tool: str, sensor: str, sensor_kind: str, *, backend: str | None = None, privileged: bool = False,
                       request: dict[str, Any] | None = None, status: str = "ok", summary: str = "",
                       media: list[dict[str, Any]] | None = None, values: dict[str, Any] | None = None,
                       duration_s: float | None = None, error_code: str | None = None) -> dict[str, Any]:  # fmt: skip
    """Fields of one ``sensor_call`` event (any sensor; ``em.emit("sensor_call", **fields)``).

    Example (an IMU read, no picture):
        >>> f = sensor_call_fields("get_state", "pelvis_imu", "imu", values={"gyro_rad_s": [0.0, 0.01, 0.0], "roll_deg": 0.4})
        >>> f["sensor_kind"], f["values"]["roll_deg"], f["media"]
        ('imu', 0.4, [])
    """
    return {"tool": tool, "sensor": sensor, "sensor_kind": sensor_kind, "backend": backend, "privileged": bool(privileged),
            "request": dict(request or {}), "status": status, "summary": summary, "media": list(media or []),
            "values": dict(values or {}), "duration_s": None if duration_s is None else round(max(0.0, float(duration_s)), 4),
            "error_code": error_code}  # fmt: skip


def run_folder_of(em: Any, fallback: str | Path | None = None) -> Path | None:
    """The run folder an emitter writes to (the folder of its ``events.jsonl``), else ``fallback``.

    Example:
        >>> from agentic_humanoids.common.events import EventEmitter, JsonlSink, MemorySink
        >>> import tempfile; d = Path(tempfile.mkdtemp())
        >>> run_folder_of(EventEmitter(JsonlSink(d), "r")) == d, run_folder_of(EventEmitter(MemorySink(), "r"))
        (True, None)
    """
    sink = getattr(em, "sink", None)
    stack = [sink]
    while stack:
        s = stack.pop()
        if s is None:
            continue
        p = getattr(s, "path", None)
        if p is not None:
            return Path(p).parent
        stack.extend(getattr(s, "sinks", []) or [])
    return None if fallback is None else Path(fallback)


def next_sensor_dir(run_dir: str | Path, cfg: SensorCallsConfig | None = None) -> str:
    """Relative folder for the next sensor call's files: ``<subdir>/s000``, ``s001``, ... (first unused).

    Example:
        >>> import tempfile; d = Path(tempfile.mkdtemp()); (d / "sensors" / "s000").mkdir(parents=True)
        >>> next_sensor_dir(d)
        'sensors/s001'
    """
    cfg = cfg or _default_cfg()
    base = Path(run_dir) / cfg.subdir
    k = 0
    while (base / f"s{k:03d}").exists():
        k += 1
    (base / f"s{k:03d}").mkdir(parents=True, exist_ok=True)
    return f"{cfg.subdir}/s{k:03d}"


def box_of_mask(mask: np.ndarray, scale: float = 1.0) -> list[float] | None:
    """``[u0, v0, u1, v1]`` (pixel edges, ``u1``/``v1`` exclusive) of a boolean mask, scaled; None when empty.

    Example:
        >>> m = np.zeros((6, 8), bool); m[2:4, 3:7] = True
        >>> box_of_mask(m), box_of_mask(m, 0.5), box_of_mask(np.zeros((2, 2), bool))
        ([3.0, 2.0, 7.0, 4.0], [1.5, 1.0, 3.5, 2.0], None)
    """
    ys, xs = np.nonzero(np.asarray(mask))
    if not len(xs):
        return None
    return [round(float(v) * scale, 1) for v in (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)]


def _project(frame: Any, pts_w: Any) -> np.ndarray:
    from agentic_humanoids.perception.steps import project

    return np.asarray(project(frame, pts_w), float)


def projected_box(frame: Any, center_w: Any, half_xy: float, z0: float, z1: float, yaw: float = 0.0,
                  scale: float = 1.0) -> list[float] | None:  # fmt: skip
    """Image box of an upright 3D box (centre, half size in x/y, bottom / top z, yaw) projected with the frame's
    camera; None when a corner is behind the camera or the box is outside the image.

    Example:
        >>> from agentic_humanoids.perception.types import PerceptionFrame
        >>> projected_box(PerceptionFrame.synthetic_example(), [0.99, 0.0, 1.0], 0.05, 0.95, 1.05)
        [28.7, 20.7, 35.3, 27.3]
    """
    c, s = np.cos(yaw), np.sin(yaw)
    cx, cy = float(center_w[0]), float(center_w[1])
    pts = [[cx + c * dx - s * dy, cy + s * dx + c * dy, z] for dx in (-half_xy, half_xy) for dy in (-half_xy, half_xy)
           for z in (z0, z1)]  # fmt: skip
    uv = _project(frame, pts)
    if not np.all(np.isfinite(uv)):
        return None
    o = frame.obs
    u0, v0 = max(0.0, float(uv[:, 0].min())), max(0.0, float(uv[:, 1].min()))
    u1, v1 = min(float(o.width), float(uv[:, 0].max())), min(float(o.height), float(uv[:, 1].max()))
    if u1 <= u0 or v1 <= v0:
        return None
    return [round(v * scale, 1) for v in (u0, v0, u1, v1)]


def _write_image(run_dir: Path, rel: str, rgb: np.ndarray, cfg: SensorCallsConfig) -> tuple[int, int, float]:
    from PIL import Image

    img = Image.fromarray(np.asarray(rgb, np.uint8)[..., :3])
    w, h = img.size
    scale = min(1.0, cfg.max_image_px / max(w, h))
    if scale < 1.0:
        img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BILINEAR)
    (run_dir / rel).parent.mkdir(parents=True, exist_ok=True)
    img.save(run_dir / rel, quality=cfg.jpeg_quality)
    return img.size[0], img.size[1], scale


def _write_mask(run_dir: Path, rel: str, mask: np.ndarray, size: tuple[int, int]) -> None:
    from PIL import Image

    img = Image.fromarray((np.asarray(mask, bool) * 255).astype(np.uint8))
    if img.size != size:
        img = img.resize(size, Image.NEAREST)
    img.save(run_dir / rel)


def _color(o: dict[str, Any], cfg: SensorCallsConfig) -> str:
    return cfg.colors.get(str(o.get("color_name") or ""), cfg.colors.get("default", "#f59e0b"))


def camera_sensor_call(frame: Any, tool: str, objects: list[dict[str, Any]], run_dir: str | Path | None, *,
                       backend: str | None = None, request: dict[str, Any] | None = None, summary: str | None = None,
                       masks: dict[str, np.ndarray] | None = None, status: str = "ok", values: dict[str, Any] | None = None,
                       duration_s: float | None = None, privileged: bool = False, sensor: str | None = None,
                       caption: str | None = None, cfg: SensorCallsConfig | None = None) -> dict[str, Any]:  # fmt: skip
    """``sensor_call`` fields of one camera frame and the objects the perception found in it.

    ``objects``: ``{"object_id", "class_name", "color_name", "position_w" (world, for projection), "xyz" (what the
    agent got, ``frame`` default robot_base), "half_xy_m", "z0", "z1", "yaw_rad", "score", "box" (image pixels, e.g. a
    detector box) + "box_source"}``; any key but ``object_id`` may be missing. Per object, overlays: the mask (when ``masks`` has
    it), a box (mask bbox, else the detector ``box``, else the projected 3D estimate), the projected position point
    and a text label with the 3D position. With ``run_dir`` None (nothing to write to) the call keeps only ``values``.

    Example: see the module docstring.
    """
    cfg = cfg or _default_cfg()
    rgb = getattr(getattr(frame, "obs", None), "rgb", None)
    rows: dict[str, Any] = {}
    media: list[dict[str, Any]] = []
    rd = None if run_dir is None else Path(run_dir)
    if rgb is not None and rd is not None:
        sub = next_sensor_dir(rd, cfg)
        w, h, sc = _write_image(rd, f"{sub}/rgb.jpg", rgb, cfg)
        ov: list[dict[str, Any]] = []
        for o in objects[: cfg.max_objects]:
            oid, col = str(o["object_id"]), _color(o, cfg)
            xyz = o.get("xyz")
            m = None if masks is None else masks.get(oid)
            box, src = None, None
            if m is not None and np.asarray(m).any():
                rel = f"{sub}/mask_{oid}.png"
                _write_mask(rd, rel, m, (w, h))
                ov.append({"type": "mask", "path": rel, "label": oid, "color": col})
                box, src = box_of_mask(m, sc), "mask bbox"
            if box is None and o.get("box") is not None:
                box, src = [round(float(v) * sc, 1) for v in o["box"]], o.get("box_source") or "detector box"
            pw = o.get("position_w")
            if box is None and pw is not None:
                z0 = o.get("z0", float(pw[2]) - cfg.box_half_m)
                z1 = o.get("z1", float(pw[2]) + cfg.box_half_m)
                box = projected_box(frame, pw, float(o.get("half_xy_m") or cfg.box_half_m), z0, z1, float(o.get("yaw_rad") or 0.0), sc)
                src = "3D estimate projected"
            if box is not None:
                ov.append({"type": "box", "box": box, "label": oid, "color": col, "xyz": xyz, "score": o.get("score"), "source": src})
            uv = None
            if pw is not None:
                p = _project(frame, [pw])[0]
                if np.all(np.isfinite(p)) and 0 <= p[0] <= frame.obs.width and 0 <= p[1] <= frame.obs.height:
                    uv = [round(float(p[0]) * sc, 1), round(float(p[1]) * sc, 1)]
                    ov.append({"type": "point", "uv": uv, "label": oid, "color": col, "xyz": xyz, "source": "3D position projected"})
            anchor = [box[0], max(0.0, box[1] - 2)] if box is not None else uv
            if anchor is not None:
                txt = oid + ("" if xyz is None else " (" + ", ".join(f"{float(v):.2f}" for v in xyz) + ")")
                ov.append({"type": "text", "uv": anchor, "text": txt, "label": oid, "color": col})
        media.append({"kind": "image", "path": f"{sub}/rgb.jpg", "width": w, "height": h, "overlays": ov,
                      "caption": caption or f"{sensor or cfg.camera_sensor} RGB, frame {getattr(frame, 'frame_id', '')}".strip(", ")})  # fmt: skip
    for o in objects[: cfg.max_objects]:
        rows[str(o["object_id"])] = {k: o.get(k) for k in ("class_name", "color_name", "xyz", "score") if o.get(k) is not None}
    fields = sensor_call_fields(tool, sensor or cfg.camera_sensor, "camera", backend=backend, privileged=privileged,
                                request=request, status=status, media=media, duration_s=duration_s,
                                summary=summary if summary is not None else f"{len(objects)} objects",
                                values={"objects": rows, **(values or {})})  # fmt: skip
    return fields


def scene_graph_sensor_call(tool: str, objects: list[dict[str, Any]], *, backend: str | None = "gt", frame: str | None = "robot_base",
                            request: dict[str, Any] | None = None, duration_s: float | None = None,
                            cfg: SensorCallsConfig | None = None) -> dict[str, Any]:  # fmt: skip
    """``sensor_call`` fields of a perception result without a picture: one row per object. With ``gt`` perception
    the sensor is the simulator's scene graph (``sim_scene_graph``, ``privileged``: a real robot does not have it);
    with a camera backend whose frame was not kept, the camera with its values only (``oracle``: privileged, it
    reads the renderer's segmentation ids). ``objects`` = ``perception_result`` objects (``id``, ``class``, ``color``,
    ``xyz``).

    Example:
        >>> f = scene_graph_sensor_call("perceive", [{"id": "cube_red", "class": "cube", "color": "red", "xyz": [0.31, -0.12, 0.91]}])
        >>> f["sensor"], f["privileged"], f["values"]["objects"]["cube_red"]["xyz"], f["values"]["frame"]
        ('sim_scene_graph', True, [0.31, -0.12, 0.91], 'robot_base')
        >>> f = scene_graph_sensor_call("perceive", [], backend="hsv_ransac"); f["sensor"], f["sensor_kind"], f["privileged"]
        ('head_rgbd', 'camera', False)
    """
    cfg = cfg or _default_cfg()
    rows = {str(o.get("id")): {k: o.get(k) for k in ("class", "color", "xyz", "reachable") if o.get(k) is not None}
            for o in objects[: cfg.max_objects]}  # fmt: skip
    if backend == "gt":
        return sensor_call_fields(tool, "sim_scene_graph", "scene_graph", backend=backend, privileged=True, request=request,
                                  summary=f"{len(objects)} objects from the simulator (privileged, no pixels)",
                                  values={"frame": frame, "objects": rows}, duration_s=duration_s)  # fmt: skip
    return sensor_call_fields(tool, cfg.camera_sensor, "camera", backend=backend, privileged=backend == "oracle", request=request,
                              summary=f"{len(objects)} objects (camera frame not kept)",
                              values={"frame": frame, "objects": rows}, duration_s=duration_s)  # fmt: skip


def tabletop_objects(result: Any, frame: Any, pcfg: Any = None, rb_xyz: dict[str, list[float]] | None = None) -> list[dict[str, Any]]:
    """Objects of a ``perception.localize_tabletop.TabletopResult`` for :func:`camera_sensor_call`: world centre (for
    projection), the upright box (half size from the object's metadata extents, None without ``pcfg``: then
    ``sensor_calls.box_half_m``; table -> top z; yaw) and the
    ``robot_base`` position the agent got (``rb_xyz``, from the scene graph).

    Example:
        >>> from types import SimpleNamespace as N
        >>> t = N(class_name="cube", color_name="red", center_w=np.array([0.6, -0.1, 0.91]), yaw_rad=0.2, table_z=0.86, top_z=0.96)
        >>> o = tabletop_objects(N(targets={"cube_red": t}), None, None, {"cube_red": [0.3, -0.1, 0.91]})[0]
        >>> o["object_id"], o["z0"], o["z1"], o["xyz"], o["half_xy_m"]
        ('cube_red', 0.86, 0.96, [0.3, -0.1, 0.91], None)
    """
    out = []
    for oid, t in sorted((getattr(result, "targets", None) or {}).items()):
        meta = None
        if pcfg is not None and callable(getattr(pcfg, "meta_for", None)):
            meta = pcfg.meta_for(oid, t.class_name)
        half = 0.5 * float(max(np.asarray(meta.extents)[:2])) if meta is not None else None
        out.append({"object_id": oid, "class_name": t.class_name, "color_name": t.color_name,
                    "position_w": [round(float(v), 4) for v in np.asarray(t.center_w)], "yaw_rad": t.yaw_rad,
                    "z0": round(float(t.table_z), 4), "z1": round(float(t.top_z), 4), "half_xy_m": half,
                    "xyz": (rb_xyz or {}).get(oid)})  # fmt: skip
    return out


def perceiver_sensor_call(perceiver: Any, fields: dict[str, Any], run_dir: str | Path | None, tool: str = "perceive",
                          duration_s: float | None = None, cfg: SensorCallsConfig | None = None) -> dict[str, Any]:  # fmt: skip
    """The ``sensor_call`` of a ``perceive``: the camera frame and its tabletop targets when the perceiver has them
    (``last_frame`` + ``last_result``, also through ``perceiver.camera``), else the scene graph of ``fields`` (the
    ``perception_result`` fields) as values. Masks show when the perceiver exposes ``last_stage_info["masks"]``
    (``{object_id: bool array}``); else the boxes are the projected 3D estimates.

    Example (the gt perceiver: no camera):
        >>> f = perceiver_sensor_call(object(), {"backend": "gt", "frame": "robot_base", "objects": []}, None)
        >>> f["sensor"], f["privileged"]
        ('sim_scene_graph', True)
    """
    cfg = cfg or _default_cfg()
    cam = getattr(perceiver, "camera", None) or perceiver
    frame, res = getattr(cam, "last_frame", None), getattr(cam, "last_result", None)
    objs = fields.get("objects") or []
    backend = fields.get("backend")
    if frame is None or getattr(getattr(frame, "obs", None), "rgb", None) is None or res is None or backend == "gt":
        return scene_graph_sensor_call(tool, objs, backend=backend, frame=fields.get("frame"), duration_s=duration_s, cfg=cfg)
    rb = {str(o.get("id")): o.get("xyz") for o in objs}
    cam_objs = tabletop_objects(res, frame, getattr(cam, "pcfg", None), rb)
    seen = {o["object_id"] for o in cam_objs}
    others = {str(o.get("id")): {k: o.get(k) for k in ("class", "xyz") if o.get(k) is not None} | {"source": "layout / located (not in this frame)"}
              for o in objs if str(o.get("id")) not in seen}  # fmt: skip
    info = getattr(perceiver, "last_stage_info", None) or {}
    out = camera_sensor_call(frame, tool, cam_objs, run_dir, backend=backend, masks=info.get("masks"), duration_s=duration_s,
                             summary=f"{len(cam_objs)} objects in the camera frame" + (f", {len(others)} from the layout" if others else ""),
                             values={"other_objects": others} if others else None, cfg=cfg)  # fmt: skip
    return out


def reading_sensor_call(reading: Any, tool: str, run_dir: str | Path | None, *, request: dict[str, Any] | None = None,
                        cfg: SensorCallsConfig | None = None) -> dict[str, Any]:  # fmt: skip
    """``sensor_call`` fields of one registry read (``perception.sensors.SensorReading``): its ``values`` table (plus
    ``mode``, ``simulated`` and ``notes`` rows), and its pictures written once under ``<run>/sensors/s<NNN>/``: a camera
    frame (``images["frame"]``) through :func:`camera_sensor_call`, any other image (the LiDAR's ``topdown``) as a PNG.
    The page draws per-sensor cards from ``sensor_kind`` + ``values`` (force bars, IMU tilt, LiDAR plot).

    Example:
        >>> import tempfile
        >>> from agentic_humanoids.perception.sensors import SensorReading
        >>> r = SensorReading(sensor="lidar", kind="lidar", device="livox_mid360", mode="sim", summary="clear",
        ...                   values={"front_clear": True}, images={"topdown": np.zeros((8, 8, 3), np.uint8)})
        >>> f = reading_sensor_call(r, "read_lidar", Path(tempfile.mkdtemp()))
        >>> f["sensor"], f["sensor_kind"], f["media"][0]["path"], f["values"]["mode"]
        ('livox_mid360', 'lidar', 'sensors/s000/topdown.png', 'sim')
    """
    cfg = cfg or _default_cfg()
    vals = {"mode": reading.mode, **dict(reading.values)}
    if reading.simulated:
        vals["simulated"] = list(reading.simulated)
    if reading.notes:
        vals["notes"] = list(reading.notes)
    frame = reading.images.get("frame")
    if frame is not None:
        return camera_sensor_call(frame, tool, [], run_dir, backend=reading.mode, request=request, summary=reading.summary,
                                  status=reading.status, values=vals, duration_s=reading.duration_s,
                                  sensor=reading.device, cfg=cfg)  # fmt: skip
    media: list[dict[str, Any]] = []
    if run_dir is not None:
        for name, img in reading.images.items():
            from PIL import Image

            rel = f"{next_sensor_dir(run_dir, cfg)}/{name}.png"
            Image.fromarray(np.asarray(img, np.uint8)).save(Path(run_dir) / rel)
            media.append({"path": rel, "width": int(img.shape[1]), "height": int(img.shape[0]), "caption": f"{name} (robot at the centre, forward = up)"})
    return sensor_call_fields(tool, reading.device, reading.kind, backend=reading.mode, privileged=reading.privileged,
                              request=request, status=reading.status, summary=reading.summary, media=media, values=vals,
                              duration_s=reading.duration_s, error_code=reading.error_code)  # fmt: skip


def emit_sensor_call(em: Any, fields: dict[str, Any] | None) -> Any:
    """Emit one ``sensor_call`` (None emitter or fields: nothing). Never raises; a failure is kept on ``em.errors``.

    Example:
        >>> from agentic_humanoids.common.events import EventEmitter, MemorySink
        >>> em = EventEmitter(MemorySink(), "r")
        >>> emit_sensor_call(em, sensor_call_fields("perceive", "sim_scene_graph", "scene_graph")).kind
        'sensor_call'
    """
    if em is None or fields is None or not _default_cfg().enabled:
        return None
    try:
        return em.emit("sensor_call", **fields)
    except Exception as e:  # noqa: BLE001 - UI events must not break a tool
        errs = getattr(em, "errors", None)
        if isinstance(errs, list):
            errs.append(f"sensor_call: {type(e).__name__}: {e}")
        return None
