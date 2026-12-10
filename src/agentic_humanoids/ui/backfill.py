"""Back-fill ``skill_stage`` events into a run recorded before the stage events existed (offline, CPU).

A recorded run folder holds ``events.jsonl`` and, per API-2 call, ``calls/<request_id>/`` (``result.json``,
``telemetry.npz``, ``plan.json``) plus ``video/index.jsonl``. :func:`add_stages` builds each call's stages with the
SAME builders the live emit path uses (:mod:`agentic_humanoids.orchestrator.stages`) and inserts them before the call's
first ``detector_status`` / ``skill_result`` (where a live run writes them); the perception stages go right after each
``perception_result``. Inserted events copy the envelope (``run_id``, ``t_wall``, ``t_sim``, ``video_frame``,
``call_id``) of the event they precede / follow, and ``seq`` is renumbered gap-free. A run that already has
``skill_stage`` events for a call is left as it is for that call, and one with perception stages gets no new ones
(idempotent).

The script ``scripts/ui/add_stages.py`` writes the result to a new run folder (events + state, video and calls linked),
so the recorded run is never modified.

Example (a two-call run in memory; no call folders, so only what the events imply):
    >>> ev = [{"kind": "skill_start", "run_id": "r", "seq": 0, "t_wall": 1.0, "request_id": "call4_shift_stance",
    ...        "skill": "shift_stance", "call_id": "c5"},
    ...       {"kind": "skill_result", "run_id": "r", "seq": 1, "t_wall": 2.0, "request_id": "call4_shift_stance",
    ...        "skill": "shift_stance", "status": "SUCCEEDED", "duration_s": 1.0, "call_id": "c5"}]
    >>> out, info = add_stages(ev, None)
    >>> [(e["seq"], e["kind"]) for e in out], info["calls_without_folder"]
    ([(0, 'skill_start'), (1, 'skill_stage'), (2, 'skill_result')], ['call4_shift_stance'])
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

__all__ = ["add_stages", "read_run_events", "write_backfilled_run", "check_new_run_folder", "write_run_copy"]

_ENVELOPE = ("run_id", "t_wall", "t_sim", "video_frame", "call_id")


def _env(ev: dict[str, Any]) -> dict[str, Any]:
    return {k: ev.get(k) for k in _ENVELOPE if k in ev}


def _result_of(run_dir: Path | None, request_id: str) -> tuple[dict[str, Any] | None, Path | None]:
    if run_dir is None:
        return None, None
    d = run_dir / "calls" / request_id
    p = d / "result.json"
    if not p.is_file():
        return None, None
    try:
        return json.loads(p.read_text()), d
    except (OSError, json.JSONDecodeError):
        return None, None


def _cameras(run_dir: Path | None) -> list[str]:
    if run_dir is None:
        return []
    prov = run_dir / "video" / "provenance.json"
    try:
        frames = json.loads(prov.read_text()).get("frames") or {}
        return sorted(k for k, v in frames.items() if v)
    except (OSError, json.JSONDecodeError, AttributeError):
        return sorted(p.name[: -len("_camera.mp4")] for p in (run_dir / "video").glob("*_camera.mp4"))


def add_stages(events: list[dict[str, Any]], run_dir: str | Path | None, n_max: int = 120) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Events with ``skill_stage`` events inserted (module doc) and a report ``{"added", "calls",
    "calls_without_folder", "perception"}``.

    Example: see the module doc.
    """
    from agentic_humanoids.orchestrator.pick.config import load_pick_config
    from agentic_humanoids.orchestrator.stages import FrameIndex, load_telemetry, perception_stages, stages_for_result
    from agentic_humanoids.schemas.ui_events import parse_event

    rd = None if run_dir is None else Path(run_dir)
    fixtures = tuple(load_pick_config().sort.perception.fixture_classes)  # camera runs: buckets come from the layout
    fi = FrameIndex.from_file(rd / "video" / "index.jsonl") if rd is not None else None
    cams = _cameras(rd)
    have = {e.get("request_id") for e in events if e.get("kind") == "skill_stage"}
    have_perception = any(e.get("kind") == "skill_stage" and e.get("skill") == "perceive" for e in events)
    starts = {e.get("request_id"): e for e in events if e.get("kind") == "skill_start"}
    results = {e.get("request_id"): e for e in events if e.get("kind") == "skill_result"}
    done: set[str] = set()
    out: list[dict[str, Any]] = []
    info: dict[str, Any] = {"added": 0, "calls": [], "calls_without_folder": [], "perception": 0}

    def put(fields: dict[str, Any], env: dict[str, Any]) -> None:
        ev = {"kind": "skill_stage", **env, **fields, "seq": 0}
        if fields.get("request_id") is None:
            ev["request_id"] = None
        parse_event(ev)  # a stage that does not validate is a bug here, not data to write
        out.append(ev)
        info["added"] += 1

    for e in sorted(events, key=lambda x: x.get("seq", 0)):
        k, rid = e.get("kind"), e.get("request_id")
        if k in ("detector_status", "skill_result") and rid and rid not in done and rid not in have:
            done.add(rid)
            res, d = _result_of(rd, rid)
            if res is None:  # no calls/ folder: the call's own skill_result (not a detector event) gives status + metrics
                st, sr = starts.get(rid, {}), results.get(rid, {})
                res = {"request_id": rid, "skill_id": sr.get("skill") or st.get("skill") or e.get("skill"),
                       "status": sr.get("status") or "ERROR", "metrics": sr.get("metrics") or {},
                       "error": {"code": sr["error_code"], "message": sr.get("message") or ""} if sr.get("error_code") else None}  # fmt: skip
                info["calls_without_folder"].append(rid)
                tel = None
            else:
                info["calls"].append(rid)
                tel = load_telemetry(d / "telemetry.npz")
            for f in stages_for_result(res, tel, fi, cams, n_max, t_start=starts.get(rid, {}).get("t_sim")):
                put(f, _env(e))
        out.append(dict(e))
        if k == "perception_result" and not have_perception:
            vf = e.get("video_frame")
            for f in perception_stages(e, None, skill="perceive", cameras=cams, fixture_classes=fixtures,
                                       video_frame=None if vf is None else max(0, int(vf) - 1)):  # fmt: skip
                put(f, _env(e))
            info["perception"] += 1
    for i, ev in enumerate(out):
        ev["seq"] = i
    return out, info


def read_run_events(run_dir: str | Path) -> list[dict[str, Any]]:
    """The lines of ``<run>/events.jsonl`` as dicts (bad lines skipped).

    Example:
        >>> read_run_events("/nonexistent")
        []
    """
    p = Path(run_dir) / "events.jsonl"
    if not p.is_file():
        return []
    out = []
    for line in p.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def write_backfilled_run(src: str | Path, dst: str | Path, n_max: int = 120) -> dict[str, Any]:
    """Write ``dst`` = ``src`` with stage events: ``events.jsonl`` (new), ``state.jsonl`` (copied), ``scene.json``
    (copied or rebuilt, for the 3D view), ``video/`` and ``calls/`` linked to the source folders (nothing in ``src``
    changes). Refuses (``ValueError``, nothing written) when ``dst`` is ``src`` or already holds an ``events.jsonl``.
    Returns the :func:`add_stages` report.

    Example:
        >>> import tempfile
        >>> s, d = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp()) / "out"
        >>> _ = (s / "events.jsonl").write_text(json.dumps({"kind": "user_message", "run_id": "r", "seq": 0, "t_wall": 0.0, "text": "hi"}) + "\\n")
        >>> write_backfilled_run(s, d)["added"], (d / "events.jsonl").is_file()
        (0, True)
    """
    s, d = check_new_run_folder(src, dst)
    events, info = add_stages(read_run_events(s), s, n_max)
    write_run_copy(s, d, events, "stages_backfill.json", info)
    return info


def check_new_run_folder(src: str | Path, dst: str | Path) -> tuple[Path, Path]:
    """``(src, dst)`` resolved, after refusing (``ValueError``) a ``dst`` that is ``src`` or already holds an
    ``events.jsonl`` (a derived run never overwrites a recorded one).

    Example:
        >>> import tempfile; s = Path(tempfile.mkdtemp())
        >>> check_new_run_folder(s, s / "new")[1].name
        'new'
        >>> try:
        ...     check_new_run_folder(s, s)
        ... except ValueError as e:
        ...     print("source run" in str(e))
        True
    """
    s, d = Path(src).resolve(), Path(dst).resolve()
    if d == s:
        raise ValueError(f"--out is the source run ({s.name}): write into a new folder")
    if (d / "events.jsonl").exists():
        raise ValueError(f"{d.name} already holds an events.jsonl: choose a new folder (nothing was written)")
    return s, d


def write_run_copy(src: Path, dst: Path, events: list[dict[str, Any]], report_file: str, report: dict[str, Any]) -> None:
    """Write ``dst`` as a replayable copy of ``src`` with ``events``: ``events.jsonl``, ``state.jsonl`` copied,
    ``scene.json`` (copied or rebuilt), ``video/`` and ``calls/`` linked, ``report_file`` = ``{"source_run", **report}``.
    Call :func:`check_new_run_folder` first.

    Example:
        >>> import tempfile; s, d = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp()) / "o"
        >>> write_run_copy(s, d, [{"kind": "user_message"}], "r.json", {"n": 1}); sorted(p.name for p in d.iterdir())
        ['events.jsonl', 'r.json']
    """
    import shutil

    d = Path(dst)
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "events.jsonl", "w", encoding="utf-8") as fh:
        for ev in events:
            fh.write(json.dumps(ev) + "\n")
    if (src / "state.jsonl").is_file():
        shutil.copyfile(src / "state.jsonl", d / "state.jsonl")
    from agentic_humanoids.ui.sim3d import scene_spec_for_run, write_scene

    spec, _ = scene_spec_for_run(src)  # the 3D view's scene (the new folder's name no longer names the layout)
    if spec is not None:
        write_scene(d, spec)
    for sub in ("video", "calls"):
        if (src / sub).is_dir() and not (d / sub).exists():
            (d / sub).symlink_to(src / sub, target_is_directory=True)
    (d / report_file).write_text(json.dumps({"source_run": str(src), **report}, indent=1))
