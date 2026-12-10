"""Pipeline stages of one skill call for the agent UI (``skill_stage`` events, CaP-X-style per-step view).

A tool call card in the UI expands into the stages that ran inside it: ``perceive`` / ``segment`` / ``localize``
(perception), ``approach`` (walk into the pick band), ``plan`` (grasp or release plan from the target),
``generate`` (DreamControl through API-1: bank, cache or live candidates), ``refine`` (IK: the pick block, the place
release corrections), ``track`` (SONIC tracking the reference, with the in-loop servo corrections), ``grasp`` /
``release`` and ``verify`` (the success detectors). This module turns what a skill already records (the
``ExecutionResult``: ``metrics``, ``provenance.extra``, ``timings``; its ``telemetry.npz``; the run video's frame
index) into the fields of those events. The SAME functions serve the live emit path (``execute_skill`` at the end of
a call, ``orchestrator.pick.execute`` for the ``running`` markers) and the offline back-fill of a recorded run
(``scripts/ui/add_stages.py``), so a replayed run and a live run show the same stages.

Every stage says where its numbers come from (``source``): ``sim_privileged`` (simulator ground truth),
``camera`` (perception on camera pixels), ``bank`` / ``cache`` / ``live`` (API-1 motion source), ``ik``, ``sonic``,
``detector``. A picture that does not exist yet is a ``placeholder`` image (the UI draws an empty box with its
caption), never a stand-in picture. Pure python + numpy; nothing here can stop a skill (callers guard the emit).

Example (a pick result as the pick executor records it; no telemetry):
    >>> res = {"request_id": "call0_pick_side_table", "skill_id": "pick_side_table", "status": "SUCCEEDED",
    ...        "metrics": {"success": True, "max_lift_m": 0.31, "attach_dist_mm": 72.6},
    ...        "timings": {"generation_s": 1.67, "plan_s": 27.2},
    ...        "provenance": {"extra": {"object_id": "cube_red", "planned_center_w": [0.61, -0.12, 0.91],
    ...                       "api1": {"state": "SUCCEEDED", "source": "bank", "bank_distance_m": 0.0787,
    ...                                "target_rb": [0.23, -0.19, 0.93]}}}}
    >>> [(s["stage"], s["status"], s["source"]) for s in stages_for_result(res)][:3]
    [('plan', 'ok', 'perception target'), ('generate', 'ok', 'bank'), ('track', 'skipped', 'sonic')]
"""

from __future__ import annotations

import bisect
import contextlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from agentic_humanoids.common.events import default_events_config as _caps

__all__ = ["stage_fields", "resample", "FrameIndex", "load_telemetry", "track_numbers", "pick_stages", "place_stages",
           "generic_stages", "stages_for_result", "perception_stages", "running_stage", "emit_stages", "video_cameras",
           "live_frame_index", "result_stages", "dc_text"]  # fmt: skip

#: G1 29-DoF (MuJoCo order) arm joint indices per hand (``schemas.g1.G1_JOINT_NAMES``: 15-21 left, 22-28 right)
ARM_IDX = {"left": list(range(15, 22)), "right": list(range(22, 29))}
SIDE_IDX = {"left": 0, "right": 1}  # telemetry ``palm`` / ``wrist_pos`` rows
_SCALAR = (bool, int, float, str)


def _r(x: Any, d: int = 4) -> Any:
    """Round floats (also inside lists) for an event; other values unchanged.

    Example:
        >>> _r([0.123456, 2, None, "a"], 2)
        [0.12, 2, None, 'a']
    """
    if isinstance(x, bool) or x is None or isinstance(x, str):
        return x
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else round(float(x), d)
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_r(v, d) for v in list(x)]
    if isinstance(x, dict):
        return {k: _r(v, d) for k, v in x.items()}
    return x


def stage_fields(skill: str, stage: str, status: str, *, request_id: str | None = None, title: str = "",
                 summary: str = "", numbers: dict[str, Any] | None = None, series: dict[str, list] | None = None,
                 images: list[dict[str, Any]] | None = None, frame_start: int | None = None, frame_end: int | None = None,
                 source: str | None = None, duration_s: float | None = None) -> dict[str, Any]:  # fmt: skip
    """Fields of one ``skill_stage`` event (``None`` numbers dropped, floats rounded).

    Example:
        >>> f = stage_fields("place", "verify", "ok", numbers={"inside": True, "err": None}, source="detector")
        >>> f["numbers"], f["source"], f["images"]
        ({'inside': True}, 'detector', [])
    """
    return {"skill": skill, "stage": stage, "status": status, "request_id": request_id, "title": title,
            "summary": summary, "numbers": {k: _r(v) for k, v in (numbers or {}).items() if v is not None},
            "series": series, "images": images or [], "frame_start": frame_start, "frame_end": frame_end,
            "source": source, "duration_s": None if duration_s is None else round(max(0.0, float(duration_s)), 3)}  # fmt: skip


def resample(values: Any, n_max: int) -> list[Any]:
    """At most ``n_max`` evenly spaced samples of ``values`` (first and last kept), rounded.

    Example:
        >>> resample(list(range(10)), 4)
        [0, 3, 6, 9]
    """
    v = list(values)
    if len(v) <= n_max or n_max < 2:
        return _r(v)
    idx = np.unique(np.round(np.linspace(0, len(v) - 1, n_max)).astype(int))
    return _r([v[i] for i in idx])


class FrameIndex:
    """Simulator time -> run video frame, from the run video's rows (``video/index.jsonl`` lines, or the live
    recorder's ``rows``; each has ``t_sim``). Frame k = row k (the mp4's k-th frame).

    Example:
        >>> fi = FrameIndex([{"t_sim": 0.04}, {"t_sim": 0.08}, {"t_sim": 0.12}])
        >>> fi.frame_at(0.1), fi.frame_at(0.0), fi.frame_at(9.0), FrameIndex([]).frame_at(1.0)
        (1, 0, 2, None)
    """

    def __init__(self, rows: list[dict[str, Any]] | None) -> None:
        self.t = [float(r["t_sim"]) for r in (rows or []) if r.get("t_sim") is not None]

    @classmethod
    def from_file(cls, path: str | Path) -> FrameIndex:
        """Read ``video/index.jsonl`` (missing file: empty index).

        Example:
            >>> FrameIndex.from_file("/nonexistent/index.jsonl").frame_at(1.0) is None
            True
        """
        p = Path(path)
        if not p.is_file():
            return cls([])
        rows = []
        for line in p.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return cls(rows)

    def frame_at(self, t_sim: float | None) -> int | None:
        """Index of the last frame captured at or before ``t_sim`` (0 before the first; None without frames).

        Example: see the class docstring.
        """
        if not self.t or t_sim is None:
            return None
        return max(0, bisect.bisect_right(self.t, float(t_sim) + 1e-9) - 1)


def load_telemetry(path: str | Path | None) -> dict[str, np.ndarray] | None:
    """Arrays of a skill's ``telemetry.npz`` (None when there is none).

    Example:
        >>> load_telemetry(None) is None, load_telemetry("/nonexistent.npz") is None
        (True, True)
    """
    if path is None or not Path(path).is_file():
        return None
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def call_rows(tel: dict[str, np.ndarray] | None, t_start: float | None = None,
              step_start: int | None = None) -> dict[str, np.ndarray] | None:
    """The rows of a telemetry that belong to one call. A call's ``telemetry.npz`` is CUMULATIVE since the last
    reset (every earlier call of the run is in it) and its ``segment`` column is a counter (``0``, ``1``, ...), not
    a name: keep the rows after ``t_start`` (the sim time of the call's ``skill_start``) and from ``step_start`` on.
    Per-row arrays are sliced, the rest (``body_names``, ``object_ids``) kept. None in -> None out.

    Example (rows at t = 0.02 .. 0.10; the call started at t = 0.06):
        >>> tel = {"time_s": np.arange(1, 6) * 0.02, "step": np.arange(1, 6), "object_ids": np.array(["a", "b"])}
        >>> c = call_rows(tel, t_start=0.06); c["step"].tolist(), c["object_ids"].tolist()
        ([4, 5], ['a', 'b'])
        >>> call_rows(tel, step_start=5)["step"].tolist()
        [5]
    """
    if tel is None or "time_s" not in tel:
        return tel
    t = np.asarray(tel["time_s"], float)
    keep = np.ones(len(t), bool)
    if t_start is not None:
        keep &= t > float(t_start) + 1e-6
    if step_start is not None and "step" in tel:
        keep &= np.asarray(tel["step"]) >= int(step_start)
    if keep.all():
        return tel
    return {k: (np.asarray(v)[keep] if np.ndim(v) and len(v) == len(t) and k not in _NOT_ROWS else v) for k, v in tel.items()}


_NOT_ROWS = ("body_names", "object_ids", "hand_body_names")


def pick_start_step(tel: dict[str, np.ndarray] | None, extra: dict[str, Any], metrics: dict[str, Any]) -> int | None:
    """First control step of the pick segment (``sim.execute(ref, name="pick")``) in a call's rows: the recorded
    ``pick_segment.start_step`` when the result has it; else the start of the segment holding the grasp
    (``attach_step`` / ``grasp_step``); else of the longest segment (the pick is the longest motion of a call: the
    approach walks and the hold are shorter).

    Example (segments 3 (approach, 2 rows) and 4 (pick, 4 rows); the attach is at step 13):
        >>> tel = {"step": np.arange(10, 16), "segment": np.array(["3", "3", "4", "4", "4", "4"])}
        >>> pick_start_step(tel, {}, {"attach_step": 13}), pick_start_step(tel, {}, {})
        (12, 12)
        >>> pick_start_step(tel, {"pick_segment": {"start_step": 11}}, {})
        12
    """
    ps = extra.get("pick_segment") or {}
    if ps.get("start_step") is not None:
        return int(ps["start_step"]) + 1  # rows are recorded after each step: the segment's first row is start + 1
    if tel is None or "step" not in tel or "segment" not in tel or not len(tel["step"]):
        return None
    steps, seg = np.asarray(tel["step"]), np.asarray(tel["segment"]).astype(str)
    anchor = next((metrics.get(k) for k in ("attach_step", "grasp_step") if metrics.get(k) is not None), None)
    if anchor is not None:
        k = int(np.searchsorted(steps, int(anchor)))
        if k < len(steps):
            return int(steps[np.argmax(seg == seg[k])])
    vals, counts = np.unique(seg, return_counts=True)
    return int(steps[np.argmax(seg == vals[np.argmax(counts)])])


def track_numbers(tel: dict[str, np.ndarray] | None, side: str | None,
                  n_max: int = 120) -> tuple[dict[str, Any], dict[str, list] | None]:  # fmt: skip
    """SONIC tracking numbers + plot series of the given telemetry rows (slice them to one call first:
    :func:`call_rows`): per control step the arm joint tracking error (RMS of measured - reference over the hand's 7
    arm joints, deg; needs ``q_ref``), the whole-body RMS (deg) and the palm height.

    Example (synthetic telemetry: a constant 1 deg error on the right arm):
        >>> n = 5; q = np.zeros((n, 29)); qr = q.copy(); qr[:, 22:29] = np.radians(1.0)
        >>> tel = {"time_s": np.arange(n) * 0.02, "q": q, "q_ref": qr, "palm": np.zeros((n, 2, 3))}
        >>> nums, ser = track_numbers(tel, "right")
        >>> nums["arm_err_rms_deg_mean"], nums["arm_err_rms_deg_max"], nums["steps"], len(ser["t_s"])
        (1.0, 1.0, 5, 5)
    """
    if tel is None or "q" not in tel or len(tel["q"]) == 0:
        return {}, None
    keep = np.ones(len(tel["q"]), bool)
    t = np.asarray(tel.get("time_s", np.arange(len(keep)) * 0.02), float)[keep]
    nums: dict[str, Any] = {"steps": int(keep.sum()), "t_start_s": float(t[0]), "t_end_s": float(t[-1])}
    ser: dict[str, list] = {"t_s": resample(t, n_max)}
    if "q_ref" in tel and np.shape(tel["q_ref"]) == np.shape(tel["q"]):
        err = np.degrees(np.asarray(tel["q"], float)[keep] - np.asarray(tel["q_ref"], float)[keep])
        body = np.sqrt(np.mean(err**2, axis=1))
        nums |= {"body_err_rms_deg_mean": float(body.mean()), "body_err_rms_deg_max": float(body.max())}
        ser["body_err_rms_deg"] = resample(body, n_max)
        if side in ARM_IDX:
            arm = np.sqrt(np.mean(err[:, ARM_IDX[side]] ** 2, axis=1))
            nums |= {"arm_err_rms_deg_mean": float(arm.mean()), "arm_err_rms_deg_max": float(arm.max()),
                     "arm_err_rms_deg_final": float(arm[-1])}  # fmt: skip
            ser["arm_err_rms_deg"] = resample(arm, n_max)
    if side in SIDE_IDX and "palm" in tel:
        palm = np.asarray(tel["palm"], float)[keep][:, SIDE_IDX[side]]
        ser["palm_z_m"] = resample(palm[:, 2], n_max)
    return _r(nums), ser


def _frames(fi: FrameIndex | None, t0: float | None, t1: float | None) -> tuple[int | None, int | None]:
    if fi is None:
        return None, None
    return fi.frame_at(t0), fi.frame_at(t1)


def _cam(cameras: list[str] | None, name: str, frame: int | None, caption: str) -> list[dict[str, Any]]:
    """A camera frame image ref when that camera was recorded and the frame is known, else nothing."""
    if frame is None or not cameras or name not in cameras:
        return []
    return [{"camera": name, "video_frame": int(frame), "caption": caption}]


def _placeholder(caption: str) -> dict[str, Any]:
    return {"placeholder": True, "caption": caption}


def _extra(res: dict[str, Any]) -> dict[str, Any]:
    return ((res.get("provenance") or {}).get("extra")) or {}


def dc_text(api1: dict[str, Any] | None) -> tuple[str, dict[str, Any]]:
    """The DreamControl text prompt of an API-1 call, when the call recorded one (``extra.api1.text`` and
    ``prompt_source``, e.g. ``skill_template`` / ``agent``; the live-DC path): ``(summary prefix, numbers)``; both
    empty when absent, so older results are unchanged.

    Example:
        >>> dc_text({"text": "a person reaches for a cube on the table", "prompt_source": "skill_template"})
        ('text "a person reaches for a cube on the table" (skill_template); ', {'text': 'a person reaches for a cube on the table', 'prompt_source': 'skill_template'})
        >>> dc_text({"source": "bank"})
        ('', {})
    """
    a1 = api1 or {}
    t = a1.get("text")
    if not isinstance(t, str) or not t.strip():
        return "", {}
    ps = a1.get("prompt_source")
    return f'text "{t.strip()}"' + (f" ({ps})" if ps else "") + "; ", {"text": t.strip(), **({"prompt_source": ps} if ps else {})}


def _status(ok: bool | None) -> str:
    return "skipped" if ok is None else ("ok" if ok else "failed")


def _tel_window(tel: dict[str, np.ndarray] | None, step_end: int | None = None) -> tuple[float | None, float | None]:
    """(first, last) row time of ``tel``, rows before ``step_end`` only when given."""
    if tel is None or "time_s" not in tel:
        return None, None
    t = np.asarray(tel["time_s"], float)
    if step_end is not None and "step" in tel:
        t = t[np.asarray(tel["step"]) < step_end]
    return (float(t[0]), float(t[-1])) if len(t) else (None, None)


def _step_time(tel: dict[str, np.ndarray] | None, step: Any) -> float | None:
    if tel is None or step is None or "step" not in tel:
        return None
    s = np.asarray(tel["step"])
    k = int(np.searchsorted(s, int(step)))
    k = min(max(k, 0), len(s) - 1)
    return float(np.asarray(tel["time_s"])[k]) if "time_s" in tel else None


# ------------------------------------------------------------------------------------------------------------- pick
def pick_stages(res: dict[str, Any], tel: dict[str, np.ndarray] | None = None, fi: FrameIndex | None = None,
                cameras: list[str] | None = None, n_max: int = 120,
                t_start: float | None = None) -> list[dict[str, Any]]:  # fmt: skip
    """Stages of a ``pick_side_table`` / ``pick_ground`` result: approach, plan, generate, refine, track, grasp,
    verify (a stage whose data the result does not carry is left out; one that did not run is ``skipped``).
    ``tel`` = the call's telemetry, ``t_start`` = the sim time of its ``skill_start`` (rows before it belong to
    earlier calls: :func:`call_rows`).

    Example:
        >>> res = {"request_id": "c0", "skill_id": "pick_side_table", "status": "TASK_FAILED",
        ...        "metrics": {"success": False, "executed": True, "attached": False}, "timings": {},
        ...        "provenance": {"extra": {"failure_mode": "grasp_window", "hand": "left",
        ...                                 "api1": {"state": "SUCCEEDED", "source": "live", "candidates": [
        ...                                     {"index": 0, "valid": True, "ee_error_mm": 4.1}], "selected_index": 0}}}}
        >>> st = {s["stage"]: s for s in pick_stages(res)}
        >>> st["generate"]["numbers"]["n_candidates"], st["grasp"]["status"], st["verify"]["status"]
        (1, 'failed', 'failed')
    """
    sk, rid = res.get("skill_id", "pick"), res.get("request_id")
    ex, m, tm = _extra(res), res.get("metrics") or {}, res.get("timings") or {}
    side = ex.get("hand") or (ex.get("grasp_plan") or {}).get("side")
    out: list[dict[str, Any]] = []
    S = lambda *a, **k: stage_fields(sk, *a, request_id=rid, **k)  # noqa: E731
    tel = call_rows(tel, t_start)
    s0 = pick_start_step(tel, ex, m)  # the approach walks are the rows before it, the pick (+ hold) the rows from it

    if ex.get("approach_final") or ex.get("approach"):
        fin = ex.get("approach_final") or {}
        t0, t1 = _tel_window(tel, s0)  # (None, None) when the call did not walk
        f0, f1 = _frames(fi, t0, t1)
        out.append(S("approach", _status(fin.get("in_band", ex.get("approach_in_reach"))), title="Approach (walk into the pick band)",
                     summary=f"{ex.get('approach_walks', 0)} walk(s); object in band: {fin.get('in_band')} ({fin.get('reason')})",
                     numbers={"walks": ex.get("approach_walks"), "object_rb": fin.get("object_rb"), "band_target_rb": fin.get("target_rb"),
                              "yaw_err_rad": fin.get("yaw_err"), "reason": fin.get("reason")},
                     frame_start=f0, frame_end=f1, source="sim_privileged (pelvis) + target",
                     images=_cam(cameras, "world", f1, "world camera at the end of the approach")))  # fmt: skip
    gp = ex.get("grasp_plan") or {}
    if ex.get("planned_center_w") is not None or gp:
        terr = ex.get("target_error_mm")
        out.append(S("plan", "ok" if gp or ex.get("api1") else "failed", title="Grasp plan (target -> palm waypoints)",
                     summary=f"{side or '?'} hand, {gp.get('style', ex.get('grasp_style', ''))} grasp on {ex.get('object_id')}"
                             + (f"; planned centre {terr} mm from the simulator's" if terr is not None else ""),
                     numbers={"object_id": ex.get("object_id"), "planned_center_w": ex.get("planned_center_w"),
                              "true_center_w (sim)": ex.get("true_center_w"), "target_error_mm": terr,
                              "stance_w": (ex.get("stance_w") or {}).get("pos"), "stance_yaw_rad": (ex.get("stance_w") or {}).get("yaw"),
                              "grasp_w": gp.get("grasp_w"), "pre_w": gp.get("pre_w"), "lift_w": gp.get("lift_w"),
                              "hand_yaw_deg": m.get("hand_yaw_deg"), "plan_s": (ex.get("timings_extra_s") or {}).get("plan_s")},
                     # a planned centre exactly on the simulator's is a privileged target (gt perception or target_source=sim)
                     source="sim_privileged target" if terr == 0.0 else "perception target"))  # fmt: skip
    a1 = ex.get("api1") or {}
    if a1:
        ok = a1.get("state") == "SUCCEEDED"
        cands = a1.get("candidates") or []
        src = a1.get("source") or "api1"
        how = {"bank": "nearest pre-generated DreamControl clip from the pick bank",
               "cache": "cached DreamControl generation", "live": "DreamControl generated now"}.get(src, src)
        err = a1.get("error") or {}
        summ = (f"{how}; " + (f"bank clip {a1['bank_distance_m'] * 100:.1f} cm from the target" if a1.get("bank_distance_m") is not None else
                              f"{len(cands)} candidates, chose #{a1.get('selected_index')}" if cands else "")
                if ok else f"no motion: {err.get('code')} {((err.get('detail') or {}).get('reason')) or ''}")  # fmt: skip
        tx, txn = dc_text(a1)
        out.append(S("generate", "ok" if ok else "failed", title="DreamControl motion (API-1)", summary=(tx + summ).strip("; "),
                     numbers={**txn, "source": src, "profile": a1.get("profile"), "variant": a1.get("variant"),
                              "target_rb": a1.get("target_rb"), "target_waypoint": a1.get("target_waypoint"),
                              "bank_distance_m": a1.get("bank_distance_m"), "n_candidates": len(cands) or None,
                              "selected_index": a1.get("selected_index"), "generation_s": a1.get("generation_s", tm.get("generation_s")),
                              "clip_start_offset_m": a1.get("clip_start_offset_m"), "retreat": a1.get("api1_retreat") or ex.get("api1_retreat"),
                              "motion_path": a1.get("motion_path"), "error": err.get("code"),
                              "candidates": [{k: c.get(k) for k in ("index", "valid", "score", "ee_error_mm", "rejection_reasons") if c.get(k) is not None}
                                             for c in cands][:_caps().stage_candidates_max] or None},
                     source=src, duration_s=a1.get("generation_s", tm.get("generation_s"))))  # fmt: skip
        if not ok:
            return out
    blk = ex.get("pick_block") or {}
    if blk or ex.get("clearance_replans"):
        clr = ex.get("clearance") or {}
        out.append(S("refine", "ok" if blk else "failed", title="IK refinement (clip -> pick block)",
                     summary=(f"{blk.get('reach_mode', '')} reach; IK error max {blk.get('ik_err_max_mm')} mm; "
                              f"table penetration {m.get('plan_table_penetration_mm')} mm; {m.get('clearance_replans', 0):.0f} re-plan(s)") if blk
                             else f"no IK pick block: {ex.get('failure_mode')}",
                     numbers={"reach_mode": blk.get("reach_mode"), "ik_err_max_mm": blk.get("ik_err_max_mm"),
                              "transit_ik_err_mm": blk.get("transit_ik_err_mm"), "phase_frames": blk.get("counts"),
                              "contact_frame": blk.get("contact_frame"), "dc_contact_frame": blk.get("dc_contact_frame"),
                              "table_penetration_mm": m.get("plan_table_penetration_mm"), "object_contact_frames": clr.get("object_contact_frames"),
                              "clearance_replans": m.get("clearance_replans"), "waypoints_pelvis": blk.get("waypoints_pelvis")},
                     source="ik"))  # fmt: skip
        if not blk:
            return out
    executed = m.get("executed")
    ran = executed or m.get("fell")  # a pick that did not reach SONIC has no tracking rows of its own
    nums, ser = track_numbers(call_rows(tel, step_start=s0), side, n_max) if ran else ({}, None)
    t0, t1 = nums.get("t_start_s"), nums.get("t_end_s")
    f0, f1 = _frames(fi, t0, t1)
    servo = ex.get("servo") or []
    sv = [s for s in servo if s.get("err_mm") is not None]
    if sv:
        ser = ser or {}
        # a servo log ``step`` is the loop index k inside the pick segment: its row is s0 + k
        ser["servo_t_s"] = [None if s0 is None else _r(_step_time(tel, s0 + int(s.get("step", 0)))) for s in sv]
        ser["servo_err_mm"] = [_r(float(np.linalg.norm(s["err_mm"])), 1) for s in sv]
    out.append(S("track", "skipped" if not executed else ("failed" if m.get("fell") else "ok"),
                 title="SONIC tracking + in-loop IK corrections",
                 summary=(f"{m.get('duration_s')} s on SONIC; arm tracking error {nums.get('arm_err_rms_deg_mean')} deg mean; "
                          f"{m.get('servo_updates', 0):.0f} servo re-solves; pelvis drift {m.get('drift_mm')} mm") if executed else "not executed",
                 numbers={**{k: v for k, v in nums.items() if k not in ("t_start_s", "t_end_s")}, "duration_s": m.get("duration_s"),
                          "servo_updates": m.get("servo_updates"), "drift_mm": m.get("drift_mm"), "fell": m.get("fell"),
                          "palm_err_at_contact_mm": m.get("palm_err_at_contact_mm"),
                          "servo_err_mm_first_last": [ser["servo_err_mm"][0], ser["servo_err_mm"][-1]] if sv else None},
                 series=ser, frame_start=f0, frame_end=f1, source="sonic", duration_s=m.get("duration_s"),
                 images=_cam(cameras, "closeup", f1, "close-up camera at the end of the pick")))  # fmt: skip
    if not executed:
        return out
    if is_physics_grasp(ex, tel):  # articulated Dex3 fingers (wave6/real-grasp): finger rows instead of the attach
        out.append(physics_grasp_stage(res, call_rows(tel, step_start=s0), s0, fi, cameras, n_max))
    else:
        out.append(_attach_grasp_stage(res, tel, s0, fi, cameras))
    pdet = ex.get("pick_detector") or {}
    cimg, cnum, csum = camera_check_parts(ex.get("camera_check"), m.get("success"))
    out.append(S("verify", "ok" if m.get("success") else "failed", title="Verify: object lifted (pick detector" + (" + camera)" if cnum else ")"),
                 summary=f"lift {m.get('max_lift_m')} m (need {(pdet.get('thresholds') or {}).get('lift_m')}), held {m.get('hold_time_s')} s; "
                         + ("success" if m.get("success") else f"failed: {ex.get('failure_mode')}") + csum,
                 numbers={"success": m.get("success"), "max_lift_m": m.get("max_lift_m"), "hold_time_s": m.get("hold_time_s"),
                          "dropped": m.get("dropped"), "thresholds": pdet.get("thresholds"), "failure_mode": ex.get("failure_mode"), **cnum},
                 frame_end=f1, source="detector (sim privileged object pose)" + (" + camera check" if cnum else ""),
                 images=_cam(cameras, "closeup", f1, "close-up camera when the detector decided") + cimg))  # fmt: skip
    return out


def _attach_grasp_stage(res: dict[str, Any], tel: dict[str, np.ndarray] | None, s0: int | None, fi: FrameIndex | None,
                        cameras: list[str] | None) -> dict[str, Any]:  # fmt: skip
    """The grasp stage of an attachment grasp (the object is welded to the palm point inside the grasp window)."""
    sk, rid = res.get("skill_id", "pick"), res.get("request_id")
    ex, m = _extra(res), res.get("metrics") or {}
    S = lambda *a, **k: stage_fields(sk, *a, request_id=rid, **k)  # noqa: E731
    att_step = m.get("attach_step")
    if att_step is None:  # ``grasp_events`` are cumulative over the run: this call's last attach of its object
        ge = [e for e in ex.get("grasp_events") or [] if e.get("kind") == "attach" and e.get("object_id") == ex.get("object_id")
              and (s0 is None or (e.get("step") or 0) >= s0)]  # fmt: skip
        att_step = ge[-1].get("step") if ge else None
    if att_step is None:  # no attach: the step of the palm's closest approach in the grasp window
        att_step = m.get("grasp_step")
    t_att = _step_time(tel, att_step)
    f_att = None if fi is None else fi.frame_at(t_att)
    mode = ex.get("grasp_mode") or ""
    return S("grasp", "ok" if m.get("attached") else "failed", title="Grasp (" + (mode.split(" ")[0] or "attach") + ")",
                 summary=(f"attached at {m.get('attach_dist_mm')} mm from the palm point, snap {m.get('snap_mm')} mm / {m.get('snap_deg')} deg"
                          if m.get("attached") else f"no grasp: {ex.get('failure_mode')} (palm-object min {m.get('palm_obj_min_mm')} mm)")
                         + (f" · {mode}" if mode else ""),
                 numbers={"grasp_mode": mode, "attached": m.get("attached"), "attach_dist_mm": m.get("attach_dist_mm"),
                          "attach_centre_mm": m.get("attach_centre_mm"), "snap_mm": m.get("snap_mm"), "snap_deg": m.get("snap_deg"),
                          "palm_obj_min_mm": m.get("palm_obj_min_mm"), "window_opened": m.get("window_opened"),
                          "attach_refusals": ex.get("attach_refusals"), "contacts": ex.get("contacts"), "finger_q": ex.get("finger_q")},
                 frame_start=f_att, frame_end=f_att, source="sim (grasp window)",
                 images=_cam(cameras, "hand", f_att, "hand camera at the grasp step" if m.get("attached")
                             else "hand camera at the palm's closest approach (no attach)"))  # fmt: skip


def is_physics_grasp(extra: dict[str, Any], tel: dict[str, np.ndarray] | None = None) -> bool:
    """True when the pick ran with articulated fingers (``grasp_mode: physics``, branch wave6/real-grasp): its
    ``extra.grasp_mode`` text starts with ``physics``, or the telemetry's ``grasp_mode`` says so.

    Example:
        >>> is_physics_grasp({"grasp_mode": "physics (articulated Dex3 fingers ...)"}), is_physics_grasp({"grasp_mode": "attach (...)"})
        (True, False)
    """
    if str(extra.get("grasp_mode") or "").startswith("physics"):
        return True
    return tel is not None and "grasp_mode" in tel and str(np.asarray(tel["grasp_mode"])) == "physics"


def physics_grasp_stage(res: dict[str, Any], rows: dict[str, np.ndarray] | None, s0: int | None = None,
                        fi: FrameIndex | None = None, cameras: list[str] | None = None, n_max: int = 120) -> dict[str, Any]:  # fmt: skip
    """The grasp stage of a physics (finger) grasp: the fingers close when the grasp window opens and the object is
    held by finger contact and friction (no weld). ``rows`` = the pick's telemetry rows (:func:`call_rows`) with the
    recorder columns of wave6/real-grasp: ``finger_closure`` (N, 2: left, right; 0 open .. 1 closed), ``finger_q``
    (N, 2, 7; rad) and ``finger_contact_n`` (N: contact force on the grasping hand's finger links). Grasp events
    ``close`` / ``held`` / ``lost`` / ``open`` come from ``extra.grasp_events`` (cumulative over the run: only
    those from ``s0`` on count). The frame is the object's first ``held`` (else the ``close``).

    Example (synthetic: the right hand closes at step 3 and holds from step 5):
        >>> n = 8; cl = np.zeros((n, 2)); cl[3:, 1] = np.linspace(0.2, 0.9, 5)
        >>> rows = {"step": np.arange(1, n + 1), "time_s": np.arange(1, n + 1) * 0.02, "finger_closure": cl,
        ...         "finger_q": np.zeros((n, 2, 7)), "finger_contact_n": np.r_[np.zeros(4), np.full(4, 6.5)]}
        >>> res = {"skill_id": "pick_side_table", "metrics": {"attached": True}, "provenance": {"extra": {
        ...        "object_id": "cube_red", "hand": "right", "grasp_mode": "physics (articulated Dex3 fingers ...)",
        ...        "grasp_events": [{"kind": "close", "object_id": "cube_red", "step": 3},
        ...                         {"kind": "held", "object_id": "cube_red", "step": 5}]}}}
        >>> st = physics_grasp_stage(res, rows, s0=1)
        >>> st["title"], st["status"], st["numbers"]["held_step"], st["numbers"]["contact_n_max"], len(st["series"]["finger_closure"])
        ('Grasp: fingers (physics)', 'ok', 5, 6.5, 8)
    """
    sk, rid = res.get("skill_id", "pick"), res.get("request_id")
    ex, m = _extra(res), res.get("metrics") or {}
    side = ex.get("hand") or (ex.get("grasp_plan") or {}).get("side")
    si = SIDE_IDX.get(side, 1)
    oid = ex.get("object_id")
    evs = [e for e in ex.get("grasp_events") or [] if s0 is None or (e.get("step") or 0) >= s0]
    ev_close = next((e for e in evs if e.get("kind") == "close"), None)
    ev_held = next((e for e in evs if e.get("kind") == "held" and e.get("object_id") == oid), None)
    n_lost = sum(1 for e in evs if e.get("kind") == "lost" and e.get("object_id") == oid)
    held = bool(m.get("attached")) or ev_held is not None
    step = (ev_held or ev_close or {}).get("step")
    fr = None if fi is None else fi.frame_at(_step_time(rows, step))
    nums: dict[str, Any] = {"grasp_mode": ex.get("grasp_mode"), "held": held, "object_id": oid, "hand": side,
                            "close_step": (ev_close or {}).get("step"), "held_step": (ev_held or {}).get("step"),
                            "lost_events": n_lost, "obj_in_palm_m (at held)": (ev_held or {}).get("obj_in_palm_m"),
                            "palm_obj_min_mm": m.get("palm_obj_min_mm"), "max_lift_m": m.get("max_lift_m")}  # fmt: skip
    ser: dict[str, list] | None = None
    if rows is not None and "finger_closure" in rows and len(rows["finger_closure"]):
        tt = np.asarray(rows["time_s"], float) if "time_s" in rows else np.arange(len(rows["finger_closure"])) * 0.02
        cl = np.asarray(rows["finger_closure"], float)[:, si]
        ser = {"t_s": resample(tt, n_max), "finger_closure": resample(cl, n_max)}
        nums["closure_max"] = float(cl.max())
        if "finger_contact_n" in rows:
            cn = np.asarray(rows["finger_contact_n"], float).reshape(len(tt), -1)[:, 0]
            ser["finger_contact_n"] = resample(cn, n_max)
            nums |= {"contact_n_max": float(cn.max()), "contact_n_final": float(cn[-1])}
        if "finger_q" in rows and step is not None and "step" in rows:
            k = int(np.clip(np.searchsorted(np.asarray(rows["step"]), int(step)), 0, len(tt) - 1))
            nums["finger_q_deg (at held)"] = np.round(np.degrees(np.asarray(rows["finger_q"], float)[k, si]), 1).tolist()
    summ = (f"{side or '?'} hand fingers closed at step {nums['close_step']}; "
            + (f"holding {oid} by finger contact from step {nums['held_step']}" if held else f"not held ({ex.get('failure_mode')})")
            + (f"; contact up to {nums['contact_n_max']:.1f} N" if "contact_n_max" in nums else "")
            + (f"; lost {n_lost}x" if n_lost else ""))  # fmt: skip
    return stage_fields(sk, "grasp", "ok" if held else "failed", request_id=rid, title="Grasp: fingers (physics)", summary=summ,
                        numbers=_r(nums), series=ser, frame_start=fr, frame_end=fr, source="sim (finger contact, physics; no attachment)",
                        images=_cam(cameras, "hand", fr, "hand camera when the fingers hold the object" if held
                                    else "hand camera when the fingers closed"))  # fmt: skip


# ------------------------------------------------------------------------------------------------------------ place
def place_stages(res: dict[str, Any], tel: dict[str, np.ndarray] | None = None, fi: FrameIndex | None = None,
                 cameras: list[str] | None = None, n_max: int = 120,
                 t_start: float | None = None) -> list[dict[str, Any]]:  # fmt: skip
    """Stages of a ``place`` result: plan (release point, IK), track (SONIC carries the arm), refine (release
    corrections: measured error per check), release, verify (container detector).

    Example:
        >>> res = {"request_id": "c1", "skill_id": "place", "status": "SUCCEEDED",
        ...        "metrics": {"success": True, "executed": True, "released": True, "release_err_xy_mm": 10.8},
        ...        "provenance": {"extra": {"container_id": "bucket_red", "hand": "right",
        ...                                 "release_corrections": [{"iteration": 0, "err_xy_mm": 78.5, "ok": False},
        ...                                                         {"iteration": 1, "err_xy_mm": 10.8, "ok": True}],
        ...                                 "container_detector": {"success": True, "reason": "inside"}}}}
        >>> st = {s["stage"]: s for s in place_stages(res)}
        >>> st["refine"]["series"]["err_xy_mm"], st["verify"]["status"]
        ([78.5, 10.8], 'ok')
    """
    sk, rid = res.get("skill_id", "place"), res.get("request_id")
    ex, m = _extra(res), res.get("metrics") or {}
    side = ex.get("hand")
    S = lambda *a, **k: stage_fields(sk, *a, request_id=rid, **k)  # noqa: E731
    out: list[dict[str, Any]] = []
    tel = call_rows(tel, t_start)
    pp = ex.get("place_plan") or {}
    if pp or ex.get("container_id"):
        out.append(S("plan", "ok" if pp else "failed", title="Release plan (IK over the container)",
                     summary=(f"hold {ex.get('held_object')} over {ex.get('container_id')} ({ex.get('place_release_mode', '')}); "
                              f"arm IK error {pp.get('ik_err_mm')} mm") if pp else f"no release pose: {ex.get('failure_mode')}",
                     numbers={"container": ex.get("container_id"), "held_object": ex.get("held_object"),
                              "object_target_w": ex.get("object_target_w"), "palm_target_w": pp.get("palm_target_w"),
                              "ik_err_mm": pp.get("ik_err_mm"), "planned_clearance_above_rim_m": m.get("planned_clearance_above_rim_m"),
                              "options": ex.get("place_options"), "container_inner_aabb (sim)": ex.get("container_inner_aabb")},
                     source="ik"))  # fmt: skip
    if not m.get("executed"):
        return out
    nums, ser = track_numbers(tel, side, n_max)
    f0, f1 = _frames(fi, nums.get("t_start_s"), nums.get("t_end_s"))
    out.append(S("track", "failed" if m.get("fell") else "ok", title="SONIC tracking (carry to the release pose)",
                 summary=f"arm tracking error {nums.get('arm_err_rms_deg_mean')} deg mean, {nums.get('arm_err_rms_deg_max')} deg max",
                 numbers={k: v for k, v in nums.items() if k not in ("t_start_s", "t_end_s")}, series=ser, frame_start=f0,
                 frame_end=f1, source="sonic", images=_cam(cameras, "closeup", f1, "close-up camera at the release pose")))  # fmt: skip
    rc = ex.get("release_corrections") or []
    if rc:
        out.append(S("refine", "ok" if any(r.get("ok") for r in rc) else "failed", title="IK release corrections (measured object vs plan)",
                     summary=" -> ".join(f"{r.get('err_xy_mm')} mm" for r in rc) + f"; stop: {ex.get('release_correction_stop')}",
                     numbers={"checks": len(rc), "err_xy_mm_first": rc[0].get("err_xy_mm"), "err_xy_mm_last": rc[-1].get("err_xy_mm"),
                              "max_step_deg": [((r.get("correction") or {}).get("step_max_deg")) for r in rc],
                              "tracking_err_mm": [r.get("tracking_err_mm") for r in rc], "reverted_to": ex.get("release_reverted_to")},
                     series={"check": list(range(len(rc))), "err_xy_mm": [_r(r.get("err_xy_mm"), 1) for r in rc]},
                     source="ik + sim_privileged object pose"))  # fmt: skip
    rel = ex.get("release") or {}
    cd = ex.get("container_detector") or {}
    t_rel = cd.get("release_time_s")
    f_rel = None if fi is None else fi.frame_at(t_rel)
    out.append(S("release", "ok" if m.get("released") else "failed", title="Release (open the grasp)",
                 summary=f"released {m.get('release_err_xy_mm')} mm (xy) from the planned point, {m.get('release_clearance_above_rim_m')} m above the rim"
                         if m.get("released") else "not released (object not over the opening)",
                 numbers={"released": m.get("released"), "release_err_xy_mm": m.get("release_err_xy_mm"),
                          "release_palm_err_mm": m.get("release_palm_err_mm"), "object_planned_w": rel.get("object_planned_w"),
                          "object_measured_w (sim)": rel.get("object_measured_w"), "inside_opening": m.get("release_inside_opening"),
                          "still_holding": m.get("still_holding")},
                 frame_start=f_rel, frame_end=f_rel, source="sim_privileged object pose",
                 images=_cam(cameras, "hand", f_rel, "hand camera at the release")))  # fmt: skip
    if is_physics_grasp(ex, tel) and tel is not None and "finger_closure" in tel and len(tel["finger_closure"]):
        # physics grasp: releasing = the fingers open (``open`` grasp event); the closure curve shows it
        si = SIDE_IDX.get(side, 1)
        ev_open = next((e for e in reversed(ex.get("grasp_events") or []) if e.get("kind") == "open"), None)
        tt = np.asarray(tel["time_s"], float) if "time_s" in tel else np.arange(len(tel["finger_closure"])) * 0.02
        rs = out[-1]
        rs["title"] = "Release: fingers open (physics)"
        rs["series"] = {"t_s": resample(tt, n_max), "finger_closure": resample(np.asarray(tel["finger_closure"], float)[:, si], n_max)}
        if ev_open is not None:
            rs["numbers"]["fingers_open_step"] = ev_open.get("step")
        if f_rel is None and ev_open is not None and fi is not None:
            rs["frame_start"] = rs["frame_end"] = fi.frame_at(_step_time(tel, ev_open.get("step")))
    fin = cd.get("final") or {}
    cimg, cnum, csum = camera_check_parts(ex.get("camera_check"), m.get("success"))
    out.append(S("verify", "ok" if m.get("success") else "failed",
                 title="Verify: object in the container (container detector" + (" + camera)" if cnum else ")"),
                 summary=f"{cd.get('reason')}; final xy error {m.get('place_xy_err_mm')} mm, settled {m.get('settle_time_s')} s" + csum,
                 numbers={"success": m.get("success"), "reason": cd.get("reason"), "place_xy_err_mm": m.get("place_xy_err_mm"),
                          "final_pos_w (sim)": fin.get("pos"), "settled": fin.get("settled"), "basket_detector": m.get("basket_detector_success"),
                          "thresholds": cd.get("thresholds"), **cnum},
                 frame_end=f1, source="detector (sim privileged object pose)" + (" + camera check" if cnum else ""),
                 images=_cam(cameras, "closeup", f1, "close-up camera when the detector decided") + cimg))  # fmt: skip
    return out


# ---------------------------------------------------------------------------------------------------------- generic
def generic_stages(res: dict[str, Any], tel: dict[str, np.ndarray] | None = None, fi: FrameIndex | None = None,
                   cameras: list[str] | None = None, n_max: int = 120,
                   t_start: float | None = None) -> list[dict[str, Any]]:  # fmt: skip
    """Stages of any other skill (``shift_stance``, ``return_to_ready``, ``rotate_wrist``, press, walk, ...): the
    motion source when it has one, SONIC tracking from its telemetry, and an ``execute`` summary of its metrics.

    Example:
        >>> res = {"request_id": "c4", "skill_id": "shift_stance", "status": "SUCCEEDED", "metrics": {"moved_m": 0.12}}
        >>> [(s["stage"], s["status"]) for s in generic_stages(res)]
        [('execute', 'ok')]
    """
    sk, rid = res.get("skill_id", "skill"), res.get("request_id")
    ex, m = _extra(res), res.get("metrics") or {}
    out: list[dict[str, Any]] = []
    a1 = ex.get("api1") or {}
    if a1:
        out.append(stage_fields(sk, "generate", "ok" if a1.get("state") == "SUCCEEDED" else "failed", request_id=rid,
                                title="DreamControl motion (API-1)", summary=dc_text(a1)[0] + f"source {a1.get('source')}",
                                numbers={**dc_text(a1)[1], **{k: a1.get(k) for k in ("source", "profile", "variant", "target_rb", "bank_distance_m", "generation_s")}},
                                source=a1.get("source")))  # fmt: skip
    nums, ser = track_numbers(call_rows(tel, t_start), ex.get("hand"), n_max)
    if nums:
        f0, f1 = _frames(fi, nums.get("t_start_s"), nums.get("t_end_s"))
        out.append(stage_fields(sk, "track", "ok", request_id=rid, title="SONIC tracking",
                                summary=f"{nums.get('steps')} control steps; body tracking error {nums.get('body_err_rms_deg_mean')} deg mean",
                                numbers={k: v for k, v in nums.items() if k not in ("t_start_s", "t_end_s")}, series=ser,
                                frame_start=f0, frame_end=f1, source="sonic",
                                images=_cam(cameras, "world", f1, "world camera at the end")))  # fmt: skip
    err = res.get("error") or {}
    scal = {k: v for k, v in m.items() if isinstance(v, _SCALAR)}
    ok = res.get("status") == "SUCCEEDED"
    out.append(stage_fields(sk, "execute", "ok" if ok else "failed", request_id=rid, title=f"{sk} result",
                            summary=res.get("status", "") + (f": {err.get('code')} {err.get('message', '')}" if err else ""),
                            numbers=dict(list(scal.items())[:_caps().stage_numbers_max]), source="sim"))  # fmt: skip
    return out


def stages_for_result(res: dict[str, Any], tel: dict[str, np.ndarray] | None = None, fi: FrameIndex | None = None,
                      cameras: list[str] | None = None, n_max: int = 120,
                      t_start: float | None = None) -> list[dict[str, Any]]:  # fmt: skip
    """Stages of one ``ExecutionResult`` (as a JSON dict): pick, place or generic (see the module doc).

    Example: see the module doc.
    """
    sk = res.get("skill_id")
    if sk in ("pick_side_table", "pick_ground"):
        return pick_stages(res, tel, fi, cameras, n_max, t_start)
    if sk == "place":
        return place_stages(res, tel, fi, cameras, n_max, t_start)
    return generic_stages(res, tel, fi, cameras, n_max, t_start)


# ---------------------------------------------------------------------------------------------- camera check
CAMERA_CHECK_PLACEHOLDER = "camera completion check (head camera + VLM): not in this run"


def camera_check_parts(check: dict[str, Any] | None, detector_success: bool | None = None,
                       ) -> tuple[list[dict[str, Any]], dict[str, Any], str]:  # fmt: skip
    """Pictures, numbers and a summary suffix of a **camera completion check** for a ``verify`` stage; with no check,
    the labelled placeholder picture (and no numbers).

    Contract (what ``wave6/perception-loop``'s post-pick / post-place camera check writes, as
    ``ExecutionResult.provenance.extra["camera_check"]``, or passes to :func:`camera_check_stage`); every key optional:

    * ``verdict`` (str: ``inside`` / ``not_inside`` / ``lifted`` / ``on_table`` / ...), ``success`` (bool: the camera's
      yes / no for the skill's goal), ``confidence`` (0..1), ``backend`` (e.g. ``hsv_ransac``, ``vlm:<model>``);
    * ``object_id``, ``container_id``;
    * ``frame_path``, ``mask_path``, ``overlay_path``: pictures inside the run folder (relative paths, png / jpg /
      webp / svg; served by ``GET /api/file/<path>``), or ``camera`` + ``video_frame`` (a frame of the run video);
    * ``detector_success`` (the simulator detector's verdict it was compared with; default: the stage's own) and
      ``agrees_with_detector`` (default: computed from the two);
    * ``numbers``: any measured values to list (e.g. ``{"centroid_err_mm": 12.3, "mask_px": 812}``).

    Example:
        >>> cc = {"verdict": "inside", "success": True, "frame_path": "calls/c1/check.jpg", "mask_path": "calls/c1/mask.png",
        ...       "backend": "hsv_ransac", "numbers": {"mask_px": 812}}
        >>> imgs, nums, summ = camera_check_parts(cc, detector_success=True)
        >>> [i["path"] for i in imgs], nums["camera_agrees_with_detector"], summ
        (['calls/c1/check.jpg', 'calls/c1/mask.png'], True, '; camera: inside (agrees with the detector)')
        >>> camera_check_parts(None)[0][0]["placeholder"], camera_check_parts(None)[1]
        (True, {})
    """
    if not check:
        return [_placeholder(CAMERA_CHECK_PLACEHOLDER)], {}, ""
    imgs: list[dict[str, Any]] = []
    for key, cap in (("frame_path", "camera check: frame"), ("overlay_path", "camera check: overlay"), ("mask_path", "camera check: mask")):
        if check.get(key):
            imgs.append({"path": str(check[key]), "caption": cap + (f" ({check.get('backend')})" if check.get("backend") else "")})
    if not imgs and check.get("camera") and check.get("video_frame") is not None:
        imgs.append({"camera": str(check["camera"]), "video_frame": int(check["video_frame"]), "caption": "camera check: frame"})
    det = check.get("detector_success", detector_success)
    ok = check.get("success")
    agree = check.get("agrees_with_detector")
    if agree is None and ok is not None and det is not None:
        agree = bool(ok) == bool(det)
    nums = {"camera_verdict": check.get("verdict"), "camera_success": ok, "camera_confidence": check.get("confidence"),
            "camera_backend": check.get("backend"), "camera_agrees_with_detector": agree,
            **{f"camera_{k}": v for k, v in (check.get("numbers") or {}).items()}}  # fmt: skip
    summ = f"; camera: {check.get('verdict') or ('yes' if ok else 'no' if ok is not None else '?')}"
    summ += "" if agree is None else (" (agrees with the detector)" if agree else " (DISAGREES with the detector)")
    return imgs, {k: v for k, v in nums.items() if v is not None}, summ


def camera_check_stage(check: dict[str, Any], skill: str, request_id: str | None = None) -> dict[str, Any]:
    """A ``verify`` stage made only of a camera check (contract: :func:`camera_check_parts`), for a stand-alone
    check (its own tool call) that a perception loop emits with ``emit_stages``.

    Example:
        >>> st = camera_check_stage({"verdict": "not_inside", "success": False, "detector_success": True}, "check_placed", "c9")
        >>> st["stage"], st["status"], st["source"], st["summary"]
        ('verify', 'failed', 'camera', 'camera: not_inside (DISAGREES with the detector)')
    """
    imgs, nums, summ = camera_check_parts(check)
    ok = check.get("success")
    return stage_fields(skill, "verify", "skipped" if ok is None else ("ok" if ok else "failed"), request_id=request_id,
                        title="Verify: camera completion check", summary=summ.lstrip("; "), numbers=nums,
                        images=imgs, source="camera")  # fmt: skip


# ------------------------------------------------------------------------------------------------------- perception
PRIVILEGED_BACKENDS = {"gt": "sim_privileged", "oracle": "camera (oracle: renderer segmentation ids, privileged)"}
FIXTURE_CLASSES = ("basket",)  # layout fixtures a camera perceiver takes from the scene layout (pick config sort.perception)


def perception_stages(perception: dict[str, Any], info: dict[str, Any] | None = None, skill: str = "perceive",
                      request_id: str | None = None, cameras: list[str] | None = None, video_frame: int | None = None,
                      fixture_classes: tuple[str, ...] | list[str] | None = None) -> list[dict[str, Any]]:  # fmt: skip
    """``perceive`` / ``segment`` / ``localize`` stages of a perception call. ``perception`` = the fields of its
    ``perception_result`` event (``orchestrator.events.perception_fields``). ``info`` = what a camera backend exposes
    about its last frame (contract below): then the stages show its pictures and the per-object pixel -> camera ->
    world -> robot_base numbers.

    The wording follows the backend: ``gt`` = the simulator's scene graph (privileged, no pixels); ``oracle`` = the
    camera with the renderer's segmentation ids (privileged); any other backend (``hsv_ransac``, ``learned``, ...) =
    camera perception, whose masks show only when it exposes ``info``. With a camera backend, objects of
    ``fixture_classes`` (default :data:`FIXTURE_CLASSES`; the sort's buckets, out of the camera's view) come from
    the scene layout and are labelled ``sim_privileged``.

    ``info`` contract (a perceiver attribute ``last_stage_info``, written by camera perception, e.g.
    ``wave6/perception-loop``): ``{"camera": "head", "images": {"rgb": <path>, "mask": <path>, "depth": <path>,
    "target": <path>}, "objects": {<id>: {"pixel_uv": [u, v], "depth_m": d, "p_cam": [x, y, z], "p_world": [..],
    "p_robot_base": [..], "mask_px": n, "points": n, "confidence": c, "err_mm_vs_sim": e}}, "K": [fx, fy, cx, cy]}``;
    image paths are relative to the run folder. Any key may be missing.

    Example (gt perception, then a camera backend that exposes nothing):
        >>> p = {"backend": "gt", "frame": "robot_base", "n_objects": 2, "duration_s": 0.01,
        ...      "objects": [{"id": "cube_red", "class": "cube", "color": "red", "xyz": [0.31, -0.12, 0.91]},
        ...                  {"id": "bucket_red", "class": "basket", "color": "red", "xyz": [0.0, -0.4, 0.58]}]}
        >>> [(s["stage"], s["status"], s["source"]) for s in perception_stages(p)]
        [('perceive', 'ok', 'sim_privileged'), ('segment', 'skipped', 'sim_privileged'), ('localize', 'ok', 'sim_privileged')]
        >>> st = perception_stages(p | {"backend": "hsv_ransac"})
        >>> st[0]["source"], st[1]["summary"], st[2]["numbers"]["bucket_red"]["source"], st[2]["numbers"]["cube_red"]["source"]
        ('camera (hsv_ransac)', 'the hsv_ransac backend did not expose its masks (no last_stage_info)', 'sim_privileged (layout fixture)', 'camera (hsv_ransac)')
    """
    backend = perception.get("backend")
    gt = backend == "gt"
    src = PRIVILEGED_BACKENDS.get(str(backend), f"camera ({backend})")
    fixtures = set(FIXTURE_CLASSES if fixture_classes is None else fixture_classes) if not gt else set()
    imgs = (info or {}).get("images") or {}
    S = lambda *a, **k: stage_fields(skill, *a, request_id=request_id, **k)  # noqa: E731
    no_rgb = ("robot head camera RGB: not captured (gt perception)" if gt else
              f"robot camera RGB: the {backend} backend did not expose its frame")  # fmt: skip
    view = ([{"path": imgs["rgb"], "caption": f"{info.get('camera', 'robot')} camera RGB"}] if imgs.get("rgb") else
            _cam(cameras, "world", video_frame, "world camera (observer view, not the robot's camera)")
            + ([] if info is not None else [_placeholder(no_rgb)]))  # fmt: skip
    out = [S("perceive", "ok" if perception.get("error_code") is None else "failed", title="Perceive (what the robot sees)",
             summary=f"{perception.get('n_objects', 0)} objects · backend {backend}"
                     + (f" ({perception.get('algorithm')})" if perception.get("algorithm") else ""),
             numbers={"backend": backend, "algorithm": perception.get("algorithm"), "frame": perception.get("frame"),
                      "n_objects": perception.get("n_objects"), "duration_s": perception.get("duration_s"),
                      "camera": (info or {}).get("camera"), "K": (info or {}).get("K"),
                      "fixtures_from_layout": sorted(fixtures) or None},
             images=view, frame_end=video_frame, source=src)]  # fmt: skip
    seg_imgs = [{"path": imgs[k], "caption": c} for k, c in (("mask", "segmentation masks"), ("depth", "depth + mask outline"))
                if imgs.get(k)]  # fmt: skip
    objs_info = (info or {}).get("objects") or {}
    seg_none = ("no camera segmentation: positions are the simulator's (privileged)" if gt else
                f"the {backend} backend did not expose its masks (no last_stage_info)")  # fmt: skip
    out.append(S("segment", "ok" if seg_imgs or objs_info else "skipped", title="Segment (masks per object)",
                 summary=f"{len(objs_info)} masks" if objs_info else seg_none,
                 numbers={oid: {"mask_px": o.get("mask_px"), "confidence": o.get("confidence")} for oid, o in objs_info.items()} or {},
                 images=seg_imgs or [_placeholder("segmentation mask overlay: needs camera perception" if gt else
                                                  f"segmentation mask overlay: not exposed by {backend}")], source=src))  # fmt: skip
    rows = {}
    for o in perception.get("objects") or []:
        oi = objs_info.get(o["id"], {})
        osrc = "sim_privileged (layout fixture)" if o.get("class") in fixtures else src
        rows[o["id"]] = {k: v for k, v in {"pixel_uv": oi.get("pixel_uv"), "depth_m": oi.get("depth_m"), "p_cam": oi.get("p_cam"),
                                           "p_world": oi.get("p_world"), perception.get("frame") or "xyz": o.get("xyz"),
                                           "reachable": o.get("reachable"), "err_mm_vs_sim": oi.get("err_mm_vs_sim"),
                                           "source": None if gt else osrc}.items() if v is not None}  # fmt: skip
    tgt = [{"path": imgs["target"], "caption": "estimated centres (cross) vs simulator (ring)"}] if imgs.get("target") else []
    summ = (f"scene graph in {perception.get('frame')} from simulator poses (no pixels involved)" if gt and info is None else
            "depth back-projection per mask, then camera -> world -> robot_base"
            + (f"; {', '.join(sorted(fixtures))} fixtures from the scene layout (privileged)" if fixtures else ""))  # fmt: skip
    out.append(S("localize", "ok" if rows else "failed", title="Localize (pixel -> camera -> world -> robot_base)",
                 summary=summ, numbers=rows, images=tgt, source=src))  # fmt: skip
    return out


def running_stage(skill: str, stage: str, request_id: str | None = None, summary: str = "",
                  numbers: dict[str, Any] | None = None, frame_start: int | None = None) -> dict[str, Any]:  # fmt: skip
    """A ``running`` marker (the UI lights the stage until its final event arrives).

    Example:
        >>> running_stage("pick_side_table", "track", "c0", "SONIC tracking the pick reference")["status"]
        'running'
    """
    return stage_fields(skill, stage, "running", request_id=request_id, summary=summary, numbers=numbers,
                        frame_start=frame_start)  # fmt: skip


_OPEN: Any = None  # emitter -> {request_id: [stage, ...]} of running markers not closed yet (weak: dies with the emitter)


def mark_running(em: Any, request_id: str | None, stage: str) -> None:
    """Remember that ``stage`` of ``request_id`` got a ``running`` marker (:func:`close_running` ends it).

    Example: see :func:`close_running`.
    """
    global _OPEN
    import weakref

    if em is None or request_id is None:
        return
    if _OPEN is None:
        _OPEN = weakref.WeakKeyDictionary()
    with contextlib.suppress(TypeError):  # an emitter that cannot be weakly referenced: nothing tracked
        lst = _OPEN.setdefault(em, {}).setdefault(request_id, [])
        if stage not in lst:
            lst.append(stage)


def close_running(em: Any, request_id: str | None, final: list[dict[str, Any]], status: str | None = None,
                  error: str | None = None) -> list[dict[str, Any]]:  # fmt: skip
    """Stages to emit for running markers of ``request_id`` that no final stage replaced (the call raised or
    returned before that stage reported): ``failed``, saying how the call ended. Forgets the request.

    Example:
        >>> class Em: pass
        >>> em = Em(); mark_running(em, "c0", "generate"); mark_running(em, "c0", "track")
        >>> [(s["stage"], s["status"]) for s in close_running(em, "c0", [{"stage": "generate"}], "ERROR", "INTERNAL")]
        [('track', 'failed')]
        >>> close_running(em, "c0", [])
        []
    """
    if _OPEN is None or em is None or request_id is None or em not in _OPEN:
        return []
    names = _OPEN[em].pop(request_id, [])
    done = {f.get("stage") for f in final}
    skill = next((f.get("skill") for f in final if f.get("skill")), None)
    return [stage_fields(skill or "skill", n, "failed", request_id=request_id, title=n,
                         summary=f"did not report: the call ended {status or ''}{(' ' + error) if error else ''} before this stage finished".replace("  ", " "))
            for n in names if n not in done]  # fmt: skip


def emit_stages(em: Any, stages: list[dict[str, Any]]) -> int:
    """Emit ``skill_stage`` events (an emitter that is None does nothing); returns how many were written.

    Example:
        >>> from agentic_humanoids.common.events import EventEmitter, MemorySink
        >>> em = EventEmitter(MemorySink(), "r1")
        >>> emit_stages(em, [stage_fields("place", "verify", "ok")]), emit_stages(None, [{}])
        (1, 0)
    """
    if em is None:
        return 0
    n = 0
    for f in stages:
        n += em.emit("skill_stage", **f) is not None
    return n


def result_stages(res: Any, sim: Any = None, n_max: int = 120, t_start: float | None = None) -> list[dict[str, Any]]:
    """Stages of an ``ExecutionResult`` (model or dict) in a live run: its telemetry file (rows after ``t_start``,
    the sim time at the call's ``skill_start``), the live run video's frame index and cameras (from ``sim``). Used by
    ``execute_skill`` before ``skill_result``.

    Example:
        >>> from agentic_humanoids.schemas import ExecutionResult
        >>> r = ExecutionResult(request_id="q", skill_id="shift_stance", status="SUCCEEDED", metrics={"moved_m": 0.1})
        >>> [s["stage"] for s in result_stages(r)]
        ['execute']
    """
    d = res.model_dump(mode="json") if hasattr(res, "model_dump") else dict(res)
    tel = None
    tp = d.get("telemetry_path")
    if tp:
        p = Path(tp)
        if not p.is_absolute():
            from agentic_humanoids.orchestrator.config import repo_root

            p = repo_root() / p
        tel = load_telemetry(p)
    return stages_for_result(d, tel, live_frame_index(sim), video_cameras(sim), n_max, t_start)


def video_cameras(sim: Any) -> list[str]:
    """Names of the cameras the live run video records (empty when none).

    Example:
        >>> video_cameras(object())
        []
    """
    rec = getattr(sim, "_video_rec", None)
    cams = getattr(rec, "cameras", None) or getattr(rec, "dirs", None) or {}
    return sorted(str(c) for c in cams)


def live_frame_index(sim: Any) -> FrameIndex | None:
    """:class:`FrameIndex` of the live run video (None when nothing records).

    Example:
        >>> live_frame_index(object()) is None
        True
    """
    rec = getattr(sim, "_video_rec", None)
    rows = getattr(rec, "rows", None)
    return None if rows is None else FrameIndex(list(rows))

