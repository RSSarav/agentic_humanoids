#!/usr/bin/env python
"""Isaac validation of the mechanical ``rotate_wrist`` skill (wave2): standing rotations and pick -> rotate -> place.

One Isaac process (SONIC + the ``t_sort_probe`` props, ``IsaacPickRuntime``) runs the matrix of
``configs/orchestrator_rotate_wrist.yaml`` ``validation``:

* (a) **standing**: per sequence and seed, reset (spawn perturbed per seed), hold ``settle_s``, then the sequence's
  ``rotate_wrist`` calls back to back through API-2 ``execute_skill`` (no reset between them);
* (b) **holding**: per right-hand layout and seed, API-2 ``pick_side_table`` of the layout's cube, then each
  ``holding_calls`` ``rotate_wrist`` (the cube is attached: it must turn with the palm), then API-2 ``place`` into the
  basket. **Grasp = attachment abstraction** (SONIC's G1 has fixed Dex3 fingers): the attach driver re-poses the cube
  on the palm every step (sim weld), so ``still_attached`` / ``object_rel_rot_deg = 0`` hold by construction.
* (c) **agent**: per ``agent_layouts`` x ``agent_seeds``, the closed tool loop (``agent.loop.AgentLoop``) with the
  deterministic ``SortPolicyProvider`` (``agent_wrist`` turn before the place, turned back after it) drives the robot
  through :class:`~agentic_humanoids.orchestrator.agent_env.SkillToolEnv`: every tool call the model makes becomes one
  API-2 ``execute_skill`` on the same runtime (pick_side_table -> rotate_wrist -> place -> rotate_wrist back -> done).
  The transcript and every call's status go to ``<out>/<episode>/loop.json``.

Writes ``<out>/rows.jsonl`` (one row per sequence / cell, the rotate_wrist metrics nested), ``<out>/summary.json``
(per sequence: n, falls, successes, final / max tracking error statistics in deg; holding: pick / place counts,
``still_attached``, ``object_rel_rot_deg``, release height above the rim) and, with ``--video``, the Isaac RTX
cameras per episode under ``<out>/<episode>/video/``: with the runtime run-video API (``orchestrator.video``,
``configs/ui.yaml`` ``video``) ``world_camera.mp4``, ``closeup_camera.mp4`` and ``composite.mp4`` with the burned-in
banner (sim time, skill, phase, ATTACHED marker, and the live wrist angles of the turned joint); on a checkout without
that API, the world camera only (``world_camera.mp4``). On clifford the camera needs ``AH_ISOLATE=bwrap``. Without
``--video`` no camera is created.

Usage (GPU, sonic env, one GPU through the job runner):
    AH_ISOLATE=bwrap scripts/remote/clifford/run_job.sh <gpu> logs/rotate_wrist_v1.log env PYTHONPATH=src \\
        .envs/sonic/bin/python scripts/orchestrator/rotate_wrist_run.py --out runs/orchestrator/wrist/v1 --video --hard-exit
Only the agent-driven episode(s) and the standing roll (``--set`` narrows the matrix):
    ... rotate_wrist_run.py --out runs/orchestrator/wrist/v3 --only standing agent --video --hard-exit \\
        --set "validation.standing=[{name: right_roll_90_and_back, calls: [{side: right, axis: roll, angle_deg: 90}, {side: right, axis: roll, angle_deg: -90}]}]"
CPU dry run (kinematic pick fake, no physics, standing part only):
    .envs/sonic/bin/python scripts/orchestrator/rotate_wrist_run.py --fake --only standing --out runs/orchestrator/wrist/fake

Example output line (one per episode):
    {"episode": "standing_right_pitch_40_s0", "fell": false, "final_error_deg": [1.3], ...}
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(os.environ.get("AH_ROOT") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "orchestrator"))

WRIST_KEYS = ("success", "fell", "clamped", "start_deg", "commanded_target_deg", "measured_final_deg", "final_error_deg",
              "max_tracking_error_deg", "profile_error_deg", "corrections", "final_command_deg", "duration_s", "still_attached", "palm_rot_deg", "object_rot_deg", "object_rel_rot_deg",
              "requested_target_deg", "requested_error_deg", "achieved_delta_deg")  # fmt: skip


def log(**kw) -> None:
    print(json.dumps(kw, default=str), flush=True)


def wrist_row(res) -> dict:
    """Compact row of one rotate_wrist ``ExecutionResult``.

    Example:
        >>> from agentic_humanoids.schemas import ExecutionResult, ExecutionStatus
        >>> wrist_row(ExecutionResult(request_id="r", skill_id="rotate_wrist", status=ExecutionStatus.SUCCEEDED,
        ...                           metrics={"fell": False, "final_error_deg": 1.5}))["final_error_deg"]
        1.5
    """
    ex = res.provenance.extra or {}
    r = {"status": res.status.value, "error": None if res.error is None else res.error.code.value,
         "side": ex.get("side"), "axis": ex.get("axis"), "hold_from": ex.get("hold_from"), "clamp_note": ex.get("clamp_note"),
         "open_loop": ex.get("open_loop"), "grasp_mode": ex.get("grasp_mode")}  # fmt: skip
    return r | {k: res.metrics.get(k) for k in WRIST_KEYS if k in res.metrics}


def stats(v: list[float]) -> dict | None:
    """``{n, median, max}`` of finite values (None when empty).

    Example:
        >>> stats([1.0, 3.0, None])
        {'n': 2, 'median': 2.0, 'max': 3.0}
    """
    v = [float(x) for x in v if x is not None]
    return None if not v else {"n": len(v), "median": round(float(np.median(v)), 2), "max": round(max(v), 2)}


def summarize(rows: list[dict]) -> dict:
    """Per standing sequence and per holding call: episodes, falls, successes, angle-error statistics.

    Example:
        >>> rows = [{"kind": "standing", "sequence": "a", "calls": [{"fell": False, "success": True, "final_error_deg": 2.0,
        ...          "max_tracking_error_deg": 9.0}]}]
        >>> summarize(rows)["standing"]["a"]["final_error_deg"]
        {'n': 1, 'median': 2.0, 'max': 2.0}
    """
    out: dict = {"standing": {}, "holding": {}}
    for r in rows:
        if r["kind"] == "agent":
            d = out.setdefault("agent", {"episodes": 0, "loop_done": 0, "calls": {}, "place_success": 0})
            d["episodes"] += 1
            d["loop_done"] += int(r.get("loop_status") == "done")
            d["place_success"] += int(bool(r.get("place_success")))
            for c in r.get("tool_calls", []):
                cs = d["calls"].setdefault(c["name"], {"n": 0, "ok": 0})
                cs["n"] += 1
                cs["ok"] += int(bool(c.get("ok")))
            continue
        key = r.get("sequence") if r["kind"] == "standing" else "pick_rotate_place"
        d = out[r["kind"]].setdefault(key, {"episodes": 0, "calls": 0, "falls": 0, "success_calls": 0, "final_error_deg": [],
                                            "max_tracking_error_deg": [], "profile_error_deg": [], "corrections": [],
                                            "clamped": 0})  # fmt: skip
        d["episodes"] += 1
        for c in r.get("calls", []):
            d["calls"] += 1
            d["falls"] += int(bool(c.get("fell")))
            d["success_calls"] += int(bool(c.get("success")))
            d["clamped"] += int(bool(c.get("clamped")))
            d["final_error_deg"].append(c.get("final_error_deg"))
            d["max_tracking_error_deg"].append(c.get("max_tracking_error_deg"))
            d["profile_error_deg"].append(c.get("profile_error_deg"))
            d["corrections"].append(c.get("corrections"))
        if r["kind"] == "holding":
            d.setdefault("release_height_above_rim_m", []).append(r.get("release_height_above_rim_m"))
            for k in ("pick_success", "place_success", "final_obj_in_aabb"):
                d[k] = d.get(k, 0) + int(bool(r.get(k)))
            d.setdefault("still_attached", []).extend(c.get("still_attached") for c in r.get("calls", []))
            d.setdefault("object_rel_rot_deg", []).extend(c.get("object_rel_rot_deg") for c in r.get("calls", []))
            d.setdefault("palm_rot_deg", []).extend(c.get("palm_rot_deg") for c in r.get("calls", []))
    for name, kind in out.items():
        if name == "agent":
            continue
        for d in kind.values():
            for k in ("final_error_deg", "max_tracking_error_deg", "profile_error_deg", "corrections", "object_rel_rot_deg",
                      "palm_rot_deg", "release_height_above_rim_m"):
                if k in d:
                    d[k] = stats(d[k])
            if "still_attached" in d:
                d["still_attached"] = f"{sum(1 for x in d['still_attached'] if x)}/{len(d['still_attached'])}"
    return out


class EpisodeVideo:
    """Isaac RTX video per episode (``--video``).

    With the runtime run-video API (``sim.start_video`` / ``stop_video``, ``orchestrator.video``): world + close-up +
    composite with the burned-in banner; :meth:`label` sets a banner label and :meth:`overlay` adds the wrist-angle
    line. Without it (older checkout): the world camera only (``sim.cameras.recorder.WorldCameraRecorder``).

    Example:
        >>> EpisodeVideo.wrist_line({"right_roll": 90.04}, ["right_roll"])
        'wrist right_roll 90.0 deg'
    """

    def __init__(self, sim, wc=None) -> None:
        self.sim, self.wc = sim, wc
        self.api = hasattr(sim, "start_video") and getattr(sim, "video", None) is not None
        self.placed = False
        self.rec = None
        self.gate = None
        if not self.api:
            from agentic_humanoids.sim.cameras import CAMERA_KEY
            from agentic_humanoids.sim.cameras.recorder import RenderGate

            self.cam = sim.tr.isaac_scene[CAMERA_KEY]
            self.gate = RenderGate(sim.tr.mc._env.sim) if wc.gate_rendering else None

    @staticmethod
    def wrist_line(angles: dict, keys: list[str]) -> str:
        """Banner line of the live wrist joint angles (deg)."""
        return "wrist " + "  ".join(f"{k} {angles[k]:.1f} deg" for k in keys if k in angles)

    def start(self, run_dir: Path, wrist_keys: list[str] | None = None, **labels) -> None:
        if self.api:
            self.sim.start_video(run_dir / "video", **labels)
            if wrist_keys:
                from agentic_humanoids.orchestrator.agent_env import wrist_angles_deg

                self.sim.add_video_overlay(lambda ctx: [self.wrist_line(wrist_angles_deg(self.sim.robot_state()["q"]), wrist_keys)])
            return
        from agentic_humanoids.sim.cameras import hide_debug_markers, place_world_camera
        from agentic_humanoids.sim.cameras.recorder import WorldCameraRecorder

        if not self.placed:  # after the first reset (SONIC's env origin is known then)
            if self.wc.hide_debug_markers:
                hide_debug_markers(self.sim.tr)
            log(event="camera_placed", pose=place_world_camera(self.cam, self.wc, self.sim.tr.origin))
            self.placed = True
        self.rec = WorldCameraRecorder(self.cam, run_dir, self.wc.every_n_steps, self.wc.jpeg_quality, gate=self.gate,
                                       renders_per_capture=self.wc.renders_per_capture)  # fmt: skip
        self.sim.tr.add_step_callback(self.rec)
        if self.gate is not None:
            self.gate.enable()

    def label(self, key: str, value) -> None:
        if self.api:
            self.sim.set_video_label(key, value)

    def stop(self, **extra) -> dict | None:
        if self.api:
            v = self.sim.stop_video(**extra) or {}
            return {k: str(Path(p).relative_to(REPO)) if Path(p).is_absolute() else str(p) for k, p in (v.get("mp4") or {}).items()} or None
        from agentic_humanoids.sim.cameras.recorder import assemble_mp4

        if self.rec is None:
            return None
        if self.gate is not None:
            self.gate.disable()
        self.rec.close()
        try:
            self.sim.tr._callbacks.remove(self.rec)
        except (AttributeError, ValueError):
            pass
        rec, self.rec = self.rec, None
        if not rec.rows:
            return None
        try:
            fps = 1.0 / (float(self.sim.step_s) * rec.every_n)  # sim real time
            return {"world": str(Path(assemble_mp4(rec.frames_dir, rec.out / "world_camera.mp4", fps)).relative_to(REPO))}
        except Exception as e:  # noqa: BLE001 - the video is a by-product; the metrics are the result
            log(event="mp4_error", error=repr(e))
            return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*", choices=["standing", "holding", "agent"], default=None,
                    help="parts to run (default: all three)")
    ap.add_argument("--video", action="store_true", help="record the Isaac RTX world camera per episode (AH_ISOLATE=bwrap)")
    ap.add_argument("--video-set", nargs="*", default=[], help="configs/ui.yaml video overrides, e.g. world_camera.eye_m=[...]")
    ap.add_argument("--set", nargs="*", default=[], help="orchestrator_rotate_wrist.yaml overrides a.b=v")
    ap.add_argument("--fake", action="store_true", help="kinematic pick fake (CPU; standing part only is meaningful)")
    ap.add_argument("--hard-exit", action="store_true", help="os._exit(0) after close() (the RTX camera under bwrap may not exit)")
    a = ap.parse_args()
    os.chdir(REPO)

    from pick_run import grid_cfg, row_of

    from agentic_humanoids.orchestrator.config import load_orchestrator_config
    from agentic_humanoids.orchestrator.execute_skill import execute_skill
    from agentic_humanoids.orchestrator.pick.config import load_pick_config
    from agentic_humanoids.orchestrator.pick.execute import (
        GRASP_MODE,
        PickRuntime,
        execute_pick_skill,
    )
    from agentic_humanoids.orchestrator.pick.scenes import spawn_for_seed, target_of, task_scene, task_spawn_xy_yaw
    from agentic_humanoids.orchestrator.wrist import GRASP_DISCLOSURE, load_rotate_wrist_config
    from agentic_humanoids.schemas import SkillRequest

    parts = set(a.only or ["standing", "holding", "agent"])
    wcfg = load_rotate_wrist_config(a.set)
    vc = wcfg.validation
    pcfg = load_pick_config(vc.pick_set)
    tc = pcfg.tasks[vc.task]
    lcfg = grid_cfg(pcfg, vc.task)
    out = REPO / a.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "config_snapshot.json").write_text(json.dumps({"rotate_wrist": wcfg.model_dump(mode="json"), "set": a.set,
                                                          "video": a.video, "video_set": a.video_set, "fake": a.fake}, indent=1))  # fmt: skip
    spec0 = task_scene(lcfg, vc.task, layout=vc.holding_layouts[0] if vc.holding_layouts else 0)
    ocfg = load_orchestrator_config()
    t0 = time.time()
    video = None
    if a.fake:
        from agentic_humanoids.orchestrator.pick.fakes import KinematicPickRuntime

        sim = KinematicPickRuntime(pcfg, spec0)
    else:
        from agentic_humanoids.orchestrator.pick.runtime import IsaacPickRuntime

        if os.environ.get("AH_ISOLATE") == "bwrap" or "CUDA_VISIBLE_DEVICES" not in os.environ:
            os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # bwrap namespace: the one visible GPU is ordinal 0
        import inspect

        ov: dict = {"gpu": 0}
        hooks = []
        wc = None
        kw: dict = {}
        run_video_api = "video" in inspect.signature(IsaacPickRuntime.__init__).parameters
        if a.video and run_video_api:  # world + close-up + composite with banner (orchestrator.video)
            from agentic_humanoids.orchestrator.video import make_video_session

            kw["video"] = make_video_session(tc.scene, overrides=a.video_set)
        elif a.video:  # older checkout: the world camera only
            from agentic_humanoids.sim.cameras import load_video_config, world_camera_app_hook

            wc = load_video_config(overrides=a.video_set).world_camera
            ov["enable_cameras"] = True
            hooks.append(world_camera_app_hook(wc))
        sim = IsaacPickRuntime(ocfg, pcfg, spec0, tracker_overrides=ov, app_hooks=hooks, **kw)
        if a.video:
            video = EpisodeVideo(sim, wc)
            log(event="video", api=video.api, source=getattr(getattr(sim, "video", None), "source", "world_camera_recorder"))
    rt = PickRuntime.from_config(sim, pcfg=pcfg, ocfg=ocfg, walk=not a.fake)
    log(event="launched", s=round(time.time() - t0, 1), fake=a.fake, video=a.video, isolate=os.environ.get("AH_ISOLATE"))
    rows: list[dict] = []
    rows_f = (out / "rows.jsonl").open("w")

    def write(row: dict) -> None:
        rows.append(row)
        rows_f.write(json.dumps(row, default=str) + "\n")
        rows_f.flush()
        log(**{k: v for k, v in row.items() if k not in ("pick", "place")})

    def episode(name: str, layout: int, seed: int, wrist_keys: list[str]):
        spec = task_scene(lcfg, vc.task, layout=layout)
        rt.sim.set_layout(spec)
        rt.sim.reset(seed, spawn_for_seed(pcfg, task_spawn_xy_yaw(pcfg, vc.task), seed))
        rt.last_reference = None
        if video is not None:
            video.start(out / name, wrist_keys=wrist_keys, run=name)
        return spec

    def keys_of(calls: list[dict]) -> list[str]:
        return sorted({f"{c['side']}_{c['axis']}" for c in calls})

    def rotate(opts: dict, rid: str):
        if video is not None:
            video.label("skill", f"rotate_wrist({opts.get('side')} {opts.get('axis')} {opts.get('angle_deg', opts.get('target_deg'))})")
        return execute_skill(SkillRequest(skill_id="rotate_wrist", options=dict(opts), seed=0, request_id=rid), rt)

    try:
        if "standing" in parts:
            for seq in vc.standing:
                for s in vc.seeds:
                    name = f"standing_{seq.name}_s{s}"
                    te = time.time()
                    episode(name, 0, s, keys_of(seq.calls))
                    rt.sim.hold(vc.settle_s, name="settle")
                    calls = []
                    for i, opts in enumerate(seq.calls):
                        r = rotate(opts, f"{name}_c{i}")
                        calls.append(wrist_row(r) | {"options": opts})
                        if r.metrics.get("fell"):
                            break
                    mp4 = video.stop() if video is not None else None
                    write({"episode": name, "kind": "standing", "sequence": seq.name, "seed": s, "calls": calls,
                           "fell": any(c.get("fell") for c in calls), "final_error_deg": [c.get("final_error_deg") for c in calls],
                           "video": mp4, "wall_s": round(time.time() - te, 1)})  # fmt: skip
        if "holding" in parts:
            for L in vc.holding_layouts:
                for s in vc.seeds:
                    name = f"holding_L{L}_s{s}"
                    te = time.time()
                    spec = episode(name, L, s, keys_of(vc.holding_calls))
                    rt.sim.hold(pcfg.execution.object_settle_s, name="object_settle")
                    oid = target_of(pcfg, vc.task, L)[0]
                    o = rt.sim.objects()[oid]
                    cell = {"run_id": name, "layout": L, "seed": s}
                    if video is not None:
                        video.label("skill", f"pick_side_table({oid})")
                    pick = execute_pick_skill(SkillRequest(skill_id="pick_side_table", object_id=oid, seed=s, request_id=f"{name}_pick",
                                                           target={"position": list(o["pos"]), "frame": "world"}),
                                              rt, run_dir=out / name / "pick")  # fmt: skip
                    ok_pick = bool(pick.metrics.get("success"))
                    calls = []
                    if ok_pick and rt.sim.attached() == oid:
                        for i, opts in enumerate(vc.holding_calls):
                            r = rotate(opts, f"{name}_c{i}")
                            calls.append(wrist_row(r) | {"options": opts})
                            if r.metrics.get("fell"):
                                break
                    basket = spec.get("basket")
                    if video is not None:
                        video.label("skill", "place(basket)")
                    place = execute_pick_skill(SkillRequest(skill_id="place", object_id="basket", seed=s, request_id=f"{name}_place",
                                                            target={"position": list(basket.pos), "frame": "world"}),
                                               rt, run_dir=out / name / "place")  # fmt: skip
                    mp4 = video.stop() if video is not None else None
                    plr = row_of(cell, place)
                    write({"episode": name, "kind": "holding", "layout": L, "seed": s, "target": oid,
                           "side": row_of(cell, pick).get("side"), "pick_success": ok_pick,
                           "pick_failure_mode": (pick.provenance.extra or {}).get("failure_mode"),
                           "attached_after_pick": rt.sim.attached() if not calls else calls[0].get("still_attached"),
                           "calls": calls, "place_success": bool(place.metrics.get("success")),
                           "place_failure_mode": plr.get("failure_mode"), "final_obj_in_aabb": plr.get("final_obj_in_aabb"),
                           "release_from_centre_mm": place.metrics.get("release_from_centre_mm"),
                           "release_height_above_rim_m": place.metrics.get("release_height_above_rim_m"),
                           "grasp_mode": GRASP_MODE, "rotate_grasp_mode": GRASP_DISCLOSURE,
                           "video": mp4, "wall_s": round(time.time() - te, 1), "pick": row_of(cell, pick), "place": plr})  # fmt: skip
        if "agent" in parts:
            from agentic_humanoids.agent.llm.mock_loop import SortPolicyProvider
            from agentic_humanoids.agent.loop import AgentLoop
            from agentic_humanoids.agent.loop_config import load_loop_config
            from agentic_humanoids.orchestrator.agent_env import SkillToolEnv

            lcfg_loop = load_loop_config(list(vc.agent_loop_set))
            for L in vc.agent_layouts:
                for s in vc.agent_seeds:
                    name = f"agent_L{L}_s{s}"
                    te = time.time()
                    episode(name, L, s, keys_of([vc.agent_wrist]))
                    rt.sim.hold(pcfg.execution.object_settle_s, name="object_settle")
                    oid = target_of(pcfg, vc.task, L)[0]

                    def on_call(phase: str, info: dict) -> None:
                        what = info["object_id"] or " ".join(f"{v}" for v in info["arguments"].values())
                        if video is not None:
                            video.label("skill", f"agent -> {info['skill_id']}({what})" + ("" if phase == "start" else
                                        f" {'OK' if info.get('ok') else info.get('status')}"))  # fmt: skip
                        log(event=f"agent_call_{phase}", episode=name, **{k: v for k, v in info.items() if k != "message"})

                    env = SkillToolEnv(rt, run_dir=out / name / "calls", seed=s, on_call=on_call)
                    prov = SortPolicyProvider(wrist=dict(vc.agent_wrist), objects=[oid], any_container=True)
                    res = AgentLoop(prov, cfg=lcfg_loop).run(vc.agent_instruction, env)
                    mp4 = video.stop(loop_status=res.status) if video is not None else None
                    (out / name).mkdir(parents=True, exist_ok=True)
                    (out / name / "loop.json").write_text(json.dumps({"loop": res.model_dump(mode="json"), "calls": env.calls},
                                                                     indent=1, default=str))  # fmt: skip
                    calls = [{"name": st.name, "arguments": st.arguments, "ok": st.result.ok, "error_code": st.result.error_code,
                              "message": st.result.message[:200], "wrist": st.result.data.get("wrist"),
                              "failure_mode": st.result.data.get("failure_mode")} for st in res.steps]  # fmt: skip
                    place_calls = [c for c in env.calls if c["skill_id"] == "place"]
                    write({"episode": name, "kind": "agent", "layout": L, "seed": s, "target": oid, "loop_status": res.status,
                           "stop_reason": res.stop_reason, "n_tool_calls": res.n_tool_calls, "n_failures": res.n_failures,
                           "tool_calls": calls, "api2_calls": [{k: c[k] for k in ("skill_id", "object_id", "arguments", "status", "error", "failure_mode")}
                                                               for c in env.calls],
                           "place_success": bool(place_calls and place_calls[-1]["ok"]),
                           "final_obj_pos": [round(float(x), 3) for x in rt.sim.objects()[oid]["pos"]],
                           "grasp_mode": GRASP_MODE, "provider": prov.name, "video": mp4, "wall_s": round(time.time() - te, 1)})  # fmt: skip
    finally:
        rows_f.close()
        summ = {"grasp_mode": GRASP_MODE, "fake_sim": a.fake, "video": a.video, "isolate": os.environ.get("AH_ISOLATE"),
                "summary": summarize(rows), "videos": [v for r in rows if r.get("video") for v in
                                                       (r["video"].values() if isinstance(r["video"], dict) else [r["video"]])],
                "wall_s_total": round(time.time() - t0, 1)}  # fmt: skip
        (out / "summary.json").write_text(json.dumps(summ, indent=1, default=str))
        log(event="done", **summ)
        if hasattr(rt.sim, "close") and not a.fake:
            rt.sim.close()
    if a.hard_exit:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
