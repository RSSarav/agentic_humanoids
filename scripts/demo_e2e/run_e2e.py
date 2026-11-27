#!/usr/bin/env python3
"""One end-to-end API-3 run for the presentation demo, with every stage's artifacts captured (sonic env, one GPU, bwrap).

"Press the elevator button" -> live Isaac RTX torso camera + perception backend (``configs/perception.yaml``, default
``oracle``) -> replayed agent (golden case ``direct_001``, pre-built tool calls, no live LLM) -> grounding -> API-2 in the
default condition C3+S2 (approach walks, re-measured pelvis, re-grounded reach) with the reach clip generated LIVE by
API-1 (DreamControl diffusion over the localhost HTTP service, stand mode, best-of-K) -> SONIC in Isaac Lab -> button
detector -> TaskResult. Nothing in ``src/`` is changed: artifacts are captured by wrapping two objects at runtime
(``CapturingPerceiver`` keeps every camera frame + perception result, ``capture_api1`` keeps API-1's request, result,
ranking and candidate clips).

Attempts: live API-1 with ``--seeds`` in order until one SUCCEEDS; if every live attempt failed in GENERATION (API-1
error, no candidate), one more attempt runs with the DreamControl motion bank (``regrounding.motion_source=auto``) and the
summary says so (``fallback_bank: true``).

Demo options: ``--perception <backend>`` (any registered or opt-in backend, e.g. ``hsv_ransac`` / ``hybrid``),
``--camera-overlay configs/demo/camera_f420.yaml`` (dotted ``configs/perception.yaml`` overrides applied to the Isaac RTX
perception camera; recorded in ``camera.json`` so the clip's MuJoCo torso-camera inset uses the same lens),
``--save-steps`` (``perception.steps`` images + data of every capture: raw RGB, detection, depth, 3D points + plane,
target), ``--dry-run`` (CPU, no Isaac / API-1: configs, backend, overlay and the perception capture path on a saved or
synthetic frame through the same capturing perceiver; writes ``summary.json`` with ``"dry_run": true``).

Run (normally through ``scripts/demo_e2e/run_e2e.sh``, which also starts / warms / stops the API-1 service):
    AH_GPU_SHARE=2 AH_ISOLATE=bwrap scripts/remote/clifford/run_job.sh 3 logs/demo_e2e_run.log .envs/sonic/bin/python \
        scripts/demo_e2e/run_e2e.py --out runs/demo/e2e/<stamp> --api1-url http://127.0.0.1:8799
Output (``<out>/``): ``summary.json`` (key numbers, stage wall times, attempts), ``attempt<i>_seed<s>/`` = the API-3 run dir
(``result.json``, ``scene_graph.json``, ``observation.npz``, ``state_log.jsonl``, ``llm_transcript.jsonl``,
``step0_press_button/{plan,approach,result}.json, telemetry.npz, motion_*.npz``) + ``perception/frame_<n>.npz`` +
``perception/result_<n>.json`` (+ ``perception/steps_<n>/`` with ``--save-steps``) +
``generation/{api1_request,api1_result}.json, cand_<i>.npz, motion.npz``; ``camera.json`` (overlay + resolved camera).
Dry run (CPU): ``.envs/sonic/bin/python scripts/demo_e2e/run_e2e.py --out runs/demo/e2e_dry --dry-run --perception
hsv_ransac --camera-overlay configs/demo/camera_f420.yaml --save-steps`` -> ``{"event": "dry_run", "status": "OK", ...}``.
Last stdout line (JSON): ``{"event": "done", "status": "SUCCEEDED", "attempt": "attempt0_seed0", "fallback_bank": false, ...}``
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

#: error codes that mean "live generation did not deliver a clip" (-> bank fallback after every live attempt)
GENERATION_CODES = {"GENERATION_FAILED", "NO_FEASIBLE_CANDIDATE", "SERVICE_UNAVAILABLE", "TIMEOUT"}


def rel(p: Path | str) -> str:
    """Repo-relative path string (absolute paths outside the repo are returned unchanged).

    >>> rel(REPO / "runs" / "x.json")
    'runs/x.json'
    """
    p = Path(p)
    try:
        return str(p.resolve().relative_to(REPO))
    except ValueError:
        return str(p)


def jdump(obj: Any) -> Any:
    """JSON-able form of pydantic models / numpy values (recursively).

    >>> import numpy as np
    >>> jdump({"a": np.float32(1.5), "b": [np.int64(2)], "c": (1, 2)})
    {'a': 1.5, 'b': [2], 'c': [1, 2]}
    """
    import numpy as np

    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")
    if isinstance(obj, dict):
        return {str(k): jdump(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jdump(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def write_json(path: Path, obj: Any) -> None:
    """Write ``obj`` as indented JSON (parents created).

    >>> import tempfile; p = Path(tempfile.mkdtemp()) / "a" / "b.json"; write_json(p, {"x": 1}); p.read_text()
    '{\\n "x": 1\\n}'
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jdump(obj), indent=1))


def make_capturing_perceiver(base_cls: type) -> type:
    """Subclass of the live perceiver that saves every frame (``PerceptionFrame`` npz: RGB, depth, instance-id
    segmentation, K, extrinsics) and the detailed perception result into ``self.capture_dir``.

    Example (GPU)::

        P = make_capturing_perceiver(LivePerceiver); p = P(sim, pcfg); p.capture_dir = Path("runs/x/perception")
        p.perceive()   # -> SceneGraph; runs/x/perception/frame_001.npz + result_001.json written
    """

    class CapturingPerceiver(base_cls):  # type: ignore[misc,valid-type]
        capture_dir: Path | None = None
        n_saved = 0
        log: list[dict] = []
        save_steps = False  # also write perception.steps images + data (steps_<n>/) of every capture
        recorder: Any = None

        def perceive(self):  # noqa: D401 - same contract as the base class
            if self.save_steps and self.recorder is None:  # attach before the first observe (instance hooks only)
                from agentic_humanoids.perception.steps import StepRecorder

                self.recorder = StepRecorder(self.inner.backend)
            t0 = time.time()
            g = super().perceive()
            dt = time.time() - t0
            if self.capture_dir is not None:
                self.n_saved += 1
                d = self.capture_dir
                d.mkdir(parents=True, exist_ok=True)
                if self.last_frame is not None:
                    self.last_frame.save(d / f"frame_{self.n_saved:03d}.npz")
                write_json(d / f"result_{self.n_saved:03d}.json", {"perceive_wall_s": round(dt, 3), "tier": self.tier,
                                                                    "result": getattr(self, "last_result", None),
                                                                    "scene_graph": g})  # fmt: skip
                row = {"n": self.n_saved, "wall_s": round(dt, 3)}
                if self.save_steps and self.last_frame is not None:
                    try:  # never break the run for a picture
                        from agentic_humanoids.perception.steps import save_steps

                        info = save_steps(d / f"steps_{self.n_saved:03d}", self.last_frame, self.last_result, self.recorder,
                                          tier=self.tier)
                        row["steps"] = {"dir": rel(d / f"steps_{self.n_saved:03d}"), "source": info["source"],
                                        "err_mm": info["numbers"]["err_mm"]}
                    except Exception as e:  # noqa: BLE001
                        row["steps_error"] = f"{type(e).__name__}: {e}"
                self.log.append(row)
            return g

    return CapturingPerceiver


def capture_api1(src: Any, state: dict) -> None:
    """Wrap an ``Api1Source`` so that every request asks API-1 to save all candidates and every call's request, result
    (ranking, per-candidate scores and contact errors, stage timings) and candidate clips land in ``state["dir"]``.

    Example:
        >>> class Src:
        ...     def request_for(self, tp, seed, k=None, save_candidates=False): return {"options": {"save": save_candidates}}
        ...     def candidates(self, *a, **kw): self.last_result = None; self.last_error = None; return []
        >>> s, st = Src(), {"dir": None, "calls": []}; capture_api1(s, st); s.request_for([0, 0, 0], 0)
        {'options': {'save': True}}
        >>> s.candidates([0, 0, 0], "right", 1), st["calls"][0]["n_returned"]
        ([], 0)
    """
    orig_req, orig_cand = src.request_for, src.candidates

    def request_for(target_pelvis, seed, k=None, save_candidates=False):
        req = orig_req(target_pelvis, seed, k, True)
        state["last_request"] = req
        return req

    def candidates(*a, **kw):
        t0 = time.time()
        out = orig_cand(*a, **kw)
        wall = time.time() - t0
        res = getattr(src, "last_result", None)
        err = getattr(src, "last_error", None)
        call = {"wall_s": round(wall, 2), "n_returned": len(out), "labels": [lbl for _, lbl in out],
                "error": None if err is None else jdump(err), "request": state.get("last_request")}  # fmt: skip
        state["calls"].append(call)
        d = state.get("dir")
        if d is not None:
            k = len(state["calls"])
            write_json(d / f"api1_call{k}_request.json", state.get("last_request"))
            write_json(d / f"api1_call{k}_result.json", {"client_wall_s": round(wall, 2), "result": res, "error": err})
            srv = (((getattr(res, "provenance", None) and res.provenance.extra) or {}) if res is not None else {}).get("server_motion_path")
            try:
                if srv:
                    sd = (REPO / srv) if not Path(srv).is_absolute() else Path(srv)
                    for f in sorted(sd.parent.glob("*.npz")) + sorted(sd.parent.glob("*.json")):
                        shutil.copy2(f, d / f"call{k}_{f.name}")
                    call["server_dir"] = rel(sd.parent)
            except OSError as e:  # never break the run for a copy
                call["copy_error"] = repr(e)
        return out

    src.request_for, src.candidates = request_for, candidates


class ReplayPerceiver:
    """CPU stand-in for ``LivePerceiver`` (dry run): the same backend + perceiver contract on saved / synthetic frames.

    Example:
        >>> from agentic_humanoids.perception.config import load_perception_config
        >>> p = ReplayPerceiver(None, load_perception_config(["backend=hsv_ransac", "localize.min_pixels=10"]))
        >>> p.perceive().ids(), p.tier, p.last_frame.frame_id
        (['button_1'], 'hsv_ransac (HSV colour mask + simulator depth + RANSAC plane) (replayed frame)', 'syn000')
    """

    def __init__(self, frame_path: str | Path | None, pcfg: Any) -> None:
        from agentic_humanoids.perception.perceiver import BackendPerceiver
        from agentic_humanoids.perception.types import PerceptionFrame

        def src():
            return PerceptionFrame.load(frame_path) if frame_path else PerceptionFrame.synthetic_example()

        def grab():
            self.last_frame = src()
            return self.last_frame

        self.last_frame: Any = None
        self.inner = BackendPerceiver.from_config(pcfg, grab, query="button")
        self.tier = f"{self.inner.tier} (replayed frame)"

    def perceive(self):
        g = self.inner.perceive()
        self.last_result = self.inner.last_result
        return g


def camera_record(overlay: dict, pcfg: Any, backend: str) -> dict:
    """``camera.json`` content: the overlay, the resolved torso camera and the backend (the clip's inset reads it).

    Example:
        >>> from agentic_humanoids.perception.config import load_perception_config
        >>> r = camera_record({"name": "default", "overrides": []}, load_perception_config(), "oracle")
        >>> r["camera"]["fx"], r["perception_overrides"], r["perception_backend"]
        (615.0, [], 'oracle')
    """
    return {"overlay": overlay.get("name"), "overlay_path": overlay.get("path"), "label": overlay.get("label"),
            "perception_overrides": list(overlay.get("overrides") or []), "camera": pcfg.camera.model_dump(),
            "perception_backend": backend}


def check_backend(name: str) -> str:
    """A registered or opt-in backend name, else ``SystemExit`` naming the choices.

    Example:
        >>> check_backend("hsv_ransac")
        'hsv_ransac'
    """
    from agentic_humanoids.perception.backends import available_backends
    from agentic_humanoids.perception.backends.base import optional_backends

    ok = available_backends() + optional_backends()
    if name not in ok:
        raise SystemExit(f"--perception {name!r}: choose one of {ok}")
    return name


def dry_run(a: argparse.Namespace, out: Path, backend: str, overlay: dict) -> int:
    """CPU dry run (module doc): no Isaac, no API-1; returns 0 when the perception capture path produced a graph."""
    from agentic_humanoids.orchestrator.config import load_orchestrator_config
    from agentic_humanoids.perception.config import load_perception_config

    pcfg = load_perception_config([f"backend={backend}", *overlay["overrides"]])
    cfg = load_orchestrator_config((["regrounding.motion_source=auto"] if a.no_live else _live_set(a)) + list(a.set))
    fr = None if a.dry_run_frame in (None, "", "synthetic") else (REPO / a.dry_run_frame if not Path(a.dry_run_frame).is_absolute() else Path(a.dry_run_frame))
    perceiver = make_capturing_perceiver(ReplayPerceiver)(fr, pcfg)
    perceiver.capture_dir, perceiver.save_steps = out / "attempt0_dry" / "perception", a.save_steps
    g = perceiver.perceive()
    cam = camera_record(overlay, pcfg, backend)
    write_json(out / "camera.json", cam)
    summ = {"dry_run": True, "instruction": a.instruction, "button_world": list(a.button), "case_id": a.case_id,
            "perception_backend": backend, "perception_tier": perceiver.tier, "camera_overlay": cam,
            "frame": rel(fr) if fr else "synthetic", "scene_graph_ids": g.ids(), "capture_log": perceiver.log,
            "orchestrator": {"motion_source": cfg.regrounding.motion_source, "api1_mode": cfg.api1.mode,
                             "api1_k": cfg.api1.num_candidates, "api1_url": cfg.api1.url},
            "status": "OK" if g.ids() else "NO_OBJECTS"}  # fmt: skip
    write_json(out / "summary.json", summ)
    print(json.dumps({"event": "dry_run", "status": summ["status"], "backend": backend, "tier": perceiver.tier,
                      "overlay": overlay["name"], "fx": pcfg.camera.fx, "pitch_deg": pcfg.camera.pitch_deg,
                      "ids": g.ids(), "log": perceiver.log}), flush=True)  # fmt: skip
    return 0 if g.ids() else 1


def _live_set(a: argparse.Namespace) -> list[str]:
    """Orchestrator overrides of a live API-1 attempt (HTTP service, best-of-K)."""
    return ["regrounding.motion_source=api1", "api1.transport=http", "api1.mode=live", f"api1.num_candidates={a.k}",
            f"api1.url={a.api1_url}", "api1.timeout_s=1500", "state_timeouts_s.EXECUTE_SKILL=2400"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--instruction", default="Press the elevator button")
    ap.add_argument("--case-id", default="direct_001")
    ap.add_argument("--button", nargs=3, type=float, default=[1.6, -0.1, 1.0], help="button face, world (robot at origin facing +x)")
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1], help="live attempts, in order, until one succeeds")
    ap.add_argument("--perception", default=None, help="perception backend (default: configs/perception.yaml)")
    ap.add_argument("--k", type=int, default=8, help="API-1 num_candidates (best-of-K)")
    ap.add_argument("--api1-url", default="http://127.0.0.1:8799")
    ap.add_argument("--no-live", action="store_true", help="bank only (no API-1 service needed)")
    ap.add_argument("--no-fallback", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], help="extra orchestrator overrides a.b=v")
    ap.add_argument("--camera-overlay", default=None, help="demo camera overlay YAML (e.g. configs/demo/camera_f420.yaml)")
    ap.add_argument("--save-steps", action="store_true", help="save perception step images + data of every capture")
    ap.add_argument("--dry-run", action="store_true", help="CPU: no Isaac / API-1; run the perception capture path only")
    ap.add_argument("--dry-run-frame", default=None, help="dry run: saved PerceptionFrame .npz (default: synthetic frame)")
    a = ap.parse_args(argv)

    out = Path(a.out) if Path(a.out).is_absolute() else REPO / a.out
    out.mkdir(parents=True, exist_ok=True)
    from demo_camera import load_overlay

    from agentic_humanoids.perception.config import load_perception_config

    backend = check_backend(a.perception or load_perception_config().backend)
    overlay = load_overlay(a.camera_overlay)
    if a.dry_run:
        return dry_run(a, out, backend, overlay)
    t_launch = time.time()
    if os.environ.get("AH_ISOLATE") == "bwrap" or "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # the bwrap namespace exposes exactly one GPU (ordinal 0)

    from agentic_humanoids.orchestrator.config import load_orchestrator_config
    from agentic_humanoids.orchestrator.execute_instruction import InstructionRuntime, execute_instruction
    from agentic_humanoids.orchestrator.execute_skill import OrchestratorRuntime
    from agentic_humanoids.orchestrator.isaac_runtime import IsaacButtonRuntime
    from agentic_humanoids.orchestrator.live_perception import LivePerceiver, install_live_camera
    from agentic_humanoids.orchestrator.retry import load_retry_policy

    live_set = _live_set(a)
    bank_set = ["regrounding.motion_source=auto"]
    pcfg = install_live_camera(backend, overlay["overrides"])  # the overlay reaches the RTX camera spawn and the FK chain
    cam_rec = camera_record(overlay, pcfg, backend)
    write_json(out / "camera.json", cam_rec)
    cfg0 = load_orchestrator_config((bank_set if a.no_live else live_set) + list(a.set))
    sim = IsaacButtonRuntime(cfg0, inject_scene=False, tracker_overrides={"gpu": 0})
    launch_s = time.time() - t_launch
    perceiver = make_capturing_perceiver(LivePerceiver)(sim, pcfg)
    perceiver.save_steps = a.save_steps
    retry = load_retry_policy()
    print(json.dumps({"event": "launched", "s": round(launch_s, 1), "isaac_launch_s": round(sim.launch_s, 1), "tier": perceiver.tier}), flush=True)

    plans = [("live", s) for s in ([] if a.no_live else a.seeds)] or [("bank", a.seeds[0] if a.seeds else 0)]
    attempts, final = [], None
    i = 0
    while i < len(plans):
        kind, seed = plans[i]
        cfg = load_orchestrator_config((live_set if kind == "live" else bank_set) + list(a.set))
        orch = OrchestratorRuntime.from_config(cfg, sim=sim, runs_dir=out)
        name = f"attempt{i}_seed{seed}" + ("_bank" if kind == "bank" else "")
        rd = out / name
        api1_state: dict = {"dir": rd / "generation", "calls": []}
        if orch.api1_source is not None:
            capture_api1(orch.api1_source, api1_state)
        perceiver.capture_dir = rd / "perception"
        perceiver.n_saved = 0
        t0 = time.time()
        sim.reset(seed=seed)
        sim.hold(cfg.regrounding.settle_s, name="settle")
        sim.place_button(list(a.button), 0.0)
        rt = InstructionRuntime.from_orchestrator(orch, runs_dir=rd, retry=retry)
        rt.perceiver = perceiver
        res = execute_instruction(a.instruction, None, rt, {"case_id": a.case_id}, run_dir=rd, seed=seed)
        wall = time.time() - t0
        st = res.step_results[-1] if res.step_results else None
        m = dict(st.metrics) if st else {}
        ex = dict(st.provenance.extra) if st else {}
        codes = [e.code.value for e in res.errors]
        row = {"attempt": name, "kind": kind, "seed": seed, "status": res.status.value, "errors": codes,
               "error_messages": [e.message for e in res.errors],
               "decisions": [f"{d.skill_id}({d.object_id})" for d in res.decisions],
               "grounded_target": [jdump(g.target) for g in res.grounded_targets],
               "metrics": {k: m.get(k) for k in ("success", "max_travel_mm", "ee_err_world_mm_at_contact", "ee_err_true_mm_at_contact",
                                                  "tracking_err_mm", "drift_mm", "predicted_error_mm", "pre_ik_error_mm",
                                                  "approach_iterations", "fell", "duration_s", "mpjpe_l_mm")},
               "condition": ex.get("condition"), "motion_source": ex.get("motion_source"), "escalation": ex.get("escalation"),
               "online_correction": ex.get("online_correction"), "approach_final": ex.get("approach_final"),
               "error_split_mm": ex.get("error_split_mm"), "timings": res.timings.model_dump(),
               "state_durations": res.provenance.extra.get("state_durations"), "perception_tier": res.provenance.extra.get("perception_tier"),
               "api1_calls": api1_state["calls"], "perception_frames": perceiver.n_saved,
               "perception_captures": perceiver.log[-perceiver.n_saved:] if perceiver.n_saved else [],
               "wall_s": round(wall, 1)}  # fmt: skip
        attempts.append(row)
        write_json(rd / "attempt.json", row)
        print(json.dumps({"event": "attempt", **{k: row[k] for k in ("attempt", "status", "errors", "decisions", "wall_s")},
                          "success": m.get("success"), "travel": m.get("max_travel_mm"), "err": m.get("ee_err_world_mm_at_contact")}), flush=True)  # fmt: skip
        final = row
        if res.status.value == "SUCCEEDED":
            break
        i += 1
        live_rows = [r for r in attempts if r["kind"] == "live"]
        if (i == len(plans) and kind == "live" and not a.no_fallback and live_rows
                and all(set(r["errors"]) & GENERATION_CODES for r in live_rows)):  # fmt: skip
            plans.append(("bank", seed + 100))
    summ = {"instruction": a.instruction, "button_world": list(a.button), "case_id": a.case_id, "agent_source": "replay (pre-built outputs)",
            "perception_backend": backend, "perception_tier": perceiver.tier, "camera_overlay": cam_rec, "save_steps": a.save_steps,
            "api1": {"transport": "http", "mode": "live", "k": a.k} if not a.no_live else None,
            "isaac_launch_s": round(sim.launch_s, 1), "process_launch_s": round(launch_s, 1),
            "fallback_bank": bool(final and final["kind"] == "bank" and not a.no_live), "final": final["attempt"] if final else None,
            "status": final["status"] if final else None, "attempts": attempts, "total_wall_s": round(time.time() - t_launch, 1)}  # fmt: skip
    write_json(out / "summary.json", summ)
    print(json.dumps({"event": "done", "status": summ["status"], "attempt": summ["final"], "fallback_bank": summ["fallback_bank"],
                      "total_wall_s": summ["total_wall_s"]}), flush=True)  # fmt: skip
    try:
        sim.close()
    except Exception:  # noqa: BLE001
        pass
    os._exit(0 if summ["status"] == "SUCCEEDED" else 1)  # the RTX kit under bwrap does not always exit after close


if __name__ == "__main__":
    sys.exit(main())
