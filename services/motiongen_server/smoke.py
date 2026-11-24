"""API-1 live smoke from the client side (047.2 / 047.3 / 048 acceptance evidence). Runs in ``.envs/sonic`` (py3.11).

Talks to a running service (``start_server.sh``), never imports torch/jax. Steps (each recorded in ``summary.json`` and a
markdown table under ``runs/motiongen/server_smoke/<run_id>/``):

1. ``/healthz`` until ready (cold-start seconds as the server measured them), ``/v1/skills``;
2. synchronous refusals: unreachable target (time to answer), invalid request, unknown skill, dead port -> SERVICE_UNAVAILABLE;
3. two identical generation jobs (different request ids): wall times (warm-cache reuse), byte-identical joints, the
   downloaded motion loads (008) and the SONIC exporter (132) accepts it; FK target error with/without the IK post-pass;
4. cancel a queued job; cancel a running job as soon as it reaches each of ``--cancel-at`` stages (default
   ``sample:start retarget:start refine:start``) and measure how long the worker needs to stop (GPU release) and at which
   boundary it stopped; jobs with ``--timeouts`` seconds (default 15 and 45) end TIMED_OUT / TIMEOUT, same measurement.

Paths written to ``summary.json`` are repo-relative (no host paths).

Example::

    .envs/sonic/bin/python services/motiongen_server/smoke.py --url http://127.0.0.1:8765 \
        --target 0.30 -0.15 1.0 --k 4 --respacing ddim50
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

import numpy as np  # noqa: E402

from agentic_humanoids.common.errors import ErrorInfo  # noqa: E402
from agentic_humanoids.common.runs import new_run_id  # noqa: E402
from agentic_humanoids.motiongen.service.client import MotionGenClient, local_motion_path  # noqa: E402
from agentic_humanoids.schemas import load_npz  # noqa: E402
from agentic_humanoids.schemas.api import MotionResult  # noqa: E402


def _req(rid: str, skill: str, xyz: list[float], k: int, seed: int, sampling: dict, **kw: Any) -> dict[str, Any]:
    return {"request_id": rid, "skill_id": skill, "seed": seed, "num_candidates": k,
            "target": {"position": xyz, "frame": "robot_base", "frame_pose_world": {"pos": [0.0, 0.0, 0.0]}},
            "options": {"sampling": sampling, **kw.pop("options", {})}, **kw}  # fmt: skip


def _row(name: str, res: MotionResult, wall_s: float) -> dict[str, Any]:
    ex = res.provenance.extra or {}
    sel = next((c for c in res.candidates if c.index == res.selected_index), None)
    sm = sel.metrics if sel is not None else {}
    return {"name": name, "state": res.state.value, "error": None if res.error is None else res.error.code.value,
            "message": None if res.error is None else res.error.message[:160], "wall_s": round(wall_s, 3),
            "server_total_s": res.timings.total_s, "queue_s": res.timings.queue_s, "generation_s": res.timings.generation_s,
            "selected": res.selected_index, "n_feasible": sum(c.valid for c in res.candidates) if res.candidates else None,
            "kin_err_m": sm.get("contact_error_m"), "kin_err_before_ik_m": sm.get("contact_error_pre_ik_m"),
            "stages_s": ex.get("stage_timings"), "service": ex.get("service"), "motion_path": res.motion_path,
            "error_detail": None if res.error is None else res.error.detail,
            "candidates": [{"i": c.index, "valid": c.valid, "reasons": c.rejection_reasons, "ee_error_mm": c.ee_error_mm,
                            "pre_ik_m": c.metrics.get("contact_error_pre_ik_m"),
                            "pipeline_err_m": c.metrics.get("hand_error_pipeline_m")} for c in res.candidates]}  # fmt: skip


def _timed(c: MotionGenClient, req: dict, **kw: Any) -> tuple[MotionResult, float]:
    t0 = time.monotonic()
    r = c.generate_motion(req, **kw)
    return r, time.monotonic() - t0


def _wait_worker_free(c: MotionGenClient, job_id: str, limit_s: float = 900.0) -> float:
    """Seconds until ``/healthz`` shows the worker no longer computing ``job_id`` (polled every 0.25 s)."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < limit_s:
        h = c.health()
        if isinstance(h, dict) and not (h.get("running_job") == job_id or (h.get("stopping") and h.get("running_job"))):
            break
        time.sleep(0.25)
    return time.monotonic() - t0


def _cancel_at(c: MotionGenClient, req: dict, stage: str, limit_s: float = 600.0) -> dict[str, Any]:
    """Submit ``req``, DELETE it once its job ``stage`` starts with ``stage``; measure the worker's stop latency."""
    jid = c.submit(req)
    if not isinstance(jid, str):
        return {"cancel_at": stage, "error": jid.error.code.value if jid.error else jid.state.value}
    t0 = time.monotonic()
    seen = None
    while time.monotonic() - t0 < limit_s:
        st = c.status(jid)
        if isinstance(st, dict):
            seen = st.get("stage")
            if st.get("state") in ("SUCCEEDED", "FAILED", "TIMED_OUT", "CANCELLED") or (seen or "").startswith(stage):
                break
        time.sleep(0.25)
    t_cancel = time.monotonic()
    ca = c.cancel(jid)
    free_s = _wait_worker_free(c, jid)
    end = c.status(jid)
    return {"cancel_at": stage, "stage_seen": seen, "submitted_to_cancel_s": round(t_cancel - t0, 2),
            "state_after": ca.get("state") if isinstance(ca, dict) else str(ca),
            "stopped_at_stage": end.get("stage") if isinstance(end, dict) else None,
            "worker_free_after_s": round(free_s, 2)}  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    """Run the smoke; prints one line per step and writes the summary. Exit code 0 even if a step fails (see table).

    Needs a running service, so the example is a command line, not a doctest.

    Example::

        main(["--url", "http://127.0.0.1:8765", "--skip", "pair", "approach"])
        # stdout: "[smoke] ready: load_s=26.4 ...", "[smoke] unknown_skill: FAILED UNKNOWN_SKILL in 0.041 s", ...,
        #         "[smoke] wrote runs/motiongen/server_smoke/<run_id>/summary.json and timing.md"; returns 0
    """
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8765")
    p.add_argument("--skill", default="press_button_stand")
    p.add_argument("--target", type=float, nargs=3, default=[0.30, -0.15, 1.0])
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--respacing", default="ddim50")
    p.add_argument("--ik", choices=["on", "off"], default="on")
    p.add_argument("--skip", nargs="*", default=[], help="steps to skip: errors, pair, cancel, timeout, approach")
    p.add_argument("--approach-target", type=float, nargs=3, default=[1.6, 0.0, 1.0])
    p.add_argument("--cancel-at", nargs="*", default=["sample:start", "retarget:start", "refine:start"])
    p.add_argument("--timeouts", type=float, nargs="*", default=[15.0, 45.0])
    p.add_argument("--out", default="runs/motiongen/server_smoke")
    a = p.parse_args(argv)
    run = _ROOT / a.out / new_run_id()
    run.mkdir(parents=True, exist_ok=True)
    c = MotionGenClient(a.url, download_dir=run / "client")
    rel = run.relative_to(_ROOT)
    rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {"url": a.url, "args": vars(a), "run_dir": str(rel), "rows": rows}
    sampling = {"respacing": a.respacing} if a.respacing else {}

    def log(msg: str) -> None:
        print(f"[smoke] {msg}", flush=True)
        (run / "smoke.log").open("a").write(msg + "\n")

    t0 = time.monotonic()
    while True:
        h = c.health()
        if isinstance(h, dict) and h.get("ready"):
            break
        if time.monotonic() - t0 > 900:
            log(f"server not ready after 900 s: {h}")
            return 1
        time.sleep(2)
    summary["health_at_start"] = h
    log(f"ready: load_s={h.get('load_s')} timings={h.get('load_timings')} gpu={h.get('gpu')}")
    sk = c.skills()
    summary["skills"] = sk if isinstance(sk, dict) else sk.model_dump(mode="json")
    log(f"skills: {[s['skill_id'] for s in sk['skills']] if isinstance(sk, dict) else sk}")

    if "errors" not in a.skip:
        for name, req in [
            ("unreachable_walkup_[3.0,0,1.2]", _req("smk-unreach", "press_button", [3.0, 0.0, 1.2], 4, 0, {})),
            ("unreachable_stand_[0.45,-0.15,1.15]", _req("smk-unreach2", "press_button_stand", [0.45, -0.15, 1.15], 4, 0, {})),
            ("invalid_num_candidates_33", {**_req("smk-invalid", a.skill, a.target, 4, 0, {}), "num_candidates": 33}),
            ("unknown_skill", _req("smk-unknown", "fly_to_moon", a.target, 4, 0, {})),
            ("unsupported_skill", _req("smk-unsup", "kick_ball", a.target, 4, 0, {})),
        ]:  # fmt: skip
            r, w = _timed(c, req)
            rows.append(_row(name, r, w))
            log(f"{name}: {r.state.value} {r.error.code.value if r.error else ''} in {w:.3f} s")
        dead = MotionGenClient("http://127.0.0.1:9", connect_timeout_s=2.0)
        r, w = _timed(dead, _req("smk-dead", a.skill, a.target, 4, 0, {}))
        rows.append(_row("server_down_port_9", r, w))
        log(f"server down: {r.state.value} {r.error.code.value} in {w:.3f} s")

    if "pair" not in a.skip:
        motions = []
        for j in (1, 2):
            req = _req(f"smk-pair{j}-{run.name[-8:]}", a.skill, a.target, a.k, a.seed, sampling,
                       options={"ik_postpass": a.ik == "on"})  # fmt: skip
            r, w = _timed(c, req, timeout_s=1800)
            row = _row(f"generate_{j}", r, w)
            rows.append(row)
            log(f"generate_{j}: {r.state.value} {r.error.code.value if r.error else ''} wall={w:.1f}s "
                f"server_total={r.timings.total_s} kin_err={row['kin_err_m']} before_ik={row['kin_err_before_ik_m']}")  # fmt: skip
            if r.error is not None:
                log(f"  error detail: {json.dumps(r.error.detail)[:600]}")
            if r.motion_path:
                m = load_npz(local_motion_path(r))
                motions.append(m)
                row["motion"] = {"T": m.num_frames, "joints": len(m.joint_names), "fps": m.fps,
                                 "quat0": m.root_quat[0].round(4).tolist(), "contact_frame": m.contact_frame,
                                 "validation_passed": m.validation.get("passed")}  # fmt: skip
                try:
                    from agentic_humanoids.adapter.export_sonic import export_motionlib

                    pkl = export_motionlib({f"api1_{j}": m}, run / f"sonic_{j}.pkl")
                    row["exporter_132"] = f"ok ({Path(pkl).name})"
                except Exception as exc:  # noqa: BLE001
                    row["exporter_132"] = f"FAILED {type(exc).__name__}: {exc}"
                log(f"  motion T={m.num_frames} fps={m.fps} exporter_132={row['exporter_132']}")
        if len(motions) == 2:
            same = motions[0].q.tobytes() == motions[1].q.tobytes()
            summary["determinism_q_byte_identical"] = same
            summary["determinism_max_abs_dq"] = float(np.abs(motions[0].q - motions[1].q).max())
            log(f"determinism: byte-identical q = {same} (max |dq| = {summary['determinism_max_abs_dq']:.3g})")

    if "cancel" not in a.skip:
        ja = c.submit(_req(f"smk-canA-{run.name[-8:]}", a.skill, a.target, 2, 1, sampling))
        jb = c.submit(_req(f"smk-canB-{run.name[-8:]}", a.skill, a.target, 2, 2, sampling))
        if isinstance(ja, str) and isinstance(jb, str):
            cb = c.cancel(jb)
            log(f"cancel queued job: {cb.get('state') if isinstance(cb, dict) else cb}")
            c.cancel(ja)
            _wait_worker_free(c, ja)
            summary["cancel"] = {"queued_state": cb.get("state") if isinstance(cb, dict) else str(cb), "running": []}
            for k, stage in enumerate(a.cancel_at):
                out = _cancel_at(c, _req(f"smk-can{k}-{run.name[-8:]}", a.skill, a.target, a.k, 10 + k, sampling), stage)
                summary["cancel"]["running"].append(out)
                log(f"cancel at {stage}: seen {out.get('stage_seen')} -> {out.get('state_after')}; worker stopped at "
                    f"{out.get('stopped_at_stage')} after {out.get('worker_free_after_s')} s")  # fmt: skip

    if "timeout" not in a.skip:
        summary["timeouts"] = []
        for tmo in a.timeouts:
            req = _req(f"smk-timeout{int(tmo)}-{run.name[-8:]}", a.skill, a.target, a.k, 3, sampling, timeout_s=tmo)
            jid = c.submit(req)
            if not isinstance(jid, str):
                log(f"timeout_s={tmo}: refused {jid.error.code.value if jid.error else jid.state.value}")
                continue
            t0 = time.monotonic()
            r = c.wait(jid, timeout_s=tmo + 600, request_id=req["request_id"], download=False)
            w = time.monotonic() - t0
            rows.append(_row(f"timeout_{tmo:g}s", r, w))
            free_s = _wait_worker_free(c, jid)
            end = c.status(jid)
            out = {"timeout_s": tmo, "state": r.state.value, "error": r.error.code.value if r.error else None,
                   "substage_at_deadline": r.error.detail.get("substage") if r.error else None, "client_wall_s": round(w, 2),
                   "stopped_at_stage": end.get("stage") if isinstance(end, dict) else None,
                   "worker_free_after_s": round(free_s, 2)}  # fmt: skip
            summary["timeouts"].append(out)
            log(f"timeout_s={tmo:g}: {out['state']} {out['error']} at {out['substage_at_deadline']} after {w:.1f} s; "
                f"worker stopped at {out['stopped_at_stage']} after {free_s:.1f} s more")  # fmt: skip

    if "approach" not in a.skip:
        req = _req(f"smk-approach-{run.name[-8:]}", "press_button", list(a.approach_target), a.k, a.seed, sampling)
        r, w = _timed(c, req, timeout_s=1800)
        row = _row("generate_approach", r, w)
        rows.append(row)
        log(f"approach: {r.state.value} {r.error.code.value if r.error else ''} wall={w:.1f}s kin_err={row['kin_err_m']}")

    h = c.health()
    summary["health_at_end"] = h if isinstance(h, dict) else (h.model_dump(mode="json") if isinstance(h, ErrorInfo) else h)
    (run / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    lines = ["| step | state | error | wall s | server total s | generation s | kin err m | before IK m | feasible |",
             "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for rw in rows:
        f = lambda v: "" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))  # noqa: E731
        lines.append(f"| {rw['name']} | {rw['state']} | {f(rw['error'])} | {f(rw['wall_s'])} | {f(rw['server_total_s'])} | "
                     f"{f(rw['generation_s'])} | {f(rw['kin_err_m'])} | {f(rw['kin_err_before_ik_m'])} | {f(rw['n_feasible'])} |")  # fmt: skip
    (run / "timing.md").write_text("\n".join(lines) + "\n")
    log(f"wrote {rel}/summary.json and timing.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
