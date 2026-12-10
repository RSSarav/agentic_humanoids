#!/usr/bin/env python
"""Isaac acceptance of ``free_motion`` (M3): prompts x seeds through API-1 (HTTP) -> adapter -> SONIC, plus one agent run.

One Isaac process (SONIC + the ``t_sort_probe`` props, ``IsaacPickRuntime``) runs the matrix of
``configs/orchestrator_free_motion.yaml`` ``validation``:

* (a) **prompts**: per prompt and seed, reset (spawn perturbed per seed, ``spawn_xy_yaw``), hold ``settle_s``, then one
  API-2 ``execute_skill(SkillRequest(skill_id="free_motion", options={"text": prompt}, seed=seed))``. The executor asks
  API-1 over HTTP (``--api1-url``; DreamControl text-only generation, K candidates ranked by API-1), the ``Free``
  importer made the CanonicalMotion, SONIC tracks it open loop. Per run: status, fall (``fall_guard``), root-relative
  MPJPE (``mpjpe_l_mm``) and global MPJPE of the segment, generation and execution wall time;
* (b) **agent**: the closed tool loop (``agent.loop.AgentLoop``) with the provider ``--agent`` (``claude_cli`` = live
  Claude through the local ``claude -p``; ``none`` skips it) gets ``agent_instruction`` ("Wave with your right hand.")
  and the loop tools of ``agent_loop_set`` (``pick_side_table``, ``place``, ``free_motion(text)``); every tool call
  becomes one API-2 call on the same runtime (:class:`~agentic_humanoids.orchestrator.agent_env.SkillToolEnv`). The
  transcript (what Claude chose, with which text) goes to ``<out>/agent/loop.json``.

Writes ``<out>/rows.jsonl`` (one row per run), ``<out>/summary.json`` (survival = SUCCEEDED / runs, MPJPE statistics
over the runs, per prompt) and, with ``--video``, Isaac RTX videos (``world_camera.mp4``, ``composite.mp4``) under
``<out>/<run>/video/`` for the ``video_seeds`` runs and the agent run. On clifford the camera needs
``AH_ISOLATE=bwrap``. Prompt fidelity (does the motion match the text) is not measured.

Usage (GPU; the launcher starts the API-1 service on the same GPU first, see run_free_motion.sh):
    scripts/orchestrator/run_free_motion.sh <gpu> [port]
Directly (API-1 already serving on 8797):
    AH_GPU_SHARE=2 AH_ISOLATE=bwrap scripts/remote/clifford/run_job.sh <gpu> logs/free_motion_v1.log env PYTHONPATH=src \\
        .envs/sonic/bin/python scripts/orchestrator/free_motion_run.py --out runs/orchestrator/free_motion/v1 \\
        --api1-url http://127.0.0.1:8797 --video --agent claude_cli --hard-exit

Example output line (one per run):
    {"run": "p0_s0", "prompt": "a person waves with the right hand", "status": "SUCCEEDED", "fell": false, ...}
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

ROW_METRICS = ("success", "fell", "duration_s", "steps", "mpjpe_l_mm", "mpjpe_g_mm")


def log(**kw) -> None:
    """One JSON line on stdout (the job log is tailed while it runs)."""
    print(json.dumps({"event": kw.pop("event", "row"), **kw}, default=str), flush=True)


def stats(v: list[float]) -> dict | None:
    """n / mean / median / min / max of finite values (None when empty).

    Example:
        >>> stats([1.0, 3.0, float("nan")])
        {'n': 2, 'mean': 2.0, 'median': 2.0, 'min': 1.0, 'max': 3.0}
    """
    a = np.asarray([x for x in v if x is not None and np.isfinite(x)], dtype=float)
    if a.size == 0:
        return None
    return {"n": int(a.size), "mean": round(float(a.mean()), 2), "median": round(float(np.median(a)), 2),
            "min": round(float(a.min()), 2), "max": round(float(a.max()), 2)}


def summarize(rows: list[dict]) -> dict:
    """Survival (SUCCEEDED / runs), falls, errors and MPJPE statistics over the prompt runs, overall and per prompt.

    Example:
        >>> rows = [{"kind": "prompt", "prompt": "a", "status": "SUCCEEDED", "fell": False, "mpjpe_l_mm": 40.0},
        ...         {"kind": "prompt", "prompt": "a", "status": "ABORTED", "fell": True, "mpjpe_l_mm": 90.0}]
        >>> s = summarize(rows); s["survival"], s["falls"], s["mpjpe_l_mm"]["mean"]
        ({'n': 1, 'of': 2, 'rate': 0.5}, 1, 65.0)
    """
    pr = [r for r in rows if r.get("kind") == "prompt"]

    def block(rs: list[dict]) -> dict:
        ok = sum(r.get("status") == "SUCCEEDED" for r in rs)
        return {"survival": {"n": ok, "of": len(rs), "rate": round(ok / len(rs), 4) if rs else None},
                "falls": sum(bool(r.get("fell")) for r in rs),
                "errors": sum(r.get("status") == "ERROR" for r in rs),
                "mpjpe_l_mm": stats([r.get("mpjpe_l_mm") for r in rs]),
                "mpjpe_l_mm_survived": stats([r.get("mpjpe_l_mm") for r in rs if r.get("status") == "SUCCEEDED"]),
                "mpjpe_g_mm": stats([r.get("mpjpe_g_mm") for r in rs]),
                "generation_s": stats([r.get("generation_s") for r in rs])}

    out = block(pr)
    out["per_prompt"] = {p: block([r for r in pr if r["prompt"] == p]) for p in dict.fromkeys(r["prompt"] for r in pr)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--api1-url", default=None, help="API-1 service URL (default: configs/orchestrator_free_motion.yaml)")
    ap.add_argument("--agent", default="claude_cli", help="loop provider for the agent run (claude_cli | mock_loop | none)")
    ap.add_argument("--only", nargs="*", choices=["prompts", "agent"], default=None, help="parts to run (default both)")
    ap.add_argument("--video", action="store_true", help="Isaac RTX run videos (AH_ISOLATE=bwrap on clifford)")
    ap.add_argument("--video-set", nargs="*", default=[], help="configs/ui.yaml video overrides")
    ap.add_argument("--set", nargs="*", default=[], help="orchestrator_free_motion.yaml overrides a.b=v")
    ap.add_argument("--hard-exit", action="store_true", help="os._exit(0) after close() (the RTX camera under bwrap may not exit)")
    a = ap.parse_args()
    os.chdir(REPO)

    from agentic_humanoids.motiongen.service.client import MotionGenClient
    from agentic_humanoids.orchestrator.config import load_orchestrator_config
    from agentic_humanoids.orchestrator.execute_skill import execute_skill
    from agentic_humanoids.orchestrator.executors.free_motion import load_free_motion_config
    from agentic_humanoids.orchestrator.pick.config import load_pick_config
    from agentic_humanoids.orchestrator.pick.execute import PickRuntime
    from agentic_humanoids.orchestrator.pick.scenes import spawn_for_seed, task_scene
    from agentic_humanoids.schemas import SkillRequest

    parts = set(a.only or ["prompts", "agent"])
    if a.agent == "none":
        parts.discard("agent")
    fcfg = load_free_motion_config(a.set + ([f"api1.url={a.api1_url}"] if a.api1_url else []))
    vc = fcfg.validation
    pcfg = load_pick_config()
    tc = pcfg.tasks[vc.task]
    spec = task_scene(pcfg, vc.task, layout=vc.layout)
    out = REPO / a.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "config_snapshot.json").write_text(json.dumps({"free_motion": fcfg.model_dump(mode="json"), "set": a.set,
                                                          "agent": a.agent, "video": a.video}, indent=1))  # fmt: skip
    ocfg = load_orchestrator_config()
    t0 = time.time()
    from agentic_humanoids.orchestrator.pick.runtime import IsaacPickRuntime

    if os.environ.get("AH_ISOLATE") == "bwrap" or "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # bwrap namespace: the one visible GPU is ordinal 0
    kw: dict = {}
    if a.video:
        from agentic_humanoids.orchestrator.video import make_video_session

        kw["video"] = make_video_session(tc.scene, overrides=a.video_set)
    sim = IsaacPickRuntime(ocfg, pcfg, spec, tracker_overrides={"gpu": 0}, **kw)
    rt = PickRuntime.from_config(sim, pcfg=pcfg, ocfg=ocfg, walk=True)
    client = MotionGenClient(base_url=fcfg.api1.url, timeout_s=fcfg.api1.timeout_s)
    rt.extra["free_motion_api1"] = client
    health = client.health()
    log(event="launched", s=round(time.time() - t0, 1), video=a.video, isolate=os.environ.get("AH_ISOLATE"),
        api1=client.base_url, api1_health=health if isinstance(health, dict) else str(health))
    rows: list[dict] = []
    rows_f = (out / "rows.jsonl").open("a")
    videos: list[str] = []

    def write(row: dict) -> None:
        rows.append(row)
        rows_f.write(json.dumps(row, default=str) + "\n")
        rows_f.flush()
        log(**row)

    def episode(name: str, seed: int, record: bool, **labels) -> None:
        sim.reset(seed, spawn_for_seed(pcfg, vc.spawn_xy_yaw, seed))
        rt.last_reference = None
        if record and a.video:
            sim.start_video(out / name / "video", run=name, **labels)
        sim.hold(vc.settle_s, name="settle")

    def stop_video(record: bool, **extra) -> dict | None:
        if not (record and a.video):
            return None
        v = (sim.stop_video(**extra) or {}).get("mp4") or {}
        mp4 = {k: str(Path(p).relative_to(REPO)) if Path(p).is_absolute() else str(p) for k, p in v.items()}
        videos.extend(mp4.values())
        return mp4 or None

    try:
        if "prompts" in parts:
            for pi, prompt in enumerate(vc.prompts):
                for s in vc.seeds:
                    name = f"p{pi}_s{s}"
                    te = time.time()
                    rec = s in vc.video_seeds
                    episode(name, s, rec)
                    if rec and a.video:
                        sim.set_video_label("skill", f"free_motion('{prompt}')")
                    r = execute_skill(SkillRequest(skill_id="free_motion", options={"text": prompt}, seed=s,
                                                   request_id=f"fm_{name}"), rt, run_dir=out / name)  # fmt: skip
                    mp4 = stop_video(rec, status=r.status.value)
                    ex = r.provenance.extra or {}
                    write({"run": name, "kind": "prompt", "prompt": prompt, "prompt_idx": pi, "seed": s,
                           "status": r.status.value, "error": None if r.error is None else r.error.code.value,
                           "error_message": None if r.error is None else r.error.message[:200],
                           **{k: r.metrics.get(k) for k in ROW_METRICS},
                           "generation_s": r.timings.generation_s, "execution_s": r.timings.execution_s,
                           "api1": ex.get("api1"), "motion_path": r.motion_path, "video": mp4,
                           "wall_s": round(time.time() - te, 1)})  # fmt: skip
        if "agent" in parts:
            from agentic_humanoids.agent.llm.registry import make_provider
            from agentic_humanoids.agent.loop import AgentLoop
            from agentic_humanoids.agent.loop_config import load_loop_config
            from agentic_humanoids.orchestrator.agent_env import SkillToolEnv

            name = "agent"
            te = time.time()
            episode(name, vc.agent_seed, True)

            def on_call(phase: str, info: dict) -> None:
                what = info["object_id"] or ", ".join(f"{v}" for v in info["arguments"].values())
                if a.video:
                    sim.set_video_label("skill", f"Claude -> {info['skill_id']}({what})" + ("" if phase == "start" else
                                        f" {'OK' if info.get('ok') else info.get('status')}"))  # fmt: skip
                log(event=f"agent_call_{phase}", **{k: v for k, v in info.items() if k != "message"})

            env = SkillToolEnv(rt, run_dir=out / name / "calls", seed=vc.agent_seed, on_call=on_call)
            prov = make_provider(a.agent)
            res = AgentLoop(prov, cfg=load_loop_config(list(vc.agent_loop_set))).run(vc.agent_instruction, env)
            mp4 = stop_video(True, loop_status=res.status)
            (out / name).mkdir(parents=True, exist_ok=True)
            (out / name / "loop.json").write_text(json.dumps({"instruction": vc.agent_instruction, "provider": prov.name,
                                                              "loop": res.model_dump(mode="json"), "calls": env.calls},
                                                             indent=1, default=str))  # fmt: skip
            fm = [c for c in env.calls if c["skill_id"] == "free_motion"]
            write({"run": name, "kind": "agent", "instruction": vc.agent_instruction, "provider": prov.name,
                   "loop_status": res.status, "stop_reason": res.stop_reason, "n_tool_calls": res.n_tool_calls,
                   "tool_calls": [{"name": st.name, "arguments": st.arguments, "ok": st.result.ok,
                                   "error_code": st.result.error_code} for st in res.steps],
                   "free_motion_calls": [{"text": c["arguments"].get("text"), "status": c["status"],
                                          **{k: c["metrics"].get(k) for k in ROW_METRICS}} for c in fm],
                   "video": mp4, "wall_s": round(time.time() - te, 1)})  # fmt: skip
    finally:
        rows_f.close()
        summ = {"summary": summarize(rows), "videos": videos, "api1_url": client.base_url,
                "prompt_fidelity": "not measured", "wall_s_total": round(time.time() - t0, 1)}  # fmt: skip
        (out / "summary.json").write_text(json.dumps(summ, indent=1, default=str))
        log(event="done", **summ)
        if hasattr(sim, "close"):
            sim.close()
    if a.hard_exit:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
