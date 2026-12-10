#!/usr/bin/env python3
"""End-to-end skills demo through API-3 (sonic env, one GPU): typed instruction -> agent -> perception -> API-2 -> SONIC.

For every golden case in ``configs/demo_nl_skills.yaml`` and every seed: reset, settle, place the button (golden scene
``btn_far``), then ``execute_instruction`` with the case's own instruction. The stages come from ``configs/pipeline.yaml``
(``orchestrator.pipeline``; override with ``--set a.b=v``): by default the agent is **replayed** (pre-built tool calls
from the golden case, no live LLM), perception is the ``gt`` tier (privileged simulator state) and reach clips come from
the DreamControl bank. ``--pipeline configs/pipeline_full.yaml`` runs everything live: the Claude agent, the oracle
backend on the live torso camera and API-1 generation (``scripts/orchestrator/run_full_pipeline.sh`` starts the API-1
service, runs this under ``AH_ISOLATE=bwrap`` and stops the service). After each
executed step the simulator telemetry since the last reset is saved to ``<run>/step<k>_<skill>/sim_telemetry.npz``
with the step's ``ExecutionResult`` as ``step_result.json`` (``play_motion`` resets the simulator at its start, so each
step's file holds that step; a retried step keeps its last attempt). Writes ``rows.jsonl``,
``summary.json`` and ``summary.md``. ``--fake`` runs the kinematic fake simulator on CPU.
Every case is recorded into ``<run>/video/`` by the Isaac RTX world camera (``configs/ui.yaml`` preset ``button``; needs
``AH_ISOLATE=bwrap`` on clifford, else the MuJoCo replica labelled ``KINEMATIC REPLAY - no physics``); banner: sim time,
skill, phase. ``--no-video`` turns it off. ``render_nl_demo.py`` splices these videos between title cards.

Run:
    scripts/remote/clifford/run_job.sh <gpu> logs/nl_demo.log .envs/sonic/bin/python scripts/orchestrator/run_nl_demo.py \
        --out runs/orchestrator/nl_demo
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))


class DemoConfig(BaseModel):
    """``configs/demo_nl_skills.yaml``.

    Example:
        >>> c = load_demo_config()
        >>> c.cases[0], c.button_world, c.seeds
        ('direct_001', [1.6, 0.1, 1.2], [0])
    """

    model_config = ConfigDict(extra="forbid")
    button_world: list[float]
    button_yaw: float = 0.0
    seeds: list[int] = [0]
    cases: list[str]


def load_demo_config(path: str | Path | None = None) -> DemoConfig:
    """Load and validate the demo config (default ``configs/demo_nl_skills.yaml``).

    Example:
        >>> len(load_demo_config().cases) >= 1
        True
    """
    p = Path(path) if path else REPO / "configs" / "demo_nl_skills.yaml"
    return DemoConfig(**yaml.safe_load(p.read_text()))


def row_for(case_id: str, seed: int, res: Any, wall_s: float) -> dict:
    """One ``rows.jsonl`` row from a ``TaskResult``.

    Example:
        >>> from agentic_humanoids.schemas import TaskResult, TaskStatus
        >>> r = row_for("amb_009", 0, TaskResult(instruction="Do some exercise", status=TaskStatus.NEEDS_CLARIFICATION,
        ...                                      clarification="Which exercise?"), 0.1)
        >>> r["status"], r["plan"], r["clarification"]
        ('NEEDS_CLARIFICATION', [], 'Which exercise?')
    """
    plan = [f"{d.skill_id}({d.motion or d.object_id or ''})" for d in res.decisions]
    return {"case_id": case_id, "seed": seed, "instruction": res.instruction, "status": res.status.value, "plan": plan,
            "agent_source": res.provenance.extra.get("agent_source"), "perception_tier": res.provenance.extra.get("perception_tier"),
            "steps": [{"skill_id": s.skill_id, "status": s.status.value, "clip": (s.provenance.extra or {}).get("clip"),
                       "success": (s.metrics or {}).get("success"), "fell": (s.metrics or {}).get("fell"),
                       "max_travel_mm": (s.metrics or {}).get("max_travel_mm"),
                       "motion_source": (s.provenance.extra or {}).get("motion_source"),
                       "motion_prompt": (s.provenance.extra or {}).get("motion_prompt"),
                       "ee_err_world_mm_at_contact": (s.metrics or {}).get("ee_err_world_mm_at_contact")} for s in res.step_results],
            "errors": [e.code.value for e in res.errors], "clarification": res.clarification,
            "assumptions": list(res.provenance.extra.get("assumptions") or []), "wall_s": round(wall_s, 1)}  # fmt: skip


def summary_md(rows: list[dict]) -> str:
    """Markdown table of the demo rows.

    Example:
        >>> print(summary_md([{"case_id": "play_001", "seed": 0, "instruction": "Dance", "plan": ["play_motion(x)"],
        ...                    "status": "SUCCEEDED", "steps": [{"status": "SUCCEEDED"}], "errors": []}]).splitlines()[2])
        | play_001 | 0 | Dance | play_motion(x) | SUCCEEDED | SUCCEEDED | - |
    """
    out = ["| case | seed | instruction | plan | task status | step statuses | errors |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        sts = ", ".join(s["status"] + (" (" + s["clip"] + ")" if s.get("clip") else "") for s in r["steps"]) or "-"
        out.append(f"| {r['case_id']} | {r['seed']} | {r['instruction']} | {', '.join(r['plan']) or '-'} | {r['status']} | "
                   f"{sts} | {', '.join(r['errors']) or '-'} |")  # fmt: skip
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    """CLI (see module docstring). Returns 0.

    Example (CPU, kinematic fake)::

        main(["--fake", "--out", "runs/orchestrator/nl_demo_fake"])   # prints one JSON row per case and seed
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--cases", nargs="*", default=None, help="subset of the config's case ids")
    ap.add_argument("--instruction", action="append", default=[],
                    help="free-text instruction run as case free_<n> (repeatable; needs a live agent provider)")
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--fake", action="store_true", help="kinematic fake simulator (CPU)")
    ap.add_argument("--pipeline", default=None, help="pipeline config (default configs/pipeline.yaml; full: configs/pipeline_full.yaml)")
    ap.add_argument("--set", nargs="*", action="extend", default=[], help="pipeline config overrides a.b=v (repeatable)")
    ap.add_argument("--no-video", action="store_true", help="do not record <run>/video")
    ap.add_argument("--hard-exit", action="store_true",
                    help="end with os._exit(0) after the summary and close(): with the Isaac RTX camera under bwrap the process does "
                         "not exit after close() (wave2_play_video_v1 hung 10 min after done), and run_job.sh "
                         "writes EXIT_CODE only once it does")
    a = ap.parse_args(argv)

    from agentic_humanoids.agent import GoldenSet
    from agentic_humanoids.orchestrator.execute_instruction import execute_instruction
    from agentic_humanoids.orchestrator.pipeline import build_pipeline, load_pipeline_config

    dc = load_demo_config(a.config)
    free = {f"free_{i + 1:03d}": t for i, t in enumerate(a.instruction)}
    cases = list(free) + (a.cases or ([] if free else dc.cases))
    seeds = a.seeds if a.seeds is not None else dc.seeds
    golden = GoldenSet.load().cases
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    pipe = build_pipeline(load_pipeline_config(a.set, a.pipeline), fake=a.fake, runs_dir=out,
                          video=None if a.no_video else "auto")  # live perception: off unless video.record.with_perception
    orch, cfg = pipe.orch, pipe.orch.cfg
    print(json.dumps({"event": "launched", "s": round(time.time() - t0, 1), **pipe.describe()}), flush=True)
    rows = []
    for cid in cases:
        instr = free[cid] if cid in free else golden[cid].instruction
        for seed in seeds:
            rd = out / f"{cid}_s{seed}"
            orch.sim.reset(seed=seed)
            orch.sim.hold(cfg.regrounding.settle_s, name="settle")
            orch.sim.place_button(list(dc.button_world), dc.button_yaw)
            start = getattr(orch.sim, "start_video", None)  # Isaac runtimes only (orchestrator.video)
            if start is not None and not a.no_video:
                start(rd / "video", case=cid)
            rt = pipe.runtime(runs_dir=rd)
            inner = rt.executor

            def executor(req, k, inner=inner, rd=rd):
                label = getattr(orch.sim, "set_video_label", None)
                if label is not None:
                    arg = getattr(req, "motion", None) or req.object_id
                    label("skill", req.skill_id + (f"({arg})" if arg else ""))
                res = inner(req, k)
                d = rd / f"step{k}_{req.skill_id}"
                d.mkdir(parents=True, exist_ok=True)
                orch.sim.save_telemetry(str(d / "sim_telemetry.npz"))
                (d / "step_result.json").write_text(res.model_dump_json(indent=1))
                return res

            rt.executor = executor
            t1 = time.time()
            res = execute_instruction(instr, None, rt, pipe.agent_cfg(cid), run_dir=rd, seed=seed)
            stop = getattr(orch.sim, "stop_video", None)
            vid = stop(case=cid, status=res.status.value) if stop is not None else None
            row = row_for(cid, seed, res, time.time() - t1)
            row["video"] = None if not vid else {"source": vid["source"], "mp4": {k: str(v) for k, v in vid["mp4"].items()}}
            rows.append(row)
            with open(out / "rows.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
    summ = {"pipeline": pipe.describe(), "fake_sim": bool(a.fake), "cases": cases, "seeds": seeds, "rows": rows, "wall_s": round(time.time() - t0, 1)}  # fmt: skip
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    (out / "summary.md").write_text(summary_md(rows))
    if hasattr(orch.sim, "close"):
        orch.sim.close()
    print(json.dumps({"event": "done", "rows": len(rows), "wall_s": summ["wall_s"]}), flush=True)
    if a.hard_exit:  # only after a normal finish
        import os

        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
