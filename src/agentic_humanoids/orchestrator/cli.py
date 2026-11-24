"""Manual invocation mode (issue 077): ``python -m agentic_humanoids.orchestrator.cli run-skill|run-instruction ...``.

* ``run-skill``: build a ``SkillRequest`` from arguments, **pre-validate offline** (registry, ranges, finite target,
  reachability) *without importing Isaac*, then launch the simulator and call API-2.
* ``run-instruction``: API-3 with the replayed agent (``--case-id`` selects the pre-built output; ``--cassette`` too).
* stdout is exactly one JSON line (<= 1 KB); full results go to ``--out`` (``result.json``, telemetry, motions).
  While the simulator runs, file descriptor 1 is redirected to ``<out>/sim_stdout.log`` (SONIC's motion library and
  Kit print progress bars to stdout); the JSON line is written to the saved real stdout.
* Exit codes: 0 SUCCEEDED, 1 TASK_FAILED, 2 request/validation error (INVALID_REQUEST / UNKNOWN_SKILL /
  TARGET_UNREACHABLE), 3 ERROR (other codes, including a simulator launch / runtime crash: SIM_ERROR / INTERNAL),
  4 ABORTED, 5 NEEDS_CLARIFICATION, 6 subcommand not available.
* Ranges of the offline checks: ``configs/orchestrator.yaml`` ``cli`` block.
* GPU: ``--gpu`` (default ``$AH_GPU`` or the tracker config); headless only (SONIC/Isaac are launched headless).

Example (offline validation only, no simulator):
    >>> import contextlib, io
    >>> buf = io.StringIO()
    >>> with contextlib.redirect_stdout(buf):
    ...     code = main(["run-skill", "--skill", "press_button_stand", "--target", "2.5", "0", "1.1", "--dry-run"])
    >>> code, json.loads(buf.getvalue())["error"]
    (2, 'TARGET_UNREACHABLE')
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from agentic_humanoids.common.errors import ErrorInfo, invalid_request, target_unreachable

__all__ = ["main", "exit_code", "prevalidate", "EXIT_CODES"]

EXIT_CODES = {"SUCCEEDED": 0, "TASK_FAILED": 1, "VALIDATION": 2, "ERROR": 3, "ABORTED": 4, "NEEDS_CLARIFICATION": 5, "UNAVAILABLE": 6}
_VALIDATION = {"INVALID_REQUEST", "UNKNOWN_SKILL", "TARGET_UNREACHABLE"}


def exit_code(status: str, error_code: str | None) -> int:
    """Process exit code for a result status / error code.

    Example:
        >>> exit_code("SUCCEEDED", None), exit_code("ERROR", "TARGET_UNREACHABLE"), exit_code("ERROR", "SIM_ERROR")
        (0, 2, 3)
    """
    if error_code in _VALIDATION and status in ("ERROR", "TASK_FAILED"):
        return EXIT_CODES["VALIDATION"]
    return EXIT_CODES.get(status, EXIT_CODES["ERROR"])


def prevalidate(skill: str, target: Sequence[float], frame: str, slow_down: float) -> tuple[str | None, ErrorInfo | None]:
    """Offline checks before launching the simulator (no Isaac import).

    ``press_button_stand``: the button must be in the stand reach box of ``configs/orchestrator.yaml`` widened by the
    IK correction radius, at a height in ``cli.stand_z_range``; ``press_button``: within ``cli.walk_max_dist_m`` (4 m)
    and ``cli.walk_z_range`` (0.5-1.6 m) high (the approach walks the rest).

    Example:
        >>> prevalidate("press_button_stand", [0.5, -0.2, 1.0], "robot_base", 1.0)
        ('press_button_stand', None)
        >>> prevalidate("press_button", [1.6, 0.0, 1.1], "robot_base", 5.0)[1].code.value
        'INVALID_REQUEST'
    """
    from agentic_humanoids.orchestrator.config import load_orchestrator_config
    from agentic_humanoids.orchestrator.execute_skill import validate_request
    from agentic_humanoids.schemas import SkillRequest

    cfg = load_orchestrator_config()
    cc = cfg.cli
    if not (cc.slow_down_range[0] <= slow_down <= cc.slow_down_range[1]):
        return None, invalid_request(f"slow_down_factor {slow_down} outside {list(cc.slow_down_range)}", stage="request")
    t = np.asarray(target, dtype=float)
    try:
        req = SkillRequest(skill_id=skill, target={"position": t.tolist(), "frame": "world"})
    except Exception as e:  # noqa: BLE001
        return None, invalid_request(f"bad request: {e}", stage="request")
    sid, err = validate_request(req)
    if err is not None:
        return None, err
    if frame not in ("robot_base", "world"):
        return None, invalid_request("CLI targets use frame robot_base or world", stage="request")
    if sid == "press_button_stand":
        r = cfg.regrounding.ik_max_correction_m
        bx, by, zr = cfg.approach.reach_box_x, cfg.approach.reach_box_y, cc.stand_z_range
        ok = (bx[0] - r <= t[0] <= bx[1] + cc.stand_x_margin_m) and (by[0] - r <= t[1] <= by[1] + r) and (zr[0] <= t[2] <= zr[1])
        if not ok:
            return None, target_unreachable("button outside the stand-in-place reach (use press_button to walk up)",
                                            stage="request", detail={"reason": "out_of_workspace"})  # fmt: skip
    elif not (np.linalg.norm(t[:2]) <= cc.walk_max_dist_m and cc.walk_z_range[0] <= t[2] <= cc.walk_z_range[1]):
        return None, target_unreachable(f"button farther than {cc.walk_max_dist_m} m or outside {list(cc.walk_z_range)} m height",
                                        stage="request", detail={"reason": "out_of_workspace"})  # fmt: skip
    return sid, None


def _emit(d: dict[str, Any], stream: Any = None) -> None:
    s = json.dumps(d, separators=(",", ":"), default=str)
    if len(s) > 1024:
        s = json.dumps({k: d[k] for k in ("status", "error", "exit_code", "out") if k in d}, separators=(",", ":"))
    f = stream if stream is not None else sys.stdout
    f.write(s + "\n")
    f.flush()


#: keep fd 1 on the log file after the simulator closed (set when run as ``python -m``: Kit may print at exit)
_KEEP_REDIRECT = False


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="ah", description="Agentic Humanoids manual invocation (headless).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("run-skill", help="API-2: execute one skill in simulation")
    s.add_argument("--skill", required=True)
    s.add_argument("--target", nargs=3, type=float, required=True, metavar=("X", "Y", "Z"))
    s.add_argument("--frame", default="robot_base")
    s.add_argument("--slow-down", type=float, default=1.0)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--open-loop", action="store_true")
    s.add_argument("--out", default="runs/orchestrator/cli")
    s.add_argument("--gpu", type=int, default=None)
    s.add_argument("--set", nargs="*", default=[], help="orchestrator config overrides a.b=v")
    s.add_argument("--condition", default=None, help="named condition (default C3+S2; e.g. C3, C1b, C5, C3p)")
    s.add_argument("--dry-run", action="store_true", help="validate only; never start the simulator")
    i = sub.add_parser("run-instruction", help="API-3: natural-language instruction with the replayed agent")
    i.add_argument("instruction")
    i.add_argument("--case-id", default=None)
    i.add_argument("--cassette", default=None)
    i.add_argument("--button", nargs=3, type=float, default=[1.6, 0.1, 1.0], help="button face in robot_base (scene setup)")
    i.add_argument("--seed", type=int, default=0)
    i.add_argument("--out", default="runs/orchestrator/cli_instruction")
    i.add_argument("--gpu", type=int, default=None)
    i.add_argument("--provider", default="replay")
    i.add_argument("--set", nargs="*", default=[], help="orchestrator config overrides a.b=v")
    i.add_argument("--condition", default=None, help="named condition for every skill step (default C3+S2; e.g. C3)")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point; returns the exit code (see module docstring).

    Example:
        >>> import contextlib, io
        >>> with contextlib.redirect_stdout(io.StringIO()):
        ...     code = main(["run-instruction", "Press the button", "--provider", "openai"])
        >>> code
        6
    """
    a = _parser().parse_args(list(argv) if argv is not None else None)
    if a.cmd == "run-instruction" and a.provider != "replay":
        _emit({"status": "UNAVAILABLE", "error": "only the replay provider (pre-built outputs) exists", "exit_code": 6})
        return EXIT_CODES["UNAVAILABLE"]
    if a.cmd == "run-skill":
        sid, err = prevalidate(a.skill, a.target, a.frame, a.slow_down)
        if err is not None:
            code = exit_code("ERROR", err.code.value)
            _emit({"status": "ERROR", "error": err.code.value, "message": err.message[:200], "exit_code": code, "simulator_started": False})
            return code
        if a.dry_run:
            _emit({"status": "VALID", "skill": sid, "exit_code": 0, "simulator_started": False})
            return 0
    if a.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    return _run_sim(a)


def _run_sim(a: argparse.Namespace) -> int:
    """Run the simulator path with fd 1 sent to ``<out>/sim_stdout.log``; the JSON line goes to the real stdout."""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sys.stdout.flush()
    real_fd = os.dup(1)
    real = os.fdopen(os.dup(real_fd), "w")
    log = open(out / "sim_stdout.log", "ab")  # noqa: SIM115 - lives for the simulator's lifetime
    os.dup2(log.fileno(), 1)  # C-level / subprocess writes
    old_stdout = sys.stdout
    sys.stdout = open(out / "sim_stdout.log", "a", buffering=1)  # noqa: SIM115 - Python-level writes (also when sys.stdout is not fd 1)
    try:
        return _run_sim_inner(a, out, real)
    finally:
        sys.stdout.flush()
        if not _KEEP_REDIRECT:
            sys.stdout.close()
            sys.stdout = old_stdout
            os.dup2(real_fd, 1)
        os.close(real_fd)
        real.close()
        log.close()


def _run_sim_inner(a: argparse.Namespace, out: Path, real: Any) -> int:
    from agentic_humanoids.common.errors import AHError, from_exception

    orch = None
    try:
        from agentic_humanoids.orchestrator.config import load_orchestrator_config
        from agentic_humanoids.orchestrator.execute_skill import OrchestratorRuntime, execute_skill
        from agentic_humanoids.orchestrator.geometry import robot_base_pose
        from agentic_humanoids.schemas import SkillRequest

        cfg = load_orchestrator_config(getattr(a, "set", []) or [])
        orch = OrchestratorRuntime.from_config(cfg, runs_dir=out)
        orch.sim.reset(seed=a.seed)
        orch.sim.hold(cfg.regrounding.settle_s, name="settle")
        rb = robot_base_pose(orch.sim.pelvis_pose())
        fpw = {"pos": rb.pos.tolist(), "quat_wxyz": rb.quat.tolist()}
        if a.cmd == "run-skill":
            tgt = {"position": list(a.target), "frame": a.frame} | ({"frame_pose_world": fpw} if a.frame != "world" else {})
            req = SkillRequest(skill_id=a.skill, target=tgt, slow_down_factor=a.slow_down, seed=a.seed, closed_loop=not a.open_loop,
                               options={"place_button": True})  # fmt: skip
            res = execute_skill(req, orch, run_dir=out / req.request_id, condition=getattr(a, "condition", None))
            ec = res.error.code.value if res.error else None
            code = exit_code(res.status.value, ec)
            _emit({"status": res.status.value, "error": ec, "success": res.metrics.get("success"),
                   "condition": res.provenance.extra.get("condition"),
                   "ee_err_world_mm_at_contact": res.metrics.get("ee_err_world_mm_at_contact"), "exit_code": code, "out": res.run_dir},
                  real)  # fmt: skip
            return code
        from agentic_humanoids.frames import quat_yaw
        from agentic_humanoids.orchestrator.execute_instruction import InstructionRuntime, execute_instruction

        face = rb.apply(np.asarray(a.button, dtype=float))
        orch.sim.place_button(face, float(quat_yaw(rb.quat)))
        rt = InstructionRuntime.from_orchestrator(orch, runs_dir=out, condition=getattr(a, "condition", None))
        res3 = execute_instruction(a.instruction, None, rt, {"case_id": a.case_id, "cassette": a.cassette}, run_dir=out, seed=a.seed)
        ec = res3.errors[-1].code.value if res3.errors else None
        code = exit_code(res3.status.value, ec)
        _emit({"status": res3.status.value, "error": ec, "decisions": [d.skill_id for d in res3.decisions], "exit_code": code,
               "out": str(out)}, real)  # fmt: skip
        return code
    except BaseException as e:  # noqa: BLE001 - CLI boundary: a crash is an ERROR line + exit 3, never a traceback on stdout
        if isinstance(e, KeyboardInterrupt):
            raise
        info = e.info if isinstance(e, AHError) else from_exception(e, stage="simulator" if orch is None else "orchestrator")
        code_s = info.code.value if orch is not None or isinstance(e, AHError) else "SIM_ERROR"
        import traceback

        traceback.print_exc(file=sys.stderr)
        _emit({"status": "ERROR", "error": code_s, "message": f"{type(e).__name__}: {e}"[:300], "exit_code": EXIT_CODES["ERROR"],
               "simulator_started": orch is not None, "out": str(out)}, real)  # fmt: skip
        return EXIT_CODES["ERROR"]
    finally:
        if orch is not None and hasattr(orch.sim, "close"):
            try:
                orch.sim.close()
            except Exception:  # noqa: BLE001
                pass


if __name__ == "__main__":  # pragma: no cover
    _KEEP_REDIRECT = True
    sys.exit(main())
