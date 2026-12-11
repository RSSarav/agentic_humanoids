"""Quick actions of the live real-G1 page ("Stand", "Raise right arm"): fixed commands that go through the same
checks -> approval -> robot path as a planned step (``configs/real/quick_actions.yaml``). Stand needs only the
approval; no sim gate (the optional MuJoCo sim check is off by default and advisory).

* ``controller_start`` (Stand): the existing ``scripts/real/g1_task.sh start``; nothing is planned here.
* ``joint_motion`` (Raise right arm): :func:`joint_motion` builds a ``CanonicalMotion`` from the bank stance to the
  configured joint targets (min-jerk ramp, hold, optional return); :class:`QuickMotionExecutor` exports and checks it
  exactly like a press (``real.executor.export_checked``: joint limits, speed, gantry checks), writes the reference
  folder and ``step0/plan.json``, and :func:`write_summary` writes the ``summary.json`` that ``g1_task.sh push`` /
  ``stream`` read. ``ui_run.py --action`` wraps the executor with the UI events (stages, approval card).

Example:
    >>> qa = load_quick_actions()
    >>> sorted(qa), qa["raise_right_arm"]["kind"], qa["stand"]["kind"]
    (['raise_right_arm', 'stand'], 'joint_motion', 'controller_start')
    >>> m = joint_motion(qa["raise_right_arm"]); m.q.shape[1], round(float(m.q[-1, 22]), 2)
    (29, -1.4)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["load_quick_actions", "joint_motion", "QuickMotionExecutor", "write_summary", "DEFAULT_PATH"]

DEFAULT_PATH = "configs/real/quick_actions.yaml"


def load_quick_actions(path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """The ``actions`` of ``configs/real/quick_actions.yaml`` (unknown joint names are refused).

    Example:
        >>> load_quick_actions()["stand"]["label"]
        'Stand'
    """
    import yaml

    from agentic_humanoids.common.runs import repo_root
    from agentic_humanoids.schemas.g1 import G1_JOINT_NAMES

    p = Path(path) if path else repo_root() / DEFAULT_PATH
    acts = dict((yaml.safe_load(p.read_text()) or {}).get("actions") or {})
    for name, a in acts.items():
        bad = [j for j in (a.get("joints") or {}) if j not in G1_JOINT_NAMES]
        if bad:
            raise ValueError(f"quick action {name}: unknown joints {bad}")
    return acts


def _min_jerk(s: np.ndarray) -> np.ndarray:
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def joint_motion(action: dict[str, Any]) -> Any:
    """``CanonicalMotion``: stance for ``settle_s``, min-jerk ramp to ``joints`` over ``ramp_s``, held ``hold_s``,
    back to the stance over ``return_s`` (if > 0). Root fixed at ``pelvis_height_m``, facing +x.

    Example:
        >>> a = {"fps": 10.0, "settle_s": 0.2, "ramp_s": 1.0, "hold_s": 0.5, "joints": {"right_elbow_joint": 1.0}}
        >>> m = joint_motion(a); m.num_frames, round(float(m.q[-1, 25]), 3), m.fps
        (17, 1.0, 10.0)
    """
    from agentic_humanoids.real.capture import dc_stance_q29
    from agentic_humanoids.schemas import CanonicalMotion
    from agentic_humanoids.schemas.g1 import joint_index

    fps = float(action.get("fps", 50.0))
    q0 = dc_stance_q29()
    q1 = q0.copy()
    for j, v in (action.get("joints") or {}).items():
        q1[joint_index(j)] = float(v)
    n = lambda s: max(1, int(round(float(s) * fps)))  # noqa: E731
    parts = [np.repeat(q0[None], n(action.get("settle_s", 0.5)), 0)]
    s = _min_jerk(np.linspace(0.0, 1.0, n(action.get("ramp_s", 2.0)) + 1)[1:])[:, None]
    parts.append(q0 + s * (q1 - q0))
    parts.append(np.repeat(q1[None], n(action.get("hold_s", 2.0)), 0))
    if float(action.get("return_s", 0.0)) > 0:
        s = _min_jerk(np.linspace(0.0, 1.0, n(action["return_s"]) + 1)[1:])[:, None]
        parts.append(q1 + s * (q0 - q1))
    q = np.concatenate(parts).astype(np.float32)
    base = CanonicalMotion.standing(len(q), fps=fps, pelvis_height_m=float(action.get("pelvis_height_m", 0.78)))
    from dataclasses import replace

    return replace(base, q=q, provenance={"source": "quick_action joint_motion", "joints": dict(action.get("joints") or {})})


class QuickMotionExecutor:
    """``(SkillRequest, k) -> ExecutionResult`` for a ``joint_motion`` quick action: build, export + check, write
    ``step<k>/{reference/, sonic_arrays.npz, plan.json}``; ``last`` as :class:`~agentic_humanoids.real.executor.RealPressExecutor`
    keeps it (``joint_targets``, ``export``, ``safety``), so the UI shows the same stages.

    Example:
        >>> import tempfile
        >>> from agentic_humanoids.real.config import load_real_config
        >>> from agentic_humanoids.schemas import SkillRequest
        >>> ex = QuickMotionExecutor("raise_right_arm", load_quick_actions()["raise_right_arm"], load_real_config(), tempfile.mkdtemp())
        >>> r = ex(SkillRequest(skill_id="raise_right_arm"), 0); r.status.value in ("SUCCEEDED", "ABORTED"), "safety" in ex.last
        (True, True)
    """

    def __init__(self, name: str, action: dict[str, Any], cfg: Any, out_dir: str | Path, writer: Any = None) -> None:
        self.name, self.action, self.cfg, self.out_dir, self.writer = name, action, cfg, Path(out_dir), writer
        self.last: dict[str, Any] = {}

    def __call__(self, req: Any, k: int) -> Any:
        """Plan the quick motion (see class docs).

        Example: see the class docstring.
        """
        from agentic_humanoids.common.errors import make_error
        from agentic_humanoids.real.executor import export_checked
        from agentic_humanoids.real.export import write_reference_folder
        from agentic_humanoids.schemas import ExecutionResult, Provenance, Timings

        t0 = time.time()
        step_dir = self.out_dir / f"step{k}"
        step_dir.mkdir(parents=True, exist_ok=True)
        motion = joint_motion(self.action)
        arrays, info, safety = export_checked(motion, self.cfg)
        np.savez(step_dir / "sonic_arrays.npz", **arrays)
        folder = write_reference_folder(arrays, step_dir / "reference", self.cfg.export.motion_name, self.writer) if self.writer else None
        plan = {"quick_action": self.name, "text": self.action.get("text"),
                "joint_targets": {j: round(float(v), 3) for j, v in (self.action.get("joints") or {}).items()},
                "export": {kk: v for kk, v in info.items() if kk not in ("q_mj", "root_pos", "root_quat")},
                "safety": safety}  # fmt: skip
        plan["export"]["reference_dir"] = None if folder is None else str(step_dir / "reference")
        (step_dir / "plan.json").write_text(json.dumps(plan, indent=1, default=str))
        self.last = {"status": "SUCCEEDED" if safety["passed"] else "ABORTED", "step_dir": str(step_dir), **plan}
        extra = {"executed_on_robot": False, "plan": plan, "step_dir": str(step_dir)}
        tim = Timings(total_s=time.time() - t0)
        met = {"duration_s": info["duration_s"], "max_joint_speed_rad_s": safety["metrics"]["max_joint_speed_rad_s"]}
        if not safety["passed"]:
            return ExecutionResult(request_id=req.request_id, skill_id=req.skill_id, status="ABORTED", metrics=met, run_dir=str(step_dir),
                                   timings=tim, error=make_error("NO_FEASIBLE_CANDIDATE", "quick motion failed the checks: " + "; ".join(safety["failures"])[:500], stage="real"),
                                   provenance=Provenance(skill_id=req.skill_id, extra=extra))  # fmt: skip
        return ExecutionResult(request_id=req.request_id, skill_id=req.skill_id, status="SUCCEEDED", metrics=met, run_dir=str(step_dir),
                               timings=tim, provenance=Provenance(skill_id=req.skill_id, extra=extra))  # fmt: skip


def write_summary(out_dir: str | Path, name: str, instruction: str, res: Any, last: dict[str, Any]) -> dict[str, Any]:
    """``summary.json`` of a quick-action run in the shape ``g1_task.sh push`` / ``stream`` read (``ready``,
    ``press_step``, ``reference_dir``, ``skill_id``, ``errors``).

    Example:
        >>> import tempfile
        >>> from types import SimpleNamespace as N
        >>> s = write_summary(tempfile.mkdtemp(), "raise_right_arm", "raise", N(status=N(value="SUCCEEDED"), error=None),
        ...                   {"step_dir": "x/step0", "export": {"reference_dir": "x/step0/reference"}, "safety": {"passed": True}})
        >>> s["ready"], s["press_step"], s["skill_id"]
        (True, 'step0', 'raise_right_arm')
    """
    ref = (last.get("export") or {}).get("reference_dir")
    st = str(getattr(res.status, "value", res.status))
    err = getattr(res, "error", None)
    s = {"instruction": instruction, "instruction_used": instruction, "status": st, "skill_id": name, "quick_action": name,
         "reference_dir": ref, "press_step": Path(last["step_dir"]).name if last.get("step_dir") else None,
         "plan": {k: v for k, v in last.items() if k != "status"}, "errors": [f"{err.code.value}: {err.message}"] if err is not None else [],
         "robot_problems": [], "decisions": [], "hand_schedule": None,
         "ready": bool(st == "SUCCEEDED" and ref and (last.get("safety") or {}).get("passed"))}  # fmt: skip
    (Path(out_dir) / "summary.json").write_text(json.dumps(s, indent=1, default=str))
    return s
