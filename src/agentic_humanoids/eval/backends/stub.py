"""``StubBackend`` (issue 094): deterministic SYNTHETIC outcomes for CI and the end-to-end dry run. Nothing is simulated.

Every metric it writes is labelled ``synthetic: true``; the numbers only exercise the runner, aggregation, verdict and
figure code. Draws are seeded from (cell or sample, generation seed, DR) so arms are paired like a real sweep, with a
per-arm offset (``ee_median_mm``) so paired differences are non-trivial. Optional fault injection for tests:
``fail: {"<substring of run_id>": "<ErrorCode>"}`` (every attempt) and ``fail_once`` (first attempt only, tracked by a
marker file in the run dir); ``raise_on`` raises an exception; ``sleep_s`` slows each run; ``trace_file`` appends one line
``<run_id> <pid>`` per executed run (tests count executions with it). Candidate scores mirror API-1: ``score_s1`` /
``score_s2`` are negated error scores (HIGHER is better), ``score_131`` is the raw 131-style score (LOWER is better).

Example:
    >>> from agentic_humanoids.eval.expand import RunSpec
    >>> s = RunSpec(run_id="B__z1.00_y-0.20_d0.30__g0__dron", exp="E1", profile="tiny", arm="B", unit="cell",
    ...             cell="z1.00_y-0.20_d0.30", z=1.0, y=-0.2, depth=0.3, hand="right", generation_seed=0, sim_seed=1000,
    ...             dr="on", backend="stub", config_hash="h", protocol_hash="p")
    >>> import tempfile; o = StubBackend({}).run(s, None, Path(tempfile.mkdtemp()))
    >>> o.metrics["synthetic"], isinstance(o.metrics["success"], bool), o.metrics["ee_err_world_at_contact_mm"] > 0
    (True, True, True)
"""

from __future__ import annotations

import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np

from .base import ArmBackend, RunOutcome, error_info

__all__ = ["StubBackend", "DEFAULTS"]

DEFAULTS: dict[str, Any] = {
    "ee_median_mm": {"A": 330.0, "Ab": 120.0, "B": 28.0, "C": 150.0, "D": 45.0, "E": 55.0, "F": 90.0, "G": 30.0, "H": 32.0,
                     "I": 40.0, "J": 30.0, "K": 34.0, "L": 42.0, "M": 44.0},  # fmt: skip
    "mpjpe_l_mm": {"T0": 21.6, "T2": 40.0, "R27": 21.6, "R29": 21.4},
    "success_mid_mm": 35.0,
    "success_scale_mm": 8.0,
    "fall_rate": 0.02,
    "sigma_gain": 1.0,
}


def _h(s: str | None) -> int:
    return zlib.crc32((s or "").encode())


class StubBackend(ArmBackend):
    """Synthetic backend (see module doc).

    Example:
        >>> StubBackend({"fall_rate": 0.0}).cfg["fall_rate"]
        0.0
    """

    name = "stub"

    def __init__(self, cfg: dict[str, Any] | None = None, job: dict[str, Any] | None = None) -> None:
        super().__init__({**DEFAULTS, **(cfg or {})}, job)

    def run(self, spec, arm, run_dir: Path) -> RunOutcome:
        """Return a deterministic synthetic outcome for ``spec``.

        Example:
            >>> from agentic_humanoids.eval.expand import RunSpec
            >>> s = RunSpec(run_id="T0__s000__g0__dron", exp="E6", profile="tiny", arm="T0", unit="sample", sample_id="s000",
            ...             generation_seed=0, sim_seed=1000, dr="on", backend="stub", config_hash="h", protocol_hash="p")
            >>> import tempfile; round(StubBackend({}).run(s, None, Path(tempfile.mkdtemp())).metrics["mpjpe_l_mm"], 1) > 0
            True
        """
        c = self.cfg
        if c.get("trace_file"):
            import os

            with open(c["trace_file"], "a") as f:
                f.write(f"{spec.run_id} {os.getpid()}\n")
        if c.get("sleep_s"):
            time.sleep(float(c["sleep_s"]))
        for pat in c.get("raise_on", []):
            if pat in spec.run_id:
                raise RuntimeError(f"stub: injected exception for {spec.run_id}")
        for pat, code in (c.get("fail") or {}).items():
            if pat in spec.run_id:
                return RunOutcome(result={"status": "ERROR", "synthetic": True}, error=error_info(code, "stub: injected"), restart=code == "SIM_ERROR")
        for pat, code in (c.get("fail_once") or {}).items():
            marker = Path(run_dir) / "logs" / "stub_failed_once"
            if pat in spec.run_id and not marker.exists():
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.write_text(code)
                return RunOutcome(result={"status": "ERROR", "synthetic": True}, error=error_info(code, "stub: injected once"), restart=True)
        unit_key = spec.cell or spec.sample_id
        dr_i = 1 if spec.dr == "on" else 0
        shared = np.random.default_rng([_h(unit_key), spec.generation_seed, dr_i])  # same in every arm -> paired
        own = np.random.default_rng([_h(unit_key), spec.generation_seed, dr_i, _h(spec.arm), _h(repr(sorted(spec.factors.items())))])
        if spec.unit == "sample":
            return self._track(spec, shared, own)
        base = float(c["ee_median_mm"].get(spec.arm, 60.0))
        cell_eff = float(np.exp(shared.normal(0.0, 0.25)))
        cand = spec.factors.get("candidate_index")
        cand_eff = float(np.exp(np.random.default_rng([_h(unit_key), spec.generation_seed, int(cand)]).normal(0.0, 0.35))) if cand is not None else 1.0
        axis_gain = 0.6 if spec.factors.get("noise_axis") == "depth" else 1.0   # one axis instead of three
        sig_mm = 10.0 * float(spec.factors.get("sigma_cm", 0.0)) * float(c["sigma_gain"]) * axis_gain
        dr_eff = 1.08 if spec.dr == "on" else 1.0
        local = base * cell_eff * cand_eff * dr_eff * float(np.exp(own.normal(0.0, 0.15)))
        ee = float(np.hypot(local, sig_mm * abs(own.normal(1.0, 0.3))))
        fell = bool(own.random() < float(c["fall_rate"]))
        p_succ = 1.0 / (1.0 + np.exp((ee - float(c["success_mid_mm"])) / float(c["success_scale_mm"])))
        success = (not fell) and bool(own.random() < p_succ)
        drift = base * 0.9 if spec.arm in ("A", "C") else 12.0 * cell_eff
        m: dict[str, Any] = {
            "synthetic": True,
            "success": success,
            "pressed": success,
            "fell": fell,
            "fell_int": int(fell),
            "error_code": "ROBOT_FELL" if fell else None,
            "ee_err_world_at_contact_mm": ee,
            "ee_err_pelvis_at_contact_mm": float(22.0 * cell_eff * np.exp(own.normal(0, 0.2))),
            "min_ee_target_dist_mm": float(ee * 0.8),
            "drift_since_start_mm": float(drift),
            "mpjpe_l_mm": float(21.6 * np.exp(own.normal(0, 0.1))),
            "gen_err_mm": float(8.0 * cell_eff),
            "track_err_mm": float(22.0 * cell_eff),
            "drift_err_mm": float(drift),
            "generation_s": float(9.7 * np.exp(own.normal(0, 0.1))),
            "adapt_s": float(0.4 * np.exp(own.normal(0, 0.1))),
            "perception_s": 0.0 if spec.arm not in ("D", "E", "L", "M") else float(0.8 * np.exp(own.normal(0, 0.1))),
            "execution_s": float(8.0 * np.exp(own.normal(0, 0.05))),
            "jitter_rms_jerk": float((60.0 if spec.arm == "G" else 45.0) * np.exp(own.normal(0, 0.1))),
            "unintended_contacts": 0,
            "commanded_penetration_mm": 15.0,
        }
        if cand is not None:
            m["cand_feasible"] = bool(own.random() > 0.1)
            raw = float(ee * float(np.exp(own.normal(0.0, 0.3))))
            m["score_131"] = raw                                      # 131 convention: lower is better
            m["score_s1"] = -raw                                      # API-1 exposes -(131 score): higher is better
            m["score_s2"] = float(-ee * float(np.exp(own.normal(0.0, 0.2))))
        status = "TASK_FAILED" if not success else "SUCCEEDED"
        err = error_info("ROBOT_FELL", "stub: synthetic fall", "tracking") if fell else None
        return RunOutcome(result={"status": "ABORTED" if fell else status, "synthetic": True, "metrics": {k: m[k] for k in ("success", "ee_err_world_at_contact_mm")}},
                          metrics=m, error=err)  # fmt: skip

    def _track(self, spec, shared, own) -> RunOutcome:
        base = float(self.cfg["mpjpe_l_mm"].get(spec.arm, 25.0))
        noise = str(spec.factors.get("joint_noise", "none"))
        bump = 0.0 if noise == "none" else 40.0 * float(noise.rsplit("_", 1)[-1])
        mp = base * float(np.exp(shared.normal(0, 0.1))) * float(np.exp(own.normal(0, 0.08))) + bump
        fell = bool(own.random() < float(self.cfg["fall_rate"]) + (0.2 if spec.arm == "T2" else 0.0))
        m = {"synthetic": True, "success": not fell, "fell": fell, "fell_int": int(fell), "error_code": "ROBOT_FELL" if fell else None,
             "mpjpe_l_mm": mp, "mpjpe_g_mm": mp * 6.0, "ee_err_pelvis_at_contact_mm": mp * 1.1,
             "waist_rp_excursion_rad": float(abs(own.normal(0.04, 0.01))), "conversion_s": float(0.05 if spec.arm == "T2" else 0.0)}  # fmt: skip
        return RunOutcome(result={"status": "ABORTED" if fell else "SUCCEEDED", "synthetic": True}, metrics=m,
                          error=error_info("ROBOT_FELL", "stub: synthetic fall", "tracking") if fell else None)  # fmt: skip
