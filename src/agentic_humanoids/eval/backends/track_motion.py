"""``TrackMotionBackend``: tracking-level arms (E6 / issue 148, R153 / issue 153) through ``tracking.SonicTracker`` (054).

Per run: load the arm's input ``CanonicalMotion`` (``motion_glob`` with ``{sample_id}``; produced by 148's SMPL converter or
153's native-29 retarget), optionally add Gaussian noise to a joint group (R153 ``joint_noise`` levels such as
``unused6_0.03`` = sigma 0.03 rad on the six wrist joints, ``waist_0.10`` on waist roll/pitch), spawn the robot on the
reference (``reset(seed, reference=...)``), track it to the end, save telemetry, and compute the eval metrics (088/090).
SONIC's encoder and startup DR are per process, so runs are grouped by ``(dr, encoder)``; the tracker's ``seed`` (startup
DR draw) is the job's ``process_seed``, distinct per worker process and recorded in each manifest (``seeds.process``).

Example (fake tracker; the real one needs Isaac + a GPU):
    >>> parse_noise_level("unused6_0.03"), parse_noise_level("none")
    (('unused6', 0.03), (None, 0.0))
    >>> import numpy as np
    >>> q = add_joint_noise(np.zeros((5, 29)), "waist_0.1", {"waist": [13, 14]}, np.random.default_rng(0))
    >>> bool(np.all(q[:, :13] == 0) and np.any(q[:, 13] != 0))
    True
"""

from __future__ import annotations

import zlib
from pathlib import Path
from typing import Any

import numpy as np

from agentic_humanoids.common.runs import repo_root

from .base import ArmBackend, RunOutcome, error_info, load_entry

__all__ = ["TrackMotionBackend", "parse_noise_level", "add_joint_noise", "motion_path"]


def parse_noise_level(level: str | None) -> tuple[str | None, float]:
    """``"<group>_<sigma rad>"`` -> ``(group, sigma)``; ``"none"`` -> ``(None, 0.0)``.

    Example:
        >>> parse_noise_level("waist_0.10")
        ('waist', 0.1)
    """
    if not level or level == "none":
        return None, 0.0
    group, _, s = str(level).rpartition("_")
    return group, float(s)


def add_joint_noise(q: np.ndarray, level: str | None, groups: dict[str, list[int]], rng: np.random.Generator) -> np.ndarray:
    """Add i.i.d. N(0, sigma) (rad) per frame to the joints of a group; other joints untouched (exact copy).

    Example:
        >>> add_joint_noise(np.ones((2, 29)), "none", {}, np.random.default_rng(0)).sum()
        58.0
    """
    out = np.array(q, dtype=np.float64, copy=True)
    group, sigma = parse_noise_level(level)
    if group is None or sigma == 0.0:
        return out
    idx = groups[group]
    out[:, idx] += rng.normal(0.0, sigma, size=(out.shape[0], len(idx)))
    return out


def motion_path(arm, spec) -> Path:
    """Input motion of a track arm for a sample (repo-relative glob resolved under the repo root).

    Example:
        >>> from types import SimpleNamespace as N
        >>> motion_path(N(motion_glob="runs/E6_inputs/g1/{sample_id}.npz"), N(sample_id="s001")).name
        's001.npz'
    """
    p = Path(arm.motion_glob.format(sample_id=spec.sample_id))
    return p if p.is_absolute() else repo_root() / p


class TrackMotionBackend(ArmBackend):
    """SONIC tracker backend (see module doc). ``cfg`` = ``backends.track_motion`` of ``sweep.yaml``.

    Example:
        >>> from types import SimpleNamespace as N
        >>> TrackMotionBackend({}).process_key(N(dr="on"), N(encoder="smpl"))
        ('on', 'smpl')
    """

    name = "track_motion"

    def __init__(self, cfg: dict[str, Any] | None = None, job: dict[str, Any] | None = None) -> None:
        super().__init__(cfg, job)
        self.tracker: Any = None

    def process_key(self, spec, arm) -> tuple:
        """Encoder and startup DR are fixed per SONIC process.

        Example:
            >>> from types import SimpleNamespace as N
            >>> TrackMotionBackend({}).process_key(N(dr="off"), N(encoder="g1"))
            ('off', 'g1')
        """
        return (spec.dr, arm.encoder)

    def preflight(self, spec, arm) -> str | None:
        """Missing input motion -> reason naming the producing issues.

        Example:
            >>> from types import SimpleNamespace as N
            >>> TrackMotionBackend({}).preflight(N(sample_id="s999"), N(motion_glob="runs/none/{sample_id}.npz", requires=["148"], arm_id="T2"))
            'arm T2: input runs/none/s999.npz missing (produced by issue(s) 148)'
        """
        p = motion_path(arm, spec)
        if p.exists():
            return None
        rel = arm.motion_glob.format(sample_id=spec.sample_id)
        return f"arm {arm.arm_id}: input {rel} missing (produced by issue(s) {', '.join(arm.requires)})"

    def setup(self, key: tuple = ()) -> None:
        """Start one SonicTracker with the key's DR condition and encoder.

        Example:
            >>> TrackMotionBackend({"tracker": "builtins:dict", "tracker_config": "builtins:dict"}).setup(("on", "g1"))  # doctest: +SKIP
        """
        dr, enc = (key + ("on", "g1"))[:2] if key else ("on", "g1")
        tc = load_entry(self.cfg.get("tracker_config", "agentic_humanoids.tracking.config:TrackerConfig"))
        tr = load_entry(self.cfg.get("tracker", "agentic_humanoids.tracking.sonic_tracker:SonicTracker"))
        seed = int(self.job.get("process_seed", self.job.get("first_sim_seed", 0)))   # startup DR draw of this process
        over = {"domain_randomization": dr == "on", "push_events": False, "use_encoder": enc, "seed": seed, **(self.cfg.get("overrides") or {})}
        cfg = tc.load(overrides=over) if hasattr(tc, "load") else tc(**over)
        self.tracker = tr(cfg)

    def run(self, spec, arm, run_dir: Path) -> RunOutcome:
        """Track one input motion and score it.

        Example:
            >>> TrackMotionBackend({}).name
            'track_motion'
        """
        from agentic_humanoids.schemas.motion import load_npz

        from ..metrics import evaluate_run, flatten_metrics
        from ..telemetry import load_telemetry

        m = load_npz(motion_path(arm, spec))
        level = spec.factors.get("joint_noise")
        q = add_joint_noise(m.q, level, self.cfg.get("joint_groups") or {}, np.random.default_rng([spec.sim_seed, zlib.crc32(str(level).encode())]))
        ref = {"q": q, "root_pos": m.root_pos, "root_quat": m.root_quat, "fps": m.fps, "name": spec.run_id}
        self.tracker.reset(seed=spec.sim_seed, reference=ref)
        st = self.tracker.run_until_ref_done(max_s=float(self.cfg.get("max_s", 30.0)))
        tel_path = Path(run_dir) / "telemetry" / "telemetry.npz"
        self.tracker.save_telemetry(str(tel_path))
        ev = flatten_metrics(evaluate_run(load_telemetry(tel_path)))
        fell = bool(ev.get("fell_int")) or bool(st.get("terminated"))
        metrics = {**{k: v for k, v in ev.items() if not isinstance(v, (dict, list))}, "success": not fell, "fell": fell,
                   "fell_int": int(fell), "error_code": "ROBOT_FELL" if fell else None, "joint_noise": level}  # fmt: skip
        err = error_info("ROBOT_FELL", "tracker terminated / fell", "tracking") if fell else None
        return RunOutcome(result={"status": "ABORTED" if fell else "SUCCEEDED", "tracker": {k: v for k, v in st.items() if isinstance(v, (bool, int, float, str))},
                                  "telemetry_path": "telemetry/telemetry.npz"},
                          metrics=metrics, error=err)  # fmt: skip

    def close(self) -> None:
        """Close the tracker.

        Example:
            >>> TrackMotionBackend({}).close()
        """
        if self.tracker is not None and hasattr(self.tracker, "close"):
            self.tracker.close()
        self.tracker = None
