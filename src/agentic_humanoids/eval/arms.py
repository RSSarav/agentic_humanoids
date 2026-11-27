"""Ablation arms (issue 097): one validated YAML per arm under ``configs/experiments/ablations/``, plus the post hoc arms.

Arm letters are the benchmark arms, C-codes the Research Plan H1 conditions: A = C1 (open-loop walk-up), Ab = C1b (open-loop
stand), B = C3 (re-ground, simulator pelvis), C = C2 (drift warp), D = C3p (re-ground, perception pelvis), E full system,
F xyz-emitting VLM (H5), G = C5 (IK-only), H best-of-K (all candidates executed), I = C4 (no IK post-pass), J motion bank;
K/L/M are the target-source ablation (manual / perception / agent-selected; B is the ground-truth target); T0/T2 (E6) and
R27/R29 (153) are tracking-level arms.

Post hoc arms (:mod:`.post_hoc`; not pre-registered, outside the protocol bundle) live in the directories that
``configs/experiments/post_hoc/registry.yaml`` lists (``arms_dirs``): Bw = C3 and BSw = C3+S2 on arm A's walk-up request
(experiment E1W). :func:`load_arms` without a directory returns both sets and refuses an arm id defined twice; pass
``config_root() / ARMS_DIR`` for the ablation arms alone.

An arm is **runnable** when every module in its ``requires_features`` exists (``configs/experiments/sweep.yaml`` maps a
feature name to a module path; probed with ``importlib.util.find_spec``, nothing is imported). Otherwise the runner refuses
it with a message naming the missing issues; dry-run still expands it.

Example:
    >>> arms = load_arms(); sorted(arms)[:4], arms["B"].condition, arms["A"].ik_postpass == arms["B"].ik_postpass
    (['A', 'Ab', 'B', 'BS'], 'C3', True)
    >>> arms["Bw"].skill_id == arms["A"].skill_id, arms["Bw"].closed_loop, "Bw" in load_arms(config_root() / ARMS_DIR)
    (True, True, False)
    >>> missing_features(arms["B"], {"execute_skill": "json", "regrounding": "no_such_module_xyz"})
    ['regrounding']
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Literal

from pydantic import model_validator

from agentic_humanoids.common.config import ConfigModel, config_root, load_config

__all__ = ["ArmConfig", "load_arms", "missing_features", "blocked_reason", "module_exists", "ARMS_DIR"]

ARMS_DIR = "experiments/ablations"


class ArmConfig(ConfigModel):
    """One arm. ``kind=skill`` arms run through API-2 (``execute_skill``); ``kind=track`` arms through the SONIC tracker.

    Example:
        >>> a = ArmConfig(config_version=1, arm_id="X", kind="skill", description="d", skill_id="press_button_stand",
        ...               variant="stand", execution_mode="closed_loop", pose_source="gt", target_source="gt")
        >>> a.closed_loop, a.num_candidates, a.selector
        (True, 8, 's1')
    """

    arm_id: str
    condition: str | None = None
    hypothesis: str | None = None
    kind: Literal["skill", "track"]
    description: str
    # skill arms
    skill_id: str | None = None
    variant: Literal["walk_up", "stand"] | None = None
    execution_mode: Literal["open_loop", "closed_loop", "drift_warp", "ik_only"] | None = None
    pose_source: Literal["none", "gt", "perception"] = "none"
    ik_postpass: Literal["on", "off", "na"] = "na"
    target_source: Literal["manual", "gt", "perception", "agent", "llm_xyz"] = "gt"
    agent: Literal["none", "replay"] = "none"
    selector: Literal["s0", "s1", "s2", "s3", "all", "none"] = "s1"
    num_candidates: int = 8
    motion_source: Literal["fresh", "cache", "ik", "api1"] = "fresh"   # api1 = API-2's API-1 source (E2 candidates)
    candidate_set: Literal["none", "precomputed"] = "none"   # precomputed = stored API-1 live K-candidate set per (cell, seed)
    # track arms
    encoder: Literal["g1", "smpl"] = "g1"
    reference_set: str | None = None
    motion_glob: str | None = None
    # gating
    requires: list[str] = []
    requires_features: list[str] = []

    @model_validator(mode="after")
    def _check(self) -> ArmConfig:
        if self.kind == "skill" and not (self.skill_id and self.variant and self.execution_mode):
            raise ValueError(f"arm {self.arm_id}: skill arms need skill_id, variant and execution_mode")
        if self.kind == "track" and not self.motion_glob:
            raise ValueError(f"arm {self.arm_id}: track arms need motion_glob")
        if not 1 <= self.num_candidates <= 32:
            raise ValueError(f"arm {self.arm_id}: num_candidates must be in [1, 32]")
        if self.execution_mode == "open_loop" and self.pose_source != "none":
            raise ValueError(f"arm {self.arm_id}: open loop cannot use a pose source")
        return self

    @property
    def closed_loop(self) -> bool:
        """``SkillRequest.closed_loop`` for this arm (open loop only for A/Ab).

        Example:
            >>> load_arms()["A"].closed_loop, load_arms()["C"].closed_loop
            (False, True)
        """
        return self.execution_mode != "open_loop"


def load_arms(directory: str | Path | None = None) -> dict[str, ArmConfig]:
    """Load every ``*.yaml`` arm file; arm ids must be unique (ValueError otherwise).

    Without ``directory``: the ablation arms (``configs/experiments/ablations/``) plus the post hoc arms of every directory in
    ``configs/experiments/post_hoc/registry.yaml`` ``arms_dirs`` (:func:`~agentic_humanoids.eval.post_hoc.post_hoc_arm_dirs`).
    With ``directory``: the arm files of that directory only.

    Example:
        >>> len(load_arms()) >= 20, len(load_arms()) - len(load_arms(config_root() / ARMS_DIR))
        (True, 2)
    """
    if directory:
        return _load_arm_dir(Path(directory), {}, {})
    from .post_hoc import post_hoc_arm_dirs  # lazy: post_hoc imports eval.protocol

    out: dict[str, ArmConfig] = {}
    where: dict[str, str] = {}
    for d in [config_root() / ARMS_DIR, *post_hoc_arm_dirs()]:
        _load_arm_dir(d, out, where)
    return out


def _load_arm_dir(d: Path, out: dict[str, ArmConfig], where: dict[str, str]) -> dict[str, ArmConfig]:
    """Add the arm files of ``d`` to ``out`` (``where``: arm id -> ``<dir>/<file>`` already loaded); duplicates raise."""
    for f in sorted(d.glob("*.yaml")):
        a: ArmConfig = load_config(f, model=ArmConfig)  # type: ignore[assignment]
        if a.arm_id in out:
            raise ValueError(f"duplicate arm id {a.arm_id} in {f.name} (already defined in {where[a.arm_id]})")
        out[a.arm_id] = a
        where[a.arm_id] = f"{d.name}/{f.name}"
    return out


def module_exists(module: str) -> bool:
    """True when ``module`` can be found without importing it (parents are imported by find_spec, children are not).

    Example:
        >>> module_exists("json"), module_exists("agentic_humanoids.no_such_module_xyz")
        (True, False)
    """
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def missing_features(arm: ArmConfig, features: dict[str, str]) -> list[str]:
    """Names in ``arm.requires_features`` whose module does not exist (unknown feature names count as missing).

    Example:
        >>> missing_features(load_arms()["A"], {"execute_skill": "json"})
        []
    """
    return [f for f in arm.requires_features if f not in features or not module_exists(features[f])]


def blocked_reason(arm: ArmConfig, features: dict[str, str]) -> str | None:
    """``None`` when runnable, else ``"needs <issues> (missing: <features>)"``.

    Example:
        >>> blocked_reason(load_arms()["B"], {"execute_skill": "json", "regrounding": "nope_xyz"})
        'arm B needs 060.2, 139, 130 (missing: regrounding)'
    """
    miss = missing_features(arm, features)
    if not miss:
        return None
    return f"arm {arm.arm_id} needs {', '.join(arm.requires)} (missing: {', '.join(miss)})"
