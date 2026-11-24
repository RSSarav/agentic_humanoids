"""Protocol expansion (issue 094 step 1): (protocol, experiment id, profile) -> ordered list of :class:`RunSpec`.

Run ids are deterministic functions of (arm, cell or sample, generation seed, DR condition, factor levels), so resume and
sharding are stable and the same (cell, seed) pair gets the same sim/DR seed in every arm (pairing). Unreachable cells are
never expanded; they are listed in ``Plan.out_of_workspace``. Arms whose prerequisites are missing are listed in
``Plan.blocked_required`` (required arms: the runner refuses to execute) or ``Plan.not_run`` (optional arms, reported as
"not run: <missing issue>").

Example:
    >>> plan = expand("E1", "smoke", features=ALL_PRESENT)
    >>> plan.counts["required"], plan.counts["by_arm"]["B"], plan.runs[0].run_id
    (80, 20, 'A__z0.90_y-0.20_d0.30__g0__dron')
    >>> len(expand("E1", "smoke", features={}).blocked_required)       # nothing built -> every required arm blocked
    4
"""

from __future__ import annotations

import itertools
import json
from dataclasses import asdict, dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict

from agentic_humanoids.common.config import config_hash

from .arms import ArmConfig, blocked_reason, load_arms
from .protocol import CellsFile, ExperimentCfg, Protocol, bundle_hash, load_cells, load_experiment_cfg, load_protocol

__all__ = ["RunSpec", "Plan", "expand", "shard", "make_run_id", "factor_levels", "ALL_PRESENT", "FACTOR_ABBREV"]

FACTOR_ABBREV = {"sigma_cm": "sig", "candidate_index": "k", "joint_noise": "jn", "noise_axis": "ax"}


class _AllPresent(dict):
    """Feature map that reports every feature as present (``json`` always exists) -- for counts and tests."""

    def __contains__(self, key: object) -> bool:  # noqa: D401
        return True

    def __getitem__(self, key: str) -> str:
        return "json"


ALL_PRESENT: dict[str, str] = _AllPresent()


class RunSpec(BaseModel):
    """One run of the sweep (stored as ``manifest.json["config"]["spec"]``).

    Example:
        >>> s = RunSpec(run_id="B__c__g0__dron", exp="E1", profile="smoke", arm="B", unit="cell", cell="c", generation_seed=0,
        ...             sim_seed=1000, dr="on", backend="stub", config_hash="x", protocol_hash="y")
        >>> s.pair_key(["cell", "generation_seed", "dr"])
        ('c', 0, 'on')
    """

    model_config = ConfigDict(extra="forbid")

    run_id: str
    exp: str
    profile: str
    arm: str
    unit: str
    cell: str | None = None
    z: float | None = None
    y: float | None = None
    depth: float | None = None
    hand: str | None = None
    sample_id: str | None = None
    generation_seed: int
    sim_seed: int
    dr: str
    factors: dict[str, Any] = {}
    backend: str
    config_hash: str
    protocol_hash: str

    def pair_key(self, keys: list[str]) -> tuple:
        """Values of ``keys`` (spec fields or factor names) -- the pairing key across arms.

        Example:
            >>> RunSpec(run_id="r", exp="E4", profile="smoke", arm="A", unit="cell", cell="c", generation_seed=1, sim_seed=1001,
            ...         dr="on", factors={"sigma_cm": 2}, backend="stub", config_hash="x", protocol_hash="y").pair_key(["cell", "sigma_cm"])
            ('c', 2)
        """
        d = self.model_dump()
        return tuple(self.factors.get(k, d.get(k)) for k in keys)

    def flat(self) -> dict[str, Any]:
        """Spec fields with the factors flattened to top-level keys (what the aggregator reads).

        Example:
            >>> RunSpec(run_id="r", exp="E4", profile="smoke", arm="A", unit="cell", generation_seed=0, sim_seed=1000, dr="on",
            ...         factors={"sigma_cm": 2}, backend="stub", config_hash="x", protocol_hash="y").flat()["sigma_cm"]
            2
        """
        d = self.model_dump()
        f = d.pop("factors")
        return {**d, **f}


@dataclass
class Plan:
    """Expansion result. ``runs`` holds every run of every non-skipped arm (required arms even when blocked).

    Example:
        >>> p = Plan(exp="E1", profile="smoke", protocol_hash="h"); p.counts, p.runs
        ({}, [])
    """

    exp: str
    profile: str
    protocol_hash: str
    runs: list[RunSpec] = field(default_factory=list)
    blocked_required: list[dict[str, str]] = field(default_factory=list)
    not_run: list[dict[str, str]] = field(default_factory=list)
    out_of_workspace: list[dict[str, Any]] = field(default_factory=list)
    counts: dict[str, Any] = field(default_factory=dict)
    arms: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_json(self) -> str:
        """Deterministic JSON (sorted keys) -- the ``expansion.json`` artifact.

        Example:
            >>> json.loads(Plan(exp="E", profile="tiny", protocol_hash="h").to_json())["exp"]
            'E'
        """
        d = asdict(self)
        d["runs"] = [r.model_dump() for r in self.runs]
        return json.dumps(d, sort_keys=True, indent=1)

    def runnable(self) -> bool:
        """True when no required arm is blocked.

        Example:
            >>> Plan(exp="E", profile="s", protocol_hash="h", blocked_required=[{"arm": "B", "reason": "x"}]).runnable()
            False
        """
        return not self.blocked_required


def make_run_id(arm: str, unit_id: str, generation_seed: int, dr: str, factors: dict[str, Any]) -> str:
    """Deterministic, filesystem-safe run id.

    Example:
        >>> make_run_id("B", "z1.00_y-0.20_d0.30", 3, "off", {"sigma_cm": 2, "candidate_index": 5})
        'B__z1.00_y-0.20_d0.30__g3__droff__k5__sig2'
    """
    parts = [arm, unit_id, f"g{generation_seed}", f"dr{dr}"]
    for k in sorted(factors, key=lambda k: FACTOR_ABBREV.get(k, k)):
        parts.append(f"{FACTOR_ABBREV.get(k, k)}{factors[k]}")
    return "__".join(parts)


def factor_levels(ec: ExperimentCfg, profile: str, cap: int | None = None) -> dict[str, list[Any]]:
    """Levels of every factor for ``profile`` (fallback order: profile -> smoke -> full), optionally capped.

    Example:
        >>> factor_levels(load_experiment_cfg("E4"), "tiny", cap=2)
        {'noise_axis': ['iso', 'depth'], 'sigma_cm': [0, 2]}
    """
    out = {}
    for name in sorted(ec.factors):
        per = ec.factors[name]
        levels = per.get(profile) or per.get("smoke") or per.get("full") or []
        out[name] = list(levels[:cap]) if cap else list(levels)
    return out


def _units(ec: ExperimentCfg, prof_name: str, protocol: Protocol, cells: CellsFile) -> list[dict[str, Any]]:
    prof = protocol.profiles[prof_name]
    if ec.unit == "sample":
        n = ec.samples.get(prof_name) or ec.samples.get("smoke") or 0
        if prof.max_samples:
            n = min(n, prof.max_samples)
        ids = ec.sample_ids.get(prof_name if prof_name in ec.samples else "smoke")   # same profile key as the count
        if not ids:  # first n sample ids in order, skipping excluded ones (amendment 3)
            ids, i = [], 0
            while len(ids) < n and i < n + len(ec.exclude_samples):
                if f"s{i:03d}" not in ec.exclude_samples:
                    ids.append(f"s{i:03d}")
                i += 1
        return [{"unit_id": s, "sample_id": s} for s in list(ids)[:n]]
    sel = prof.cells_override or ec.cells.get(prof_name)
    if sel is None:
        raise KeyError(f"{ec.id}: no cell selection for profile {prof_name!r}")
    return [{"unit_id": c.id, "cell": c.id, "z": c.z, "y": c.y, "depth": c.depth, "hand": c.hand} for c in cells.selection(sel)]


def expand(
    exp_id: str, profile: str, *, protocol: Protocol | None = None, cells: CellsFile | None = None,
    arms: dict[str, ArmConfig] | None = None, features: dict[str, str] | None = None, include_optional: bool = True,
    backend_override: str | None = None, only_arms: list[str] | None = None, phash: str | None = None,
) -> Plan:  # fmt: skip
    """Expand one experiment for one profile.

    Args:
        features: feature -> module map (``sweep.yaml``); ``None`` = load it. ``ALL_PRESENT`` treats everything as built.
        backend_override: e.g. ``"stub"`` (CI / dry-run): every arm runs on that backend and nothing is blocked.
        only_arms: restrict to these arm ids (after validation).

    Example:
        >>> p = expand("E2", "smoke", features=ALL_PRESENT); p.counts["required"], p.counts["claim_n_min"]
        (80, 10)
        >>> expand("E6", "full", features=ALL_PRESENT).counts["by_dr"]
        {'off': 20, 'on': 20}
    """
    p = protocol or load_protocol()
    cf = cells or load_cells(p, profile)
    ec = load_experiment_cfg(exp_id, p)
    all_arms = arms or load_arms()
    if profile not in p.profiles:
        raise KeyError(f"unknown profile {profile!r}; known: {sorted(p.profiles)}")
    prof = p.profiles[profile]
    if features is None:
        from .sweep_config import load_sweep_config

        features = load_sweep_config().features
    ph = phash or bundle_hash()
    plan = Plan(exp=exp_id, profile=profile, protocol_hash=ph)
    wanted = list(ec.arms_required) + (list(ec.arms_optional) if include_optional else [])
    if only_arms:
        wanted = [a for a in wanted if a in only_arms]
    units = _units(ec, profile, p, cf)
    seeds = [p.seeds.sample_seed] if ec.unit == "sample" else p.seeds.generation[: prof.generation_seeds]
    levels = factor_levels(ec, profile, prof.max_factor_levels)
    combos = [dict(zip(levels, c, strict=True)) for c in itertools.product(*levels.values())] if levels else [{}]
    combos = [c for c in combos if not any(all(c.get(k) == v for k, v in rule.items()) for rule in ec.factor_skip)]
    fixed = {"fixed_settings": p.fixed_settings, "exclusion": p.exclusion_rule.model_dump()}
    by_arm: dict[str, int] = {}
    for arm_id in wanted:
        if arm_id not in all_arms:
            raise KeyError(f"{exp_id}: arm {arm_id!r} has no config in configs/experiments/ablations/")
        arm = all_arms[arm_id]
        required = arm_id in ec.arms_required
        reason = None if backend_override == "stub" else blocked_reason(arm, features)
        if reason and not required:
            plan.not_run.append({"arm": arm_id, "reason": f"not run: {reason}"})
            continue
        if reason:
            plan.blocked_required.append({"arm": arm_id, "reason": reason})
        backend = backend_override or ec.backend
        plan.arms[arm_id] = arm.model_dump()
        for u in units:
            for g in seeds:
                for dr in prof.dr:
                    for fac in combos:
                        ident = {k: v for k, v in u.items() if k != "unit_id"}
                        h = config_hash({"arm": arm.model_dump(), "exp": ec.model_dump(exclude={"expected_runs"}), "dr": p.dr.conditions[dr],
                                         "unit": ident, "g": g, "factors": fac, "backend": backend, **fixed})  # fmt: skip
                        plan.runs.append(RunSpec(run_id=make_run_id(arm_id, u["unit_id"], g, dr, fac), exp=exp_id, profile=profile,
                                                 arm=arm_id, unit=ec.unit, generation_seed=g, sim_seed=p.seeds.sim_seed(g), dr=dr,
                                                 factors=fac, backend=backend, config_hash=h, protocol_hash=ph, **ident))  # fmt: skip
                        by_arm[arm_id] = by_arm.get(arm_id, 0) + 1
    if ec.unit != "sample":
        plan.out_of_workspace = [c.model_dump() for c in cf.out_of_workspace()]
    plan.counts = _counts(plan, ec, units, seeds, levels, by_arm, combos)
    return plan


def _counts(plan: Plan, ec: ExperimentCfg, units: list, seeds: list, levels: dict, by_arm: dict, combos: list[dict]) -> dict[str, Any]:
    by_dr: dict[str, int] = {}
    for r in plan.runs:
        by_dr[r.dr] = by_dr.get(r.dr, 0) + 1
    n_groups = max(1, len({tuple(sorted((k, v) for k, v in c.items() if k != "candidate_index")) for c in combos}))
    claim_n = len(units) * len(seeds)  # independent (cell/sample, seed) units per (arm, dr, factor level)
    return {
        "total": len(plan.runs),
        "required": sum(n for a, n in by_arm.items() if a in ec.arms_required),
        "by_arm": dict(sorted(by_arm.items())),
        "by_dr": dict(sorted(by_dr.items())),
        "n_units": len(units),
        "n_seeds": len(seeds),
        "factor_levels": levels,
        "claim_n_min": claim_n,
        "groups_per_arm_dr": n_groups,
        "expected_required": ec.expected_runs.get(plan.profile),
        "out_of_workspace": len(plan.out_of_workspace),
    }


def shard(runs: list[RunSpec], i: int, n: int) -> list[RunSpec]:
    """Deterministic shard ``i`` of ``n`` (round robin over the expansion order); shards partition the runs.

    Example:
        >>> rs = expand("E1", "smoke", features=ALL_PRESENT).runs
        >>> a, b = shard(rs, 0, 2), shard(rs, 1, 2); len(a) + len(b) == len(rs), not ({r.run_id for r in a} & {r.run_id for r in b})
        (True, True)
    """
    if not 0 <= i < n:
        raise ValueError(f"shard {i}/{n} out of range")
    return [r for k, r in enumerate(runs) if k % n == i]
