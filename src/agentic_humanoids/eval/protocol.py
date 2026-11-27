"""Experiment protocol (issue 084) + pre-registration (issue 117): typed view of ``configs/experiments/*.yaml``.

* :class:`Protocol` = ``configs/experiments/protocol_v1.yaml`` (grid file, seeds, profiles, DR conditions, fixed settings,
  success definitions, statistics, exclusion and stopping rules, hypotheses H0-H6, experiment files).
* :class:`CellsFile` = the explicit cell list generated from issue 037 (``cells_button_v1.yaml``): every grid cell with its
  reachability verdict; unreachable cells are reported as "out of workspace", never run, never counted as failures.
* :class:`ExperimentCfg` = one runnable experiment (``E1.yaml`` ...): unit, arms, cell selection per profile, factors,
  metrics, analysis (pairs, verdict rule), the stated run counts that the expander must reproduce.
* :func:`bundle_hash` hashes every protocol file (protocol + cells + experiments + arms + noise specs); it is recorded in
  ``internal/results/phase4_M4_protocol.md`` and in every run manifest, so a frozen protocol is checkable.
* Post hoc experiments (designed after pre-registered results were seen, :mod:`.post_hoc`) are NOT in the bundle:
  :func:`load_experiment_cfg` falls back to their registry for ids the protocol does not list.

Example:
    >>> p = load_protocol()
    >>> p.protocol_version, p.dr.headline, p.statistics.min_n_task_claim, sorted(p.experiments)[:3]
    ('1.3', 'on', 50, ['ABL', 'E1', 'E2'])
    >>> cells = load_cells(p); cells.counts["reachable"], len(cells.selection("smoke"))
    (35, 10)
    >>> load_cells(p, "m4a3").grid_id, load_cells(p, "m4a3").counts["reachable"]     # amendment 2 profiles: grid v2
    ('button_v2', 22)
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agentic_humanoids.common.config import ConfigModel, config_root, load_config

__all__ = [
    "ProfileCfg",
    "SeedsCfg",
    "DrCfg",
    "StatisticsCfg",
    "ExclusionCfg",
    "StoppingCfg",
    "HypothesisCfg",
    "Protocol",
    "Cell",
    "CellsFile",
    "AnalysisCfg",
    "ExperimentCfg",
    "load_protocol",
    "load_cells",
    "cells_file_for",
    "load_experiment_cfg",
    "protocol_files",
    "bundle_hash",
    "amendment_files_hash",
    "PROTOCOL_NAME",
]

PROTOCOL_NAME = "experiments/protocol_v1"


class _Sub(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ProfileCfg(_Sub):
    """One profile (``tiny`` / ``smoke`` / ``full`` / amendment profiles). ``cells_file`` (config-relative, part of the
    bundle) replaces the protocol's ``grid.cells_file`` for this profile (amendment 2: grid v2).

    Example:
        >>> ProfileCfg(generation_seeds=2, dr=["on"]).max_factor_levels is None
        True
    """

    generation_seeds: int = Field(ge=1)
    dr: list[Literal["on", "off"]]
    cells_file: str | None = None
    cells_override: str | None = None
    max_factor_levels: int | None = None
    max_samples: int | None = None


class SeedsCfg(_Sub):
    """Seed lists: generation seeds; sim/DR seed = ``sim_offset + generation_seed`` (identical across arms).

    Example:
        >>> SeedsCfg(generation=[0, 1]).sim_seed(1)
        1001
    """

    generation: list[int]
    sim_offset: int = 1000
    sample_seed: int = 0

    def sim_seed(self, generation_seed: int) -> int:
        """Sim/DR seed paired with ``generation_seed``.

        Example:
            >>> SeedsCfg(generation=[0], sim_offset=10).sim_seed(3)
            13
        """
        return self.sim_offset + generation_seed


class DrCfg(_Sub):
    """Domain-randomisation conditions; ``headline`` is reported first (user decision: DR on).

    Example:
        >>> DrCfg(headline="on", conditions={"on": {"domain_randomization": True}}).headline
        'on'
    """

    headline: Literal["on", "off"]
    conditions: dict[str, dict[str, Any]]


class StatisticsCfg(_Sub):
    """Statistics block (084 step 5 / 117 common rules).

    Example:
        >>> StatisticsCfg().pairing_keys
        ['cell', 'generation_seed', 'dr']
    """

    rates: str = "wilson_95"
    continuous: str = "median_with_percentile_bootstrap_95"
    bootstrap_resamples: int = 10000
    bootstrap_seed: int = 20261123
    pairing_keys: list[str] = ["cell", "generation_seed", "dr"]
    min_n_task_claim: int = 50
    multiple_comparisons: str = "none"

    def stats_cfg(self, low_n_pairs: int | None = None):
        """The ``eval.config.StatsCfg`` that analysis and verdicts use, built from THIS (frozen, hashed) block, so a verdict
        cannot change without the protocol hash changing. Confidence comes from ``rates`` (``wilson_95`` -> 0.95);
        ``low_n_pairs`` (a display flag only) from ``configs/eval_gates.yaml`` unless given.

        Example:
            >>> c = StatisticsCfg().stats_cfg(low_n_pairs=5)
            >>> c.bootstrap_resamples, c.seed, c.min_n_task_claim, c.confidence
            (10000, 20261123, 50, 0.95)
        """
        from .config import StatsCfg, load_eval_config

        try:
            conf = float(self.rates.rsplit("_", 1)[1]) / 100.0
        except (IndexError, ValueError):
            conf = 0.95
        low = load_eval_config().stats.low_n_pairs if low_n_pairs is None else int(low_n_pairs)
        return StatsCfg(bootstrap_resamples=self.bootstrap_resamples, seed=self.bootstrap_seed, confidence=conf,
                        min_n_task_claim=self.min_n_task_claim, low_n_pairs=low)  # fmt: skip


class ExclusionCfg(_Sub):
    """084 step 6: which error codes exclude a run (after re-runs), which are results, which are bugs.

    Example:
        >>> e = ExclusionCfg(excludable_codes=["SIM_ERROR"], result_codes=["ROBOT_FELL"], infrastructure_codes=["INTERNAL"])
        >>> e.classify("ROBOT_FELL"), e.classify("SIM_ERROR"), e.classify("INTERNAL"), e.classify(None)
        ('result', 'excludable', 'infrastructure', 'none')
    """

    excludable_codes: list[str]
    automatic_reruns: int = 1
    result_codes: list[str]
    infrastructure_codes: list[str]

    def classify(self, code: str | None) -> str:
        """``none`` | ``result`` | ``excludable`` | ``infrastructure`` (unknown codes count as infrastructure).

        Example:
            >>> ExclusionCfg(excludable_codes=[], result_codes=[], infrastructure_codes=[]).classify("WHATEVER")
            'infrastructure'
        """
        if not code:
            return "none"
        if code in self.result_codes:
            return "result"
        if code in self.excludable_codes:
            return "excludable"
        return "infrastructure"


class StoppingCfg(_Sub):
    """Testable stopping rules (084 step 5; amendment 3: plan-vs-results and motion-provenance refusals).

    Example:
        >>> StoppingCfg().max_infra_crash_rate, StoppingCfg().max_missing_fraction, StoppingCfg().max_provenance_mismatch_fraction
        (0.1, 0.02, 0.0)
    """

    early_stopping_on_results: bool = False
    drop_cells_after_results: bool = False
    max_infra_crash_rate: float = 0.10
    max_missing_fraction: float = 0.02             # planned runs without a final result / planned runs: above -> no claim
    max_provenance_mismatch_fraction: float = 0.0  # runs whose executed motion contradicts the arm's motion source: above -> no claim
    amendments_only_before_first_result: bool = True


class HypothesisCfg(_Sub):
    """One pre-registered hypothesis (117). ``thresholds`` are the numbers the verdict code reads.

    Example:
        >>> HypothesisCfg(status="exploratory", experiment="E6", claim="c", primary_metric="m", sample="s", test="t",
        ...               support="exploratory: no pass/fail claim", reject="exploratory: no pass/fail claim").status
        'exploratory'
    """

    status: Literal["confirmatory", "exploratory", "context"]
    experiment: str
    claim: str
    primary_metric: str
    comparison: dict[str, Any] = {}
    sample: str
    test: str
    support: str
    reject: str
    thresholds: dict[str, float] = {}


class GridRef(_Sub):
    """Where the explicit cell list lives.

    Example:
        >>> GridRef(cells_file="experiments/cells_button_v1.yaml").frame
        'robot_base'
    """

    cells_file: str
    frame: str = "robot_base"
    unreachable_policy: str = "report_separately"


class Protocol(ConfigModel):
    """``configs/experiments/protocol_v1.yaml``.

    Example:
        >>> p = load_protocol(); p.exclusion_rule.classify("TIMEOUT"), p.profiles["smoke"].generation_seeds
        ('result', 2)
    """

    protocol_version: str
    status: Literal["draft", "frozen"]
    grid: GridRef
    seeds: SeedsCfg
    profiles: dict[str, ProfileCfg]
    dr: DrCfg
    fixed_settings: dict[str, Any]
    success: dict[str, str]
    metrics: dict[str, Any]
    statistics: StatisticsCfg
    exclusion_rule: ExclusionCfg
    stopping_rules: StoppingCfg
    reporting: dict[str, Any]
    hypotheses: dict[str, HypothesisCfg]
    experiments: dict[str, str]
    amendments: list[dict[str, Any]] = []

    @model_validator(mode="after")
    def _check(self) -> Protocol:
        for name, prof in self.profiles.items():
            bad = [d for d in prof.dr if d not in self.dr.conditions]
            if bad:
                raise ValueError(f"profile {name}: unknown DR condition(s) {bad}")
            if prof.generation_seeds > len(self.seeds.generation):
                raise ValueError(f"profile {name}: needs {prof.generation_seeds} seeds, only {len(self.seeds.generation)} listed")
        for hid, h in self.hypotheses.items():
            if h.status == "exploratory" and "no pass/fail" not in (h.support + h.reject):
                raise ValueError(f"{hid} is exploratory but states a pass/fail rule")
        return self


class Cell(_Sub):
    """One grid cell (robot_base target ``[depth, y, z]``) with its 037 verdict.

    Example:
        >>> c = Cell(id="z1.00_y-0.20_d0.30", z=1.0, y=-0.2, depth=0.3, hand="right", reachable=True, reason="ok", margin_m=0.05)
        >>> c.target_robot_base()
        [0.3, -0.2, 1.0]
    """

    id: str
    z: float
    y: float
    depth: float
    hand: Literal["right", "left"]
    reachable: bool
    reason: str
    margin_m: float
    walkup_margin_m: float | None = None   # grid v2: API-2's walk-up stance verdict margin

    def target_robot_base(self) -> list[float]:
        """Target position in robot_base (x fwd = depth, y left, z up from the floor).

        Example:
            >>> Cell(id="c", z=1.1, y=0.0, depth=0.35, hand="right", reachable=True, reason="ok", margin_m=0.0).target_robot_base()
            [0.35, 0.0, 1.1]
        """
        return [self.depth, self.y, self.z]


class CellsFile(ConfigModel):
    """The generated explicit cell list.

    Example:
        >>> cf = load_cells(); cf.grid_id, cf.cell("z1.00_y-0.20_d0.30").hand, len(cf.out_of_workspace())
        ('button_v1', 'right', 35)
    """

    grid_id: str
    source: dict[str, Any]
    axes: dict[str, Any]
    counts: dict[str, Any]
    cells: list[Cell]
    selections: dict[str, list[str]]

    @model_validator(mode="after")
    def _check(self) -> CellsFile:
        ids = [c.id for c in self.cells]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate cell ids")
        known = set(ids)
        by_id = {c.id: c for c in self.cells}
        for name, sel in self.selections.items():
            missing = [i for i in sel if i not in known]
            if missing:
                raise ValueError(f"selection {name}: unknown cells {missing[:3]}")
            unreach = [i for i in sel if not by_id[i].reachable]
            if unreach:
                raise ValueError(f"selection {name}: contains unreachable cells {unreach[:3]}")
        return self

    def cell(self, cell_id: str) -> Cell:
        """Look up one cell.

        Example:
            >>> load_cells().cell("z1.10_y+0.00_d0.30").reachable
            True
        """
        for c in self.cells:
            if c.id == cell_id:
                return c
        raise KeyError(cell_id)

    def selection(self, name: str) -> list[Cell]:
        """Cells of a named selection, in file order (``reachable`` = all reachable cells).

        Example:
            >>> [c.id for c in load_cells().selection("tiny")]
            ['z0.90_y-0.20_d0.30', 'z1.30_y+0.20_d0.30']
        """
        if name not in self.selections:
            raise KeyError(f"unknown cell selection {name!r}; known: {sorted(self.selections)}")
        return [self.cell(i) for i in self.selections[name]]

    def out_of_workspace(self) -> list[Cell]:
        """Every unreachable grid cell (reported separately, never run).

        Example:
            >>> load_cells().out_of_workspace()[0].reason
            'out_of_reach'
        """
        return [c for c in self.cells if not c.reachable]


class AnalysisCfg(_Sub):
    """Analysis block of an experiment.

    Example:
        >>> AnalysisCfg(pairs=[["A", "B"]], verdict="H1").group_factors
        []
    """

    pairs: list[list[str]] = []
    verdict: str = "none"
    group_factors: list[str] = []
    selection: dict[str, Any] | None = None
    verdict_filter: dict[str, Any] = {}          # rows the verdict uses (e.g. E4: the isotropic noise series only)
    monotonic: dict[str, Any] | None = None      # {factor, series: [...], baseline_level}: 096 monotonicity check
    boundary_margin_m: float = 0.03              # 037 margin under which a reachable cell counts as near the boundary


class ExperimentCfg(ConfigModel):
    """One runnable experiment (``configs/experiments/<id>.yaml``).

    Example:
        >>> e = load_experiment_cfg("E1"); e.unit, e.arms_required, e.expected_runs["smoke"]
        ('cell', ['A', 'Ab', 'B', 'BS'], 80)
    """

    id: str
    issue: str
    hypothesis: str
    title: str
    unit: Literal["cell", "candidate", "sample"]
    backend: str
    arms_required: list[str]
    arms_optional: list[str] = []
    cells: dict[str, str] = {}
    samples: dict[str, int] = {}
    sample_ids: dict[str, list[str]] = {}        # explicit sample ids per profile (amendment 3: E6 = button samples only)
    exclude_samples: dict[str, str] = {}         # sample id -> reason; never run (amendment 3: misaligned study inputs)
    motion_source_override: dict[str, str] | None = None   # {source: bank, reason}: every generated-motion arm uses the bank here
    factors: dict[str, dict[str, list[Any]]] = {}
    factor_skip: list[dict[str, Any]] = []       # factor-level combinations never run (e.g. sigma 0 x depth axis = sigma 0 x iso)
    noise: str | None = None
    metrics: dict[str, Any]
    analysis: AnalysisCfg
    expected_runs: dict[str, int]

    @model_validator(mode="after")
    def _check(self) -> ExperimentCfg:
        arms = set(self.arms_required) | set(self.arms_optional)
        for pair in self.analysis.pairs:
            if len(pair) != 2 or not set(pair) <= arms:
                raise ValueError(f"{self.id}: pair {pair} must name two arms of the experiment")
        if self.unit in ("cell", "candidate") and not self.cells:
            raise ValueError(f"{self.id}: unit {self.unit} needs a cells selection per profile")
        if self.unit == "sample" and not self.samples:
            raise ValueError(f"{self.id}: unit sample needs samples per profile")
        if self.unit == "candidate" and "candidate_index" not in self.factors:
            raise ValueError(f"{self.id}: unit candidate needs the candidate_index factor")
        if self.motion_source_override is not None and (self.motion_source_override.get("source") != "bank"
                                                        or not self.motion_source_override.get("reason")):  # fmt: skip
            raise ValueError(f"{self.id}: motion_source_override must be {{source: bank, reason: <why>}}")
        bad = sorted({i for ids in self.sample_ids.values() for i in ids} & set(self.exclude_samples))
        if bad:
            raise ValueError(f"{self.id}: sample_ids lists excluded samples {bad}")
        return self


def load_protocol(name: str = PROTOCOL_NAME, overrides: list[str] | None = None) -> Protocol:
    """Load and validate the protocol file (``configs/<name>.yaml``).

    Example:
        >>> load_protocol().hypotheses["H5"].status
        'exploratory'
    """
    return load_config(name, overrides, model=Protocol)  # type: ignore[return-value]


def _strip_yaml(name: str) -> str:
    return name[:-5] if name.endswith(".yaml") else name


def cells_file_for(protocol: Protocol, profile: str | None = None) -> str:
    """Config-relative cell file of ``profile``: its ``cells_file`` if set, else the protocol's ``grid.cells_file``.

    Example:
        >>> p = load_protocol(); cells_file_for(p), cells_file_for(p, "m4r5")
        ('experiments/cells_button_v1.yaml', 'experiments/cells_button_v2.yaml')
    """
    prof = protocol.profiles.get(profile) if profile else None
    return (prof.cells_file if prof is not None and prof.cells_file else None) or protocol.grid.cells_file


def load_cells(protocol: Protocol | None = None, profile: str | None = None) -> CellsFile:
    """Load the explicit cell list of ``profile`` (default: the protocol's grid file).

    Example:
        >>> load_cells().counts["total"], load_cells(profile="m4hr").grid_id
        (70, 'button_v2')
    """
    p = protocol or load_protocol()
    return load_config(_strip_yaml(cells_file_for(p, profile)), model=CellsFile)  # type: ignore[return-value]


def load_experiment_cfg(exp_id: str, protocol: Protocol | None = None) -> ExperimentCfg:
    """Load one experiment config by id (``E1``, ``E2`` ...) via the protocol's ``experiments`` map. An id the protocol does
    not list falls back to the post hoc registry (:mod:`.post_hoc`, ``configs/experiments/post_hoc/registry.yaml``, outside
    the bundle: :func:`protocol_files` and :func:`bundle_hash` never read it).

    Example:
        >>> load_experiment_cfg("E4").factors["sigma_cm"]["full"]
        [0, 1, 2, 4, 8]
        >>> e = load_experiment_cfg("E1W"); e.hypothesis, e.arms_required          # post hoc (exploratory, after E1)
        ('none', ['A', 'B', 'BS', 'Bw', 'BSw'])
    """
    p = protocol or load_protocol()
    rel = p.experiments.get(exp_id)
    if rel is None:
        from .post_hoc import load_post_hoc, post_hoc_entry  # lazy: post_hoc imports this module

        ent = post_hoc_entry(exp_id, p)
        if ent is None:
            raise KeyError(f"unknown experiment {exp_id!r}; known: {sorted(p.experiments)}, "
                           f"post hoc: {sorted(load_post_hoc().experiments)}")  # fmt: skip
        rel = ent.file
    cfg = load_config(_strip_yaml(rel), model=ExperimentCfg)
    if cfg.id != exp_id:  # type: ignore[union-attr]
        raise ValueError(f"{rel} declares id {cfg.id!r}, expected {exp_id!r}")  # type: ignore[union-attr]
    return cfg  # type: ignore[return-value]


def protocol_files(protocol: Protocol | None = None, root: Path | None = None) -> list[Path]:
    """Every file of the protocol bundle: protocol, cells, experiment files, their noise specs and all arm files.

    Example:
        >>> sorted(p.name for p in protocol_files())[:3]
        ['ABL.yaml', 'A_open_loop_walkup.yaml', 'Ab_open_loop_stand.yaml']
    """
    r = root or config_root()
    p = protocol or load_protocol()
    files = {r / f"{PROTOCOL_NAME}.yaml", r / p.grid.cells_file}
    files.update(r / prof.cells_file for prof in p.profiles.values() if prof.cells_file)
    for exp_id, rel in p.experiments.items():
        files.add(r / rel)
        ec = load_experiment_cfg(exp_id, p)
        if ec.noise:
            files.add(r / ec.noise)
    files.update((r / "experiments" / "ablations").glob("*.yaml"))
    return sorted(files)


def amendment_files_hash(protocol: Protocol | None = None, root: Path | None = None) -> str:
    """Bundle hash over every bundle file EXCEPT the protocol file itself: the value an amendment records in
    ``protocol_v1.yaml`` (a file cannot contain its own hash). A test checks it against the latest amendment.

    Example:
        >>> len(amendment_files_hash())
        16
    """
    r = root or config_root()
    files = [f for f in protocol_files(protocol, r) if f != r / f"{PROTOCOL_NAME}.yaml"]
    return bundle_hash(files, r)


def bundle_hash(paths: list[Path] | None = None, root: Path | None = None) -> str:
    """sha256 (first 16 hex) over (relative path, bytes) of every bundle file, sorted; whitespace-exact.

    Example:
        >>> len(bundle_hash())
        16
    """
    r = root or config_root()
    h = hashlib.sha256()
    for f in sorted(paths if paths is not None else protocol_files(root=r)):
        try:
            rel = str(f.relative_to(r))
        except ValueError:
            rel = f.name
        h.update(rel.encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()[:16]
