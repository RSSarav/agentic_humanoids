"""Post hoc experiments: designed AFTER pre-registered results were seen (exploratory, outside the pre-registration).

``configs/experiments/post_hoc/registry.yaml`` (:class:`PostHocRegistry`) lists each one with the pre-registered experiment it
follows (``after``), a ``label`` that starts with ``POST HOC``, the ``reason``, and the directories of its arm files
(``arms_dirs``). A post hoc experiment has hypothesis ``none`` and no verdict rule; it is never pooled with a pre-registered
experiment and never used to revise a hypothesis.

Why outside the protocol bundle, and not a numbered amendment of ``protocol_v1.yaml``: amendments are allowed only before the
first result (``stopping_rules.amendments_only_before_first_result``), and an amendment changes the bundle hash
(:func:`~agentic_humanoids.eval.protocol.bundle_hash`) that every pre-registered plan and run manifest records and that
``sweep run --reuse-from`` requires to match. :func:`~agentic_humanoids.eval.protocol.protocol_files` never reads
``configs/experiments/post_hoc/``. Runs of a post hoc experiment still record the bundle hash, because they use its grid,
seeds, DR conditions, fixed settings, statistics and rules (which also lets them reuse pre-registered runs); the post hoc
files are hashed on their own (:func:`post_hoc_files_hash`) and that hash goes into the analysis.

Wiring: :func:`~agentic_humanoids.eval.protocol.load_experiment_cfg` falls back to :func:`post_hoc_entry` for an id the protocol
does not list; :func:`~agentic_humanoids.eval.arms.load_arms` also reads :func:`post_hoc_arm_dirs` (duplicate arm ids are
refused); :func:`~agentic_humanoids.eval.analysis.analyze` writes :func:`post_hoc_record` into ``verdict.json`` (``post_hoc``)
and a POST HOC banner into ``report.md``.

Example:
    >>> reg = load_post_hoc(); sorted(reg.experiments), reg.experiments["E1W"].after
    (['E1W'], 'E1')
    >>> post_hoc_entry("E1W").label.startswith("POST HOC"), post_hoc_entry("E1") is None
    (True, True)
    >>> [d.name for d in post_hoc_arm_dirs()], len(post_hoc_files_hash())
    (['arms'], 16)
"""

from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import Any

from pydantic import BaseModel, ConfigDict, field_validator

from agentic_humanoids.common.config import ConfigModel, config_root, load_config

from .protocol import ExperimentCfg, Protocol, bundle_hash, load_protocol

__all__ = [
    "POST_HOC_DIR",
    "REGISTRY_NAME",
    "LABEL_PREFIX",
    "PostHocExperiment",
    "PostHocRegistry",
    "load_post_hoc",
    "post_hoc_entry",
    "post_hoc_arm_dirs",
    "post_hoc_files",
    "post_hoc_files_hash",
    "post_hoc_record",
]

POST_HOC_DIR = "experiments/post_hoc"          # config-relative; eval.protocol.protocol_files never reads it
REGISTRY_NAME = f"{POST_HOC_DIR}/registry"
LABEL_PREFIX = "POST HOC"


def _under_post_hoc(rel: str) -> str:
    """``rel`` when it is a config-relative path strictly inside ``experiments/post_hoc/`` (outside the bundle), else ValueError.

    Example:
        >>> _under_post_hoc("experiments/post_hoc/arms")
        'experiments/post_hoc/arms'
    """
    p = PurePosixPath(rel)
    if p.is_absolute() or ".." in p.parts or p.parts[:2] != ("experiments", "post_hoc") or len(p.parts) < 3:
        raise ValueError(f"{rel!r} must be a config-relative path inside {POST_HOC_DIR}/ (outside the protocol bundle)")
    return rel


class PostHocExperiment(BaseModel):
    """One registry entry: the experiment file, the pre-registered experiment it follows, its label and the reason.

    Example:
        >>> e = PostHocExperiment(file="experiments/post_hoc/X.yaml", after="E1", label="POST HOC (exploratory): x", reason="r")
        >>> e.after, e.label.startswith(LABEL_PREFIX)
        ('E1', True)
    """

    model_config = ConfigDict(extra="forbid")

    file: str
    after: str
    label: str
    reason: str

    @field_validator("file")
    @classmethod
    def _file(cls, v: str) -> str:
        if not v.endswith(".yaml"):
            raise ValueError(f"{v!r} must be a .yaml file")
        return _under_post_hoc(v)

    @field_validator("label")
    @classmethod
    def _label(cls, v: str) -> str:
        if not v.startswith(LABEL_PREFIX):
            raise ValueError(f"label must start with {LABEL_PREFIX!r} (every output of a post hoc experiment carries it)")
        return v


class PostHocRegistry(ConfigModel):
    """``configs/experiments/post_hoc/registry.yaml``.

    Example:
        >>> PostHocRegistry(config_version=1).experiments, PostHocRegistry(config_version=1, arms_dirs=["experiments/post_hoc/a"]).arms_dirs
        ({}, ['experiments/post_hoc/a'])
    """

    arms_dirs: list[str] = []
    experiments: dict[str, PostHocExperiment] = {}

    @field_validator("arms_dirs")
    @classmethod
    def _dirs(cls, v: list[str]) -> list[str]:
        return [_under_post_hoc(d) for d in v]


def _root(root: str | Path | None) -> Path:
    return Path(root) if root is not None else config_root()


def load_post_hoc(root: str | Path | None = None, protocol: Protocol | None = None) -> PostHocRegistry:
    """The registry under config root ``root`` (default :func:`config_root`); an empty registry when the file is absent.

    With ``protocol``: refuse an id the protocol already lists (the protocol would always win, so the entry could never run)
    and an ``after`` the protocol does not list (ValueError).

    Example:
        >>> import tempfile
        >>> load_post_hoc(tempfile.mkdtemp()).experiments            # no registry file: no post hoc experiments
        {}
        >>> sorted(load_post_hoc(protocol=load_protocol()).experiments)
        ['E1W']
    """
    r = _root(root)
    if not (r / f"{REGISTRY_NAME}.yaml").is_file():
        return PostHocRegistry(config_version=1)
    reg: PostHocRegistry = load_config(REGISTRY_NAME, model=PostHocRegistry, root=r)  # type: ignore[assignment]
    if protocol is not None:
        clash = sorted(set(reg.experiments) & set(protocol.experiments))
        if clash:
            raise ValueError(f"post hoc experiment id(s) {clash} are pre-registered ids (protocol_v1.yaml); choose new ids")
        bad = {k: e.after for k, e in sorted(reg.experiments.items()) if e.after not in protocol.experiments}
        if bad:
            raise ValueError(f"post hoc experiment(s) {bad}: 'after' must name a pre-registered experiment")
    return reg


def post_hoc_entry(exp_id: str, protocol: Protocol | None = None, root: str | Path | None = None) -> PostHocExperiment | None:
    """Registry entry of ``exp_id``, ``None`` when it is not a post hoc experiment (checked against ``protocol``, default
    :func:`~agentic_humanoids.eval.protocol.load_protocol`).

    Example:
        >>> post_hoc_entry("E1W").file, post_hoc_entry("E9") is None
        ('experiments/post_hoc/E1W.yaml', True)
    """
    p = protocol if protocol is not None else load_protocol()
    return load_post_hoc(root, p).experiments.get(exp_id)


def post_hoc_arm_dirs(root: str | Path | None = None) -> list[Path]:
    """Absolute arm directories the registry lists (``arms_dirs``); a listed directory that does not exist is an error.

    Example:
        >>> [d.relative_to(config_root()).as_posix() for d in post_hoc_arm_dirs()]
        ['experiments/post_hoc/arms']
    """
    r = _root(root)
    out = []
    for d in load_post_hoc(r).arms_dirs:
        if not (r / d).is_dir():
            raise FileNotFoundError(f"post hoc arms dir {d!r} (listed in {REGISTRY_NAME}.yaml) does not exist under {r}")
        out.append(r / d)
    return out


def post_hoc_files(root: str | Path | None = None) -> list[Path]:
    """Every post hoc file, sorted by path: the registry, each experiment file (+ its noise spec) and every arm file of
    ``arms_dirs``; ``[]`` without a registry.

    Example:
        >>> [f.relative_to(config_root()).as_posix() for f in post_hoc_files()]   # doctest: +NORMALIZE_WHITESPACE
        ['experiments/post_hoc/E1W.yaml', 'experiments/post_hoc/arms/BSw_reground_gt_servo_walkup.yaml',
         'experiments/post_hoc/arms/Bw_reground_gt_walkup.yaml', 'experiments/post_hoc/registry.yaml']
    """
    r = _root(root)
    reg_file = r / f"{REGISTRY_NAME}.yaml"
    if not reg_file.is_file():
        return []
    files = {reg_file}
    for e in load_post_hoc(r).experiments.values():
        files.add(r / e.file)
        ec: ExperimentCfg = load_config(e.file[: -len(".yaml")], model=ExperimentCfg, root=r)  # type: ignore[assignment]
        if ec.noise:
            files.add(r / ec.noise)
    for d in post_hoc_arm_dirs(r):
        files.update(d.glob("*.yaml"))
    return sorted(files)


def post_hoc_files_hash(root: str | Path | None = None) -> str:
    """:func:`~agentic_humanoids.eval.protocol.bundle_hash` (16 hex) over :func:`post_hoc_files`: the post hoc counterpart of
    the protocol bundle hash, recorded by the analysis of a post hoc experiment.

    Example:
        >>> import re; bool(re.fullmatch(r"[0-9a-f]{16}", post_hoc_files_hash()))
        True
    """
    r = _root(root)
    return bundle_hash(post_hoc_files(r), r)


def post_hoc_record(exp_id: str, protocol: Protocol | None = None, root: str | Path | None = None) -> dict[str, Any] | None:
    """``{label, after, reason, files_hash}`` of a post hoc experiment (what its analysis records); ``None`` for a
    pre-registered or unknown id.

    Example:
        >>> rec = post_hoc_record("E1W"); rec["after"], rec["label"][:8], len(rec["files_hash"])
        ('E1', 'POST HOC', 16)
        >>> post_hoc_record("E1") is None
        True
    """
    p = protocol if protocol is not None else load_protocol()
    if exp_id in p.experiments:
        return None
    e = post_hoc_entry(exp_id, p, root)
    if e is None:
        return None
    return {"label": e.label, "after": e.after, "reason": e.reason, "files_hash": post_hoc_files_hash(root)}
