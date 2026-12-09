"""Protocol checks of the Sort MVP benchmark (:mod:`agentic_humanoids.eval.sort_benchmark`): which episodes conform to
``configs/experiments/sort_mvp.yaml``, whether a directory's ``config_snapshot.json`` covers its episodes, and which
model answered an agent episode.

* :func:`snapshot_deviations`: a run directory's ``config_snapshot.json`` against the protocol (CPU fake, video off,
  another agent or task, config overrides). It applies to every episode of the directory.
* :func:`row_deviations`: what one episode row itself shows (video presence, the agent provider in the row, the
  perception backend). These are per-episode facts, independent of the snapshot.
* :func:`snapshot_covers`: ``scripts/orchestrator/sort_run.py`` rewrites ``config_snapshot.json`` on every launch,
  ``--resume`` relaunches included, so the snapshot describes only the latest launch. An episode whose run directory
  ``<dir>/<run_id>/`` was last written before the snapshot ran in an earlier launch, possibly with other flags; one
  without a run directory cannot be dated. Both are reported as "snapshot may not cover all episodes".
* :func:`episode_models`: the model that answered each turn (``loop.json`` ``turn_usage[].model``, the model the
  provider reported, e.g. the ``modelUsage`` of ``claude -p``), falling back to the row's ``agent.model``.

Example:
    >>> from agentic_humanoids.eval.sort_benchmark import load_sort_benchmark_config
    >>> cfg = load_sort_benchmark_config()
    >>> row_deviations(cfg, "scripted", {"run_id": "t200_sort_L0_s0", "video": None, "perception": "gt (privileged)"})
    ['no video in the row (--no-video, --fake or no camera)']
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

__all__ = ["snapshot_deviations", "row_deviations", "snapshot_covers", "episode_models"]

NO_VIDEO = "no video in the row (--no-video, --fake or no camera)"


def snapshot_deviations(cfg: Any, condition: str, snap: dict[str, Any] | None) -> list[str]:
    """Differences between a run directory's ``config_snapshot.json`` and the protocol (empty = conforms).

    ``cfg`` is a :class:`~agentic_humanoids.eval.sort_benchmark.SortBenchmarkCfg`.

    Example:
        >>> from agentic_humanoids.eval.sort_benchmark import load_sort_benchmark_config
        >>> cfg = load_sort_benchmark_config()
        >>> snap = {"task": "t200_sort", "fake": False, "no_video": True, "agent": None, "set": [], "oset": [], "vset": [], "agent_set": []}
        >>> snapshot_deviations(cfg, "scripted", snap)
        ['video off (--no-video)']
        >>> snapshot_deviations(cfg, "loop_live", {**snap, "no_video": False, "set": ["a.b=1"]})
        ["agent None, protocol 'claude_cli'", "config overrides set=['a.b=1']"]
        >>> snapshot_deviations(cfg, "scripted", None)
        ['no config_snapshot.json']
    """
    if snap is None:
        return ["no config_snapshot.json"]
    c = cfg.conditions[condition]
    out = []
    if snap.get("task") != cfg.task:
        out.append(f"task {snap.get('task')!r}, protocol {cfg.task!r}")
    if snap.get("fake"):
        out.append("CPU kinematic fake (--fake), no physics")
    if bool(snap.get("no_video")) == cfg.video:
        out.append("video off (--no-video)" if cfg.video else "video on")
    if snap.get("agent") != c.agent:
        out.append(f"agent {snap.get('agent')!r}, protocol {c.agent!r}")
    for k in ("set", "oset", "vset", "agent_set"):
        if snap.get(k):
            out.append(f"config overrides {k}={snap[k]}")
    return out


def row_deviations(cfg: Any, condition: str, row: dict[str, Any]) -> list[str]:
    """Deviations one episode row shows by itself (empty = nothing in the row contradicts the protocol).

    Checked only when the row carries the field (older rows without it are not judged on it): ``video`` (``sort_run.py``
    writes None when no video was recorded: ``--no-video``, the CPU fake, or no camera), the agent provider
    (``agent.provider``; a scripted row has no ``agent``) and ``perception`` (its first word is the backend). A TIMEOUT
    row has neither video nor agent fields, so only its perception could be judged. Flags that leave no trace in a row
    (config overrides, ``--fake`` with video off in the protocol) are only in the snapshot (:func:`snapshot_deviations`).

    Example:
        >>> from agentic_humanoids.eval.sort_benchmark import load_sort_benchmark_config
        >>> cfg = load_sort_benchmark_config()
        >>> ok = {"run_id": "t200_sort_L0_s0", "video": {"mp4": {"world": "v.mp4"}}, "agent": {"provider": "claude_cli"}}
        >>> row_deviations(cfg, "loop_live", ok), row_deviations(cfg, "loop_live", {**ok, "agent": {"provider": "mock_loop"}})
        ([], ["agent provider 'mock_loop' in the row, protocol 'claude_cli'"])
        >>> row_deviations(cfg, "scripted", ok)
        ["agent provider 'claude_cli' in the row, protocol scripted (no agent)"]
        >>> row_deviations(cfg, "loop_live", {"run_id": "t200_sort_L0_s1", "video": None})
        ['no video in the row (--no-video, --fake or no camera)', 'no agent record in the row, protocol agent claude_cli']
        >>> row_deviations(cfg, "loop_live", {"run_id": "t200_sort_L0_s2", "status": "TIMEOUT"})
        []
    """
    c = cfg.conditions[condition]
    out = []
    if row.get("status") != "TIMEOUT":
        if "video" in row and cfg.video and not row["video"]:
            out.append(NO_VIDEO)
        elif "video" in row and not cfg.video and row["video"]:
            out.append("video recorded, protocol video off")
        ag = row.get("agent")
        prov = ag.get("provider") if isinstance(ag, dict) else None
        if c.agent is None and ag:
            out.append(f"agent provider {prov!r} in the row, protocol scripted (no agent)")
        elif c.agent is not None and not ag:
            out.append(f"no agent record in the row, protocol agent {c.agent}")
        elif c.agent is not None and prov != c.agent:
            out.append(f"agent provider {prov!r} in the row, protocol {c.agent!r}")
    if row.get("perception") and str(row["perception"]).split()[0] != cfg.perception:
        out.append(f"perception {row['perception']!r}, protocol {cfg.perception!r}")
    return out


def snapshot_covers(run_dir: str | Path, run_id: str) -> bool | None:
    """Did this episode run under the launch that wrote ``<run_dir>/config_snapshot.json``?

    True: its run directory ``<run_dir>/<run_id>/`` was last written at or after the snapshot (the episode ran in the
    snapshot's launch). False: before it (an earlier launch, e.g. before a ``--resume`` relaunch; its flags are not on
    record). None: no snapshot, or no run directory to date the episode by. Uses file modification times, which
    ``rsync -a`` (``ah_remote.sh fetch``) preserves.

    Example:
        >>> import os, tempfile; d = Path(tempfile.mkdtemp())
        >>> (d / "t_L0_s0").mkdir(); _ = (d / "config_snapshot.json").write_text("{}"); (d / "t_L0_s1").mkdir()
        >>> os.utime(d / "t_L0_s0", (1, 1))      # an episode written long before the snapshot (an earlier launch)
        >>> snapshot_covers(d, "t_L0_s0"), snapshot_covers(d, "t_L0_s1"), snapshot_covers(d, "t_L0_s2")
        (False, True, None)
    """
    try:
        t_snap = (Path(run_dir) / "config_snapshot.json").stat().st_mtime
        t_ep = (Path(run_dir) / str(run_id)).stat().st_mtime
    except OSError:
        return None
    return t_ep >= t_snap


def episode_models(row: dict[str, Any], loop: dict[str, Any] | None) -> dict[str, int | None]:
    """Model -> number of turns it answered in one agent episode.

    From ``loop.json`` ``turn_usage[].model`` (the model the provider reported for that turn; ``claude_cli`` reads it
    from the CLI's ``modelUsage``); a turn model equal to the provider name (older ``claude_cli`` fallback) or empty is
    not a model. Without per-turn models the row's ``agent.model`` (the configured model; None = CLI default) is used,
    with turns None. Empty dict = not recorded.

    Example:
        >>> lp = {"turn_usage": [{"turn": 1, "model": "claude-haiku-5-5"}, {"turn": 2, "model": "claude-haiku-5-5"},
        ...                      {"turn": 3, "model": "claude_cli"}]}
        >>> row = {"agent": {"provider": "claude_cli", "model": None}}
        >>> episode_models(row, lp), episode_models(row, None), episode_models({"agent": {"model": "m"}}, None)
        ({'claude-haiku-5-5': 2}, {}, {'m': None})
    """
    ag = row.get("agent") if isinstance(row.get("agent"), dict) else {}
    out: dict[str, int | None] = {}
    for t in (loop or {}).get("turn_usage") or []:
        m = t.get("model")
        if m and m != ag.get("provider"):
            out[m] = (out.get(m) or 0) + 1
    if not out and ag.get("model"):
        out[str(ag["model"])] = None
    return out
