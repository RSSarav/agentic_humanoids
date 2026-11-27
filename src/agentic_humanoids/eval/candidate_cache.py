"""Precomputed API-1 candidate sets for every arm that executes newly generated motion (protocol amendments 2 and 3).

Generate once per (cell, generation seed, skill), replay to every arm and experiment that needs it, so all arms see
IDENTICAL DreamControl-generated motions (E1 A/Ab/B/BS, E3's B, E2's H, ABL's B/D share one set per unit and skill):

* E2 executes every one of K = 8 candidates (arm H, one run per ``candidate_index``) and replays the selectors offline,
  so its 8 runs of a unit need the SAME set, and selector S1 needs API-1's own score (``score_s1`` = -(131 score)),
  which only live diffusion produces (bank clips carry none).
* The selector-S1 arms (A, Ab, B, BS, D, ...) execute API-1's selected (best-of-K) clip of the same stored set.
* Generating live inside each run would draw a new set per run (and cost ~133 s of diffusion each).

``skill`` is the request kind: ``press_button_stand`` (stand arms; request at the seed's spawn, as API-2's
``Api1Source`` sends it there) or ``press_button`` (walk-up arms A / C: the open-loop reach is planned at the standoff
stance the approach aims for, ``approach.standoff_xy`` from the button face, so the request does not depend on the
spawn; API-1's stand generator still makes the reach clip). API-2 serves API-1 clips to the right hand only
(``Api1Source``), so stand requests exist for right-hand cells only; walk-up requests are always right-handed.

1. ``scripts/eval/precompute_candidates.py`` (trajgen env, one GPU per process) sends API-1 the request of
   :func:`nominal_request` (``mode: live``, K = 8, ``save_candidates``) and stores the result under
   ``<root>/<cell>__g<seed>[__press_button]/`` (``<request_id>/motion.npz`` + ``cand_<i>.npz``, ``result.json``,
   ``entry.json`` with the request, its API-1 ``config_hash``, the ``hint_files_sha16`` digest of the hint-calibration
   files it read and the ``code_snapshot`` id).
2. In the sweep, the execute-skill backend installs :class:`CachedApi1Client` behind an ``orchestrator.sources.Api1Source``
   as the runtime's API-1 source for every arm whose effective motion is ``generated``
   (:func:`agentic_humanoids.eval.motion_provenance.effective_motion`) and selects the run's (cell, seed, skill) entry;
   API-2 (``motion_source: api1``) then plans and executes the selected clip, or candidate i with ``candidate_index``.

The stored request is for the nominal stance; API-2 plans from the measured pelvis (a few cm away after the settle), and
its re-grounding + IK post-pass absorb the difference (``request_offset_mm`` is recorded per run).

``runs/`` is shared by every code snapshot, so :func:`entry_status` reports a stored set as ``stale`` (not replayable:
CAND regenerates it, the sweep preflight refuses it) when it was made for another request or with another config: its
``entry.json`` request differs from :func:`nominal_request_for` the unit now, or the API-1 ``config_hash`` it recorded
differs from :func:`agentic_humanoids.motiongen.api.expected_config_hash` of that request now (the motiongen config,
including its hint-map settings, or the ranking / IK / sampling / skill-registry files changed), or the
``hint_files_sha16`` it recorded differs from :func:`agentic_humanoids.motiongen.api.hint_files_sha16` of that request
now (the bytes of a hint-calibration file changed, e.g. a re-fit in place; the config hash only names those files). Sets
without a recorded hash or digest (made before these checks), or with the digest ``unknown``, are stale too.

Example:
    >>> from agentic_humanoids.eval.protocol import load_protocol
    >>> r = nominal_request(0.30, -0.2, 1.0, 0, load_protocol().fixed_settings)
    >>> r["target"]["position"], r["num_candidates"], r["options"]["mode"], r["request_id"]
    ([0.3, -0.2, 1.0], 8, 'live', 'cand_z1.00_y-0.20_d0.30__g0')
    >>> w = nominal_request(0.30, 0.2, 1.0, 2, load_protocol().fixed_settings, skill="press_button")
    >>> w["target"]["position"], w["skill_id"], w["request_id"]           # standoff stance: button face at (0.45, -0.20)
    ([0.2955, -0.2, 1.0], 'press_button_stand', 'cand_z1.00_y+0.20_d0.30__g2__press_button')
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from agentic_humanoids.common.runs import repo_root

__all__ = ["DEFAULT_ROOT", "SKILLS", "RESULT_FAILURES", "entry_dir", "nominal_request", "nominal_request_for", "entry_status",
           "units_for", "CachedApi1Client"]  # fmt: skip

DEFAULT_ROOT = "runs/M4_candidates"
#: request kinds of a stored set (see module doc); the first one keeps the amendment-2 directory name ``<cell>__g<seed>``.
SKILLS = ("press_button_stand", "press_button")


def _abs(root: str | Path) -> Path:
    p = Path(root)
    return p if p.is_absolute() else repo_root() / p


def _tag(cell_id: str, generation_seed: int, skill: str) -> str:
    if skill not in SKILLS:
        raise ValueError(f"unknown candidate-set skill {skill!r} (known: {SKILLS})")
    return f"{cell_id}__g{int(generation_seed)}" + ("" if skill == SKILLS[0] else f"__{skill}")


def entry_dir(root: str | Path, cell_id: str, generation_seed: int, skill: str = SKILLS[0]) -> Path:
    """Directory of one unit's candidate set.

    Example:
        >>> entry_dir("runs/M4_candidates", "z1.00_y-0.20_d0.30", 3).name
        'z1.00_y-0.20_d0.30__g3'
        >>> entry_dir("runs/M4_candidates", "z1.00_y-0.20_d0.30", 3, "press_button").name
        'z1.00_y-0.20_d0.30__g3__press_button'
    """
    return _abs(root) / _tag(cell_id, generation_seed, skill)


def _cell_id(z: float, y: float, depth: float) -> str:
    return f"z{z:.2f}_y{y:+.2f}_d{depth:.2f}"


_CELL_RE = re.compile(r"z(-?\d+\.\d+)_y([+-]\d+\.\d+)_d(-?\d+\.\d+)")


def _cell_coords(cell_id: str) -> tuple[float, float, float]:
    """``(depth, y, z)`` of a cell id (the inverse of ``_cell_id``); ``ValueError`` for another format.

    Example:
        >>> _cell_coords("z1.00_y-0.20_d0.30")
        (0.3, -0.2, 1.0)
    """
    m = _CELL_RE.fullmatch(str(cell_id))
    if m is None:
        raise ValueError(f"cell id {cell_id!r} is not z<z>_y<+y>_d<depth>")
    z, y, depth = (float(v) for v in m.groups())
    return depth, y, z


def nominal_request(depth: float, y: float, z: float, generation_seed: int, fixed_settings: dict[str, Any], *, k: int = 8,
                    orch_cfg: Any = None, mode: str = "live", skill: str = SKILLS[0]) -> dict[str, Any]:  # fmt: skip
    """The API-1 request API-2's ``Api1Source`` sends for this unit at its nominal plan stance.

    Contact patch = button face (cell + ``button_face_offset_m``, + ``walkup_extra_m`` for ``press_button``) +
    ``press.penetration_m`` along +x, expressed in the yaw-only pelvis frame of the stance at ``Api1Source``'s standing
    pelvis height; ``Api1Source.request_for`` then turns it into the robot_base request (palm point = patch -
    ``api1.palm_to_patch_m``). Stance: ``press_button_stand`` = the seed's spawn (``spawn_for``: seed 0 = nominal,
    ``g >= 1`` perturbed); ``press_button`` = the standoff stance (face at ``approach.standoff_xy``, facing the button).

    Example:
        >>> from agentic_humanoids.eval.protocol import load_protocol
        >>> nominal_request(0.30, -0.2, 1.0, 1, load_protocol().fixed_settings)["target"]["position"]
        [0.3502, -0.1639, 1.0]
    """
    from agentic_humanoids.frames import Pose, quat_from_yaw
    from agentic_humanoids.orchestrator.sources import Api1Source

    from .backends.execute_skill_backend import request_mapping, spawn_for

    if orch_cfg is None:
        from agentic_humanoids.orchestrator.config import load_orchestrator_config

        orch_cfg = load_orchestrator_config()
    tag = _tag(_cell_id(z, y, depth), generation_seed, skill)
    mp = request_mapping(fixed_settings)
    src = Api1Source(None, num_candidates=k, palm_to_patch_m=orch_cfg.api1.palm_to_patch_m, mode=mode)
    face_x = depth + mp["face_offset_m"] + (mp["walkup_extra_m"] if skill == "press_button" else 0.0)
    if skill == "press_button":  # open-loop walk-up: the reach is planned where the approach should end (button yaw 0)
        sx, sy = orch_cfg.approach.standoff_xy
        sp = (face_x - float(sx), y - float(sy), 0.0)
    else:
        sp = spawn_for(generation_seed, mp["jitter_xy_m"], mp["jitter_yaw_rad"]) or (0.0, 0.0, 0.0)
    pelvis = Pose([sp[0], sp[1], src.z], quat_from_yaw(sp[2]))
    tw = np.array([face_x + orch_cfg.press.penetration_m, y, z], dtype=np.float64)
    req = src.request_for(pelvis.inverse().apply(tw), int(generation_seed), k=k, save_candidates=True)
    return {"request_id": f"cand_{tag}", **req}


def nominal_request_for(cell_id: str, generation_seed: int, *, k: int = 8, skill: str = SKILLS[0],
                        fixed_settings: dict[str, Any] | None = None, orch_cfg: Any = None,
                        mode: str = "live") -> dict[str, Any]:  # fmt: skip
    """:func:`nominal_request` of a unit given by its cell id (``z<z>_y<+y>_d<depth>``); ``fixed_settings`` default to
    the protocol's (``load_protocol().fixed_settings``, as CAND uses them). ``ValueError`` for an unknown id format.

    Example:
        >>> r = nominal_request_for("z1.00_y-0.20_d0.30", 1)
        >>> r["request_id"], r["target"]["position"]
        ('cand_z1.00_y-0.20_d0.30__g1', [0.3502, -0.1639, 1.0])
    """
    depth, y, z = _cell_coords(cell_id)
    if fixed_settings is None:
        from .protocol import load_protocol

        fixed_settings = load_protocol().fixed_settings
    return nominal_request(depth, y, z, generation_seed, fixed_settings, k=k, orch_cfg=orch_cfg, mode=mode, skill=skill)


def _sha16(paths: list[Path]) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(p.name.encode() + b"\0" + p.read_bytes())
    return h.hexdigest()[:16]


#: API-1 failures that are outcomes of the request (stored and replayed as such); any other failure is regenerated.
RESULT_FAILURES = ("TARGET_UNREACHABLE", "GENERATION_FAILED", "NO_FEASIBLE_CANDIDATE")


def entry_status(root: str | Path, cell_id: str, generation_seed: int, k: int = 8, skill: str = SKILLS[0], *,
                 fixed_settings: dict[str, Any] | None = None, orch_cfg: Any = None) -> dict[str, Any]:  # fmt: skip
    """``{ok, state, reason, dir, n_candidates, sha16, skill, config_hash}`` of one stored candidate set.

    ``state``: ``succeeded`` (API-1 SUCCEEDED, ``n_candidates`` files; fewer than ``k`` when API-1 dropped candidates),
    ``failed_result`` (a stored API-1 outcome such as ``NO_FEASIBLE_CANDIDATE``: replayed, so the runs report it),
    ``stale`` (either of those, made for another request or with another config; ``reason`` names the mismatch:
    regenerate), ``incomplete`` (SUCCEEDED without candidate files, or an infrastructure failure: regenerate) or
    ``missing``. ``ok`` = the set can be replayed (``succeeded`` or ``failed_result``).

    Staleness (see the module doc): ``entry.json`` ``request`` (without ``options.out_dir``) must equal
    :func:`nominal_request_for` of the unit (``k``, ``skill``, ``fixed_settings`` / ``orch_cfg`` defaults as CAND), and
    the recorded ``config_hash`` (``result.json`` provenance, else ``entry.json``) must equal
    :func:`agentic_humanoids.motiongen.api.expected_config_hash` of that request, and the recorded ``hint_files_sha16``
    must equal :func:`agentic_humanoids.motiongen.api.hint_files_sha16` of it now (a set without the key, or with
    ``unknown``, is stale); ``config_hash`` returns the recorded one.

    Example:
        >>> entry_status("/nonexistent", "z1.00_y-0.20_d0.30", 0)["state"]
        'missing'
    """
    d = entry_dir(root, cell_id, generation_seed, skill)
    out: dict[str, Any] = {"ok": False, "state": "missing", "reason": "missing", "dir": str(d), "n_candidates": 0, "sha16": None,
                           "skill": skill, "config_hash": None}  # fmt: skip
    try:
        res = json.loads((d / "result.json").read_text())
    except (OSError, ValueError):
        return out
    if res.get("state") != "SUCCEEDED":
        code = (res.get("error") or {}).get("code")
        ok = code in RESULT_FAILURES
        out |= {"ok": ok, "state": "failed_result" if ok else "incomplete", "reason": f"api1 {res.get('state')}: {code}"}
    else:
        files = sorted(d.glob("*/cand_*.npz"))
        out |= {"n_candidates": len(files), "sha16": _sha16(files) if files else None}
        if not files:
            return out | {"state": "incomplete", "reason": "no candidate files"}
        reason = "ok" if len(files) == k else f"{len(files)} of {k} candidates stored (API-1 dropped the rest)"
        out |= {"ok": True, "state": "succeeded", "reason": reason}
    if not out["ok"]:
        return out
    why, out["config_hash"] = _stale_reasons(d, res, cell_id, generation_seed, k, skill, fixed_settings, orch_cfg)
    if why:
        return out | {"ok": False, "state": "stale", "reason": "stale: " + "; ".join(why)}
    return out


def _comparable(req: Any) -> Any:
    """``req`` as plain JSON data without ``options.out_dir`` (where CAND wrote the set, not what it asked for).

    Example:
        >>> _comparable({"skill_id": "s", "options": {"mode": "live", "out_dir": "runs/x"}, "target": {"position": (1, 2)}})
        {'skill_id': 's', 'options': {'mode': 'live'}, 'target': {'position': [1, 2]}}
    """
    r = json.loads(json.dumps(req, default=str))
    if isinstance(r, dict) and isinstance(r.get("options"), dict):
        r["options"].pop("out_dir", None)
    return r


_ABSENT = object()


def _diff_keys(a: Any, b: Any, prefix: str = "") -> list[str]:
    """Dotted keys where two JSON values differ (dicts compared per key, anything else as a whole).

    Example:
        >>> _diff_keys({"a": 1, "t": {"p": [1, 2], "f": "x"}}, {"a": 1, "t": {"p": [1, 3], "f": "x"}, "n": 8})
        ['n', 't.p']
    """
    if isinstance(a, dict) and isinstance(b, dict):
        out: list[str] = []
        for key in sorted(set(a) | set(b), key=str):
            out += _diff_keys(a.get(key, _ABSENT), b.get(key, _ABSENT), f"{prefix}{key}.")
        return out
    return [] if a == b else [prefix.rstrip(".") or "request"]


def _stale_reasons(d: Path, res: dict[str, Any], cell_id: str, generation_seed: int, k: int, skill: str,
                   fixed_settings: dict[str, Any] | None, orch_cfg: Any) -> tuple[list[str], str | None]:  # fmt: skip
    """``(mismatches, recorded config_hash)`` of a replayable stored set (``[]`` = current); see :func:`entry_status`."""
    have = (res.get("provenance") or {}).get("config_hash")
    try:
        ent = json.loads((d / "entry.json").read_text())
    except (OSError, ValueError):
        ent = None
    if not isinstance(ent, dict):
        return ["no readable entry.json (the request of the set is unknown)"], have
    have = have or ent.get("config_hash")
    why: list[str] = []
    stored = ent.get("request")
    try:
        want = nominal_request_for(cell_id, generation_seed, k=k, skill=skill, fixed_settings=fixed_settings, orch_cfg=orch_cfg)
    except ValueError as exc:
        want = None
        why.append(f"no nominal request for this unit ({exc})")
    if not isinstance(stored, dict):
        why.append("entry.json has no request")
    elif want is not None:
        diff = _diff_keys(_comparable(stored), _comparable(want))
        if diff:
            why.append("entry.json request differs from the nominal request in " + ", ".join(diff))
    if not have:
        why.append("no config_hash recorded (set made before config tracking)")
        return why, have
    from agentic_humanoids.motiongen.api import expected_config_hash

    now, err = None, None
    for r in (stored, want):  # the stored request's hash; the nominal one's when the stored request does not validate
        try:
            now = expected_config_hash(r)
            break
        except Exception as exc:  # noqa: BLE001 - AHError / malformed stored data: reported, never raised
            err = exc
    if now is None:
        why.append(f"current config_hash unknown ({type(err).__name__}: {str(err)[:120]})")
    elif now != have:
        why.append(f"config_hash {have} != current {now} (motiongen / ranking / IK config changed)")
    # config_hash only NAMES the hint-calibration files: their bytes are compared through hint_files_sha16
    from agentic_humanoids.motiongen.api import hint_files_sha16

    if "hint_files_sha16" not in ent:
        why.append("no hint_files_sha16 recorded (set made before hint-file tracking)")
    else:
        cur, err = "unknown", None
        for r in (stored, want):
            try:
                cur = hint_files_sha16(r)
                break
            except Exception as exc:  # noqa: BLE001 - reported, never raised
                err = exc
        if cur == "unknown":
            why.append(f"current hint_files_sha16 unknown ({type(err).__name__}: {str(err)[:120]})")
        elif ent["hint_files_sha16"] != cur:
            why.append(f"hint calibration files changed (hint_files_sha16 {ent['hint_files_sha16']} != current {cur})")
    return why, have


def units_for(pairs: list[tuple[str, str, list[str] | None]]) -> dict[str, list[dict[str, Any]]]:
    """Distinct (cell, seed, skill) units the given ``(experiment, profile, arms or None)`` sweeps need a stored set for.

    A unit is needed by every run whose arm's effective motion (with the experiment's override) is ``generated`` with
    ``candidate_set: precomputed``. Returns ``{"units": [...], "unservable": [...]}`` in expansion order; each unit has
    ``cell, seed, skill, depth, y, z, hand, k, used_by`` (``<exp>:<arm>`` list). ``unservable`` = stand units of left-hand
    cells (API-2's API-1 source serves right-hand targets only): no request is made for them. Raises ``ValueError`` when
    arms that share a unit ask for different ``num_candidates`` (a stored set has one K; CAND's plan fails loudly instead
    of the sweep preflight refusing the smaller-K arm's runs as stale).

    Example:
        >>> u = units_for([("E1", "m4r3", ["A", "Ab", "B", "BS"]), ("E2", "m4hr", None), ("E4", "m4hr", ["A", "B"])])
        >>> len(u["units"]), sorted({x["skill"] for x in u["units"]}), len(u["unservable"])
        (104, ['press_button', 'press_button_stand'], 0)
    """
    from .arms import load_arms
    from .expand import ALL_PRESENT, expand
    from .motion_provenance import effective_motion
    from .protocol import load_experiment_cfg

    arms = load_arms()
    seen: dict[tuple, dict[str, Any]] = {}
    bad: dict[tuple, dict[str, Any]] = {}
    for exp, prof, only in pairs:
        ec = load_experiment_cfg(exp)
        for r in expand(exp, prof, features=ALL_PRESENT, only_arms=list(only) if only else None).runs:
            mot = effective_motion(arms[r.arm], ec)
            if mot["source"] != "generated" or mot["candidate_set"] != "precomputed" or r.cell is None:
                continue
            key = (r.cell, int(r.generation_seed), mot["skill"])
            tgt = bad if (mot["skill"] == SKILLS[0] and r.hand == "left") else seen
            u = tgt.setdefault(key, {"cell": r.cell, "seed": int(r.generation_seed), "skill": mot["skill"], "depth": r.depth, "y": r.y,
                                     "z": r.z, "hand": r.hand, "k": int(arms[r.arm].num_candidates), "used_by": []})  # fmt: skip
            tag = f"{exp}:{r.arm}"
            k_arm = int(arms[r.arm].num_candidates)
            if k_arm != u["k"]:  # one stored set has ONE K: an arm with another K would be refused as stale at its preflight
                raise ValueError(f"unit {key}: {tag} asks for K={k_arm} but {u['used_by']} share it with K={u['k']}; "
                                 "every arm that shares a stored candidate set must use the same num_candidates")
            if tag not in u["used_by"]:
                u["used_by"].append(tag)
    return {"units": list(seen.values()), "unservable": list(bad.values())}


class CachedApi1Client:
    """``generate_motion(request) -> MotionResult`` from the stored candidate set of the selected (cell, seed, skill).

    Same call shape as ``MotionGenClient`` / ``LibraryApi1Client``, so it plugs into ``orchestrator.sources.Api1Source``.
    A stored API-1 failure (``failed_result``) is returned as stored. Nothing selected or nothing replayable -> a ``FAILED``
    result with ``SERVICE_UNAVAILABLE`` (the run is an exclusion candidate, never a silent fallback to another clip
    source); so is a ``stale`` set. ``last_info`` records the entry (``skill, state, reason, sha16, n_candidates`` and the
    set's API-1 ``config_hash``) and the distance between the requested and the stored request target.

    Example:
        >>> c = CachedApi1Client("/nonexistent"); c.select("z1.00_y-0.20_d0.30", 0)
        >>> r = c.generate_motion({"skill_id": "press_button_stand", "target": {"position": [0.3, -0.2, 1.0]}})
        >>> r.state.value, r.error.code.value, c.last_info["reason"]
        ('FAILED', 'SERVICE_UNAVAILABLE', 'missing')
    """

    def __init__(self, root: str | Path = DEFAULT_ROOT, k: int = 8) -> None:
        self.root, self.k = root, int(k)
        self.key: tuple[str, int, str] | None = None
        self.last_info: dict[str, Any] = {}

    def select(self, cell_id: str, generation_seed: int, skill: str = SKILLS[0]) -> None:
        """Serve this unit's candidate set from now on, and reset ``last_info`` to ``reason: not_requested``.

        The execute-skill backend selects once per run and copies ``last_info`` into the run's provenance, so the reset
        keeps a run that stops before asking API-1 (e.g. ``PERCEPTION_FAILED``) from recording the previous run's set
        (its ``cand_set_sha16`` stays empty).

        Example:
            >>> c = CachedApi1Client(); c.select("z0.90_y-0.20_d0.30", 2); c.key, c.last_info["reason"], "sha16" in c.last_info
            (('z0.90_y-0.20_d0.30', 2, 'press_button_stand'), 'not_requested', False)
        """
        _tag(cell_id, generation_seed, skill)
        self.key = (str(cell_id), int(generation_seed), str(skill))
        self.last_info = {"cell": self.key[0], "generation_seed": self.key[1], "skill": self.key[2], "reason": "not_requested"}

    def generate_motion(self, req: dict[str, Any], timeout_s: float | None = None) -> Any:
        """The stored ``MotionResult`` of the selected unit (``timeout_s`` is ignored).

        Example:
            >>> CachedApi1Client().generate_motion({"target": {"position": [0, 0, 1]}}).error.message
            'no candidate set selected'
        """
        from agentic_humanoids.schemas.api import MotionResult

        def failed(msg: str) -> MotionResult:
            return MotionResult(request_id=str(req.get("request_id") or "cached"), state="FAILED",
                                error={"code": "SERVICE_UNAVAILABLE", "message": msg, "stage": "generation",
                                       "detail": {"reason": "candidate_cache"}})  # fmt: skip

        if self.key is None:
            self.last_info = {"reason": "not_selected"}
            return failed("no candidate set selected")
        cell, seed, skill = self.key
        st = entry_status(self.root, cell, seed, k=self.k, skill=skill)
        self.last_info = {"cell": cell, "generation_seed": seed,
                          **{k: st[k] for k in ("skill", "state", "reason", "sha16", "n_candidates", "config_hash")}}
        if not st["ok"]:
            return failed(f"candidate set {_tag(cell, seed, skill)}: {st['reason']}")
        d = Path(st["dir"])
        res = MotionResult.model_validate_json((d / "result.json").read_text())
        self.last_info["selected_index"] = res.selected_index
        try:
            stored = json.loads((d / "entry.json").read_text())["request"]["target"]["position"]
            asked = (req.get("target") or {}).get("position")
            if asked is not None:
                self.last_info["request_offset_mm"] = round(1000.0 * float(np.linalg.norm(np.subtract(asked, stored))), 1)
        except (OSError, ValueError, KeyError, TypeError):
            self.last_info["request_offset_mm"] = None
        return res
