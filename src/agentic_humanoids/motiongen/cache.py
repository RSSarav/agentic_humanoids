"""Motion cache + precomputed motion bank (issue 135): a demo-latency fallback that is honest about its source.

* **Cache** (``mode: cache_first``): exact match on ``sha256(skill:bundle, right-handed generation target rounded to
  1 mm in robot_base, variant, seed, K, sampling params, ik_postpass, the skill's spec hash (its catalogue entry +
  resolved preset, M2), model sha256, config hash without the catalogue files)``. Motions
  are stored right-handed, so a left-arm request (y > 0) hits the entry of its mirror image (y < 0) and is mirrored
  back. This equals a live left-arm run with the same seed only when live generation is deterministic
  (``generation.deterministic``, see :mod:`.determinism`); without it a live repeat differs at GPU float level and the
  cached motion is one valid same-seed sample. Per-candidate contact points of the cached result are mirrored too
  when the arm differs from the original request. Entries live under
  ``runs/motiongen/cache/<key[:2]>/<key>/`` as the selected motion in ``robot_base`` (``motion_rb.npz``), the original
  ``result.json`` and ``meta.json`` (sha256 of the npz: a mismatch is treated as corruption, the entry is moved aside
  and the request falls through to live generation). A hit returns in well under a second.
* **Bank** (``mode: bank_only``): a grid of motions generated offline (``scripts/motiongen/build_bank.py``, normally
  harvested from the 049 benchmark). Entries are stored right-handed in ``robot_base``; a request picks the nearest entry
  of the same skill (left-arm requests are mirrored first), re-targets it with the 130 arm IK to the exact target and
  mirrors back. The result is gated like a live candidate: 043/044 validation errors or a contact error above
  ``bank.max_contact_error_m`` (0.02 m, the 135 acceptance bound) give NO_FEASIBLE_CANDIDATE.
  ``provenance.extra.source = "bank"`` and ``bank_distance_m`` are always set. Bank + IK is a clearly labelled
  engineering fallback: M4 headline numbers use ``live``.

Pure numpy (+ the IK module); any env.

Example:
    >>> import tempfile
    >>> from agentic_humanoids.schemas import CanonicalMotion
    >>> root = tempfile.mkdtemp()
    >>> bank = MotionBank(root)
    >>> m = CanonicalMotion.standing(30).copy(contact_frame=20, end_effector="right_rubber_hand")
    >>> e = bank.add(m, "press_button_stand", "stand", [0.30, -0.15, 1.0]); _ = bank.save()
    >>> hit = MotionBank(root).nearest("press_button_stand", [0.32, -0.15, 1.0])
    >>> hit[0]["id"] == e["id"], round(hit[1], 3)
    (True, 0.02)
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from agentic_humanoids.common.errors import make_error
from agentic_humanoids.schemas import CanonicalMotion, load_npz, save_npz
from agentic_humanoids.schemas.api import CandidateInfo, MotionRequest, MotionResult, Provenance

from .config import resolve_path

__all__ = ["cache_key", "cache_get", "cache_put", "MotionBank", "bank_generate", "bank_rekey", "file_sha256",
           "mirror_candidate_points", "POINT_METRICS"]


def file_sha256(path: str | Path) -> str:
    """sha256 hex digest of a file.

    Example:
        >>> import tempfile, os
        >>> p = os.path.join(tempfile.mkdtemp(), "x"); _ = open(p, "w").write("a")
        >>> file_sha256(p)[:8]
        'ca978112'
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _model_sha(cfg: dict) -> str:
    from .pipelines.button import _checkpoint_sha256

    p = resolve_path(cfg["paths"]["checkpoint"])
    return _checkpoint_sha256(p) if p.exists() else "missing"


def cache_key(skill_id: str, rt: Any, variant: str, seed: int, k: int, params: dict, ik_on: bool, cfg: dict,
              *, registry_version: str | None = None, model_sha: str | None = None,
              spec_hash: str | None = None, text: str | None = None, prompt: str | None = None) -> str:  # fmt: skip
    """Content address of a live request (see module docs). ``rt`` is a :class:`~.api.ResolvedTarget`. ``prompt``: the
    request's text prompt (``options.prompt``); ``None`` keeps the key of a request without one.

    ``text`` (M3): the request's free prompt (``free_motion``); a target-free request (``rt.gen_target_rb`` None) is
    keyed by its text instead of a target.

    ``spec_hash`` (M2; :func:`agentic_humanoids.skills.spec_hash` of the requested skill and variant): when given, the
    key covers that skill's catalogue entry and resolved preset instead of the whole catalogue (``registry_version``
    and the catalogue bytes in :func:`~.api.config_hash` are left out), so editing another skill keeps the entry.
    ``generate_motion`` passes it, with ``skill_id = "<skill>:<bundle>"``. The key then also records the
    ``preset_impl`` switch of ``configs/motiongen/constraint_presets.yaml`` (``constraints`` | ``legacy``), which the
    spec hash does not cover, so switching to the legacy hint builder never serves an entry built with the other one.

    Example:
        >>> from types import SimpleNamespace
        >>> from agentic_humanoids.motiongen.config import load_config
        >>> rt = SimpleNamespace(gen_target_rb=np.array([0.3, -0.15, 1.0]))
        >>> a = cache_key("press_button_stand", rt, "stand", 0, 8, {}, True, load_config(), registry_version="r", model_sha="m")
        >>> rt2 = SimpleNamespace(gen_target_rb=np.array([0.3002, -0.15, 1.0]))      # same mm (e.g. a mirrored y > 0 request)
        >>> a == cache_key("press_button_stand", rt2, "stand", 0, 8, {}, True, load_config(), registry_version="r", model_sha="m")
        True
        >>> a == cache_key("press_button_stand", rt, "stand", 1, 8, {}, True, load_config(), registry_version="r", model_sha="m")
        False
        >>> b = cache_key("press_button_stand:press_stand", rt, "stand", 0, 8, {}, True, load_config(), model_sha="m",
        ...               spec_hash="s1")
        >>> b == cache_key("press_button_stand:press_stand", rt, "stand", 0, 8, {}, True, load_config(), model_sha="m",
        ...                spec_hash="s2")
        False
        >>> import agentic_humanoids.motiongen.constraints as C
        >>> real = C.preset_impl
        >>> C.preset_impl = lambda path=None: "legacy"      # the constraint_presets.yaml fallback switch
        >>> try:
        ...     b == cache_key("press_button_stand:press_stand", rt, "stand", 0, 8, {}, True, load_config(),
        ...                    model_sha="m", spec_hash="s1")
        ... finally:
        ...     C.preset_impl = real
        False
        >>> a == cache_key("press_button_stand", rt, "stand", 0, 8, {}, True, load_config(), registry_version="r", model_sha="m",
        ...                prompt="a person stands in place, touches a small object")
        False
        >>> free = SimpleNamespace(gen_target_rb=None)
        >>> w = cache_key("free_motion:free", free, "approach", 0, 4, {}, False, load_config(), model_sha="m", spec_hash="s",
        ...               text="a person waves")
        >>> w == cache_key("free_motion:free", free, "approach", 0, 4, {}, False, load_config(), model_sha="m",
        ...                spec_hash="s", text="a person bows")
        False
    """
    from .api import config_hash

    payload = {
        "skill_id": skill_id, "gen_target_mm": None if rt.gen_target_rb is None else
        [int(round(1000.0 * float(v))) for v in rt.gen_target_rb],
        "frame": "robot_base", "variant": variant, "seed": int(seed), "k": int(k),
        "params": json.loads(json.dumps(params, sort_keys=True, default=str)), "ik_postpass": bool(ik_on),
        "model_sha256": model_sha or _model_sha(cfg),
    }  # fmt: skip
    if text is not None:
        payload["text"] = text
    if spec_hash is not None:
        from .constraints import preset_impl

        payload.update(spec_hash=spec_hash, config_hash=config_hash(cfg, catalogue=False), preset_impl=preset_impl())
    else:
        if registry_version is None:
            from .registry import load_registry

            registry_version = load_registry().version
        payload.update(registry_version=registry_version, config_hash=config_hash(cfg))
    if prompt:
        payload["prompt"] = prompt
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _cache_dir(key: str, cfg: dict) -> Path:
    return resolve_path(cfg["cache"]["dir"]) / key[:2] / key


def cache_put(key: str, res: MotionResult, motion_rb: CanonicalMotion, cfg: dict) -> Path:
    """Store a successful live result (motion in ``robot_base``) under ``key``; returns the entry dir.

    Example:
        >>> import tempfile
        >>> from agentic_humanoids.schemas.api import JobState
        >>> cfg = {"cache": {"dir": tempfile.mkdtemp()}}
        >>> r = MotionResult(request_id="r", state=JobState.SUCCEEDED, motion_path="x.npz")
        >>> d = cache_put("ab" * 32, r, CanonicalMotion.standing(4), cfg); sorted(p.name for p in d.iterdir())
        ['meta.json', 'motion_rb.npz', 'result.json']
    """
    d = _cache_dir(key, cfg)
    d.mkdir(parents=True, exist_ok=True)
    p = save_npz(motion_rb, d / "motion_rb.npz")
    (d / "result.json").write_text(res.model_dump_json())
    (d / "meta.json").write_text(json.dumps({"key": key, "sha256": file_sha256(p), "created_unix": time.time()}))
    return d


def cache_get(key: str, req: MotionRequest, rt: Any, cfg: dict, prov: Provenance, out_dir: Path,
              t0: float) -> MotionResult | None:  # fmt: skip
    """Return a ``SUCCEEDED`` result built from the cached motion (placed for *this* request's robot pose), or None on a
    miss / corrupt entry (``prov.extra.cache`` says which).

    Example:
        >>> import tempfile
        >>> prov = Provenance()
        >>> cache_get("ab" * 32, None, None, {"cache": {"dir": tempfile.mkdtemp()}}, prov, None, 0.0) is None, prov.extra["cache"]["status"]
        (True, 'miss')
    """
    from .api import _finish

    d = _cache_dir(key, cfg)
    meta_p, npz_p, res_p = d / "meta.json", d / "motion_rb.npz", d / "result.json"
    if not (meta_p.exists() and npz_p.exists() and res_p.exists()):
        prov.extra["cache"] = {"status": "miss", "key": key}
        return None
    try:
        meta = json.loads(meta_p.read_text())
        if meta.get("sha256") != file_sha256(npz_p):
            raise ValueError("sha256 mismatch")
        m = load_npz(npz_p)
        old = MotionResult.model_validate_json(res_p.read_text())
    except Exception as exc:  # noqa: BLE001 - corrupt entry: move aside, fall through to live
        bad = d.with_name(d.name + f".corrupt-{int(time.time())}")
        shutil.move(str(d), str(bad))
        prov.extra["cache"] = {"status": "corrupt", "key": key, "detail": f"{type(exc).__name__}: {exc}"[:200]}
        return None
    if rt.side == "left":
        from .mirror import mirror_motion

        m = mirror_motion(m)
    old_arm = old.provenance.extra.get("arm")
    cands = old.candidates if old_arm in (None, rt.side) else [mirror_candidate_points(c) for c in old.candidates]
    prov.extra.update(source="cache", cache={"status": "hit", "key": key, "original_request_id": old.request_id,
                                             "original_arm": old_arm, "points_mirrored": old_arm not in (None, rt.side)})
    prov.model_shas = old.provenance.model_shas
    prov.submodule_shas = old.provenance.submodule_shas
    for k in ("hint", "sampling", "ranking"):
        if k in old.provenance.extra:
            prov.extra[k] = old.provenance.extra[k]
    st = {"cache_lookup_s": time.time() - t0, "generation_s": time.time() - t0}
    return _finish(req, m, rt, out_dir, prov, cands, old.selected_index, st, t0)


#: per-candidate metrics that hold a point in robot_base (their y flips when the arm is mirrored)
POINT_METRICS = ("contact_point_rb", "contact_point_pre_ik_rb")


def mirror_candidate_points(c: CandidateInfo) -> CandidateInfo:
    """Copy of a cached candidate with the y of its robot_base contact points negated (left/right mirror image).

    Example:
        >>> c = CandidateInfo(index=0, valid=True, metrics={"contact_point_rb": [0.3, -0.2, 1.1], "contact_error_m": 0.0})
        >>> mirror_candidate_points(c).metrics["contact_point_rb"]
        [0.3, 0.2, 1.1]
    """
    mt = dict(c.metrics or {})
    for k in POINT_METRICS:
        v = mt.get(k)
        if isinstance(v, (list, tuple)) and len(v) == 3:
            mt[k] = [v[0], -v[1] if v[1] != 0 else 0.0, v[2]]
    return c.model_copy(update={"metrics": mt})


class MotionBank:
    """Precomputed motions (right-handed, ``robot_base``) with a JSON index; nearest-neighbour lookup per skill.

    Example:
        >>> import tempfile
        >>> b = MotionBank(tempfile.mkdtemp()); b.nearest("press_button_stand", [0.3, -0.1, 1.0]) is None
        True
    """

    def __init__(self, root: str | Path):
        self.root = Path(root)
        p = self.root / "index.json"
        self.index: dict[str, Any] = json.loads(p.read_text()) if p.exists() else {"entries": []}

    @classmethod
    def from_config(cls, cfg: dict) -> MotionBank:
        """The configured bank ``<bank.dir>/<bank.version>``.

        Example:
            >>> from agentic_humanoids.motiongen.config import load_config
            >>> MotionBank.from_config(load_config()).root.name
            'v1'
        """
        return cls(resolve_path(cfg["bank"]["dir"]) / str(cfg["bank"]["version"]))

    def add(self, motion_rb: CanonicalMotion, skill_id: str, variant: str, target_rb: Sequence[float],
            meta: dict[str, Any] | None = None) -> dict[str, Any]:  # fmt: skip
        """Store one right-handed robot_base motion whose contact point is at ``target_rb``; returns its index entry.

        Example:
            >>> import tempfile
            >>> e = MotionBank(tempfile.mkdtemp()).add(CanonicalMotion.standing(3), "press_button_stand", "stand", [0.3, -0.2, 1.0])
            >>> e["id"], e["path"]
            ('press_button_stand_300_-200_1000', 'entries/press_button_stand_300_-200_1000.npz')
        """
        t = [round(float(v), 4) for v in target_rb]
        eid = f"{skill_id}_{int(round(t[0] * 1000))}_{int(round(t[1] * 1000))}_{int(round(t[2] * 1000))}"
        rel = Path("entries") / f"{eid}.npz"
        (self.root / "entries").mkdir(parents=True, exist_ok=True)
        p = save_npz(motion_rb, self.root / rel)
        entry = {"id": eid, "skill_id": skill_id, "variant": variant, "target_rb": t, "path": str(rel),
                 "sha256": file_sha256(p), **(meta or {})}  # fmt: skip
        self.index["entries"] = [e for e in self.index["entries"] if e["id"] != eid] + [entry]
        return entry

    def save(self) -> Path:
        """Write ``index.json``.

        Example:
            >>> import tempfile
            >>> MotionBank(tempfile.mkdtemp()).save().name
            'index.json'
        """
        self.root.mkdir(parents=True, exist_ok=True)
        p = self.root / "index.json"
        self.index["n_entries"] = len(self.index["entries"])
        p.write_text(json.dumps(self.index, indent=1))
        return p

    def nearest(self, skill_id: str, target_rb: Sequence[float]) -> tuple[dict[str, Any], float] | None:
        """Nearest entry of ``skill_id`` to ``target_rb`` (right-handed robot_base) and its distance, or None.

        Example:
            >>> import tempfile
            >>> b = MotionBank(tempfile.mkdtemp())
            >>> b.index["entries"] = [{"id": "a", "skill_id": "s", "target_rb": [0, 0, 1]},
            ...                       {"id": "b", "skill_id": "s", "target_rb": [0, 0, 1.2]}]
            >>> b.nearest("s", [0, 0, 1.15])[0]["id"]
            'b'
        """
        es = [e for e in self.index["entries"] if e["skill_id"] == skill_id]
        if not es:
            return None
        d = np.linalg.norm(np.array([e["target_rb"] for e in es]) - np.asarray(target_rb, float)[None], axis=1)
        i = int(np.argmin(d))
        return es[i], float(d[i])

    def load(self, entry: dict[str, Any]) -> CanonicalMotion:
        """Load an entry's motion, verifying its sha256 (raises ValueError on corruption).

        Example:
            >>> import tempfile
            >>> b = MotionBank(tempfile.mkdtemp()); e = b.add(CanonicalMotion.standing(3), "s", "stand", [0, 0, 1])
            >>> b.load(e).num_frames
            3
        """
        p = self.root / entry["path"]
        if entry.get("sha256") and file_sha256(p) != entry["sha256"]:
            raise ValueError(f"bank entry {entry['id']} is corrupt (sha256 mismatch)")
        return load_npz(p)


def bank_rekey(bank: MotionBank) -> dict[str, int]:
    """Re-key a bank's index to the M2 keys ``<skill>:<bundle>`` (in memory; call ``bank.save()`` to write it).

    Pre-M2 keys: ``<skill>`` (press bank: the skill's default bundle) and ``<skill>:<pick_profile>`` (pick bank: the
    bundle of the skill's pipeline with that ``pick_profile``). The old key is kept as ``legacy_skill_id``; entry ids
    and files are unchanged. Keys that already name a bundle, and keys of unknown skills, are left as they are.
    ``bank_only`` reads both forms, so re-keying is optional.

    Example:
        >>> import tempfile
        >>> b = MotionBank(tempfile.mkdtemp())
        >>> b.index["entries"] = [{"id": "a", "skill_id": "press_button_stand"}, {"id": "b", "skill_id": "pick_ground:ground"},
        ...                       {"id": "c", "skill_id": "pick_ground:pick_ground"}, {"id": "d", "skill_id": "fly"}]
        >>> bank_rekey(b), [e["skill_id"] for e in b.index["entries"]], b.index["entries"][0]["legacy_skill_id"]
        ({'rekeyed': 2, 'kept': 2}, ['press_button_stand:press_stand', 'pick_ground:pick_ground', 'pick_ground:pick_ground', 'fly'], 'press_button_stand')
    """
    from .profiles import bundle_for, generation_status, load_profiles, pipeline_for

    prof = load_profiles()
    n = {"rekeyed": 0, "kept": 0}
    for e in bank.index["entries"]:
        skill, _, tail = str(e["skill_id"]).partition(":")
        new = None
        try:
            ok = generation_status(skill, prof)[0]
        except Exception:  # noqa: BLE001 - not a catalogue skill: leave the entry alone
            ok = False
        if ok and not tail:
            new = f"{skill}:{bundle_for(skill, None, prof)[0]}"
        elif ok and tail not in prof.bundles:
            _, entry = pipeline_for(skill, None, prof)
            hit = [b for b in entry.variants.values() if prof.bundles[b].pick_profile == tail]
            new = f"{skill}:{hit[0]}" if hit else None
        if new is None:
            n["kept"] += 1
            continue
        e.setdefault("legacy_skill_id", e["skill_id"])
        e["skill_id"] = new
        n["rekeyed"] += 1
    return n


def bank_generate(req: MotionRequest, rt: Any, variant: str, cfg: dict, prov: Provenance, out_dir: Path,
                  t0: float, *, bank: MotionBank | None = None, bank_skill: str | Sequence[str] | None = None,
                  ik_cfg: Any = None,
                  ik_fn: Any = None, max_distance_m: float | None = None, max_contact_error_m: float | None = None,
                  extra: Any = None) -> MotionResult:  # fmt: skip
    """``bank_only`` mode: nearest bank motion -> arm IK to the exact target -> (mirror) -> validate -> result.

    Keyword overrides (the pick skills use them; defaults = the button bank of ``cfg["bank"]``): ``bank`` (another
    :class:`MotionBank`), ``bank_skill`` (index key, or keys tried in order until one has entries (M2:
    ``<skill>:<bundle>`` then the pre-M2 key); default ``prov.skill_id``), ``ik_cfg`` (130 IK config) or ``ik_fn``
    (``(motion, target_pelvis) -> IKResult`` replacing ``correct_motion``),
    ``max_distance_m`` / ``max_contact_error_m`` (gates), ``extra(None, motion) -> (metrics, reasons)`` (extra gates).

    Example (CPU; needs a built bank, see ``scripts/motiongen/build_bank.py``)::

        generate_motion({..., "options": {"mode": "bank_only"}}).provenance.extra["source"]     # 'bank'
    """
    from agentic_humanoids.adapter.validate import validate

    from .api import _fail, _finish, _jsonable
    from .convert import ee_contact_point
    from .ik.correct import correct_motion, world_to_pelvis
    from .mirror import mirror_motion

    ta = time.time()
    bank = bank if bank is not None else MotionBank.from_config(cfg)
    max_d = float(cfg["bank"]["max_distance_m"] if max_distance_m is None else max_distance_m)
    keys = [bank_skill] if isinstance(bank_skill, str) else list(bank_skill or [])
    hit = None
    for key in keys or [str(prov.skill_id)]:
        hit = bank.nearest(str(key), rt.gen_target_rb)
        if hit is not None:
            break
    prov.extra["source"] = "bank"
    if hit is None or hit[1] > max_d:
        dist = None if hit is None else hit[1]
        prov.extra["bank_distance_m"] = dist
        return _fail(req.request_id, make_error("GENERATION_FAILED", "no bank motion within "
                     f"{max_d} m of the target (bank {bank.root.name}, "
                     f"{len(bank.index['entries'])} entries)", stage="bank",
                     detail={"reason": "bank_miss", "bank_distance_m": dist}), t0, prov)  # fmt: skip
    entry, dist = hit
    m = bank.load(entry)
    gen = np.asarray(rt.gen_target_rb, float)
    r = ik_fn(m, world_to_pelvis(m, gen)) if ik_fn is not None else correct_motion(m, world_to_pelvis(m, gen), cfg=ik_cfg)
    prov.extra.update(bank_distance_m=dist, bank_entry=entry["id"], bank_version=bank.root.name,
                      ik=_jsonable({k: r.report.get(k) for k in ("status", "delta_m", "residual_m", "solve_s")}))  # fmt: skip
    if r.error is not None:
        return _fail(req.request_id, r.error, t0, prov)
    m = r.motion
    if rt.side == "left":
        m = mirror_motion(m)
    tgt = np.asarray(rt.target_rb, float)
    r0 = _qm(m.root_quat[0])
    m = m.copy(target={"world": tgt.tolist(), "robot_base": tgt.tolist(),
                       "pelvis": (r0.T @ (tgt - m.root_pos[0].astype(np.float64))).tolist()})
    err = float(np.linalg.norm(ee_contact_point(m) - tgt))
    from .convert import adapter_config

    rep, m = validate(m, adapter_config(), contact=True, attach=True)
    bound = float(cfg["bank"].get("max_contact_error_m", 0.02) if max_contact_error_m is None else max_contact_error_m)
    reasons = [f"validation:{c}" for c in sorted(rep.codes("error"))]
    if not err <= bound:
        reasons.append(f"contact_error_exceeds_{bound:g}m")
    xm: dict[str, Any] = {}
    if extra is not None:
        xm, xr = extra(None, m)
        reasons.extend(xr)
    info = CandidateInfo(index=0, valid=not reasons, score=None, ee_error_mm=round(1000 * err, 3),
                         rejection_reasons=reasons,
                         metrics=_jsonable({"contact_error_m": err, "bank_distance_m": dist, "bank_entry": entry["id"],
                                            "validation_passed": rep.passed, "cand_feasible": not reasons, **xm}))  # fmt: skip
    st = {"bank_s": time.time() - ta, "generation_s": time.time() - t0}
    if reasons:
        st["total_s"] = time.time() - t0
        prov.extra["stage_timings"] = st
        return _fail(req.request_id, make_error("NO_FEASIBLE_CANDIDATE", f"bank motion {entry['id']} failed the gates: "
                     f"{reasons}", stage="bank", detail={"reasons": {"0": reasons}, "bank_distance_m": dist}),
                     t0, prov, [info])  # fmt: skip
    return _finish(req, m, rt, out_dir, prov, [info], 0, st, t0)


def _qm(q) -> np.ndarray:
    from agentic_humanoids.frames import quat_to_mat

    return quat_to_mat(np.asarray(q, dtype=np.float64))
