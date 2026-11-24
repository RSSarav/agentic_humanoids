"""``ExecuteSkillBackend``: runs skill arms through API-2, ``execute_skill(SkillRequest, runtime) -> ExecutionResult`` (060.2).

Wiring (documented interface of 060.2 / 139; entry points configurable in ``configs/experiments/sweep.yaml``):

* one runtime per worker process: ``make_runtime(config_dict)`` with ``domain_randomization`` (SONIC's startup DR is fixed
  per process, so jobs are grouped by DR condition), ``push_events: False`` and ``seed`` = the job's ``process_seed``
  (distinct per worker process, recorded in every run manifest as ``seeds.process``);
* one ``SkillRequest`` per run: ``skill_id`` / ``closed_loop`` / ``num_candidates`` from the arm, ``seed`` = generation seed,
  ``target`` = the cell target in ``robot_base`` (after target-layer noise for E4), and ``options`` carrying the arm switches
  the orchestrator reads (``variant, execution_mode, pose_source, ik_postpass, target_source, agent, selector, motion_source,
  end_effector, sim_seed, domain_randomization, candidate_index, eval_target_robot_base, noise, run_dir``);
* the cell -> request mapping of protocol amendment 1 (:func:`request_mapping`, from the protocol's ``fixed_settings``,
  carried in the job): button face = cell + ``button_face_offset_m`` along +x (cells are 037 palm points), walk-up arms get
  the button ``walkup_extra_m`` further ahead, generation seed ``g >= 1`` perturbs the spawn (:func:`spawn_for`, same draw
  in every arm) and the robot stands ``settle_after_reset_s`` after each reset;
* the ``ExecutionResult`` is mapped to eval column names (``ee_err_pelvis_mm`` -> ``ee_err_pelvis_at_contact_mm``),
  ``success`` = status ``SUCCEEDED`` (the button sits at the TRUE target, so success is scored against it); when a
  telemetry file is returned (API-2: ``<run>/orchestrator/telemetry.npz``), the eval metrics (088 tracking, 089 hand at
  API-2's contact step, 090 stability, 091 jitter, press-contact stability) are recomputed from it under a ``tel_`` prefix
  (:mod:`agentic_humanoids.eval.api2_telemetry`), plus ``jitter_rms_jerk`` (H3's naturalness metric) unprefixed;
* EE error against the TRUE target (095): API-2 measures ``ee_err_world_mm_at_contact`` against the target it was sent,
  which in E4 is the noisy one. With ``adapter: orchestrator`` eval recomputes the hand tip at API-2's contact step against
  the true commanded contact point (true button face + penetration along the press direction):
  ``ee_err_world_at_contact_mm`` = that value (``ee_err_ref: true_target``), API-2's own value is kept as
  ``ee_err_request_at_contact_mm``. When the recompute is impossible (no recorder / contact step) the column falls back to
  API-2's value and ``ee_err_ref`` says ``request_target``.

Example (with a fake API-2; the real one needs the orchestrator + a GPU):
    >>> import types, sys, tempfile
    >>> from agentic_humanoids.schemas.api import ExecutionResult
    >>> fake = types.ModuleType("fake_api2")
    >>> fake.make_runtime = lambda cfg: {"cfg": cfg}
    >>> fake.execute_skill = lambda req, rt: ExecutionResult(request_id=req.request_id, skill_id=req.skill_id, status="SUCCEEDED",
    ...                                                      metrics={"ee_err_world_mm_at_contact": 21.0, "fell": False})
    >>> sys.modules["fake_api2"] = fake
    >>> b = ExecuteSkillBackend({"entry": "fake_api2:execute_skill", "runtime_factory": "fake_api2:make_runtime"}); b.setup(("on",))
    >>> from agentic_humanoids.eval.arms import load_arms
    >>> from agentic_humanoids.eval.expand import expand, ALL_PRESENT
    >>> spec = expand("E1", "tiny", features=ALL_PRESENT, only_arms=["B"]).runs[0]
    >>> o = b.run(spec, load_arms()["B"], Path(tempfile.mkdtemp()))
    >>> o.metrics["success"], o.metrics["ee_err_world_at_contact_mm"], b.last_request.options["pose_source"]
    (True, 21.0, 'gt')
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

from ..noise import NoiseSpec, apply_target_noise, rng_for
from .base import ArmBackend, RunOutcome, error_info, load_entry

__all__ = ["ExecuteSkillBackend", "build_request", "outcome_from_execution", "METRIC_RENAMES", "request_mapping", "spawn_for", "api2_fields"]

METRIC_RENAMES = {
    "ee_err_world_mm_at_contact": "ee_err_world_at_contact_mm",
    "ee_err_pelvis_mm": "ee_err_pelvis_at_contact_mm",
}


def request_mapping(fixed_settings: dict[str, Any] | None = None) -> dict[str, float]:
    """Cell -> request mapping (protocol amendment 1) from the protocol's ``fixed_settings``; missing keys -> 0 (the
    pre-amendment behaviour: button face at the cell, no walk-up offset, nominal spawn, no settle).

    Example:
        >>> from agentic_humanoids.eval.protocol import load_protocol
        >>> request_mapping(load_protocol().fixed_settings)
        {'face_offset_m': 0.1545, 'walkup_extra_m': 1.15, 'jitter_xy_m': 0.05, 'jitter_yaw_rad': 0.1, 'settle_s': 1.0}
        >>> request_mapping({})["face_offset_m"]
        0.0
    """
    f = fixed_settings or {}
    return {"face_offset_m": float(f.get("button_face_offset_m", 0.0)), "walkup_extra_m": float(f.get("walkup_extra_m", 0.0)),
            "jitter_xy_m": float(f.get("spawn_jitter_xy_m", 0.0)), "jitter_yaw_rad": float(f.get("spawn_jitter_yaw_rad", 0.0)),
            "settle_s": float(f.get("settle_after_reset_s", 0.0))}  # fmt: skip


def spawn_for(generation_seed: int, xy_m: float, yaw_rad: float) -> tuple[float, float, float] | None:
    """Spawn perturbation of one generation seed (orchestrator experiment convention): seed 0 -> ``None`` (nominal spawn);
    seed ``g >= 1`` -> ``(x, y, yaw)`` with xy uniform in a disc of radius ``xy_m`` and yaw uniform in ``[-yaw_rad, yaw_rad]``,
    drawn from ``numpy.random.default_rng(1000 + g)`` (identical in every arm, so runs stay paired).

    Example:
        >>> spawn_for(0, 0.05, 0.1) is None, [round(v, 4) for v in spawn_for(1, 0.05, 0.1)]
        (True, [-0.0389, -0.0039, -0.0625])
    """
    if int(generation_seed) == 0 or (xy_m <= 0 and yaw_rad <= 0):
        return None
    import numpy as np

    rng = np.random.default_rng(1000 + int(generation_seed))
    r, a = xy_m * float(np.sqrt(rng.uniform())), float(rng.uniform(-np.pi, np.pi))
    return (float(r * np.cos(a)), float(r * np.sin(a)), float(rng.uniform(-yaw_rad, yaw_rad)))


def build_request(spec, arm, noise: dict[str, Any] | None = None, run_dir: str | Path | None = None, timeout_s: float | None = None,
                  spawn_pose_world: dict[str, Any] | None = None, mapping: dict[str, float] | None = None, motion: dict[str, Any] | None = None):
    """``(SkillRequest, provenance)`` for one skill run. Target-layer noise is applied when the spec has ``sigma_cm``.

    The request target (button face) is in ``robot_base`` of the scenario's nominal spawn pose (``spawn_pose_world``, default
    identity: the robot spawns at the env origin facing +x, so the button sits at the target coordinates in world). With a
    ``mapping`` (:func:`request_mapping`) the face is ``cell depth + face_offset_m`` ahead (``+ walkup_extra_m`` for walk-up
    arms); without one the face is the cell itself (pre-amendment behaviour). ``options["motion_source"]`` is API-2's word
    for the arm's EFFECTIVE motion (``motion``, default :func:`~agentic_humanoids.eval.motion_provenance.effective_motion`
    of the arm alone): ``api1`` (generated; stored candidate set), ``bank`` or ``ik``, never the arm's own vocabulary
    (API-2 reads ``fresh`` as its bank-first chain).

    Example:
        >>> from agentic_humanoids.eval.arms import load_arms
        >>> from agentic_humanoids.eval.expand import expand, ALL_PRESENT
        >>> spec = [r for r in expand("E4", "tiny", features=ALL_PRESENT, only_arms=["A"]).runs if r.factors["sigma_cm"] == 2][0]
        >>> req, prov = build_request(spec, load_arms()["A"], {"layer": "target", "axis": "iso", "seed": 95})
        >>> req.closed_loop, req.skill_id, prov["noise"]["params"]["sigma_m"], req.options["eval_target_robot_base"] == prov["true_target_robot_base"]
        (False, 'press_button', 0.02, True)
        >>> m = {"face_offset_m": 0.1545, "walkup_extra_m": 1.15}
        >>> [round(v, 4) for v in build_request(spec, load_arms()["A"], mapping=m)[1]["true_target_robot_base"]]   # walk-up arm
        [1.6045, -0.2, 0.9]
        >>> [round(v, 4) for v in build_request(spec, load_arms()["B"], mapping=m)[1]["true_target_robot_base"]]   # stand arm
        [0.4545, -0.2, 0.9]
        >>> [build_request(spec, load_arms()[a])[0].options["motion_source"] for a in ("B", "J", "G")]
        ['api1', 'bank', 'ik']
    """
    from agentic_humanoids.schemas.api import PoseModel, SkillRequest, TargetSpec

    mp = mapping or {}
    ahead = float(mp.get("face_offset_m", 0.0)) + (float(mp.get("walkup_extra_m", 0.0)) if arm.variant == "walk_up" else 0.0)
    true_t = [float(spec.depth) + ahead, float(spec.y), float(spec.z)]
    rec = None
    target = list(true_t)
    sigma_cm = spec.factors.get("sigma_cm")
    if sigma_cm is not None:
        axis = spec.factors.get("noise_axis") or (noise or {}).get("axis", "iso")
        ns = NoiseSpec(**{**(noise or {}), "sigma_m": float(sigma_cm) / 100.0, "axis": axis})
        target, rec = apply_target_noise(true_t, ns, rng_for(ns, spec.generation_seed, spec.cell))
    from ..motion_provenance import effective_motion

    mot = motion or effective_motion(arm)
    opts: dict[str, Any] = {
        "experiment": spec.exp, "run_id": spec.run_id, "arm": arm.arm_id, "condition": arm.condition, "variant": arm.variant,
        "execution_mode": arm.execution_mode, "pose_source": arm.pose_source, "ik_postpass": arm.ik_postpass,
        "target_source": arm.target_source, "agent": arm.agent, "selector": arm.selector, "motion_source": mot["api2_motion_source"],
        "end_effector": spec.hand, "sim_seed": spec.sim_seed, "dr": spec.dr, "domain_randomization": spec.dr == "on",
        "eval_target_robot_base": true_t, "noise": rec,
    }  # fmt: skip
    if "candidate_index" in spec.factors:
        opts["candidate_index"] = int(spec.factors["candidate_index"])
    if run_dir is not None:
        opts["run_dir"] = str(run_dir)
    pose = PoseModel(**(spawn_pose_world or {"pos": [0.0, 0.0, 0.0], "quat_wxyz": [1.0, 0.0, 0.0, 0.0]}))
    req = SkillRequest(skill_id=arm.skill_id, target=TargetSpec(position=target, frame="robot_base", frame_pose_world=pose), num_candidates=arm.num_candidates,
                       seed=spec.generation_seed, closed_loop=arm.closed_loop, timeout_s=timeout_s, options=opts)  # fmt: skip
    return req, {"true_target_robot_base": true_t, "request_target_robot_base": target, "noise": rec,
                 "cell_robot_base": [float(spec.depth), float(spec.y), float(spec.z)], "face_ahead_of_cell_m": round(ahead, 6),
                 "motion": mot}  # fmt: skip


def _dump(res: Any) -> dict[str, Any]:
    if hasattr(res, "model_dump"):
        return res.model_dump(mode="json")
    return dict(res)


def api2_fields(d: dict[str, Any]) -> dict[str, Any]:
    """Flat per-run fields from an ``ExecutionResult`` dict that the failure-mode table (119) and the reports need:
    ``error_reason`` (``error.detail.reason`` / guard), ``api2_condition`` (what ran), ``motion_source_api2`` (clip label),
    ``escalation_n``, ``workspace_reachable`` / ``workspace_margin_m`` (037 verdict), ``approach_in_reach`` /
    ``approach_residual_m`` (walk-up stop pose), ``online_correction``, and the press detector's evidence
    (``detector_rule`` contact | legacy, ``detector_contact_data``, ``success_legacy``, ``detector_link``,
    ``detector_peak_hand_force_n``).

    Example:
        >>> api2_fields({"error": {"code": "TARGET_UNREACHABLE", "detail": {"reason": "out_of_workspace"}},
        ...              "provenance": {"extra": {"condition": "C3", "workspace": {"reachable": False, "margin_m": -0.01}}}})
        {'error_reason': 'out_of_workspace', 'api2_condition': 'C3', 'workspace_reachable': False, 'workspace_margin_m': -0.01}
        >>> api2_fields({"provenance": {"extra": {"detector": {"rule": "contact", "contact_data": "sensor", "success_legacy": True}}}})
        {'detector_rule': 'contact', 'detector_contact_data': 'sensor', 'success_legacy': True}
    """
    out: dict[str, Any] = {}
    err = d.get("error") or {}
    det = err.get("detail") or {}
    if isinstance(det, dict) and (det.get("reason") or det.get("guard")):
        out["error_reason"] = str(det.get("reason") or det.get("guard"))
    ex = ((d.get("provenance") or {}).get("extra")) or {}
    if ex.get("condition") is not None:
        out["api2_condition"] = str(ex["condition"])
    if ex.get("motion_source") is not None:
        out["motion_source_api2"] = str(ex["motion_source"])
    if isinstance(ex.get("escalation"), list):
        out["escalation_n"] = len(ex["escalation"])
    ws = ex.get("workspace")
    if isinstance(ws, dict) and "reachable" in ws:
        out["workspace_reachable"] = bool(ws["reachable"])
        if ws.get("margin_m") is not None:
            out["workspace_margin_m"] = float(ws["margin_m"])
    af = ex.get("approach_final")
    if isinstance(af, dict):
        if "in_reach" in af:
            out["approach_in_reach"] = bool(af["in_reach"])
        if af.get("standoff_residual_m") is not None:
            out["approach_residual_m"] = float(af["standoff_residual_m"])
    if ex.get("online_correction") is not None:
        out["online_correction"] = str(ex["online_correction"])
    det_x = ex.get("detector")
    if isinstance(det_x, dict):  # 085 contact rule (amendment 2 headline success); "legacy" = a run without the rule key
        out["detector_rule"] = str(det_x.get("rule") or "legacy")
        for src, dst in (("contact_data", "detector_contact_data"), ("success_legacy", "success_legacy"),
                         ("activating_link", "detector_link"), ("peak_hand_force_n", "detector_peak_hand_force_n")):
            if det_x.get(src) is not None:
                out[dst] = det_x[src]
    return out


def outcome_from_execution(res: Any, spec, provenance: dict[str, Any] | None = None, enrich: bool = True) -> RunOutcome:
    """Map an ``ExecutionResult`` (or its dict) to a :class:`RunOutcome` with eval column names.

    Example:
        >>> o = outcome_from_execution({"status": "ABORTED", "metrics": {"fell": True},
        ...                              "error": {"code": "ROBOT_FELL", "message": "fell"}}, None, enrich=False)
        >>> o.metrics["success"], o.metrics["fell_int"], o.error_code
        (False, 1, 'ROBOT_FELL')
    """
    d = _dump(res)
    status = str(d.get("status"))
    raw = dict(d.get("metrics") or {})
    m: dict[str, Any] = dict(raw)
    for old, new in METRIC_RENAMES.items():
        if old in raw and new not in m:
            m[new] = raw[old]
    m["ee_err_request_at_contact_mm"] = raw.get("ee_err_world_mm_at_contact")
    true_ee = (provenance or {}).get("true_target_ee") or {}
    if true_ee.get("ee_err_mm") is not None:
        m["ee_err_world_at_contact_mm"] = true_ee["ee_err_mm"]
        m["depth_err_true_mm"] = true_ee.get("depth_err_mm")
        m["lateral_err_true_mm"] = true_ee.get("lateral_err_mm")
        m["ee_err_ref"] = "true_target"
    else:  # API-2's value (vs the request target) or no EE value at all (e.g. GENERATION_FAILED: no contact)
        m["ee_err_ref"] = "request_target" if m.get("ee_err_world_at_contact_mm") is not None else None
    for k, v in (d.get("timings") or {}).items():
        if v is not None:
            m.setdefault(k, v)
    err = d.get("error")
    m["success"] = status == "SUCCEEDED"
    m["status_api2"] = status
    fell = bool(m.get("fell")) or (err or {}).get("code") == "ROBOT_FELL"
    m["fell"] = fell
    m["fell_int"] = int(fell)
    m["error_code"] = (err or {}).get("code")
    for k, v in api2_fields(d).items():
        m.setdefault(k, v)
    if provenance and provenance.get("spawn") is not None:
        m["spawn_dx_m"], m["spawn_dy_m"], m["spawn_dyaw_rad"] = (round(float(x), 5) for x in provenance["spawn"])
    if provenance and provenance.get("noise"):
        m["noise_sigma_m"] = provenance["noise"]["params"]["sigma_m"]
    if provenance and provenance.get("motion"):  # what the arm executes (generated / bank / ik), checked against API-2's clip label
        m["motion_source_eval"] = provenance["motion"].get("source")
    if provenance and provenance.get("candidate_set"):  # which stored API-1 set served the run, and how far its request was
        cs = provenance["candidate_set"]
        m["cand_set_sha16"] = cs.get("sha16")
        m["cand_set_skill"] = cs.get("skill")
        m["cand_request_offset_mm"] = cs.get("request_offset_mm")
        m["cand_selected_index"] = cs.get("selected_index")
    if enrich and d.get("telemetry_path"):
        side = ((provenance or {}).get("true_target_ee") or {}).get("side")
        cs = raw.get("contact_step", raw.get("contact_frame"))
        for k, v in _enrich(d["telemetry_path"], None if cs is None else int(cs), side).items():
            if k.startswith("tel_"):
                m[k] = v
            else:
                m.setdefault(k, v)
    if status not in ("SUCCEEDED", "TASK_FAILED", "ABORTED") and err is None:
        err = error_info("INTERNAL", f"execute_skill returned status {status!r} without an error")
    result = {**d, "eval_provenance": provenance or {}}
    return RunOutcome(result=result, metrics=m, error=err, restart=(err or {}).get("code") == "SIM_ERROR")


def _enrich(telemetry_path: str, contact_step: int | None, side: str | None = None) -> dict[str, Any]:
    """Telemetry metrics (``tel_*`` + ``jitter_rms_jerk``) of the run whose telemetry file is ``telemetry_path``
    (:func:`agentic_humanoids.eval.api2_telemetry.run_telemetry_metrics`; API-2 layout ``<run>/orchestrator/telemetry.npz``)."""
    from ..api2_telemetry import run_telemetry_metrics

    p = Path(telemetry_path)
    run_dir = p.parent.parent if p.parent.name == "orchestrator" else p.parent
    return run_telemetry_metrics(run_dir, contact_step=contact_step, side=side, telemetry_path=p)


class ExecuteSkillBackend(ArmBackend):
    """API-2 backend (see module doc). ``cfg`` = ``backends.execute_skill`` of ``sweep.yaml``.

    Example:
        >>> ExecuteSkillBackend({}).process_key(type("S", (), {"dr": "off"})(), None)
        ('off',)
    """

    name = "execute_skill"

    def __init__(self, cfg: dict[str, Any] | None = None, job: dict[str, Any] | None = None) -> None:
        super().__init__(cfg, job)
        self.runtime: Any = None
        self._fn: Any = None
        self._base_cfg: Any = None
        self._accepts_run_dir = False
        self.last_request: Any = None
        self._cand: dict[tuple, dict[str, Any]] = {}    # (cell, seed, k) -> candidate_cache.entry_status
        self._api1: dict[str, Any] = {}                 # "orig" = the runtime's own API-1 source, "cached" = the stored-set replay source
        self._ec: dict[str, Any] = {}                   # experiment id -> ExperimentCfg (motion_source_override)

    def process_key(self, spec, arm) -> tuple:
        """SONIC's startup DR is per process -> group runs by DR condition.

        Example:
            >>> ExecuteSkillBackend({}).process_key(type("S", (), {"dr": "on"})(), None)
            ('on',)
        """
        return (spec.dr,)

    def setup(self, key: tuple = ()) -> None:
        """Import ``execute_skill`` and build one runtime for this process (DR from ``key``).

        Example:
            >>> ExecuteSkillBackend({"entry": "json:dumps", "runtime_factory": "builtins:dict"}).setup(("off",))
        """
        self._fn = load_entry(self.cfg.get("entry", "agentic_humanoids.orchestrator.execute_skill:execute_skill"))
        factory = load_entry(self.cfg.get("runtime_factory", "agentic_humanoids.eval.backends.orchestrator_adapter:make_orchestrator_runtime"))
        dr = key[0] if key else "on"
        seed = self.job.get("process_seed", self.job.get("first_sim_seed", 0))
        rc = {"domain_randomization": dr == "on", "push_events": False, "seed": int(seed), **(self.cfg.get("runtime") or {})}
        self.runtime = factory(rc)
        self._base_cfg = getattr(self.runtime, "cfg", None)
        if self._base_cfg is not None and hasattr(self._base_cfg, "model_copy"):
            self._base_cfg = self._base_cfg.model_copy(deep=True)
        try:
            self._accepts_run_dir = "run_dir" in inspect.signature(self._fn).parameters
        except (TypeError, ValueError):
            self._accepts_run_dir = False

    def preflight(self, spec, arm) -> str | None:
        """With ``adapter: orchestrator``: refuse arm switches API-2 cannot apply yet (see ``orchestrator_adapter``).

        Example:
            >>> from agentic_humanoids.eval.arms import load_arms
            >>> ExecuteSkillBackend({"adapter": "orchestrator"}).preflight(None, load_arms()["M"])
            'arm M: API-2 (orchestrator.execute_skill) has no switch for target_source=agent yet'
            >>> ExecuteSkillBackend({"adapter": "orchestrator"}).preflight(None, load_arms()["G"]) is None
            True
        """
        if self.cfg.get("adapter") != "orchestrator":
            return None
        from .orchestrator_adapter import unsupported_switches

        bad = unsupported_switches(arm, self.cfg.get("runtime") or {})
        if bad:
            return f"arm {arm.arm_id}: API-2 (orchestrator.execute_skill) has no switch for {', '.join(bad)} yet"
        if spec is None:
            return None
        mot = self.motion_for(spec, arm)
        if mot["source"] != "generated":
            return None
        if mot["candidate_set"] != "precomputed":
            return (f"arm {arm.arm_id}: generated motion without a stored candidate set (candidate_set: precomputed); API-2 would "
                    "serve its bank-first chain under a 'fresh' label")  # fmt: skip
        if mot["skill"] == "press_button_stand" and getattr(spec, "hand", None) == "left":
            return (f"arm {arm.arm_id}: cell {spec.cell} is a left-hand cell; API-2's API-1 source serves right-hand targets only "
                    "(the stand generator is right-handed), so no generated motion exists for it (orchestrator request filed)")  # fmt: skip
        st = self._cand_status(spec.cell, spec.generation_seed, arm.num_candidates, mot["skill"])
        if not st["ok"]:
            return (f"arm {arm.arm_id}: precomputed API-1 candidate set {Path(st['dir']).name} {st['reason']} under "
                    f"{self.cfg.get('candidate_cache')} (scripts/eval/precompute_candidates.py)")  # fmt: skip
        return None

    def motion_for(self, spec, arm) -> dict[str, Any]:
        """The arm's effective motion in the run's experiment (:func:`~agentic_humanoids.eval.motion_provenance.effective_motion`).

        Example:
            >>> from agentic_humanoids.eval.arms import load_arms
            >>> ExecuteSkillBackend({}).motion_for(type("S", (), {"exp": "E4"})(), load_arms()["B"])["source"]
            'bank'
        """
        from ..motion_provenance import effective_motion
        from ..protocol import load_experiment_cfg

        exp = getattr(spec, "exp", None)
        if exp and exp not in self._ec:
            try:
                self._ec[exp] = load_experiment_cfg(exp)
            except (KeyError, ValueError, OSError):
                self._ec[exp] = None
        return effective_motion(arm, self._ec.get(exp) if exp else None)

    def _cand_status(self, cell: str, seed: int, k: int, skill: str = "press_button_stand") -> dict[str, Any]:
        from ..candidate_cache import DEFAULT_ROOT, entry_status

        key = (cell, int(seed), int(k), skill)
        if key not in self._cand:
            self._cand[key] = entry_status(self.cfg.get("candidate_cache") or DEFAULT_ROOT, cell, int(seed), int(k), skill)
        return self._cand[key]

    def _use_candidate_set(self, spec, arm) -> Any:
        """Generated-motion arms: API-1 source = the stored set of (cell, seed, skill); others: the runtime's own."""
        if "orig" not in self._api1:
            self._api1["orig"] = getattr(self.runtime, "api1_source", None)
        mot = self.motion_for(spec, arm)
        if mot["source"] != "generated" or mot["candidate_set"] != "precomputed":
            self.runtime.api1_source = self._api1["orig"]
            return None
        if "cached" not in self._api1:
            from agentic_humanoids.orchestrator.sources import Api1Source

            from ..candidate_cache import DEFAULT_ROOT, CachedApi1Client

            off = getattr(getattr(self._base_cfg, "api1", None), "palm_to_patch_m", 0.172)
            client = CachedApi1Client(self.cfg.get("candidate_cache") or DEFAULT_ROOT, k=arm.num_candidates)
            self._api1["cached"] = Api1Source(client, num_candidates=arm.num_candidates, palm_to_patch_m=off, mode=None)
        src = self._api1["cached"]
        src.client.select(spec.cell, spec.generation_seed, mot["skill"])
        self.runtime.api1_source = src
        return src.client

    def run(self, spec, arm, run_dir: Path) -> RunOutcome:
        """Build the request, call API-2, map the result.

        Example:
            >>> ExecuteSkillBackend({}).name
            'execute_skill'
        """
        mp = request_mapping(self.job.get("fixed_settings"))
        req, prov = build_request(spec, arm, self.job.get("noise"), run_dir, self.job.get("per_run_timeout_s"), self.cfg.get("spawn_pose_world"),
                                  mapping=mp, motion=self.motion_for(spec, arm))  # fmt: skip
        kw: dict[str, Any] = {}
        orch = self.cfg.get("adapter") == "orchestrator"
        if orch:
            from .orchestrator_adapter import configure_for_arm, place_true_button, true_button_pose

            spawn = spawn_for(spec.generation_seed, mp["jitter_xy_m"], mp["jitter_yaw_rad"])
            prov["spawn"] = list(spawn) if spawn is not None else None
            if self.cfg.get("reset_each_run", True) and hasattr(self.runtime.sim, "reset"):
                if spawn is None:
                    self.runtime.sim.reset(seed=spec.sim_seed)
                else:
                    self.runtime.sim.reset(seed=spec.sim_seed, spawn_xy_yaw=spawn)
            if self._base_cfg is not None:
                configure_for_arm(self.runtime, self._base_cfg, arm)
            cand_client = self._use_candidate_set(spec, arm)
            if mp["settle_s"] > 0 and hasattr(self.runtime.sim, "hold"):
                self.runtime.sim.hold(mp["settle_s"], name="settle")
            if self.cfg.get("place_button", "self") == "self":
                prov["button"] = place_true_button(self.runtime, prov["true_target_robot_base"], self.cfg.get("spawn_pose_world"))
                req.options["place_button"] = False
            else:
                prov["button"] = true_button_pose(self.runtime, prov["true_target_robot_base"], self.cfg.get("spawn_pose_world"))
        if self._accepts_run_dir:
            kw["run_dir"] = Path(run_dir) / "orchestrator"
        self.last_request = req
        res = self._fn(req, self.runtime, **kw)
        if orch:
            from .orchestrator_adapter import true_target_ee

            prov["true_target_ee"] = true_target_ee(self.runtime, _dump(res), prov["button"], kw.get("run_dir"))
            if cand_client is not None:
                prov["candidate_set"] = dict(cand_client.last_info)
        return outcome_from_execution(res, spec, prov, enrich=bool(self.cfg.get("enrich", True)))

    def close(self) -> None:
        """Close the runtime (method named by ``runtime_close``, default ``close``) if it has one.

        Example:
            >>> ExecuteSkillBackend({}).close()
        """
        fn = getattr(self.runtime, self.cfg.get("runtime_close", "close"), None)
        if callable(fn):
            fn()
        self.runtime = None
