"""Pure-numpy helpers for the baseline regression fixtures (issue 129), their check (issue 100 part a) and the
time-scaled tracking study (issue 059).  No Isaac import: the Isaac side is ``run_sonic_baseline.py``.

Contents
  * clip sets: ``DC14`` (the 14 DreamControl baseline motions), ``TIMESCALE_CLIPS`` (the 4 clips of 059)
  * ``reference_from_entry``  motion-lib entry (SONIC PKL row) -> ``SonicTracker.reset(reference=...)`` dict
  * ``keep_mask`` / ``hand_pelvis_error_mm``  telemetry metrics (same frame mask as ``tracking.mpjpe_l``)
  * ``band`` / ``build_fixture`` / ``check_run``  tolerance bands (mean +- max(3 mm, 2 sigma)) and the comparison
  * ``diff_vs_investigation`` / ``timescale_table``  markdown tables for the fixture diff and the 059 result

Every number in ``R2_F29_MPJPE_L_MM`` is copied from
``internal/Investigations/Incompatibilty_test/evidence/experiment.md`` section 3.2, column "(R2) F29 +0.035 unlocked".

Example:
    >>> band([21.0, 21.0, 21.0])
    {'mean': 21.0, 'std': 0.0, 'half_width': 3.0, 'lo': 18.0, 'hi': 24.0, 'n': 3}
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

#: The 14 DreamControl baseline motions (issue 129 Inputs; keys of runs/compat_investigation/experiment/motions/dc_full29.pkl)
DC14 = (
    "dc_Pick_10_n", "dc_Pick_13_n", "dc_Pick_14_n", "dc_Pick_17_n",
    "dc_Button_Press_0_n", "dc_Button_Press_10_n", "dc_Button_Press_11_n", "dc_Button_Press_12_n",
    "dc_Kick_0_n", "dc_Kick_11_n", "dc_Kick_13_n", "dc_Kick_14_n", "dc_Sit_0_n", "dc_Ground_Pick_0_n",
)  # fmt: skip
#: 059 clip subset: one per task family that has 4 clips (press = the project's task, pick, kick = single-leg
#: dynamic balance) plus Sit (the worst-tracked clip, a long quasi-static pose)
TIMESCALE_CLIPS = ("dc_Button_Press_0_n", "dc_Pick_10_n", "dc_Kick_11_n", "dc_Sit_0_n")
TIMESCALE_FACTORS = (1.0, 1.5, 2.0)
#: experiment.md section 3.2, "(R2) F29 +0.035 unlocked" mpjpe_l (mm), one seed, SONIC eval_agent_trl
R2_F29_MPJPE_L_MM = {
    "dc_Pick_10_n": 17.3, "dc_Pick_13_n": 19.6, "dc_Pick_14_n": 15.1, "dc_Pick_17_n": 23.8,
    "dc_Button_Press_0_n": 16.0, "dc_Button_Press_10_n": 20.3, "dc_Button_Press_11_n": 16.7,
    "dc_Button_Press_12_n": 19.5, "dc_Kick_0_n": 22.3, "dc_Kick_11_n": 23.6, "dc_Kick_13_n": 18.9,
    "dc_Kick_14_n": 18.3, "dc_Sit_0_n": 39.7, "dc_Ground_Pick_0_n": 31.4,
}  # fmt: skip
R2_F29_MEAN_MM = 21.6  # experiment.md section 3.1 table, row "R2 F29 (+0.035) unlocked"
FLOOR_MM = 3.0  # 129/100 tolerance floor: band half-width = max(3 mm, 2 sigma)
DIFF_FLAG_MM = 5.0  # 129 acceptance: explain any motion with |delta mpjpe_l| > 5 mm vs the investigation


def group_of(name: str) -> str:
    """Task family of a DC14 clip name.

    Example:
        >>> group_of("dc_Button_Press_12_n"), group_of("dc_Ground_Pick_0_n"), group_of("dc_Pick_10_n")
        ('Button_Press', 'Ground_Pick', 'Pick')
    """
    return name.removeprefix("dc_").rsplit("_", 2)[0]


def reference_from_entry(entry: dict, name: str, *, ground_fix_m: float = 0.035, time_scale: float = 1.0,
                         end_hold_s: float = 2.0) -> dict:  # fmt: skip
    """SONIC motion-lib entry (``dof``, ``root_trans_offset``, ``root_rot`` xyzw, ``fps``) -> the ``reference`` dict
    of ``SonicTracker.reset`` (root quaternion reordered to wxyz).  Same construction as the ``dc14`` stage of
    ``scripts/tracking/validate_tracking.py``; ``time_scale = 1 / slow_down_factor``.

    Example:
        >>> e = {"dof": np.zeros((2, 29)), "root_trans_offset": np.zeros((2, 3)),
        ...      "root_rot": np.tile([0.0, 0.0, 0.0, 1.0], (2, 1)), "fps": 20}
        >>> r = reference_from_entry(e, "clip", time_scale=1 / 1.5)
        >>> r["root_quat"][0].tolist(), r["fps"], r["ground_fix_m"], round(r["time_scale"], 4), r["name"]
        ([1.0, 0.0, 0.0, 0.0], 20.0, 0.035, 0.6667, 'clip')
    """
    return dict(q=np.asarray(entry["dof"], np.float64), root_pos=np.asarray(entry["root_trans_offset"], np.float64),
                root_quat=np.asarray(entry["root_rot"], np.float64)[:, [3, 0, 1, 2]], fps=float(entry["fps"]),
                name=name, ground_fix_m=float(ground_fix_m), end_hold_s=float(end_hold_s),
                time_scale=float(time_scale))  # fmt: skip


def keep_mask(tel: dict, skip_lead_in: bool = True) -> np.ndarray:
    """Frames that count for a metric: inside a segment's real motion (end-hold pad and, by default, lead-in
    excluded) and not terminated.  Mirrors ``agentic_humanoids.tracking.telemetry._keep_mask`` with ``seg=None``
    (a unit test checks the two agree).

    Example:
        >>> tel = dict(segment_id=np.zeros(5, int), ref_idx=np.arange(5), terminated=np.array([0, 0, 0, 0, 1], bool),
        ...            segments=[dict(segment_id=0, n_lead_in=1, n_motion=4)])
        >>> keep_mask(tel).tolist()
        [False, True, True, True, False]
    """
    sid_arr = np.asarray(tel["segment_id"])
    keep = np.zeros(len(sid_arr), dtype=bool)
    for i, sg in enumerate(tel.get("segments", [])):
        sid = sg.get("segment_id", i)
        lo = sg.get("n_lead_in", 0) if skip_lead_in else 0
        hi = sg.get("n_motion", 1 << 30)
        keep |= (sid_arr == sid) & (np.asarray(tel["ref_idx"]) >= lo) & (np.asarray(tel["ref_idx"]) < hi)
    keep &= ~np.asarray(tel["terminated"], dtype=bool)
    return keep


def _rotate_inv(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate ``v`` (..., 3) by the inverse of unit quaternions ``q_wxyz`` (..., 4) (world -> body frame)."""
    q = np.asarray(q_wxyz, np.float64)
    w, u = q[..., :1], -q[..., 1:]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def hand_pelvis_error_mm(tel: dict, side: str = "right") -> float:
    """Mean pelvis-frame hand (``rubber_hand`` palm point) error, mm: the robot hand expressed in the robot pelvis
    frame vs the reference hand in the reference pelvis frame, over the :func:`keep_mask` frames.  This is the T2
    "pelvis-relative hand error" (root drift removed); ``nan`` if no frame qualifies.

    Example:
        >>> T = 3
        >>> tel = dict(segment_id=np.zeros(T, int), ref_idx=np.arange(T), terminated=np.zeros(T, bool),
        ...            segments=[dict(segment_id=0, n_lead_in=0, n_motion=T)],
        ...            robot_root_pos=np.zeros((T, 3)), ref_root_pos=np.zeros((T, 3)),
        ...            robot_root_quat=np.tile([1.0, 0, 0, 0], (T, 1)), ref_root_quat=np.tile([1.0, 0, 0, 0], (T, 1)),
        ...            right_hand_pos=np.tile([0.30, -0.2, 0.1], (T, 1)), ref_right_hand_pos=np.tile([0.32, -0.2, 0.1], (T, 1)))
        >>> round(hand_pelvis_error_mm(tel, "right"), 3)
        20.0
        >>> tel["robot_root_pos"] = np.tile([1.0, 0.0, 0.0], (T, 1)); tel["right_hand_pos"] += [1.0, 0.0, 0.0]
        >>> round(hand_pelvis_error_mm(tel, "right"), 3)     # world drift of the whole robot does not count
        20.0
    """
    k = keep_mask(tel)
    if not k.any():
        return float("nan")
    rob = _rotate_inv(tel["robot_root_quat"][k], tel[f"{side}_hand_pos"][k] - tel["robot_root_pos"][k])
    ref = _rotate_inv(tel["ref_root_quat"][k], tel[f"ref_{side}_hand_pos"][k] - tel["ref_root_pos"][k])
    return float(np.linalg.norm(rob - ref, axis=-1).mean() * 1000.0)


def band(values, floor_mm: float = FLOOR_MM) -> dict:
    """Tolerance band ``mean +- max(floor_mm, 2 sigma)`` (sigma = sample std, ddof=1; 0 for one value).

    Example:
        >>> band([20.0, 21.0, 22.0])                       # sigma = 1 -> 2 sigma = 2 < 3 mm floor
        {'mean': 21.0, 'std': 1.0, 'half_width': 3.0, 'lo': 18.0, 'hi': 24.0, 'n': 3}
        >>> band([18.0, 21.0, 24.0])["half_width"]          # sigma = 3 -> 2 sigma = 6 mm
        6.0
    """
    v = np.asarray([x for x in values if x is not None and math.isfinite(x)], np.float64)
    if v.size == 0:
        return {"mean": None, "std": None, "half_width": None, "lo": None, "hi": None, "n": 0}
    m = float(v.mean())
    s = float(v.std(ddof=1)) if v.size > 1 else 0.0
    h = max(floor_mm, 2.0 * s)
    r = lambda x: round(x, 3)  # noqa: E731
    return {"mean": r(m), "std": r(s), "half_width": r(h), "lo": r(m - h), "hi": r(m + h), "n": int(v.size)}


def load_episodes(path: str | Path) -> list[dict]:
    """Rows of an ``episodes.jsonl`` written by ``run_sonic_baseline.py`` (later rows win for a repeated key).

    Example:
        >>> import tempfile, os
        >>> p = os.path.join(tempfile.mkdtemp(), "e.jsonl")
        >>> _ = open(p, "w").write('{"key": "a", "x": 1}\\n{"key": "a", "x": 2}\\n')
        >>> load_episodes(p)
        [{'key': 'a', 'x': 2}]
    """
    rows: dict[str, dict] = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            rows[r["key"]] = r
    return list(rows.values())


def build_fixture(episodes: list[dict], *, source_run: str, provenance: dict | None = None,
                  negative: list[dict] | None = None) -> dict:  # fmt: skip
    """Fixture dict (``tests/fixtures/baseline_14/metrics.json``) from the ``baseline14`` episodes of one run:
    per motion the per-seed rows and an mpjpe_l band, per group and overall the band of the per-seed means.

    Example:
        >>> eps = [dict(job="baseline14", clip=c, seed=s, success=True, fell=False, status="running",
        ...             mpjpe_l_mm=20.0 + s, mpjpe_g_mm=100.0, hand_pel_r_mm=20.0, hand_pel_l_mm=20.0)
        ...        for c in DC14 for s in (0, 1, 2)]
        >>> fx = build_fixture(eps, source_run="runs/regression/baseline_14/x")
        >>> fx["overall"]["n_motions"], fx["overall"]["success"], fx["overall"]["mpjpe_l_mm"]["mean"]
        (14, '42/42', 21.0)
        >>> fx["motions"]["dc_Kick_0_n"]["mpjpe_l_mm"]["lo"], fx["groups"]["Kick"]["mpjpe_l_mm"]["n"]
        (18.0, 3)
    """
    base = [e for e in episodes if e.get("job") == "baseline14"]
    seeds = sorted({e["seed"] for e in base})
    motions = {}
    for c in DC14:
        rows = sorted((e for e in base if e["clip"] == c), key=lambda e: e["seed"])
        motions[c] = {
            "group": group_of(c),
            "seeds": {str(e["seed"]): {k: e.get(k) for k in ("success", "status", "mpjpe_l_mm", "mpjpe_g_mm",
                                                              "hand_pel_r_mm", "hand_pel_l_mm")} for e in rows},
            "success": f"{sum(bool(e['success']) for e in rows)}/{len(rows)}",
            "mpjpe_l_mm": band([e["mpjpe_l_mm"] for e in rows]),
            "investigation_r2_f29_mm": R2_F29_MPJPE_L_MM[c],
        }  # fmt: skip

    def seed_means(clips) -> list[float]:
        out = []
        for s in seeds:
            v = [e["mpjpe_l_mm"] for e in base if e["seed"] == s and e["clip"] in clips]
            if len(v) == len(clips):
                out.append(float(np.mean(v)))
        return out

    groups = {}
    for g in dict.fromkeys(group_of(c) for c in DC14):
        clips = [c for c in DC14 if group_of(c) == g]
        groups[g] = {"clips": clips, "mpjpe_l_mm": band(seed_means(clips))}
    fx = {
        "schema": "baseline_14_fixture/1",
        "issue": "129 (consumed by 100 part a: tests/regression/test_offline_baseline.py)",
        "source_run": source_run,
        "conditions": {"ground_fix_m": 0.035, "end_hold_s": 2.0, "max_s": 60.0, "time_scale": 1.0,
                       "domain_randomization": False, "use_encoder": "g1", "seeds": seeds,
                       "runtime": "agentic_humanoids.tracking.SonicTracker (reset(seed, reference) per clip)"},
        "tolerance_rule": f"mpjpe_l: mean +- max({FLOOR_MM} mm, 2 sigma over seeds, ddof=1); success: every clip "
                          "must survive (no fall, status running)",
        "motions": motions,
        "groups": groups,
        "overall": {"n_motions": len(DC14), "success": f"{sum(bool(e['success']) for e in base)}/{len(base)}",
                    "mpjpe_l_mm": band(seed_means(list(DC14))),
                    "investigation_r2_f29_mean_mm": R2_F29_MEAN_MM},
        "provenance": provenance or {},
    }  # fmt: skip
    if negative:
        fx["negative_control"] = {
            "mutation": "no_height_fix (ground_fix_m = 0.0, raw DreamControl heights)",
            "n": len(negative), "falls": int(sum(bool(e["fell"]) for e in negative)),
            "success": f"{sum(bool(e['success']) for e in negative)}/{len(negative)}",
            "expected": "the regression check must FAIL on this run",
        }  # fmt: skip
    return fx


def check_run(episodes: list[dict], fixture: dict) -> dict:
    """Compare one fresh run (one seed, any job tag) with the fixture: every clip must survive and lie inside its
    mpjpe_l band, and the 14-clip mean must lie inside the overall band.  Returns ``{"pass": bool, "checks": [...]}``.

    Example:
        >>> eps = [dict(job="baseline14", clip=c, seed=s, success=True, fell=False, status="running",
        ...             mpjpe_l_mm=20.0 + s, mpjpe_g_mm=1.0, hand_pel_r_mm=1.0, hand_pel_l_mm=1.0)
        ...        for c in DC14 for s in (0, 1, 2)]
        >>> fx = build_fixture(eps, source_run="x")
        >>> fresh = [dict(e, mpjpe_l_mm=21.5) for e in eps if e["seed"] == 0]
        >>> check_run(fresh, fx)["pass"]
        True
        >>> bad = [dict(e, success=e["clip"] != "dc_Sit_0_n") for e in fresh]          # one fall
        >>> r = check_run(bad, fx); r["pass"], [c["name"] for c in r["checks"] if not c["ok"]]
        (False, ['dc_Sit_0_n'])
    """
    by = {}
    for e in episodes:
        by.setdefault(e["clip"], []).append(e)
    checks = []
    means = []
    for c in DC14:
        b = fixture["motions"][c]["mpjpe_l_mm"]
        rows = by.get(c, [])
        if not rows:
            checks.append({"name": c, "ok": False, "value": None, "lo": b["lo"], "hi": b["hi"], "reason": "missing"})
            continue
        v = float(np.mean([r["mpjpe_l_mm"] for r in rows]))
        ok_s = all(bool(r["success"]) for r in rows)
        ok_b = b["lo"] <= v <= b["hi"]
        means.append(v)
        why = "" if ok_s and ok_b else ("fell/aborted" if not ok_s else "mpjpe_l outside band")
        checks.append({"name": c, "ok": ok_s and ok_b, "value": round(v, 3), "lo": b["lo"], "hi": b["hi"],
                       "success": ok_s, "reason": why})  # fmt: skip
    ob = fixture["overall"]["mpjpe_l_mm"]
    m = float(np.mean(means)) if len(means) == len(DC14) else float("nan")
    ok_m = math.isfinite(m) and ob["lo"] <= m <= ob["hi"]
    checks.append({"name": "mean_14", "ok": ok_m, "value": round(m, 3) if math.isfinite(m) else None,
                   "lo": ob["lo"], "hi": ob["hi"], "reason": "" if ok_m else "mean outside band or clips missing"})
    return {"pass": all(c["ok"] for c in checks), "checks": checks}


def diff_vs_investigation(fixture: dict) -> str:
    """Markdown per-motion diff of the fixture means against the investigation's R2 F29 numbers (129 step 4);
    rows with ``|delta| > 5 mm`` are flagged.

    Example:
        >>> eps = [dict(job="baseline14", clip=c, seed=0, success=True, fell=False, status="running",
        ...             mpjpe_l_mm=R2_F29_MPJPE_L_MM[c] + 1.0, mpjpe_g_mm=1.0, hand_pel_r_mm=1.0, hand_pel_l_mm=1.0)
        ...        for c in DC14]
        >>> md = diff_vs_investigation(build_fixture(eps, source_run="x"))
        >>> md.splitlines()[2]
        '| dc_Pick_10_n | 17.3 | 18.300 | +1.00 |  |'
    """
    lines = ["| motion | investigation R2 F29 mpjpe_l (mm) | fixture mean (mm) | delta (mm) | flag |",
             "|---|---|---|---|---|"]  # fmt: skip
    for c in DC14:
        mo = fixture["motions"][c]
        m = mo["mpjpe_l_mm"]["mean"]
        d = m - mo["investigation_r2_f29_mm"]
        flag = f"|delta| > {DIFF_FLAG_MM:g} mm" if abs(d) > DIFF_FLAG_MM else ""
        lines.append(f"| {c} | {mo['investigation_r2_f29_mm']} | {m:.3f} | {d:+.2f} | {flag} |")
    o = fixture["overall"]["mpjpe_l_mm"]["mean"]
    lines.append(f"| **mean (14)** | {R2_F29_MEAN_MM} | {o:.3f} | {o - R2_F29_MEAN_MM:+.2f} | |")
    return "\n".join(lines)


def timescale_table(episodes: list[dict]) -> tuple[str, str]:
    """Two markdown tables for 059 from the ``timescale`` episodes: per factor (n, falls, mean mpjpe_l, mean
    pelvis-frame hand errors) and per clip x factor.

    Example:
        >>> eps = [dict(job="timescale", clip=c, factor=f, seed=0, success=True, fell=False, status="running",
        ...             mpjpe_l_mm=20.0 * f, hand_pel_r_mm=10.0, hand_pel_l_mm=12.0, time_s=9.0 * f)
        ...        for c in TIMESCALE_CLIPS for f in TIMESCALE_FACTORS]
        >>> per_factor, per_clip = timescale_table(eps)
        >>> per_factor.splitlines()[3]
        '| 1.5 | 4 | 0 | 4/4 | 30.00 | 10.00 | 12.00 |'
    """
    ts = [e for e in episodes if e.get("job") == "timescale"]
    facs = sorted({e["factor"] for e in ts})
    a = ["| slow_down_factor | clips | falls | survived | mean mpjpe_l (mm) | mean right-hand pelvis-frame err (mm) "
         "| mean left-hand pelvis-frame err (mm) |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    f2 = lambda x: "n/a" if x is None or not math.isfinite(x) else f"{x:.2f}"  # noqa: E731
    def mean(rows: list[dict], k: str) -> float:
        v = [x for x in (e.get(k) for e in rows) if x is not None and math.isfinite(x)]
        return float(np.mean(v)) if v else float("nan")

    for f in facs:
        r = [e for e in ts if e["factor"] == f]
        a.append(f"| {f:g} | {len(r)} | {sum(bool(e['fell']) for e in r)} | {sum(bool(e['success']) for e in r)}/{len(r)} "
                 f"| {f2(mean(r, 'mpjpe_l_mm'))} | {f2(mean(r, 'hand_pel_r_mm'))} | {f2(mean(r, 'hand_pel_l_mm'))} |")  # fmt: skip
    b = ["| clip | " + " | ".join(f"x{f:g} mpjpe_l / R-hand / status" for f in facs) + " |",
         "|---|" + "---|" * len(facs)]  # fmt: skip
    for c in dict.fromkeys(e["clip"] for e in ts):
        cells = []
        for f in facs:
            r = [e for e in ts if e["clip"] == c and e["factor"] == f]
            cells.append("-" if not r else f"{f2(r[0].get('mpjpe_l_mm'))} / {f2(r[0].get('hand_pel_r_mm'))} / {r[0]['status']}")
        b.append(f"| {c} | " + " | ".join(cells) + " |")
    return "\n".join(a), "\n".join(b)


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    """Hex SHA-256 of a file.

    Example:
        >>> import tempfile, os
        >>> p = os.path.join(tempfile.mkdtemp(), "x"); _ = open(p, "wb").write(b"abc")
        >>> sha256_file(p)[:12]
        'ba7816bf8f01'
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def tree_hash(paths: list[str | Path]) -> str:
    """Short SHA-256 over the sorted files (content + relative name) under ``paths`` (``*.py`` and ``*.yaml``),
    recorded as provenance (which tracking / adapter code and config produced a run).

    Example:
        >>> import tempfile, os
        >>> d = tempfile.mkdtemp(); _ = open(os.path.join(d, "a.py"), "w").write("x = 1")
        >>> len(tree_hash([d]))
        16
    """
    h = hashlib.sha256()
    files: list[Path] = []
    for p in map(Path, paths):
        files += [p] if p.is_file() else sorted(q for q in p.rglob("*") if q.suffix in (".py", ".yaml"))
    for q in sorted(files):
        h.update(q.name.encode())
        h.update(q.read_bytes())
    return h.hexdigest()[:16]
