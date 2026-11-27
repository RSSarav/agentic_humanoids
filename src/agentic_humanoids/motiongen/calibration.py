"""Hint -> robot-hand calibration (issue 031.2): fit, cross-validate, invert, and the opt-in loader switch. Pure numpy.

Convention (the ``file`` profile of :mod:`agentic_humanoids.motiongen.hint_frame`): ``robot_hand = A @ hint + b`` in
robot_base axes (x forward, y left, z up, metres, sole at z = 0); ``hint`` is the OmniControl wrist hint expressed in robot
axes (``hint_robot = ROT_MAT @ hint_hml``); the hint for a desired hand position is ``A^-1 (target - b)``.

Models (:data:`MODELS`, fewest parameters first):

* ``offset``: ``A = I`` (3 parameters);
* ``height_affine``: ``A = diag(1, 1, a)`` (4; the provisional M2A files use it);
* ``per_axis``: ``A = diag(ax, ay, az)`` (6);
* ``affine``: full 3x3 ``A`` + ``b`` (12);
* ``height_quadratic`` (diagnostic only, not invertible as A/b): per-axis x/y, ``z = a hz + c hz^2 + bz``; used to test
  whether the height map bends (saturates) inside the grid.

Cross-validation is by hint point (leave-one-hint-out, never by seed or candidate), so a hint's samples never sit in both
the training and the test fold.

Loader switch: the 031.2 calibration set lives in ONE file (``configs/motiongen/hint_calibration.yaml``, section
``maps.<key>``) and is ON by default only for ``press_button`` (the walk-up: ``motiongen.yaml``
``hint_frame.per_skill.press_button`` names its map; :func:`default_keys` lists the keys the default configs read).
Every other key is opt-in: :func:`calibration_overrides` returns the config overrides that point the button skills
(``motiongen.yaml`` ``hint_frame.per_skill``) and the pick profiles (``pick.yaml`` ``hint_frame``) at it through the
``file`` profile + ``calibration_key``; :func:`with_calibration` wraps warm models so ``generate_motion`` uses it.
Re-fitting a default key changes live generation at once, and the config hash covers ``motiongen.yaml``, not the set
file's bytes: clear that skill's cache entries after a re-fit.
The engines alone do not change what ``generate_motion`` hashes, so also pass ``cfg=calibration_cfg()``: then the
result's ``provenance.config_hash`` and the ``cache_first`` cache key differ from the default map's::

    res = generate_motion(req, models=with_calibration(models), cfg=calibration_cfg())

``bank_only`` requests serve the motion bank, which was built with the default maps, whatever the switch says.

Example:
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> H = rng.uniform([0.3, -0.3, 1.0], [0.5, 0.0, 1.6], size=(40, 3))
    >>> P = H @ np.diag([1.0, 1.0, 0.4]).T + [-0.1, -0.03, 0.55]
    >>> m = fit_map(H, P, "height_affine")
    >>> np.round(np.diag(m.A), 3).tolist(), np.round(m.b, 3).tolist()
    ([1.0, 1.0, 0.4], [-0.1, -0.03, 0.55])
    >>> np.round(m.invert([0.3, -0.15, 1.0]), 3).tolist()       # hint that puts the hand at the target
    [0.4, -0.12, 1.125]
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

__all__ = ["MODELS", "N_PARAMS", "DEFAULT_SET", "SLOTS", "CalibMap", "fit_map", "group_cv_errors", "error_stats",
           "check_map", "select_model", "hint_stats", "load_calibration_set", "calibration_map",
           "calibration_overrides", "calibration_cfg", "with_calibration", "write_calibration_set", "default_keys"]

MODELS = ("offset", "height_affine", "per_axis", "affine")
N_PARAMS = {"offset": 3, "height_affine": 4, "per_axis": 6, "affine": 12, "height_quadratic": 7}
#: the 031.2 calibration set (one file, all skills); a key is used only where a config names it (by default:
#: ``press_button``, see :func:`default_keys`)
DEFAULT_SET = "configs/motiongen/hint_calibration.yaml"
#: calibration key -> (config it plugs into, slot): ``motiongen`` = ``hint_frame.per_skill.<slot>`` of motiongen.yaml,
#: ``pick`` = ``hint_frame.<slot>`` (a generation profile) of pick.yaml
SLOTS = {"press_button_stand": ("motiongen", "press_button_stand"), "press_button": ("motiongen", "press_button"),
         "pick:side_stand": ("pick", "side_stand"), "pick:side_approach": ("pick", "side_approach"),
         "pick:top_stand": ("pick", "top_stand"), "pick:ground": ("pick", "ground")}


@dataclass
class CalibMap:
    """``robot_hand = A @ hint + b`` (+ ``c * hint_z**2`` on z for the diagnostic ``height_quadratic`` model).

    Example:
        >>> m = CalibMap("offset", np.eye(3), np.array([0.0, 0.0, -0.2]))
        >>> m.predict([[0.4, -0.1, 1.2]]).round(3).tolist(), m.invert([0.4, -0.1, 1.0]).round(3).tolist()
        ([[0.4, -0.1, 1.0]], [0.4, -0.1, 1.2])
    """

    model: str
    A: np.ndarray
    b: np.ndarray
    c: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)

    def predict(self, H: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
        """Hand positions (N, 3) for hints (N, 3) (robot axes).

        Example:
            >>> CalibMap("per_axis", np.diag([1, 1, 0.5]), np.zeros(3)).predict([[1.0, 2.0, 2.0]]).tolist()
            [[1.0, 2.0, 1.0]]
        """
        H = np.atleast_2d(np.asarray(H, dtype=float))
        out = H @ np.asarray(self.A, float).T + np.asarray(self.b, float)
        if self.c:
            out[:, 2] += self.c * H[:, 2] ** 2
        return out

    def invert(self, target: Sequence[float]) -> np.ndarray:
        """The hint (3,) whose predicted hand is ``target`` (affine models only).

        Example:
            >>> CalibMap("per_axis", np.diag([1, 1, 0.5]), np.array([0, 0, 0.4])).invert([0.3, -0.1, 1.0]).tolist()
            [0.3, -0.1, 1.2]
        """
        if self.c:
            raise ValueError("height_quadratic is a diagnostic model and has no A/b inverse")
        return np.linalg.solve(np.asarray(self.A, float), np.asarray(target, float) - np.asarray(self.b, float))

    def to_dict(self) -> dict[str, Any]:
        """``{"model", "A", "b", **meta}`` (JSON/YAML friendly; the ``file`` profile reads ``A`` and ``b``).

        Example:
            >>> CalibMap("offset", np.eye(3), np.array([0.1, 0.0, -0.2])).to_dict()["b"]
            [0.1, 0.0, -0.2]
        """
        d = {"model": self.model, "A": [[round(float(v), 5) for v in row] for row in np.asarray(self.A, float)],
             "b": [round(float(v), 5) for v in np.asarray(self.b, float)]}
        if self.c:
            d["c_z2"] = round(float(self.c), 5)
        d.update(self.meta)
        return d


def fit_map(H: np.ndarray, P: np.ndarray, model: str) -> CalibMap:
    """Least-squares fit of ``P ~ f(H)`` for one of :data:`MODELS` (or ``height_quadratic``).

    Args:
        H: (N, 3) hints, robot axes. P: (N, 3) measured hand positions, robot_base.
        model: model name.

    Example:
        >>> H = np.array([[0.4, -0.1, 1.0], [0.5, -0.2, 1.2], [0.3, 0.0, 1.4], [0.45, -0.3, 1.1]])
        >>> m = fit_map(H, H + [0.05, 0.0, -0.2], "offset"); np.round(m.b, 3).tolist()
        [0.05, 0.0, -0.2]
        >>> m = fit_map(H, H @ np.diag([0.9, 1.1, 0.5]).T + [0.0, 0.0, 0.3], "per_axis"); np.round(np.diag(m.A), 3).tolist()
        [0.9, 1.1, 0.5]
    """
    H = np.asarray(H, dtype=float).reshape(-1, 3)
    P = np.asarray(P, dtype=float).reshape(-1, 3)
    if len(H) != len(P) or len(H) == 0:
        raise ValueError(f"need matching non-empty H, P (got {len(H)}, {len(P)})")
    if model == "offset":
        return CalibMap(model, np.eye(3), (P - H).mean(0))
    if model == "height_affine":
        bxy = (P[:, :2] - H[:, :2]).mean(0)
        (a, bz), *_ = np.linalg.lstsq(np.c_[H[:, 2], np.ones(len(H))], P[:, 2], rcond=None)
        return CalibMap(model, np.diag([1.0, 1.0, float(a)]), np.array([bxy[0], bxy[1], bz]))
    if model in ("per_axis", "height_quadratic"):
        A, b = np.zeros((3, 3)), np.zeros(3)
        c = 0.0
        for k in range(3):
            if model == "height_quadratic" and k == 2:
                (a, cc, bk), *_ = np.linalg.lstsq(np.c_[H[:, 2], H[:, 2] ** 2, np.ones(len(H))], P[:, 2], rcond=None)
                A[2, 2], b[2], c = a, bk, float(cc)
            else:
                (a, bk), *_ = np.linalg.lstsq(np.c_[H[:, k], np.ones(len(H))], P[:, k], rcond=None)
                A[k, k], b[k] = a, bk
        return CalibMap(model, A, b, c=c)
    if model == "affine":
        W, *_ = np.linalg.lstsq(np.c_[H, np.ones(len(H))], P, rcond=None)
        return CalibMap(model, W[:3].T.copy(), W[3].copy())
    raise ValueError(f"unknown calibration model {model!r} (known: {MODELS + ('height_quadratic',)})")


def group_cv_errors(H: np.ndarray, P: np.ndarray, groups: Sequence[Any], model: str) -> dict[str, np.ndarray]:
    """Leave-one-group-out (group = hint point) errors.

    Returns ``{"sample": (N,) |pred - P| per sample, "group_mean": (G,) |pred - mean(P_g)| per held-out group}``; the
    second excludes the per-sample scatter (it is the calibration bias a user would see on average).

    Example:
        >>> H = np.repeat(np.array([[0.4, -0.1, 1.0], [0.5, -0.2, 1.2], [0.3, 0.0, 1.4]]), 2, axis=0)
        >>> e = group_cv_errors(H, H + [0.0, 0.0, -0.2], [0, 0, 1, 1, 2, 2], "offset")
        >>> float(e["sample"].max()) < 1e-12, e["group_mean"].shape
        (True, (3,))
    """
    H = np.asarray(H, float)
    P = np.asarray(P, float)
    g = np.asarray([str(x) for x in groups])
    keys = list(dict.fromkeys(g.tolist()))
    se = np.full(len(H), np.nan)
    ge = np.full(len(keys), np.nan)
    for j, k in enumerate(keys):
        test = g == k
        train = ~test
        if len(set(g[train].tolist())) < 2:
            continue
        m = fit_map(H[train], P[train], model)
        pred = m.predict(H[test])
        se[test] = np.linalg.norm(pred - P[test], axis=1)
        ge[j] = float(np.linalg.norm(pred.mean(0) - P[test].mean(0)))
    return {"sample": se, "group_mean": ge}


def error_stats(e: Iterable[float]) -> dict[str, float | int | None]:
    """``{n, mean, median, rms, p90, max}`` of finite values (metres), rounded to 0.1 mm.

    Example:
        >>> error_stats([0.01, 0.02, 0.03, float("nan")])["median"], error_stats([])["n"]
        (0.02, 0)
    """
    a = np.asarray([v for v in e if v is not None and np.isfinite(v)], dtype=float)
    if a.size == 0:
        return {"n": 0, "mean": None, "median": None, "rms": None, "p90": None, "max": None}
    r = lambda v: round(float(v), 4)  # noqa: E731
    return {"n": int(a.size), "mean": r(a.mean()), "median": r(np.median(a)), "rms": r(np.sqrt((a ** 2).mean())),
            "p90": r(np.quantile(a, 0.9)), "max": r(a.max())}


def check_map(m: CalibMap, *, min_slope: float = 0.2, max_slope: float = 2.0, max_cond: float = 10.0) -> list[str]:
    """Reasons why a map is not usable as an inverse (empty list = usable): non-invertible, negative determinant,
    a diagonal slope outside ``[min_slope, max_slope]`` (inverts to implausible hints), condition number above
    ``max_cond``, or a non-affine (diagnostic) model.

    Example:
        >>> check_map(CalibMap("per_axis", np.diag([1.0, 1.0, 0.37]), np.zeros(3)))
        []
        >>> check_map(CalibMap("affine", np.diag([0.1, 1.0, 1.0]), np.zeros(3)))
        ['slope_x 0.100 outside [0.2, 2.0]', 'cond 10.0 >= 10.0']
    """
    out = []
    if m.c:
        out.append("not_affine")
    A = np.asarray(m.A, float)
    det = float(np.linalg.det(A))
    if det <= 0:
        out.append(f"det {det:.3g} <= 0")
        return out
    for k, ax in enumerate("xyz"):
        if not (min_slope <= A[k, k] <= max_slope):
            out.append(f"slope_{ax} {A[k, k]:.3f} outside [{min_slope}, {max_slope}]")
    cond = float(np.linalg.cond(A))
    if cond >= max_cond:
        out.append(f"cond {cond:.1f} >= {max_cond}")
    return out


def select_model(cv: dict[str, dict[str, Any]], usable: dict[str, list[str]], tie_m: float = 0.005) -> str | None:
    """Pick the model with the lowest leave-one-hint-out mean error among usable ones; a model with fewer parameters wins
    when it is within ``tie_m`` of the best (so off-diagonal terms must earn their place).

    Args:
        cv: ``{model: {"sample": error_stats(...)}}``; usable: ``{model: check_map(...)}``.

    Example:
        >>> cv = {"offset": {"sample": {"mean": 0.10}}, "height_affine": {"sample": {"mean": 0.062}},
        ...       "per_axis": {"sample": {"mean": 0.060}}, "affine": {"sample": {"mean": 0.05}}}
        >>> select_model(cv, {"offset": [], "height_affine": [], "per_axis": [], "affine": ["slope_x 0.1"]})
        'height_affine'
    """
    ok = [m for m in MODELS if m in cv and not usable.get(m) and cv[m]["sample"]["mean"] is not None]
    if not ok:
        return None
    best = min(cv[m]["sample"]["mean"] for m in ok)
    for m in ok:  # MODELS is ordered by parameter count
        if cv[m]["sample"]["mean"] <= best + tie_m:
            return m
    return None


def hint_stats(H: np.ndarray, P: np.ndarray, groups: Sequence[Any], seeds: Sequence[int]) -> dict[str, Any]:
    """Spread of the hand position per hint point: per-sample 3D sd around the hint's mean hand, and the sd of the
    per-seed mean hands (seed-to-seed variation); medians over hint points.

    Example:
        >>> H = np.zeros((4, 3)); P = np.array([[0, 0, 0], [0.02, 0, 0], [0, 0, 0], [0.02, 0, 0]], float)
        >>> s = hint_stats(H, P, [0, 0, 0, 0], [0, 0, 1, 1]); s["sample_sd_3d_median_m"], s["seed_sd_3d_median_m"]
        (0.01, 0.0)
    """
    H = np.asarray(H, float)
    P = np.asarray(P, float)
    g = np.asarray([str(x) for x in groups])
    s = np.asarray(seeds)
    sd, sdd = [], []
    for k in dict.fromkeys(g.tolist()):
        m = g == k
        sd.append(float(np.sqrt(((P[m] - P[m].mean(0)) ** 2).sum(1).mean())))
        means = [P[m & (s == q)].mean(0) for q in sorted(set(s[m].tolist()))]
        if len(means) >= 2:
            mm = np.array(means)
            sdd.append(float(np.sqrt(((mm - mm.mean(0)) ** 2).sum(1).mean())))
    return {"n_hints": len(sd), "sample_sd_3d_median_m": round(float(np.median(sd)), 4) if sd else None,
            "seed_sd_3d_median_m": round(float(np.median(sdd)), 4) if sdd else None}


# --------------------------------------------------------------------------------------------------- calibration set
def _resolve(path: str | Path) -> Path:
    from .config import resolve_path

    return resolve_path(path)


def load_calibration_set(path: str | Path = DEFAULT_SET) -> dict[str, Any]:
    """Read and check a calibration-set YAML (``maps.<key>.{A (3x3), b (3)}``, keys from :data:`SLOTS`).

    Example:
        >>> import tempfile, os
        >>> p = os.path.join(tempfile.mkdtemp(), "cal.yaml")
        >>> write_calibration_set(p, {"press_button_stand": CalibMap("offset", np.eye(3), np.array([0.0, 0.0, -0.2]))})
        >>> load_calibration_set(p)["maps"]["press_button_stand"]["b"]
        [0.0, 0.0, -0.2]
    """
    import yaml

    with open(_resolve(path)) as f:
        d = yaml.safe_load(f) or {}
    for k, m in (d.get("maps") or {}).items():
        if k not in SLOTS:
            raise ValueError(f"{path}: unknown calibration key {k!r} (known: {sorted(SLOTS)})")
        A, b = np.asarray(m["A"], float), np.asarray(m["b"], float)
        if A.shape != (3, 3) or b.shape != (3,) or not (np.all(np.isfinite(A)) and np.all(np.isfinite(b))):
            raise ValueError(f"{path}: maps.{k} needs finite A (3x3) and b (3)")
        if abs(np.linalg.det(A)) < 1e-6:
            raise ValueError(f"{path}: maps.{k}.A is singular")
        clip = m.get("hint_clip")
        if clip is not None:
            lo, hi = np.asarray(clip["lo"], float), np.asarray(clip["hi"], float)
            if lo.shape != (3,) or hi.shape != (3,) or np.any(lo > hi):
                raise ValueError(f"{path}: maps.{k}.hint_clip needs lo (3) <= hi (3)")
    return d


def calibration_map(key: str, path: str | Path = DEFAULT_SET) -> CalibMap:
    """One map of the set as a :class:`CalibMap`.

    Example:
        >>> import tempfile, os
        >>> p = os.path.join(tempfile.mkdtemp(), "cal.yaml")
        >>> write_calibration_set(p, {"pick:ground": CalibMap("offset", np.eye(3), np.array([0.03, 0.0, 0.2]))})
        >>> calibration_map("pick:ground", p).invert([0.7, -0.15, 0.3]).round(3).tolist()
        [0.67, -0.15, 0.1]
    """
    m = load_calibration_set(path)["maps"][key]
    return CalibMap(m.get("model", "affine"), np.asarray(m["A"], float), np.asarray(m["b"], float))


def calibration_overrides(path: str | Path = DEFAULT_SET, keys: Iterable[str] | None = None) -> dict[str, dict]:
    """Config overrides that switch the hint maps to the calibration set (the opt-in loader switch; defaults unchanged).

    Returns ``{"motiongen": <override for motiongen.config.load_config / ButtonEngine>, "pick": <override for
    pick.config.load_pick_config>}``; each map uses the ``file`` profile with ``calibration_key`` (only the keys present
    in the file, or ``keys``).

    Example:
        >>> import tempfile, os
        >>> p = os.path.join(tempfile.mkdtemp(), "cal.yaml")
        >>> write_calibration_set(p, {"press_button_stand": CalibMap("offset", np.eye(3), np.zeros(3)),
        ...                           "pick:ground": CalibMap("offset", np.eye(3), np.zeros(3))})
        >>> o = calibration_overrides(p)
        >>> o["motiongen"]["hint_frame"]["per_skill"]["press_button_stand"]["calibration_key"], sorted(o["pick"]["hint_frame"])
        ('press_button_stand', ['ground'])
    """
    d = load_calibration_set(path)
    present = list((d.get("maps") or {}).keys())
    want = [k for k in (keys if keys is not None else present) if k in present]
    ps = str(path)
    mg: dict[str, Any] = {}
    pk: dict[str, Any] = {}
    for k in want:
        where, slot = SLOTS[k]
        entry = {"profile": "file", "calibration_file": ps, "calibration_key": k}
        (mg.setdefault("per_skill", {}) if where == "motiongen" else pk)[slot] = entry
    return {"motiongen": {"hint_frame": mg} if mg else {}, "pick": {"hint_frame": pk} if pk else {}}


def default_keys(path: str | Path = DEFAULT_SET, cfg: dict | None = None,
                 pcfg: dict | None = None) -> dict[str, list[str]]:
    """Which maps of the set the DEFAULT configs read: ``{key: [config entries that name it]}``.

    An entry counts when its effective map (the global ``hint_frame`` keys plus the entry) is ``profile: file`` with
    this ``calibration_file`` and a ``calibration_key``; entries are ``motiongen.yaml`` ``hint_frame`` /
    ``hint_frame.per_skill.<skill>`` and ``pick.yaml`` ``hint_frame.<profile>``. Re-fitting such a key
    (``calib_study.py --stages fit --write``) changes live generation at once; the config hash does not cover the set
    file's bytes, so that skill's cache entries must be cleared after a re-fit. ``cfg`` / ``pcfg`` replace the loaded
    ``motiongen.yaml`` / ``pick.yaml`` (tests).

    Example:
        >>> default_keys()                      # the walk-up map is the default; every other key is opt-in
        {'press_button': ['motiongen.yaml hint_frame.per_skill.press_button']}
        >>> default_keys(cfg={"hint_frame": {"profile": "identity"}}, pcfg={"hint_frame": {}})
        {}
    """
    from .config import load_config
    from .pick.config import load_pick_config

    want = Path(_resolve(path)).resolve()
    hf = dict((load_config() if cfg is None else cfg).get("hint_frame") or {})
    per = hf.pop("per_skill", None) or {}
    pick = (load_pick_config() if pcfg is None else pcfg).get("hint_frame") or {}
    entries = [("motiongen.yaml hint_frame", hf)]
    entries += [(f"motiongen.yaml hint_frame.per_skill.{s}", {**hf, **(e or {})}) for s, e in per.items()]
    entries += [(f"pick.yaml hint_frame.{p}", {**hf, **(e or {})}) for p, e in pick.items() if isinstance(e, dict)]
    out: dict[str, list[str]] = {}
    for where, e in entries:
        key, f = e.get("calibration_key"), e.get("calibration_file")
        if e.get("profile") == "file" and key and f and Path(_resolve(f)).resolve() == want:
            out.setdefault(str(key), []).append(where)
    return out


def calibration_cfg(path: str | Path = DEFAULT_SET, keys: Iterable[str] | None = None) -> dict[str, Any]:
    """The ``cfg`` to pass to ``generate_motion`` next to :func:`with_calibration`, so that switched requests are told
    apart by their provenance ``config_hash`` and get their own ``cache_first`` entries.

    It is the motiongen part of :func:`calibration_overrides` (the button ``hint_frame.per_skill`` entries) plus a
    ``hint_calibration`` block ``{file, keys, sha256}`` (sha256 of the set file's bytes). The block is what changes the
    hash of pick requests: their hash covers the default ``pick.yaml``, not the pick engine of :func:`with_calibration`.
    Nothing reads the block; generation itself is unchanged (the hint maps live in the engines).

    Example:
        >>> import tempfile, os
        >>> from agentic_humanoids.motiongen.api import config_hash
        >>> from agentic_humanoids.motiongen.config import load_config
        >>> from agentic_humanoids.motiongen.pick.config import pick_motiongen_cfg
        >>> p = os.path.join(tempfile.mkdtemp(), "cal.yaml")
        >>> write_calibration_set(p, {"press_button": CalibMap("offset", np.eye(3), np.zeros(3)),
        ...                           "pick:ground": CalibMap("offset", np.eye(3), np.zeros(3))})
        >>> c = calibration_cfg(p)
        >>> c["hint_calibration"]["keys"], c["hint_frame"]["per_skill"]["press_button"]["calibration_key"]
        (['press_button', 'pick:ground'], 'press_button')
        >>> config_hash(load_config(c)) != config_hash(load_config())                      # button requests
        True
        >>> config_hash(pick_motiongen_cfg(load_config(c))) != config_hash(pick_motiongen_cfg())   # pick requests
        True
    """
    import hashlib

    d = load_calibration_set(path)
    present = list((d.get("maps") or {}).keys())
    want = [k for k in (keys if keys is not None else present) if k in present]
    out = copy.deepcopy(calibration_overrides(path, want)["motiongen"])
    out["hint_calibration"] = {"file": str(path), "keys": want,
                               "sha256": hashlib.sha256(Path(_resolve(path)).read_bytes()).hexdigest()[:16]}
    return out


def with_calibration(models: Any, path: str | Path = DEFAULT_SET, keys: Iterable[str] | None = None) -> Any:
    """Warm models whose engines use the calibration set (sampler and retargeter are SHARED with ``models``, nothing
    is reloaded). Pass the result to ``generate_motion(req, models=..., cfg=calibration_cfg(path, keys))``; ``models``
    itself is not changed. Without that ``cfg`` the result carries the DEFAULT config hash and a ``cache_first``
    request reads and writes the default map's cache entries (see :func:`calibration_cfg`).

    Example (CPU, with stand-ins for the GPU parts)::

        m2 = with_calibration(load_models())              # GPU: same sampler/retargeter objects
        m2.engine.sampler is models.engine.sampler         # True
        res = generate_motion(req, models=m2, cfg=calibration_cfg())
    """
    from .api import LoadedModels
    from .config import load_config
    from .pick.config import load_pick_config
    from .pick.pipeline import PickEngine

    ov = calibration_overrides(path, keys)
    eng = _shared_button_engine(models.engine, ov["motiongen"] or None)
    peng = PickEngine(base=eng, cfg=load_config(ov["motiongen"] or None), pcfg=load_pick_config(ov["pick"] or None))
    return LoadedModels(engine=eng, load_s=getattr(models, "load_s", 0.0),
                        determinism=copy.deepcopy(getattr(models, "determinism", {})), pick_engine=peng)


def _shared_button_engine(base: Any, overrides: dict | None) -> Any:
    """A button engine with ``load_config(overrides)`` that shares ``base``'s warm sampler and retargeter (a real
    ``ButtonEngine``), or a shallow copy with the new ``cfg`` (engine-like CPU stand-ins).

    Example:
        >>> from agentic_humanoids.motiongen.pipelines.button import ButtonEngine
        >>> stub = object(); b = ButtonEngine(sampler=stub)
        >>> e = _shared_button_engine(b, {"sampler": {"cfg_scale": 3.0}}); e.sampler is stub, e.cfg["sampler"]["cfg_scale"]
        (True, 3.0)
    """
    from .config import load_config
    from .pipelines.button import ButtonEngine

    if isinstance(base, ButtonEngine):
        eng = ButtonEngine(overrides, sampler=base.sampler)
        eng._retargeter = base._retargeter
        return eng
    eng = copy.copy(base)
    eng.cfg = load_config(overrides)
    return eng


def write_calibration_set(path: str | Path, maps: dict[str, CalibMap | dict], header: str = "",
                          extra: dict[str, Any] | None = None) -> None:
    """Write a calibration-set YAML: ``# header`` lines, then ``version``, ``convention``, ``extra`` keys, ``maps``.

    Example:
        >>> import tempfile, os
        >>> p = os.path.join(tempfile.mkdtemp(), "cal.yaml")
        >>> write_calibration_set(p, {"press_button": CalibMap("offset", np.eye(3), np.array([0.08, 0.01, -0.17]))},
        ...                       header="test", extra={"study": {"k": 4}})
        >>> open(p).read().splitlines()[0], load_calibration_set(p)["study"]
        ('# test', {'k': 4})
    """
    import yaml

    for k in maps:
        if k not in SLOTS:
            raise ValueError(f"unknown calibration key {k!r} (known: {sorted(SLOTS)})")
    doc: dict[str, Any] = {"version": 1, "convention": "robot_hand = A @ hint + b; robot_base axes (x forward, y left, "
                           "z up, sole at z=0); hint in robot axes (ROT_MAT @ hml); hint for a target = A^-1 (target - b)"}
    doc.update(extra or {})
    doc["maps"] = {k: (v.to_dict() if isinstance(v, CalibMap) else dict(v)) for k, v in maps.items()}
    head = "".join(f"# {line}\n" if line else "#\n" for line in header.splitlines()) if header else ""
    Path(_resolve(path)).write_text(head + yaml.safe_dump(doc, sort_keys=False, default_flow_style=None, width=120))
