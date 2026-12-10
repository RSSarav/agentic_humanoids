"""DreamControl pickle importer (issue 134): DC ``*_n.pkl`` -> CanonicalMotion ``.npz``.

This is the **only** module that touches jax / jaxlie / torch objects (they arrive through the pickle), so the
bulk CLI runs in the **trajgen** env (``.envs/trajgen/bin/python``); everything downstream reads the ``.npz``.
:func:`import_dc_dict` itself is duck-typed numpy and works anywhere once the arrays are numpy.

Per file it: checks lengths (``global_pose`` == ``joints`` == ``global_position``, else
:class:`MotionImportError`); maps 27 -> 29 by name (041); converts the root (wxyz) and grounds it with the
single +0.035 m fix (042); labels phases from the DC hold/blend constants and ``grab_idx``; and **recomputes
the target from FK** of the task effector at ``contact_frame`` (the pkl tag is only recorded for comparison,
never trusted). The importer does not repair data (043 does) but attaches the 043/044 report.

Phases (frames, ``[start, end)``): ``hold [0,10)``, ``blend [10,20)``, ``approach [20, c-20)`` (omitted when
``c-20 <= 20``), ``reach [max(20, c-20), c)``, ``contact [c, c+1)``, ``retract [c+1, T)``.

Known upstream quirks (documented, not "fixed"): ``kick_pos`` is the **right hand**, not a foot; the Pick tag
``grab_pos`` is 21-30 mm from the rubber-hand origin (WRIST_TO_COLLISION offset) while ``hit_pos`` /
``ground_grab_pos`` coincide with it; DC default pose differs from SONIC's (blend: see ``blend.py``).

CLI (trajgen env)::

    JAX_PLATFORMS=cpu .envs/trajgen/bin/python -m agentic_humanoids.adapter.import_dc \\
        submodules/DreamControl/TrajGen/sample/Button_Press_sim2 runs/import_dc/button --task Button_Press

Example:
    >>> import numpy as np
    >>> T = 60
    >>> d = {"global_pose": np.tile([1.0, 0, 0, 0, 0, 0, 0.757], (T, 1)), "joints": np.zeros((T, 27)),
    ...      "global_position": np.zeros((T, 3)), "hit_pos": np.array([0.4, -0.2, 1.0]), "grab_idx": np.int64(45)}
    >>> m = import_dc_dict(d, task="Button_Press")
    >>> m.q.shape, m.contact_frame, [p.name for p in m.phases], round(float(m.root_pos[0, 2]), 3)
    ((60, 29), 45, ['hold', 'blend', 'approach', 'reach', 'contact', 'retract'], 0.792)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from agentic_humanoids.adapter.config import AdapterConfig, load_adapter_config
from agentic_humanoids.adapter.fk import RUBBER_HAND_OFFSET, effector_pos
from agentic_humanoids.adapter.joint_map import DC_JOINT_NAMES, map_27_to_29
from agentic_humanoids.adapter.report import Issue
from agentic_humanoids.adapter.root import convert_root, reground
from agentic_humanoids.adapter.validate import validate
from agentic_humanoids.common.errors import AHError, ErrorCode, make_error
from agentic_humanoids.schemas import CanonicalMotion, Phase, save_npz

__all__ = [
    "FREE_TASK",
    "MotionImportError",
    "to_numpy",
    "load_dc_pkl",
    "task_from_path",
    "import_dc_dict",
    "import_dc_pkl",
    "import_dc_folder",
    "main",
]

IMPORTER_VERSION = "1"
#: importer task of target-free motions (M3 ``free_motion``; ``configs/adapter/adapter.yaml`` ``importer.tasks.Free``)
FREE_TASK = "Free"
_REPO = Path(__file__).resolve().parents[3]


class MotionImportError(AHError):
    """A DC pickle could not be imported. ``ErrorCode.GENERATION_FAILED`` with ``detail.reason``.

    Reasons: ``length_mismatch``, ``missing_key``, ``bad_shape``, ``unknown_task``, ``unreadable``.

    Example:
        >>> e = MotionImportError("length_mismatch", "195 vs 215", lengths={"global_position": 195})
        >>> e.code.value, e.info.detail["reason"]
        ('GENERATION_FAILED', 'length_mismatch')
    """

    def __init__(self, reason: str, message: str, **detail: Any):
        super().__init__(
            make_error(
                ErrorCode.GENERATION_FAILED,
                message,
                stage="adapter.import_dc",
                detail={"reason": reason, **detail},
            )  # fmt: skip
        )


def to_numpy(x: Any) -> np.ndarray:
    """Convert a jaxlie ``SE3`` (-> ``(T,7)`` wxyz_xyz), torch tensor, jax array, scalar or list to numpy.

    Example:
        >>> to_numpy(np.int64(5)).item(), to_numpy([1, 2]).shape
        (5, (2,))
    """
    if hasattr(x, "wxyz_xyz"):
        return np.asarray(x.wxyz_xyz)
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def load_dc_pkl(path: str | os.PathLike) -> dict[str, Any]:
    """Unpickle a DC file with jax pinned to CPU (no GPU is touched) and return a dict of numpy arrays.

    Raises:
        MotionImportError: ``unreadable`` if the file cannot be unpickled.

    Example:
        >>> import pickle, tempfile
        >>> p = os.path.join(tempfile.mkdtemp(), "a.pkl"); pickle.dump({"joints": [[0.0]]}, open(p, "wb"))
        >>> load_dc_pkl(p)["joints"].shape
        (1, 1)
    """
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import pickle

    try:
        with open(path, "rb") as fh:
            raw = pickle.load(fh)
    except Exception as e:
        raise MotionImportError("unreadable", f"cannot unpickle {path}: {e}", path=str(path)) from e
    if not isinstance(raw, dict):
        raise MotionImportError("unreadable", "pickle is not a dict", path=str(path))
    return {k: to_numpy(v) for k, v in raw.items()}


_TASK_RE = re.compile(r"^(?P<task>.+?)_(?P<kind>sim|real)(?P<ver>\d*)$")


def task_from_path(path: str | os.PathLike) -> tuple[str, str]:
    """``(task, kind)`` from the parent folder name: ``.../Pick_sim2/10_n.pkl`` -> ``('Pick', 'sim')``.

    Example:
        >>> task_from_path("TrajGen/sample/Button_Press_sim2/0_n.pkl")
        ('Button_Press', 'sim')
        >>> task_from_path("a/Ground_Pick_Top_real1/3_n.pkl")
        ('Ground_Pick_Top', 'real')
    """
    m = _TASK_RE.match(Path(path).parent.name)
    if not m:
        raise MotionImportError(
            "unknown_task", f"cannot infer task from folder of {path}", path=str(path)
        )
    return m["task"], m["kind"]


_DC_COMMIT: dict[str, str | None] = {}


def _dc_commit() -> str | None:
    if "v" not in _DC_COMMIT:
        try:
            _DC_COMMIT["v"] = subprocess.run(
                ["git", "-C", str(_REPO / "submodules/DreamControl"), "rev-parse", "HEAD"],
                capture_output=True, text=True, timeout=10, check=True,
            ).stdout.strip() or None  # fmt: skip
        except Exception:
            _DC_COMMIT["v"] = None
    return _DC_COMMIT["v"]


def _phases(c: int, t: int, cfg: AdapterConfig) -> list[Phase]:
    ic = cfg.importer
    h, b = ic.hold_frames, ic.blend_frames
    out: list[tuple[str, int, int]] = []
    out.append(("hold", 0, min(h, t)))
    out.append(("blend", h, min(h + b, t)))
    a0 = h + b
    r0 = max(a0, c - ic.approach_lead_frames)
    if r0 > a0:
        out.append(("approach", a0, r0))
    out.append(("reach", r0, c))
    out.append(("contact", c, c + 1))
    out.append(("retract", c + 1, t))
    return [Phase(n, s, e) for n, s, e in out if 0 <= s < e <= t]


def _effector_pos(q29, rp, rq, name: str) -> np.ndarray:
    return effector_pos(q29, rp, rq, name)


def import_dc_dict(
    d: dict[str, Any],
    task: str,
    kind: str = "sim",
    source_path: str | None = None,
    cfg: AdapterConfig | None = None,
    run_validation: bool = True,
) -> CanonicalMotion:
    """Convert one DC trajectory dict (values numpy / torch / jaxlie) into a CanonicalMotion.

    Args:
        d: keys ``global_pose`` (T,7 wxyz_xyz), ``joints`` (T,27), ``global_position`` (T,3), ``grab_idx``
            and the task tag (``hit_pos`` / ``grab_pos`` / ``kick_pos`` / ``sit_pos`` / ...).
        task: task folder prefix (``Button_Press``, ``Pick``, ``Kick``, ``Sit``, ...); see config ``importer.tasks``.
            ``Free`` (:data:`FREE_TASK`, M3) imports a target-free motion: same conversion, the contact frame and
            target are only nominal (``provenance["note"]`` says so).
        kind: ``sim`` or ``real``; ``real`` motions are marked ``provenance.variant = 'stand'``.
        run_validation: attach the 043 + 044 report in ``motion.validation`` (importer never repairs).

    Raises:
        MotionImportError: ``missing_key`` / ``bad_shape`` / ``length_mismatch`` / ``unknown_task``.

    Example:
        >>> T = 50
        >>> d = {"global_pose": np.tile([1.0, 0, 0, 0, 0, 0, 0.757], (T, 1)), "joints": np.zeros((T, 27)),
        ...      "global_position": np.zeros((T, 3)), "hit_pos": np.zeros(3), "grab_idx": 30}
        >>> m = import_dc_dict(d, "Button_Press"); m.end_effector, m.fps, m.provenance["tag_key"]
        ('right_rubber_hand', 20.0, 'hit_pos')
        >>> d["global_position"] = np.zeros((T - 5, 3))                       # length mismatch
        >>> try: import_dc_dict(d, "Button_Press")
        ... except MotionImportError as e: e.info.detail["reason"]
        'length_mismatch'
    """
    cfg = cfg or load_adapter_config()
    spec = cfg.importer.tasks.get(task)
    if spec is None:
        raise MotionImportError(
            "unknown_task", f"task {task!r} not in importer.tasks", known=sorted(cfg.importer.tasks)
        )
    for k in ("global_pose", "joints", "global_position", "grab_idx", spec.tag_key):
        if k not in d:
            raise MotionImportError("missing_key", f"pickle lacks key {k!r}", key=k, keys=sorted(d))
    gp, j27, gpos = (to_numpy(d[k]) for k in ("global_pose", "joints", "global_position"))
    lengths = {"global_pose": len(gp), "joints": len(j27), "global_position": len(gpos)}
    if len(set(lengths.values())) != 1:
        raise MotionImportError("length_mismatch", f"length mismatch {lengths}", lengths=lengths)
    if gp.ndim != 2 or gp.shape[1] != 7 or j27.ndim != 2 or j27.shape[1] != 27:
        raise MotionImportError("bad_shape", "expected global_pose (T,7) and joints (T,27)",
                                shapes={"global_pose": list(gp.shape), "joints": list(j27.shape)})  # fmt: skip
    t = len(gp)
    c = int(to_numpy(d["grab_idx"]))
    c = int(np.clip(c, 0, t - 1))
    tag = to_numpy(d[spec.tag_key]).astype(np.float64).reshape(-1)[:3]

    q29 = map_27_to_29(j27.astype(np.float32), DC_JOINT_NAMES, cfg.waist_fill)
    pos, quat = convert_root(gp.astype(np.float64))
    stand = kind == "real"
    prov = {
        "source": "dreamcontrol",
        "source_path": source_path,
        "dc_commit": _dc_commit(),
        "importer_version": IMPORTER_VERSION,
        "task": task,
        "dc_kind": kind,
        "variant": "stand" if stand else "walk",
        "tag_key": spec.tag_key,
        "tag_value_dc_frame": tag.tolist(),
        "dc_fps": cfg.importer.dc_fps,
        "mapping": "27->29 by name; waist_roll/pitch=" + str(cfg.waist_fill),
    }
    if task == "Kick":
        prov["note"] = "kick_pos tag is the RIGHT HAND (upstream mislabel), not a foot"
    if task == FREE_TASK:
        prov["note"] = ("target-free motion (M3 free_motion): contact_frame, phases and target are nominal (the "
                        "generator's middle frame), not a contact")
    m = CanonicalMotion(
        q=q29, root_pos=pos, root_quat=quat, fps=cfg.importer.dc_fps,
        phases=_phases(c, t, cfg), contact_frame=c, end_effector=spec.effector, provenance=prov,
    )  # fmt: skip
    m = reground(m, cfg=cfg)  # the single +0.035 m height fix (042)
    off = m.provenance["grounded"]["offset_m"]
    # --- target recomputed from FK at the contact frame (never from the tag) ---
    ee_w = _effector_pos(
        m.q[c : c + 1].astype(np.float64),
        m.root_pos[c : c + 1],
        m.root_quat[c : c + 1],
        spec.effector,
    )[0]
    tag_w = tag + np.array(
        [0.0, 0.0, off]
    )  # tag lives in the DC (ankle-on-floor) frame: shift like the root
    r0 = _quat_mat(m.root_quat[0])
    ee_p = r0.T @ (ee_w - m.root_pos[0].astype(np.float64))
    m.target = {
        "world": ee_w.tolist(),
        "pelvis": ee_p.tolist(),  # in the pelvis frame at frame 0 (robot pose at request time)
        "frame_pose_world": {"pos": m.root_pos[0].astype(float).tolist(), "quat_wxyz": m.root_quat[0].astype(float).tolist()},
    }  # fmt: skip
    m.provenance["target_source"] = f"FK({spec.effector}) at contact_frame={c}"
    m.provenance["tag_value_world"] = tag_w.tolist()
    m.provenance["target_tag_error_m"] = float(np.linalg.norm(ee_w - tag_w))
    if spec.effector.endswith("_rubber_hand"):
        side = spec.effector.split("_")[0]
        m.ee_tip_offset_m = tuple(
            float(x) for x in RUBBER_HAND_OFFSET[side]
        )  # in the wrist_yaw_link frame
    if run_validation:
        rep = validate(m, cfg, contact=True)
        err = m.provenance["target_tag_error_m"]
        if err > spec.tag_tol_m:
            rep.add(Issue("TARGET_MISMATCH", "warning", f"FK target differs from pkl tag by {1000 * err:.1f} mm "
                          f"(tolerance {1000 * spec.tag_tol_m:.0f} mm); contact_frame={c} of {t}",
                          value=err, limit=spec.tag_tol_m, frames=[c]))  # fmt: skip
        m.validation = rep.to_dict()
    return m


def _quat_mat(q) -> np.ndarray:
    from agentic_humanoids.frames import quat_to_mat

    return quat_to_mat(np.asarray(q, dtype=np.float64))


def import_dc_pkl(
    path: str | os.PathLike, task: str | None = None, cfg: AdapterConfig | None = None,
    run_validation: bool = True,
) -> CanonicalMotion:  # fmt: skip
    """Load a DC ``*_n.pkl`` (trajgen env) and convert it; ``task`` defaults to the parent-folder prefix.

    Example:
        >>> p = "submodules/DreamControl/TrajGen/sample/Button_Press_sim2/0_n.pkl"   # doctest: +SKIP
        >>> m = import_dc_pkl(p); (m.num_frames, m.contact_frame, m.end_effector)    # doctest: +SKIP
        (215, 103, 'right_rubber_hand')
    """
    t, kind = task_from_path(path)
    d = load_dc_pkl(path)
    return import_dc_dict(d, task or t, kind, str(path), cfg, run_validation)


def import_dc_folder(
    folder: str | os.PathLike, out_dir: str | os.PathLike, task: str | None = None,
    cfg: AdapterConfig | None = None, limit: int | None = None, pattern: str = "*_n.pkl",
) -> list[dict]:  # fmt: skip
    """Bulk-import every ``*_n.pkl`` in ``folder`` to ``out_dir/<name>.npz`` and write ``summary.csv`` + ``summary.json``.

    Failed files are recorded (status = the typed error reason) and never abort the batch.

    Returns:
        Row dicts ``{file, frames, grab_idx, tag_error_mm, penetration_m, validation_passed, status}``.

    Example:
        >>> rows = import_dc_folder("submodules/DreamControl/TrajGen/sample/Sit_sim2", "/tmp/x")  # doctest: +SKIP
        >>> rows[0]["status"]                                                                    # doctest: +SKIP
        'ok'
    """
    folder, out_dir = Path(folder), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = cfg or load_adapter_config()
    files = sorted(folder.glob(pattern), key=lambda p: (len(p.stem), p.stem))
    if limit:
        files = files[:limit]
    rows = []
    for f in files:
        row: dict[str, Any] = {"file": f.name, "frames": None, "grab_idx": None, "tag_error_mm": None,
                               "penetration_m": None, "validation_passed": None, "status": "ok"}  # fmt: skip
        try:
            m = import_dc_pkl(f, task, cfg)
            save_npz(m, out_dir / (f.stem + ".npz"))
            row.update(
                frames=m.num_frames, grab_idx=m.contact_frame,
                tag_error_mm=1000 * m.provenance["target_tag_error_m"],
                penetration_m=m.validation["stats"]["contact"]["penetration_m"],
                validation_passed=m.validation["passed"],
            )  # fmt: skip
        except MotionImportError as e:
            row["status"] = e.info.detail.get("reason", "error")
        except Exception as e:  # noqa: BLE001 - recorded, never silent
            row["status"] = f"error:{type(e).__name__}:{e}"[:120]
        rows.append(row)
    keys = list(rows[0]) if rows else ["file"]
    with open(out_dir / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    (out_dir / "summary.json").write_text(json.dumps(rows, indent=1))
    return rows


def main(argv: list[str] | None = None) -> int:
    """CLI: ``python -m agentic_humanoids.adapter.import_dc <folder> <out_dir> [--task T] [--limit N] [--pattern GLOB]``.

    Example:
        >>> main(["submodules/DreamControl/TrajGen/sample/Sit_sim2", "/tmp/_sit_out"])  # doctest: +SKIP
        runs: 1/1 imported ...; validation passed 0/1
        0
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder")
    ap.add_argument("out_dir")
    ap.add_argument("--task", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument(
        "--pattern",
        default="*_n.pkl",
        help="glob of pickles in the folder (Open_Drawer uses '*.pkl')",
    )
    a = ap.parse_args(argv)
    t0 = time.time()
    rows = import_dc_folder(a.folder, a.out_dir, a.task, limit=a.limit, pattern=a.pattern)
    ok = [r for r in rows if r["status"] == "ok"]
    errs = [r["tag_error_mm"] for r in ok]
    print(f"{a.folder}: {len(ok)}/{len(rows)} imported in {time.time() - t0:.1f}s; "
          f"tag error mm median={np.median(errs) if errs else float('nan'):.2f} "
          f"max={max(errs) if errs else float('nan'):.2f}; validation passed "
          f"{sum(bool(r['validation_passed']) for r in ok)}/{len(ok)}")  # fmt: skip
    return 0 if len(ok) == len(rows) else 2


if __name__ == "__main__":
    sys.exit(main())
