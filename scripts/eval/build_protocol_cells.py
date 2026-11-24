#!/usr/bin/env python
"""Build the explicit benchmark cell lists (issue 084 step 2; protocol amendment 2) from the issue-037 reachability model.

* ``configs/experiments/cells_button_v1.yaml`` (pre-registered grid): every (z, y, depth) cell with its 037
  ``is_reachable`` verdict (reachable / reason / margin / arm), plus named selections (``reachable``,
  ``reachable_primary`` = the reachable cells at the primary depth 0.30 m, ``smoke``, ``smoke5``, ``tiny``).
* ``configs/experiments/cells_button_v2.yaml`` (amendment 2, used by the M4 headline profiles): the same 70 cells
  classified with API-2's own workspace query (``agentic_humanoids.eval.grid.classify_cell``: ``button_reachability``
  incl. its 2 cm press-depth check, stand and walk-up stances, stand margin >= 0.02 m), plus selections ``reachable``,
  ``reachable_right`` (right-hand cells only), ``reachable_primary`` (+ ``_right``), ``smoke`` / ``smoke_right`` (10
  cells), ``smoke5``, ``tiny``. Cells outside the set stay listed with ``reachable: false`` and their reason.

Both files are part of the protocol bundle: regenerating them changes the protocol hash, so any change after the first
result must be a recorded amendment (084 / 117 rules).

Env: ``.envs/sonic/bin/python`` (numpy + scipy + the orchestrator config; no GPU).

Usage:
    .envs/sonic/bin/python scripts/eval/build_protocol_cells.py            # writes both YAML files, prints the counts
    .envs/sonic/bin/python scripts/eval/build_protocol_cells.py --check    # exit 1 if a file is out of date

Sample output (counts lines):
    v1: 70 total, 35 reachable ({'0.30': 21, '0.35': 14}), smoke 10, smoke5 5, tiny 2
    v2: 70 total, 22 reachable ({'0.30': 14, '0.35': 8}), right-hand 14, smoke 10, smoke_right 10, smoke5 5, tiny 2
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from agentic_humanoids.eval.grid import STANCE_MARGIN_M, classify_cell, spread  # noqa: E402
from agentic_humanoids.motiongen.ik.workspace import asset_path, is_reachable  # noqa: E402

OUT = ROOT / "configs" / "experiments" / "cells_button_v1.yaml"
OUT_V2 = ROOT / "configs" / "experiments" / "cells_button_v2.yaml"
Z = (0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5)  # proposal heights 1.0-1.5 plus 0.9 (the reachable set starts at ~0.9 m)
Y = (-0.4, -0.2, 0.0, 0.2, 0.4)  # proposal lateral grid
DEPTH = (0.30, 0.35)  # standoff depths (x in robot_base) with the largest 037 reachable area at the proposal heights
PRIMARY_DEPTH = 0.30


def cell_id(z: float, y: float, d: float) -> str:
    """Cell id ``z{z}_y{y:+}_d{d}``.

    Example:
        >>> cell_id(1.0, -0.2, 0.3), cell_id(1.1, 0.0, 0.35)
        ('z1.00_y-0.20_d0.30', 'z1.10_y+0.00_d0.35')
    """
    return f"z{z:.2f}_y{y:+.2f}_d{d:.2f}"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.exists() else "missing"


_spread = spread


def build() -> dict:
    """Evaluate every grid cell with ``is_reachable`` (robot_base, auto arm, joint margin from configs/motiongen/ik.yaml).

    Example:
        >>> d = build(); d["counts"]["total"]          # doctest: +SKIP
        70
    """
    cells = []
    for d in DEPTH:
        for z in Z:
            for y in Y:
                r = is_reachable([d, y, z], "robot_base", "auto")
                cells.append({"id": cell_id(z, y, d), "z": float(z), "y": float(y), "depth": float(d), "hand": r.arm,
                              "reachable": bool(r.reachable), "reason": r.reason, "margin_m": round(float(r.margin_m), 4)})  # fmt: skip
    reach = [c["id"] for c in cells if c["reachable"]]
    prim = [c["id"] for c in cells if c["reachable"] and abs(c["depth"] - PRIMARY_DEPTH) < 1e-9]
    prim_sorted = sorted(prim, key=lambda i: next((c["z"], c["y"]) for c in cells if c["id"] == i))
    smoke = _spread(prim_sorted, 10)
    sel = {"reachable": reach, "reachable_primary": prim, "smoke": smoke, "smoke5": _spread(smoke, 5), "tiny": _spread(smoke, 2)}
    src = {
        "module": "agentic_humanoids.motiongen.ik.workspace.is_reachable (issue 037)",
        "frame": "robot_base (x fwd, y left, z up, floor z=0)",
        "arm_rule": "auto: right hand for y <= 0, mirrored left hand for y > 0",
        "waist_yaw": "fixed",
        "margin_m": 0.0,
        "assets_sha256_16": {a: _sha(asset_path(a)) for a in ("right", "left")},
    }
    n_d = {f"{d:.2f}": sum(1 for c in cells if c["reachable"] and abs(c["depth"] - d) < 1e-9) for d in DEPTH}
    return {"config_version": 1, "grid_id": "button_v1", "source": src,
            "axes": {"z": list(Z), "y": list(Y), "depth": list(DEPTH), "primary_depth": PRIMARY_DEPTH},
            "counts": {"total": len(cells), "reachable": len(reach), "reachable_by_depth": n_d,
                       "out_of_workspace": len(cells) - len(reach)},
            "cells": cells, "selections": sel}  # fmt: skip


def build_v2(stance_margin_m: float = STANCE_MARGIN_M) -> dict:
    """Grid v2 (amendment 2): every cell classified with API-2's workspace query (:func:`agentic_humanoids.eval.grid.classify_cell`).

    Example:
        >>> d = build_v2(); d["counts"]["reachable"], d["counts"]["reachable_right"]      # doctest: +SKIP
        (22, 14)
    """
    from agentic_humanoids.eval.protocol import load_protocol
    from agentic_humanoids.motiongen.ik.config import default_config
    from agentic_humanoids.orchestrator.config import load_orchestrator_config

    fs = load_protocol().fixed_settings
    ocfg = load_orchestrator_config()
    cells = []
    for d in DEPTH:
        for z in Z:
            for y in Y:
                v = classify_cell(z, y, d, fs, ocfg, stance_margin_m)
                cells.append({"id": cell_id(z, y, d), "z": float(z), "y": float(y), "depth": float(d), "hand": v["hand"],
                              "reachable": v["reachable"], "reason": v["reason"], "margin_m": v["margin_m"],
                              "walkup_margin_m": v["walkup_margin_m"]})  # fmt: skip
    order = sorted((c for c in cells if c["reachable"]), key=lambda c: (c["z"], c["y"], c["depth"]))
    reach = [c["id"] for c in cells if c["reachable"]]
    right = [c["id"] for c in cells if c["reachable"] and c["hand"] == "right"]
    prim = [c["id"] for c in cells if c["reachable"] and abs(c["depth"] - PRIMARY_DEPTH) < 1e-9]
    smoke = _spread([c["id"] for c in order], 10)
    smoke_r = _spread([c["id"] for c in order if c["hand"] == "right"], 10)
    sel = {"reachable": reach, "reachable_right": right, "reachable_primary": prim,
           "reachable_primary_right": [i for i in prim if i in right], "smoke": smoke, "smoke_right": smoke_r,
           "smoke5": _spread(smoke_r, 5), "tiny": _spread(smoke_r, 2)}  # fmt: skip
    b = default_config().benchmark
    src = {
        "module": "agentic_humanoids.eval.grid.classify_cell = API-2's orchestrator.regrounding.workspace_verdict "
                  "(motiongen.ik.reachable_set.button_reachability) for the stand and walk-up stances",
        "frame": "robot_base of the nominal spawn (x fwd, y left, z up, floor z=0); cell = 037 rubber_hand (palm) point",
        "arm_rule": "auto: right hand for y <= 0, mirrored left hand for y > 0",
        "button_face_offset_m": float(fs.get("button_face_offset_m", 0.0)), "walkup_extra_m": float(fs.get("walkup_extra_m", 0.0)),
        "palm_to_patch_m": float(ocfg.reach.palm_to_patch_m), "penetration_m": float(ocfg.press.penetration_m),
        "standoff_xy": [float(v) for v in ocfg.approach.standoff_xy],
        "press_depth_m": float(b.press_depth_m), "spatial_margin_m": float(b.spatial_margin_m),
        "stance_margin_m": float(stance_margin_m),
        "assets_sha256_16": {a: _sha(asset_path(a)) for a in ("right", "left")},
    }  # fmt: skip
    n_d = {f"{d:.2f}": sum(1 for c in cells if c["reachable"] and abs(c["depth"] - d) < 1e-9) for d in DEPTH}
    reasons: dict[str, int] = {}
    for c in cells:
        if not c["reachable"]:
            reasons[c["reason"]] = reasons.get(c["reason"], 0) + 1
    return {"config_version": 1, "grid_id": "button_v2", "source": src,
            "axes": {"z": list(Z), "y": list(Y), "depth": list(DEPTH), "primary_depth": PRIMARY_DEPTH},
            "counts": {"total": len(cells), "reachable": len(reach), "reachable_right": len(right), "reachable_by_depth": n_d,
                       "out_of_workspace": len(cells) - len(reach), "out_of_workspace_by_reason": dict(sorted(reasons.items()))},
            "cells": cells, "selections": sel}  # fmt: skip


HEADER_V2 = """# GENERATED by scripts/eval/build_protocol_cells.py (protocol amendment 2). Do not edit by hand.
# Cells classified with API-2's own workspace query (button_reachability incl. the 2 cm press-depth check, stand and
# walk-up stances, stand margin >= source.stance_margin_m), so API-2 does not refuse a benchmark cell as out_of_workspace.
# Part of the protocol bundle (configs/experiments/protocol_v1.yaml, profiles with cells_file: this file).
# Cells outside the set stay listed (reachable: false, reason) and are reported as "out of workspace", never as failures.
"""


HEADER = """# GENERATED by scripts/eval/build_protocol_cells.py from the issue-037 reachability model. Do not edit by hand.
# Part of the frozen protocol bundle (configs/experiments/protocol_v1.yaml): regenerating it changes the protocol hash,
# so after the first experiment result any change must be a recorded amendment (issue 084/117 rules).
# Unreachable cells stay in the list (reachable: false) and are reported as "out of workspace", never as failures.
"""


def main(argv: list[str] | None = None) -> int:
    """CLI: write (or ``--check``) the cell file.

    Example:
        >>> main(["--check"])          # doctest: +SKIP
        0
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="exit 1 if a file on disk differs from a fresh build")
    ap.add_argument("--out", default=str(OUT), help="grid v1 output")
    ap.add_argument("--out-v2", default=str(OUT_V2), help="grid v2 output (amendment 2)")
    a = ap.parse_args(argv)
    rc = 0
    for tag, d, header, out in (("v1", build(), HEADER, Path(a.out)), ("v2", build_v2(), HEADER_V2, Path(a.out_v2))):
        text = header + yaml.safe_dump(d, sort_keys=False, default_flow_style=None, width=140)
        c, s = d["counts"], d["selections"]
        extra = (f"right-hand {c['reachable_right']}, smoke {len(s['smoke'])}, smoke_right {len(s['smoke_right'])}" if tag == "v2"
                 else f"smoke {len(s['smoke'])}")  # fmt: skip
        print(f"{tag}: {c['total']} total, {c['reachable']} reachable ({c['reachable_by_depth']}), {extra}, "
              f"smoke5 {len(s['smoke5'])}, tiny {len(s['tiny'])}")  # fmt: skip
        if a.check:
            same = out.exists() and out.read_text() == text
            print(f"{tag}: " + ("up to date" if same else "OUT OF DATE"))
            rc = rc if same else 1
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text)
        print(f"wrote {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
