"""scripts/ui/measure_closeup.py helpers (CPU): telemetry lookup of a recorded cell.

Run: .envs/sonic/bin/python -m pytest -q tests/unit/test_measure_closeup.py
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "ui" / "measure_closeup.py"


def _script():
    spec = importlib.util.spec_from_file_location("measure_closeup", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_telemetry_prefers_place_then_pick_and_names_both_when_missing(tmp_path):
    mc = _script()
    with pytest.raises(FileNotFoundError, match="place/telemetry.npz.*pick/telemetry.npz"):
        mc._telemetry(tmp_path)
    (tmp_path / "pick").mkdir()
    np.savez(tmp_path / "pick" / "telemetry.npz", time_s=np.zeros(2), obj_pos=np.zeros((2, 1, 3)),
             attached=np.array([-1, 0]), object_ids=np.array(["cube_red"]))  # fmt: skip
    assert mc._telemetry(tmp_path)["object_ids"] == ["cube_red"]
