"""Adapter importer task ``Free`` (M3 free_motion): a target-free motion imports like any DC task, nominal contact."""

from __future__ import annotations

import numpy as np

from agentic_humanoids.adapter.config import load_adapter_config
from agentic_humanoids.adapter.import_dc import FREE_TASK, import_dc_dict


def _dict(T: int = 60) -> dict:
    return {"global_pose": np.tile([1.0, 0, 0, 0, 0, 0, 0.757], (T, 1)), "joints": np.zeros((T, 27)),
            "global_position": np.zeros((T, 3)), "hit_pos": np.zeros(3), "grab_idx": T // 2}


def test_free_task_is_configured_in_yaml_and_defaults():
    cfg = load_adapter_config()
    assert FREE_TASK == "Free"
    assert cfg.importer.tasks["Free"].tag_key == "hit_pos"
    assert cfg.importer.tasks["Free"].effector == "right_rubber_hand"


def test_free_import_marks_the_target_nominal():
    m = import_dc_dict(_dict(), FREE_TASK, kind="sim", run_validation=True)
    assert m.provenance["task"] == "Free"
    assert "nominal" in m.provenance["note"]
    assert m.contact_frame == 30
    assert m.q.shape == (60, 29)
    # the single +0.035 m ground fix is applied (as for every DC task)
    assert np.isclose(m.provenance["grounded"]["offset_m"], 0.035)
    assert m.validation is not None
