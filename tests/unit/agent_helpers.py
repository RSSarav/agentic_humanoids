"""Shared helpers for the agent unit tests (not a test module)."""

from __future__ import annotations

from agentic_humanoids.agent.config import load_agent_config
from agentic_humanoids.agent.semantics import load_agent_registry
from agentic_humanoids.schemas import SceneGraph


def obj(oid, cls, xyz, color=None, reachable=True, visible=1.0):
    d = {"object_id": oid, "class": cls, "centroid": list(xyz), "extents": [0.1, 0.1, 0.1],
         "distance_m": float(sum(v * v for v in xyz) ** 0.5), "bearing_deg": 0.0, "reachable": reachable,
         "visible_fraction": visible}  # fmt: skip
    if color:
        d["color_name"] = color
    return d


def scene(*objs) -> SceneGraph:
    return SceneGraph.model_validate({"stamp_s": 0.0, "objects": list(objs)})


CFG = load_agent_config()
P0 = load_agent_registry("p0")
ALL = load_agent_registry("all_skills")
