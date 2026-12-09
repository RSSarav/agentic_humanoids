"""API-3 runtime pieces for the real G1: perceiver, agent, robot pose. Thin glue over existing modules.

* :class:`RealTabletopPerceiver` - one head-D435i capture -> ``perception.localize_tabletop`` with the existing HSV
  grounder backend (``perception.interop``) -> ``SceneGraph`` (robot_base frame).
* :func:`agent_registry` / :func:`driver_factory` - the existing agent (``AgentDriver`` + an LLM via ``claude -p`` or the keyword ``MockProvider``) with
  only the configured skill enabled, for any object class, with extra trigger words.
* :class:`RealRobot` - the ``sim`` slot of :class:`~agentic_humanoids.orchestrator.execute_instruction.InstructionRuntime`:
  the captured pelvis pose (feet-anchored world) and a ``hold`` that does nothing (the robot is not driven here).
* :func:`rewrite_instruction` - maps object words ("thing", "cube") onto the class the scene graph uses.

Example:
    >>> from agentic_humanoids.real.capture import synthetic_capture
    >>> from agentic_humanoids.real.config import load_real_config
    >>> cfg = load_real_config()
    >>> p = RealTabletopPerceiver(synthetic_capture((0.32, -0.15, 0.95)), cfg)
    >>> o = p.perceive().objects[0]
    >>> o.object_id, o.class_name, [round(v, 2) for v in o.centroid]
    ('box_1', 'box', [0.37, -0.15, 0.95])
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Any

from agentic_humanoids.frames import Pose
from agentic_humanoids.real.capture import Capture, frame_from_capture
from agentic_humanoids.real.config import RealConfig
from agentic_humanoids.schemas import SceneGraph

__all__ = ["RealTabletopPerceiver", "RealRobot", "agent_registry", "driver_factory", "rewrite_instruction",
           "perception_overrides", "colour_parts", "union_grounder"]


def colour_parts(colour: str) -> list[str]:
    """``"red+orange"`` -> ``["red", "orange"]`` (a config colour may join hue bins with ``+``).

    Example:
        >>> colour_parts("red+orange"), colour_parts("red")
        (['red', 'orange'], ['red'])
    """
    return [c.strip() for c in colour.split("+") if c.strip()]


def union_grounder(cfg: RealConfig) -> Any:
    """The interop ``HsvGrounder`` (same thresholds as planning) where a class colour ``"a+b"`` masks hue bins a OR b.

    For an object on the border of two ``perception.color`` hue bins (the lab's orange spirit level: median hue 15 deg,
    where "red" ends and "orange" starts), one bin sees only part of it; the union sees all of it. The class is looked
    up by its first colour, which then expands to the union.

    Example:
        >>> import numpy as np
        >>> from agentic_humanoids.real.config import load_real_config
        >>> cfg = load_real_config(overrides={"perception": {"objects": {"box": "red+orange"}}})
        >>> rgb = np.full((60, 80, 3), 120, np.uint8); rgb[20:40, 30:40] = (230, 40, 20); rgb[20:40, 40:50] = (240, 110, 20)
        >>> d = union_grounder(cfg).ground(rgb, "box"); len(d), int(d[0].mask.sum())
        (1, 400)
    """
    from agentic_humanoids.perception.interop.config import load_interop_config
    from agentic_humanoids.perception.interop.grounders import HsvGrounder

    union = {colour_parts(c)[0]: colour_parts(c) for c in cfg.perception.objects.values()}

    class _Union(HsvGrounder):
        def color_mask(self, rgb, color):  # type: ignore[override]
            m = None
            for c in union.get(color, [color]):
                mc = HsvGrounder.color_mask(self, rgb, c)
                m = mc if m is None else (m | mc)
            return m

    h = load_interop_config(list(cfg.perception.interop_overrides)).hsv
    return _Union({k: colour_parts(v)[0] for k, v in cfg.perception.objects.items()}, h.min_sat, h.min_val, h.open_px,
                  h.close_px, h.min_area_px, h.max_detections, h.shrink_px)  # fmt: skip


def perception_overrides(cfg: RealConfig) -> list[str]:
    """Dotted overrides for ``configs/perception.yaml``: the config's list plus the measured box size.

    ``localize_tabletop`` looks object metadata up by id, then by class (``box`` -> the sim's ``box_blue`` entry), so
    the real box's size is written onto that entry.

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> perception_overrides(load_real_config())[-1]
        'objects.box_blue.extents=[0.1, 0.1, 0.1]'
    """
    ext = ", ".join(f"{float(v):g}" for v in cfg.perception.box_extents_m)
    return [*cfg.perception.overrides, f"objects.box_blue.extents=[{ext}]"]


class RealTabletopPerceiver:
    """Scene graph from one real capture (no simulator state is used).

    Attributes after :meth:`perceive`: ``last_result`` (``TabletopResult``: table plane, per-object ``GraspTarget``),
    ``frame`` (the ``PerceptionFrame``), ``pc`` (perception config), ``last_frame`` (rgb + depth for ``observation.npz``).

    Example:
        >>> from agentic_humanoids.real.capture import synthetic_capture
        >>> from agentic_humanoids.real.config import load_real_config
        >>> p = RealTabletopPerceiver(synthetic_capture((0.30, -0.22, 0.90)), load_real_config()); g = p.perceive()
        >>> round(p.last_result.table.height_m, 3), p.tier.split(":")[0]
        (0.85, 'real')
    """

    tier = "real: head D435i RGB-D + HSV colour grounder + tabletop rules (perception.localize_tabletop)"

    def __init__(self, capture: Capture, cfg: RealConfig) -> None:
        from agentic_humanoids.perception.config import load_perception_config
        from agentic_humanoids.perception.interop.config import load_interop_config

        self.capture, self.cfg = capture, cfg
        self.frame = frame_from_capture(capture, cfg)
        self.pc = load_perception_config(perception_overrides(cfg))
        self.ic = load_interop_config(list(cfg.perception.interop_overrides))
        self.last_result: Any = None
        self.last_frame: dict[str, Any] = {}
        self.reach: dict[str, dict[str, Any]] = {}  # object_id -> API-1 reachability of its press (walk.enabled)

    def perceive(self) -> SceneGraph:
        """Run ``localize_tabletop`` on the capture and return its scene graph (robot_base frame).

        Example:
            >>> from agentic_humanoids.real.capture import synthetic_capture
            >>> from agentic_humanoids.real.config import load_real_config
            >>> RealTabletopPerceiver(synthetic_capture(), load_real_config()).perceive().ids()
            ['box_1']
        """
        from agentic_humanoids.perception.interop.backend import GrounderBackend
        from agentic_humanoids.perception.localize_tabletop import localize_tabletop

        res = localize_tabletop(self.frame, self.pc, GrounderBackend(self.pc, union_grounder(self.cfg), self.ic))
        # Name each object by the colour it was searched for when its measured median hue is one of those bins (a
        # red-orange object measured "orange" stays "red" for the agent, whose keyword parser knows red, not orange).
        objs = []
        for o in res.scene_graph.objects:
            parts = colour_parts(self.cfg.perception.objects.get(o.class_name, ""))
            objs.append(o.model_copy(update={"color_name": parts[0]}) if parts and o.color_name in parts else o)
        res.scene_graph = res.scene_graph.model_copy(update={"objects": objs})
        self.last_result = res
        if self.cfg.walk.enabled:  # the agent walks first when the press target is out of reach
            res.scene_graph = res.scene_graph.model_copy(update={"objects": [self._with_reach(o) for o in objs]})
        self.last_frame = {"rgb": self.frame.obs.rgb, "depth": self.frame.obs.depth}
        return self.last_result.scene_graph


    def _with_reach(self, obj: Any) -> Any:
        """``obj`` with ``reachable`` = API-1's stand reachability of the hand target the press would aim at (None if
        that check is unavailable); the verdict is kept in ``self.reach[object_id]``."""
        from agentic_humanoids.real.executor import press_geometry

        tgt = self.last_result.targets.get(obj.object_id)
        if tgt is None:
            return obj
        r = press_reachability(press_geometry(self, tgt, self.cfg)["hand_target"], self.cfg)
        self.reach[obj.object_id] = r
        ok = None if r.get("reason") == "skipped" else bool(r.get("reachable"))
        m = r.get("margin_m")
        if ok and isinstance(m, (int, float)) and m < self.cfg.walk.min_reach_margin_m:  # only just in reach: walk closer
            ok = False
            self.reach[obj.object_id] = {**r, "reachable": False, "reason": f"margin {m:.3f} m < walk.min_reach_margin_m"}
        return obj.model_copy(update={"reachable": ok})


def press_reachability(hand_target: Any, cfg: RealConfig) -> dict[str, Any]:
    """API-1's reachability verdict (``motiongen.api.request_reachability``) for a press at ``hand_target`` (motion frame).

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> cfg = load_real_config()
        >>> press_reachability([0.30, -0.15, 1.0], cfg)["reachable"], press_reachability([0.80, -0.15, 1.0], cfg)["reachable"]
        (True, False)
    """
    from agentic_humanoids.motiongen.api import request_reachability
    from agentic_humanoids.motiongen.config import load_config
    from agentic_humanoids.schemas import MotionRequest

    req = MotionRequest(skill_id=cfg.agent.skill_id, target={"position": [float(v) for v in hand_target], "frame": "robot_base",
                        "frame_pose_world": {"pos": [0.0, 0.0, 0.0], "quat_wxyz": [1.0, 0.0, 0.0, 0.0]}})  # fmt: skip
    try:
        return request_reachability(req, load_config(dict(cfg.executor.motiongen_overrides)))
    except Exception as e:  # noqa: BLE001 - reachability unknown: the agent then does not walk on its own
        return {"reachable": None, "reason": "skipped", "detail": f"{type(e).__name__}: {e}"}


class RealRobot:
    """``InstructionRuntime.sim`` for the real robot: the pose at capture time; nothing is commanded.

    Example:
        >>> from agentic_humanoids.real.capture import synthetic_capture, frame_from_capture
        >>> from agentic_humanoids.real.config import load_real_config
        >>> r = RealRobot(frame_from_capture(synthetic_capture(), load_real_config()).robot.pelvis_w)
        >>> round(float(r.pelvis_pose().pos[2]), 3), r.hold(0.5, name="settle").name
        (0.778, 'settle')
    """

    def __init__(self, pelvis_w: Pose) -> None:
        self._pelvis = pelvis_w

    def pelvis_pose(self) -> Pose:
        """Pelvis pose in the feet-anchored world at capture time.

        Example:
            >>> RealRobot(Pose([0, 0, 0.78])).pelvis_pose().pos.tolist()
            [0.0, 0.0, 0.78]
        """
        return self._pelvis

    def hold(self, seconds: float, name: str = "hold") -> Any:
        """No-op (the planner never drives the robot); returns an empty segment result.

        Example:
            >>> RealRobot(Pose()).hold(1.0).steps
            0
        """
        from agentic_humanoids.orchestrator.runtime import SegmentResult

        return SegmentResult(name, info={"real_robot": "not driven by the planner"})


def agent_registry(cfg: RealConfig) -> Any:
    """The agent registry with only ``cfg.agent.skill_id`` (and ``walk_to`` if ``cfg.walk.enabled``) enabled, for any
    object class, plus ``cfg.agent.aliases``.

    Other skills stay known (so "pick up the box" is reported infeasible, not misread).

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> reg = agent_registry(load_real_config(overrides={"walk": {"enabled": True}}))
        >>> reg.enabled_ids(), reg.get("press_button_stand").accepts_classes, "touch" in reg.get("press_button_stand").aliases
        (['press_button_stand', 'walk_to'], ('*',), True)
        >>> agent_registry(load_real_config(overrides={"walk": {"enabled": False}})).enabled_ids()
        ['press_button_stand']
    """
    from agentic_humanoids.agent.semantics import AgentRegistry, load_agent_registry

    base = load_agent_registry("p0")
    sid = cfg.agent.skill_id
    skills = {k: replace(s, agent_enabled=False) for k, s in base.skills.items()}
    s = base.get(sid)
    skills[sid] = replace(s, agent_enabled=True, accepts_classes=("*",),
                          aliases=tuple(dict.fromkeys([*s.aliases, *cfg.agent.aliases])))  # fmt: skip
    if cfg.walk.enabled:
        w = cfg.walk.skill_id
        skills[w] = replace(base.get(w), agent_enabled=True, accepts_classes=("*",))
    return AgentRegistry(skills, "p0", base.source, base.version, list(base.warnings))


def driver_factory(cfg: RealConfig):
    """``AgentCallConfig -> AgentDriver`` for ``InstructionRuntime.driver_factory``.

    ``cfg.agent.provider``: ``claude_code`` (LLM via headless ``claude -p``, keyword fallback; ``real.claude_agent``) or
    ``mock`` (keyword parser). The provider is also ``driver_factory(cfg).provider`` (its ``last_info`` says who decided).

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> drv = driver_factory(load_real_config(overrides={"agent": {"provider": "mock"}, "walk": {"enabled": False}}))(None)
        >>> drv.provider.name, drv.registry.enabled_ids()
        ('mock', ['press_button_stand'])
    """
    from agentic_humanoids.agent import AgentDriver
    from agentic_humanoids.agent.llm.mock import MockProvider

    reg = agent_registry(cfg)
    mock = MockProvider.from_registry(reg)
    provider: Any = mock
    if cfg.agent.provider == "claude_code":
        from agentic_humanoids.real.claude_agent import ClaudeCodeProvider

        a = cfg.agent
        provider = ClaudeCodeProvider(a.claude_command, a.claude_model, a.claude_timeout_s, reg.enabled_ids(), fallback=mock)

    def make(_agent_cfg: Any) -> Any:
        return AgentDriver(provider, registry=reg)

    make.provider = provider  # type: ignore[attr-defined]
    return make


def rewrite_instruction(text: str, cfg: RealConfig, class_name: str = "box") -> str:
    """Replace object words (``cfg.perception.object_words``) by ``class_name`` when the class is not named.

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> cfg = load_real_config()
        >>> rewrite_instruction("touch the orange thing", cfg), rewrite_instruction("tap the box", cfg)
        ('touch the orange box', 'tap the box')
    """
    if re.search(rf"\b{re.escape(class_name)}\b", text, re.I) or not cfg.perception.object_words:
        return text
    pat = r"\b(" + "|".join(re.escape(w) for w in cfg.perception.object_words) + r")\b"
    return re.sub(pat, class_name, text, count=1, flags=re.I)
