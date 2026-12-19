"""R7 Text2Motion / AutoTAMP pre-execution feasibility: cheap geometric checks BEFORE a motion is generated, so an
impossible request costs milliseconds and a structured reason instead of a generation and a refused export.

For a reach / place: the C1 stance band (R5 Being-0, :func:`~agentic_humanoids.taskloop.interfaces.stance_check`),
API-1's own reachability gate on the DreamControl aim point (``motiongen.api.request_reachability``, the 037 workspace
map; ``feasibility.check_workspace``), and a static IK of the Inspire palm point to the palm goal from the pose the
controller holds (``feasibility.ik_tol_m``, solution inside the joint limits minus ``ik.joint_margin_rad``). For explore
moves the ``explore`` caps (:meth:`ExploreMove.check`); for walks the walk cap and what the walk backend can do. With a
measured state: joints inside their hard limits and the IMU tilt under ``monitors.tilt_deg``.

Example:
    >>> from agentic_humanoids.taskloop.config import TaskloopConfig
    >>> from agentic_humanoids.taskloop.interfaces import DCMotionSpec, ExploreMove
    >>> from agentic_humanoids.taskloop.motion.config import load_motion_config
    >>> from agentic_humanoids.taskloop.motion.export import PoseTracker
    >>> held, cfg, mc = PoseTracker.controller_default().held, TaskloopConfig(), load_motion_config()
    >>> ok = DCMotionSpec(text="reach the bottle", kind="reach", target_rb=(0.35, -0.15, 0.85), hand="right", standoff_m=0.06)
    >>> r = check_feasibility(ok, held, cfg, mc); r.ok, r.ik_solvable, r.stance_ok
    (True, True, True)
    >>> far = ok.model_copy(update={"target_rb": (0.9, -0.15, 0.85)})
    >>> r = check_feasibility(far, held, cfg, mc); r.ok, r.stance_ok, r.ik_solvable, r.reasons[0]
    (False, False, False, 'stance: x 0.9 m outside [0.25, 0.55]')
    >>> check_feasibility(DCMotionSpec(text="x", kind="explore", explore=ExploreMove(kind="back", magnitude=0.8)), held, cfg, mc).reasons
    ['explore: back 0.8 m exceeds max_step_m 0.5']
"""

from __future__ import annotations

import numpy as np

from agentic_humanoids.taskloop.config import TaskloopConfig
from agentic_humanoids.taskloop.interfaces import DCMotionSpec, FeasibilityReport, RobotStateObs, stance_check
from agentic_humanoids.taskloop.motion.config import MotionTrackConfig
from agentic_humanoids.taskloop.motion.export import HeldPose
from agentic_humanoids.taskloop.motion.request import plan_request

__all__ = ["check_feasibility", "palm_goal_pelvis", "ground_reach_limits"]


def palm_goal_pelvis(palm_goal_rb, held: HeldPose) -> np.ndarray:
    """A ``robot_base`` point in the pelvis frame of the held pose (pelvis placed from the feet).

    Example:
        >>> from agentic_humanoids.taskloop.motion.export import PoseTracker
        >>> [round(float(x), 2) for x in palm_goal_pelvis((0.3, 0.0, 0.757), PoseTracker.controller_default().held)]
        [0.3, 0.0, 0.0]
    """
    from agentic_humanoids.frames import quat_to_mat
    from agentic_humanoids.real.capture import pelvis_pose_from_state

    pel = pelvis_pose_from_state(np.asarray(held.q, float), [1.0, 0.0, 0.0, 0.0])[0].pos
    R = quat_to_mat(np.asarray(held.root_quat, float))
    return R.T @ (np.asarray(palm_goal_rb, float) - np.asarray(pel, float))


def ground_reach_limits(spec: DCMotionSpec, mc: MotionTrackConfig) -> list[str]:
    """Why a ``ground_reach`` grasp point cannot be reached (empty: within the MEASURED limits of
    ``ground_reach.min/max_grasp_z_m``, ``min/max_forward_m``, ``min/max_lateral_m``; lateral = how far the point is to
    the reaching hand's side: -y for the right hand, +y for the left, whose clip is the mirror image).

    Example:
        >>> mc = MotionTrackConfig()
        >>> ground_reach_limits(DCMotionSpec(text="x", kind="ground_reach", target_rb=(0.40, -0.15, 0.33), hand="right"), mc)
        []
        >>> ground_reach_limits(DCMotionSpec(text="x", kind="ground_reach", target_rb=(0.40, 0.15, 0.05), hand="left"), mc)[0][:44]
        'ground_reach: grasp z 0.05 m below min_grasp'
        >>> ground_reach_limits(DCMotionSpec(text="x", kind="ground_reach", target_rb=(0.40, 0.15, 0.33), hand="right"), mc)[0][:52]
        'ground_reach: grasp point 0.15 m to the left of the '
    """
    g = mc.ground_reach
    goal = spec.goal_rb()
    if goal is None:
        return ["ground_reach needs target_rb (the planned grasp point)"]
    x, y, z = goal
    hand = spec.hand or g.arm
    side = -y if hand == "right" else y
    out = []
    if z < g.min_grasp_z_m:
        out.append(f"ground_reach: grasp z {z:.2f} m below min_grasp_z_m {g.min_grasp_z_m:g} (the planted crouch does not reach "
                   "lower: a lower object needs a support at least that high)")  # fmt: skip
    if z > g.max_grasp_z_m:
        out.append(f"ground_reach: grasp z {z:.2f} m above max_grasp_z_m {g.max_grasp_z_m:g} (a standing reach)")
    if not g.min_forward_m <= x <= g.max_forward_m:
        out.append(f"ground_reach: grasp x {x:.2f} m outside [{g.min_forward_m:g}, {g.max_forward_m:g}] (walk first)")
    if not g.min_lateral_m <= side <= g.max_lateral_m:
        where = f"{-side:.2f} m to the {'left' if hand == 'right' else 'right'} of the" if side < 0 else f"{side:.2f} m to the {hand} of the"
        out.append(f"ground_reach: grasp point {where} robot's middle, outside [{g.min_lateral_m:g}, {g.max_lateral_m:g}] m on the "
                   f"{hand} hand's side (step sideways or use the other hand)")  # fmt: skip
    return out


def check_feasibility(spec: DCMotionSpec, held: HeldPose, cfg: TaskloopConfig, mc: MotionTrackConfig,
                      state: RobotStateObs | None = None) -> FeasibilityReport:  # fmt: skip
    """The :class:`FeasibilityReport` of ``spec`` from the held pose (module docstring). Never raises.

    Example: see the module docstring.
    """
    reasons: list[str] = []
    reachable = ik_ok = limits_ok = stance_ok = True
    if state is not None:
        from agentic_humanoids.motiongen.ik.arm_chain import joint_limits

        lo, hi = joint_limits()
        q = np.asarray(state.q, float)
        bad = np.where((q < lo - 1e-3) | (q > hi + 1e-3))[0]
        if len(bad):
            limits_ok = False
            reasons.append(f"measured joints outside their limits: {bad.tolist()}")
        if state.tilt_deg() > cfg.monitors.tilt_deg:
            stance_ok = False
            reasons.append(f"robot tilted {state.tilt_deg():.1f} deg > {cfg.monitors.tilt_deg:g}")
    if spec.explore is not None:
        reasons += [f"explore: {m}" for m in spec.explore.check(cfg)]
        reachable = reachable and not spec.explore.check(cfg)
    if spec.walk is not None:
        d = spec.walk.distance_m()
        if d > cfg.explore.max_walk_m:
            reachable = False
            reasons.append(f"walk {d:.2f} m > explore.max_walk_m {cfg.explore.max_walk_m:g}")
        if mc.walk.backend == "planner" and abs(spec.walk.dyaw_deg) > 0:
            reachable = False
            reasons.append("walk.backend planner cannot turn: use a DreamControl turn (walk.backend dreamcontrol)")
    if spec.kind == "ground_reach":
        reasons += ground_reach_limits(spec, mc)
        reachable = reachable and not reasons
    if spec.kind in ("reach", "place"):
        goal = spec.goal_rb()
        if goal is None:
            return FeasibilityReport(ok=False, reachable=False, reasons=reasons + [f"{spec.kind} needs target_rb"])
        st = stance_check(goal, cfg)
        if st:
            stance_ok = False
            reasons += [f"stance: {m}" for m in st]
        try:
            plan = plan_request(spec, mc)
        except Exception as e:  # noqa: BLE001 - a bad spec is a reason, never an exception across the boundary
            return FeasibilityReport(ok=False, reachable=False, reasons=reasons + [f"request: {type(e).__name__}: {e}"[:300]])
        if mc.feasibility.check_workspace:
            try:
                from agentic_humanoids.motiongen.api import request_reachability

                rr = request_reachability(plan.request)
                if not rr.get("reachable", True):
                    reachable = False
                    reasons.append(f"workspace: aim {[round(x, 3) for x in plan.aim_rb]} {rr.get('reason')} for the "
                                   f"{rr.get('arm')} arm ({plan.skill_id})")  # fmt: skip
            except Exception as e:  # noqa: BLE001 - AHError from routing: reported, not raised
                reachable = False
                reasons.append(f"workspace: {type(e).__name__}: {e}"[:300])
        from agentic_humanoids.taskloop.motion.ik import static_palm_ik

        tgt = palm_goal_pelvis(plan.palm_goal_rb, held)
        _, res, inside = static_palm_ik(held.q, tgt, plan.hand, mc, cfg.generation.ik.hand_model)
        if res > mc.feasibility.ik_tol_m:
            ik_ok = False
            reasons.append(f"IK: {plan.hand} palm misses the goal by {res * 100:.1f} cm (> {mc.feasibility.ik_tol_m * 100:g} cm)")
        elif not inside:
            limits_ok = False
            reasons.append(f"joint limits: the {plan.hand} arm reaches the goal only at its joint limits")
    ok = reachable and ik_ok and limits_ok and stance_ok and not reasons
    return FeasibilityReport(ok=ok, reachable=reachable, ik_solvable=ik_ok, joint_limits_ok=limits_ok, stance_ok=stance_ok,
                             reasons=reasons)  # fmt: skip
