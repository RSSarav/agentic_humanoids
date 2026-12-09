"""``FakeSortExecutor``: a pure-Python colour-sort world behind the loop's ``ToolEnv`` interface (ticket M0f).

No physics, no motion: cubes ``cube_<colour>`` sit on a table, buckets ``bucket_<colour>`` stand next to it, the robot
holds at most one object. ``pick_side_table(cube)`` and ``place(bucket)`` change that state; ``rotate_wrist(side, axis,
angle_deg | target_deg)`` (relative or absolute; the real skill's ``parse_rotate_wrist`` checks the arguments) turns a wrist joint with the real skill's planning rule (``orchestrator.wrist.plan_wrist_command``, limits
= G1 MJCF minus ``configs/orchestrator_rotate_wrist.yaml`` ``limit_margin_deg``; a held cube turns with the hand) and,
like the real skill, fails with ``TARGET_UNREACHABLE`` when the joint limit cuts the requested angle short by more than
``success_tol_deg`` (the result still reports the start, reached and limit angles so the model can pick a smaller
angle). ``return_to_ready`` succeeds without changing anything, ``shift_stance(dx_m, dy_m, dyaw_deg)`` reports the
requested move as the measured one (this world has no drift), and the optional pick/place arguments (``hand``,
``release_height_m``, ``release_point``) are recorded in :attr:`FakeSortExecutor.received_options`, not simulated.
They check their own
preconditions (hand free / holding something, object class) and can be made to fail on purpose
(:class:`InjectedFailure`) so the loop's failure handling can be tested. Every object id the executor receives is
recorded in :attr:`FakeSortExecutor.received` (the "ids are never rewritten" check). Geometry comes from
``configs/agent/loop.yaml`` ``fake_sort``. Pick results disclose ``grasp_mode: attach``.

Example:
    >>> env = FakeSortExecutor()
    >>> [o.object_id for o in env.perceive().objects]
    ['cube_red', 'cube_green', 'cube_blue', 'bucket_green', 'bucket_blue', 'bucket_red']
    >>> env.run_skill("pick_side_table", "cube_red").ok
    True
    >>> env.run_skill("place", "bucket_red").data["state"]
    {'holding': None, 'placed': {'cube_red': 'bucket_red'}}
    >>> env.verdict()["n_sorted"]
    1
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from agentic_humanoids.agent.loop import ToolResult
from agentic_humanoids.agent.loop_config import FakeSortConfig, load_loop_config
from agentic_humanoids.common.errors import ErrorCode
from agentic_humanoids.schemas import SceneGraph, SceneObject

__all__ = ["InjectedFailure", "FakeSortExecutor"]

PICK, PLACE, ROTATE = "pick_side_table", "place", "rotate_wrist"
READY, SHIFT = "return_to_ready", "shift_stance"


@dataclass
class InjectedFailure:
    """Make the next ``times`` calls of ``skill_id`` (on ``object_id``, or any object if None) fail.

    A failed place leaves the cube in the hand; a failed pick leaves it on the table.

    Example:
        >>> f = InjectedFailure("place", "bucket_green")
        >>> (f.times, f.error_code)
        (1, 'TRACKING_FAULT')
    """

    skill_id: str
    object_id: str | None = None
    times: int = 1
    error_code: str = ErrorCode.TRACKING_FAULT.value
    message: str = "injected failure: the release missed the container opening"


class FakeSortExecutor:
    """Colour-sort world state (cubes, buckets, holding) implementing the loop's ``ToolEnv``.

    Example:
        >>> env = FakeSortExecutor(failures=[InjectedFailure("place")])
        >>> _ = env.run_skill("pick_side_table", "cube_blue")
        >>> r = env.run_skill("place", "bucket_blue")
        >>> (r.ok, r.error_code, env.holding)
        (False, 'TRACKING_FAULT', 'cube_blue')
        >>> env.run_skill("place", "bucket_blue").ok      # the failure was injected once
        True
    """

    def __init__(self, cfg: FakeSortConfig | None = None, failures: list[InjectedFailure] | None = None) -> None:
        self.cfg = cfg or load_loop_config().fake_sort
        self.failures = list(failures or [])
        self.cube_color = {f"cube_{c}": c for c in self.cfg.colors}
        self.bucket_color = {f"bucket_{c}": c for c in self.cfg.bucket_order}
        self.holding: str | None = None
        self.placed: dict[str, str] = {}
        self.received: list[tuple[str, str]] = []
        self.received_args: list[tuple[str, dict[str, Any]]] = []  # object-less skills: (skill_id, arguments) verbatim
        self.received_options: list[tuple[str, str, dict[str, Any]]] = []  # object skills given options: (skill, id, args)
        self.wrist_deg: dict[str, float] = {}  # "<side>_<axis>" -> current joint angle (0 at start)

    # --- ToolEnv -----------------------------------------------------------------------------------------------
    def perceive(self) -> SceneGraph:
        """Ground-truth scene graph: cubes on the table (or in the hand / in their bucket), then buckets.

        Example:
            >>> FakeSortExecutor().perceive().get("bucket_red").class_name
            'bucket'
        """
        c = self.cfg
        objs = []
        bucket_xyz = {b: (c.bucket_x_m, y, c.bucket_z_m) for b, y in zip(self.bucket_color, c.bucket_y_m)}
        for (cube, color), y in zip(self.cube_color.items(), c.cube_y_m):
            xyz = (c.cube_x_m, y, c.cube_z_m)
            if cube == self.holding:
                xyz = tuple(c.hand_xyz_m)  # in the right hand, lifted
            elif cube in self.placed:
                bx, by, bz = bucket_xyz[self.placed[cube]]
                xyz = (bx, by, bz - c.bucket_size_m[2] / 2 + c.cube_size_m / 2)
            objs.append(self._obj(cube, "cube", color, xyz, [c.cube_size_m] * 3))
        for b, color in self.bucket_color.items():
            objs.append(self._obj(b, "bucket", color, bucket_xyz[b], list(c.bucket_size_m)))
        return SceneGraph(stamp_s=0.0, objects=objs)

    def perception_info(self) -> dict[str, str | None]:
        """Perception backend behind :meth:`perceive` for UI events: ground truth of the fake world.

        Example:
            >>> FakeSortExecutor().perception_info()["backend"]
            'gt'
        """
        return {"backend": "gt", "algorithm": "gt (fake sort world state, pure Python)", "perceiver": type(self).__name__}

    def get_state(self) -> dict[str, Any]:
        """``{"holding": id | None, "placed": {cube: bucket}}``, plus ``wrist_deg`` (``{"<side>_<axis>": angle}``) once a
        wrist has been turned (absent before, so the recorded M0f transcripts are unchanged).

        Example:
            >>> FakeSortExecutor().get_state()
            {'holding': None, 'placed': {}}
        """
        st: dict[str, Any] = {"holding": self.holding, "placed": dict(self.placed)}
        if self.wrist_deg:
            st["wrist_deg"] = dict(self.wrist_deg)
        return st

    def run_skill(self, skill_id: str, object_id: str | None, arguments: dict[str, Any] | None = None) -> ToolResult:
        """Execute one skill on the world state; preconditions and injected failures give ``ok=False``.

        Example:
            >>> r = FakeSortExecutor().run_skill("place", "bucket_red")
            >>> (r.ok, r.error_code, r.message)
            (False, 'INVALID_REQUEST', 'place needs a held object; the hand is empty')
            >>> r = FakeSortExecutor().run_skill("rotate_wrist", None, {"side": "right", "axis": "pitch", "angle_deg": 120})
            >>> (r.ok, r.error_code, r.data["wrist"]["measured_final_deg"], r.data["wrist"]["limits_deg"])
            (False, 'TARGET_UNREACHABLE', 90.5, [-90.5, 90.5])
            >>> r = FakeSortExecutor().run_skill("rotate_wrist", None, {"side": "right", "axis": "pitch", "target_deg": -30})
            >>> (r.ok, r.data["wrist"]["measured_final_deg"]), FakeSortExecutor().run_skill("rotate_wrist", None, {"side": "right", "axis": "pitch"}).error_code
            ((True, -30.0), 'INVALID_REQUEST')
            >>> r = FakeSortExecutor().run_skill("shift_stance", None, {"dx_m": 0.1})
            >>> (r.ok, r.data["shift_measured_dx_m"], r.data["shift_measured_yaw_deg"])
            (True, 0.1, 0.0)
            >>> env = FakeSortExecutor(); _ = env.run_skill("pick_side_table", "cube_red", {"hand": "left"})
            >>> env.received_options, env.run_skill("return_to_ready", None).ok
            ([('pick_side_table', 'cube_red', {'hand': 'left'})], True)
        """
        if skill_id == ROTATE:
            self.received_args.append((skill_id, dict(arguments or {})))
            return self._rotate(arguments or {})
        if skill_id == READY:  # no pose in this world: nothing to undo
            self.received_args.append((skill_id, dict(arguments or {})))
            return self._ok("returned to the ready pose")
        if skill_id == SHIFT:  # no drift in this world: the measured move is the requested one
            a = dict(arguments or {})
            self.received_args.append((skill_id, a))
            m = {"shift_measured_dx_m": round(float(a.get("dx_m", 0.0)), 3),
                 "shift_measured_dy_m": round(float(a.get("dy_m", 0.0)), 3),
                 "shift_measured_yaw_deg": round(float(a.get("dyaw_deg", 0.0)), 3)}
            return self._ok("shifted the stance", **m)
        if arguments:  # the fake world has no hands or heights: options are recorded, not simulated
            self.received_options.append((skill_id, object_id, dict(arguments)))
        self.received.append((skill_id, object_id))
        if skill_id == PICK:
            return self._pick(object_id)
        if skill_id == PLACE:
            return self._place(object_id)
        return self._fail(ErrorCode.UNKNOWN_SKILL.value, f"the fake sort world has no skill {skill_id!r}")

    # --- evaluation ----------------------------------------------------------------------------------------------
    def verdict(self) -> dict[str, Any]:
        """Per-cube outcome (``correct`` / ``wrong_bucket`` / ``held`` / ``on_table``), ``n_sorted`` and ``success``.

        Example:
            >>> FakeSortExecutor().verdict()["per_cube"]["cube_red"]
            'on_table'
        """
        per = {}
        for cube, color in self.cube_color.items():
            if cube == self.holding:
                per[cube] = "held"
            elif cube not in self.placed:
                per[cube] = "on_table"
            else:
                per[cube] = "correct" if self.bucket_color[self.placed[cube]] == color else "wrong_bucket"
        n = sum(v == "correct" for v in per.values())
        return {"per_cube": per, "n_sorted": n, "n_cubes": len(per), "success": n == len(per)}

    # --- internals -----------------------------------------------------------------------------------------------
    @staticmethod
    def _obj(oid: str, cls: str, color: str, xyz: tuple[float, float, float], ext: list[float]) -> SceneObject:
        x, y, z = (round(v, 3) for v in xyz)
        d = round((x * x + y * y) ** 0.5, 3)
        return SceneObject(object_id=oid, class_name=cls, color_name=color, centroid=[x, y, z], extents=ext,
                           distance_m=d, bearing_deg=round(math.degrees(math.atan2(y, x)), 1), reachable=True)  # fmt: skip

    def _ok(self, message: str, **extra: Any) -> ToolResult:
        return ToolResult(ok=True, message=message, data={"state": self.get_state(), **extra})

    def _fail(self, code: str, message: str) -> ToolResult:
        return ToolResult(ok=False, error_code=code, message=message, data={"state": self.get_state()})

    def _injected(self, skill_id: str, object_id: str) -> InjectedFailure | None:
        for f in self.failures:
            if f.times > 0 and f.skill_id == skill_id and f.object_id in (None, object_id):
                f.times -= 1
                return f
        return None

    def _pick(self, cube: str) -> ToolResult:
        if cube not in self.cube_color:
            return self._fail(ErrorCode.INVALID_REQUEST.value, f"{cube!r} is not a graspable object")
        if self.holding is not None:
            return self._fail(ErrorCode.INVALID_REQUEST.value, f"the hand is not free: holding {self.holding}")
        if cube in self.placed:
            return self._fail(ErrorCode.TARGET_UNREACHABLE.value, f"{cube} is inside {self.placed[cube]}")
        f = self._injected(PICK, cube)
        if f:
            return self._fail(f.error_code, f.message)
        self.holding = cube
        return self._ok(f"picked {cube}", grasp_mode="attach")

    def _rotate(self, a: dict[str, Any]) -> ToolResult:
        """Wrist joint update with the real skill's rule (:func:`~agentic_humanoids.orchestrator.wrist.plan_wrist_command`,
        configured margin); the fake tracks perfectly. Reports start / reached / limit angles and the held object."""
        import numpy as np

        from agentic_humanoids.orchestrator.wrist import load_rotate_wrist_config, parse_rotate_wrist, plan_wrist_command
        from agentic_humanoids.schemas.g1 import G1_JOINT_NAMES

        args, err = parse_rotate_wrist(a)
        if err is not None:
            return self._fail(ErrorCode.INVALID_REQUEST.value, f"{err.message} (got {a})")
        side, axis = args["side"], args["axis"]
        name = f"{side}_wrist_{axis}_joint"
        f = self._injected(ROTATE, None)
        if f:
            return self._fail(f.error_code, f.message)
        wcfg = load_rotate_wrist_config()
        key = f"{side}_{axis}"
        start = self.wrist_deg.get(key, 0.0)
        q0 = np.zeros(len(G1_JOINT_NAMES))
        q0[G1_JOINT_NAMES.index(name)] = math.radians(start)
        cmd = plan_wrist_command(q0, side, axis, angle_deg=args["angle_deg"], target_deg=args["target_deg"],
                                 limit_margin_deg=wcfg.limit_margin_deg)
        d = lambda r: round(math.degrees(r), 2)  # noqa: E731
        req, tgt = d(cmd.requested_rad), d(cmd.target_rad)
        self.wrist_deg[key] = tgt
        held = self.holding if side == "right" else None  # the fake world holds with the right hand
        info = {"side": side, "axis": axis, "start_deg": round(start, 2), "requested_target_deg": req,
                "commanded_target_deg": tgt, "measured_final_deg": tgt, "achieved_delta_deg": round(tgt - start, 2),
                "limits_deg": [d(cmd.lower_rad), d(cmd.upper_rad)], "clamped": cmd.clamped, "held_object_turned": held}  # fmt: skip
        if abs(req - tgt) > wcfg.success_tol_deg:
            return ToolResult(ok=False, error_code=ErrorCode.TARGET_UNREACHABLE.value,
                              message=f"{name}: requested {req:.1f} deg is beyond the joint limit; reached {tgt:.1f} deg "
                                      f"(limits {info['limits_deg']})",
                              data={"state": self.get_state(), "wrist": info})  # fmt: skip
        return self._ok(f"rotated {side} wrist {axis} to {tgt:.1f} deg", wrist=info)

    def _place(self, bucket: str) -> ToolResult:
        if bucket not in self.bucket_color:
            return self._fail(ErrorCode.INVALID_REQUEST.value, f"{bucket!r} is not a container")
        if self.holding is None:
            return self._fail(ErrorCode.INVALID_REQUEST.value, "place needs a held object; the hand is empty")
        f = self._injected(PLACE, bucket)
        if f:
            return self._fail(f.error_code, f.message)
        cube, self.holding = self.holding, None
        self.placed[cube] = bucket
        return self._ok(f"placed {cube} in {bucket}", grasp_mode="attach")
