"""Seeded scene layouts for the pick tasks (pure; built from the sim module's scene pieces).

* ``table``: the 065 table (top 0.86 m, front edge 0.55 m) with graspable primitives sampled in a strip just behind its
  front edge (``scenes.strip_x``): the stand-in-place pick reaches about 0.25-0.40 m ahead of the pelvis and the torso
  must stay clear of the table, so objects deeper on the table are out of the pick workspace (perception 071 FYI).
* ``ground``: a ball on a low static stand (062; ground-level balls are outside the crouched G1's arm workspace with the
  waist fixed, step 1 / 037).
* ``ball_basket``: the table scene + the 066 basket on the floor to the robot's front-right, reachable from the pick
  stance (083).
* ``sort`` (plan M5, :func:`sort_scene`): the table + 3 cubes + 3 colour buckets on stands at an M0a layout.

Every layout is a :class:`agentic_humanoids.sim.scenes.base.SceneSpec` (same props in every layout of a task, so one
Isaac process serves all seeds), with ``extras`` ``support_top_z`` (the surface the object rests on), ``front_edge_x``
and, for ``ball_basket``, ``basket_inner_aabb`` / ``ball_radius_m``.

Example:
    >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
    >>> cfg = load_pick_config()
    >>> s = task_scene(cfg, "t061", layout=0)
    >>> [o.object_id for o in s.objects], s.extras["support_top_z"]
    (['table', 'mug_red', 'box_blue', 'ball_green'], 0.86)
    >>> all(0.59 <= o.pos[0] <= 0.63 for o in s.objects[1:]), s.get("mug_red").pos[1] < -0.07   # strip; layout 0: target right
    (True, True)
    >>> task_scene(cfg, "t061", layout=0).get("mug_red").pos == s.get("mug_red").pos   # deterministic
    True
    >>> g = task_scene(cfg, "t062_stand26", position=[0.7, -0.12]); round(g.get("ball_red").pos[2], 3), g.extras["support_top_z"]
    (0.301, 0.26)
    >>> task_scene(cfg, "t062", position=[0.7, -0.12]).extras["support_top_z"]
    0.36
    >>> spawn_for_seed(cfg, (0.0, 0.0, 0.0), 0), spawn_for_seed(cfg, (0.0, 0.0, 0.0), 1) != (0.0, 0.0, 0.0)
    ((0.0, 0.0, 0.0), True)
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from agentic_humanoids.orchestrator.pick.config import PickConfig
from agentic_humanoids.sim.scenes.base import SceneObjectSpec, SceneSpec, primitive_extents

__all__ = ["task_scene", "table_scene", "ground_scene", "object_spec", "spawn_for_seed", "object_half_height",
           "union_spec", "target_of", "sort_scene", "footprint_radius", "sort_spawn_xy_yaw", "task_spawn_xy_yaw"]  # fmt: skip

SPAWN_CLEARANCE_M = 0.001


def object_spec(cfg: PickConfig, object_id: str, pos=(0.0, 0.0, 0.0), yaw: float = 0.0) -> SceneObjectSpec:
    """Graspable dynamic primitive from ``scenes.objects``.

    Example:
        >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
        >>> o = object_spec(load_pick_config(), "mug_green"); o.shape, o.size, o.graspable, o.static
        ('cylinder', (0.04, 0.1, 0.0), True, False)
    """
    d = dict(cfg.scenes.objects[object_id])
    return SceneObjectSpec(object_id=object_id, static=False, graspable=True, pos=tuple(float(x) for x in pos), yaw=float(yaw), **d)


def object_half_height(o: SceneObjectSpec) -> float:
    """Half of the object's upright height.

    Example:
        >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
        >>> object_half_height(object_spec(load_pick_config(), "box_blue"))
        0.05
    """
    return float(primitive_extents(o.shape, o.size)[2] / 2)


def _table(cfg: PickConfig) -> tuple[Any, SceneObjectSpec]:
    from agentic_humanoids.sim.scenes.tabletop import TableConfig, table_object

    t = TableConfig(**cfg.scenes.table)
    return t, table_object(t)


def table_scene(cfg: PickConfig, objects: Sequence[str], layout: int, y_range=(-0.3, 0.3), *, first: str | None = None,
                first_y_range=None, basket: bool = False, name: str = "pick_table") -> SceneSpec:  # fmt: skip
    """Table + objects in the front strip (seeded by ``layout``); ``first`` (if given) is sampled in ``first_y_range``.

    Example:
        >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
        >>> s = table_scene(load_pick_config(), ["ball_red", "mug_green"], 3, (-0.25, 0.25), first="ball_red",
        ...                 first_y_range=(-0.25, -0.08), basket=True)
        >>> -0.25 <= s.get("ball_red").pos[1] <= -0.08, s.extras["basket_inner_aabb"][0][2]
        (True, 0.012)
    """
    rng = np.random.default_rng(int(layout))
    t, tab = _table(cfg)
    front = float(t.center_xy[0] - t.top_size[0] / 2)
    x_lo, x_hi = front + cfg.scenes.strip_x[0], front + cfg.scenes.strip_x[1]
    specs = [object_spec(cfg, oid) for oid in objects]
    radii = [float(np.linalg.norm(primitive_extents(o.shape, o.size)[:2]) / 2) for o in specs]
    placed: list[SceneObjectSpec] = [tab]
    taken: list[tuple[np.ndarray, float]] = []
    order = list(range(len(specs)))
    if first is not None:
        i0 = list(objects).index(first)
        order = [i0] + [i for i in order if i != i0]
    for i in order:
        o = specs[i]
        is_first = o.object_id == first
        yr = first_y_range if (is_first and first_y_range is not None) else y_range
        for _ in range(4000):
            p = np.array([rng.uniform(x_lo, x_hi), rng.uniform(*yr)])
            ok = True
            for k, (q, rq) in enumerate(taken):
                need = radii[i] + rq + cfg.scenes.min_gap_m
                if first is not None and k == 0:  # neighbours of the pick target keep the hand's swept band free
                    need = max(need, cfg.scenes.target_clear_m)
                ok &= bool(np.linalg.norm(p - q) >= need)
            if ok:
                break
        else:  # pragma: no cover - strip too crowded
            raise ValueError(f"layout {layout}: no free spot for {o.object_id}")
        yaw = float(rng.uniform(*cfg.scenes.yaw_range_rad)) if o.shape in ("box", "cylinder") else 0.0
        z = t.height_m + object_half_height(o) + SPAWN_CLEARANCE_M
        placed.append(o.model_copy(update={"pos": (float(p[0]), float(p[1]), z), "yaw": yaw}))
        taken.append((p, radii[i]))
    # restore the configured object order after the table (stable prop order across layouts)
    by_id = {o.object_id: o for o in placed[1:]}
    objs = [tab] + [by_id[o] for o in objects]
    extras: dict[str, Any] = {"table_top_z": t.height_m, "support_top_z": t.height_m, "front_edge_x": front, "layout": int(layout)}
    if basket:
        from agentic_humanoids.sim.scenes.ball_basket import BasketConfig, basket_object

        b, aabb = basket_object(BasketConfig(**cfg.scenes.basket))
        hs = float(cfg.scenes.basket_stand_m)
        if hs > 0:  # basket on a static stand of its outer footprint (M0a sort layouts use 0.3 / 0.5 m stands)
            ox = float(cfg.scenes.basket["inner_size"][0]) + 2 * float(cfg.scenes.basket.get("wall_thickness_m", 0.012))
            oy = float(cfg.scenes.basket["inner_size"][1]) + 2 * float(cfg.scenes.basket.get("wall_thickness_m", 0.012))
            objs.append(SceneObjectSpec(object_id="basket_stand", class_name="stand", color_name="gray", shape="box", size=(ox, oy, hs),
                                        pos=(float(b.pos[0]), float(b.pos[1]), hs / 2), static=True))  # fmt: skip
            b = b.model_copy(update={"pos": (b.pos[0], b.pos[1], b.pos[2] + hs)})
            aabb = [[aabb[0][0], aabb[0][1], aabb[0][2] + hs], [aabb[1][0], aabb[1][1], aabb[1][2] + hs]]
        objs.append(b)
        extras |= {"basket_inner_aabb": aabb, "ball_radius_m": 0.04, "basket_stand_m": hs}
    return SceneSpec(name=name, seed=int(layout), objects=objs, extras=extras)


def footprint_radius(o: SceneObjectSpec) -> float:
    """Half the diagonal of an object's footprint (any yaw fits inside this circle).

    Example:
        >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
        >>> round(footprint_radius(object_spec(load_pick_config(), "cube_red")), 4)
        0.0424
    """
    return float(np.linalg.norm(primitive_extents(o.shape, o.size)[:2]) / 2)


def sort_scene(cfg: PickConfig, layout: int, bins: Any = None) -> SceneSpec:
    """3-colour sort scene (plan M5): the table, 3 buckets on stands (height: the site's ``stand_m``, else ``sort.stand_m``)
    at the M0a layout ``layout``
    (``configs/sim/scenes/sort_bins.yaml`` ``layouts.candidates``; bucket centres in the robot_base of
    ``sort.stance_xy_yaw``) and 3 cubes of ``sort.cube_size``. Site ``i`` gets the colour ``colors[(i + layout) % 3]``.
    Each cube lies in the side-grasp strip on the side of its bucket's placing hand: the side with one bucket at
    ``|y|`` in ``single_y_abs``, the side with two at ``outer_y_abs`` (picked first) and ``inner_y_abs`` (seeded by
    ``layout``, footprints ``min_gap_m`` apart).

    Buckets, cubes and table do not depend on ``sort.standoff_back_m``: only the robot's spawn stands back
    (:func:`sort_spawn_xy_yaw`, in ``extras["sort"]["spawn_xy_yaw"]``; default standoff 0: the spawn is the stance).

    ``extras``: ``containers`` (``{bucket_<colour>: {inner_aabb, color, hand, site, xy_rb, stand_m}}``, what ``place``
    reads), ``sort`` (``stance_xy_yaw``, ``spawn_xy_yaw``, ``standoff_back_m``, ``order`` = pick order, ``target`` cube ->
    bucket, ``hand`` cube -> hand), ``support_top_z`` / ``table_top_z`` / ``front_edge_x`` / ``layout``.

    Example:
        >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
        >>> s = sort_scene(load_pick_config(), 0)
        >>> sorted(s.extras["containers"]), s.extras["sort"]["order"]
        (['bucket_blue', 'bucket_green', 'bucket_red'], ['cube_green', 'cube_blue', 'cube_red'])
        >>> s.extras["sort"]["hand"], round(s.extras["containers"]["bucket_red"]["inner_aabb"][1][2], 3)
        ({'cube_green': 'left', 'cube_blue': 'left', 'cube_red': 'right'}, 0.662)
        >>> s.get("cube_red").size, s.get("cube_red").pos[1] < 0 < s.get("cube_blue").pos[1] < s.get("cube_green").pos[1]
        ((0.06, 0.06, 0.1), True)
        >>> s.extras["sort"]["spawn_xy_yaw"], s.extras["sort"]["stance_xy_yaw"]
        ([0.28, 0.0, 0.0], [0.28, 0.0, 0.0])
        >>> sort_scene(load_pick_config(["sort.standoff_back_m=0.045"]), 0).extras["sort"]["spawn_xy_yaw"]
        [0.235, 0.0, 0.0]
    """
    from agentic_humanoids.frames import Pose, quat_from_yaw
    from agentic_humanoids.orchestrator.pick.sort_reach import load_sort_bins_config
    from agentic_humanoids.sim.scenes.ball_basket import BasketConfig, basket_object

    bins = bins or load_sort_bins_config()
    sc = cfg.sort
    cands = bins.layouts.candidates
    if not 0 <= int(layout) < len(cands):
        raise ValueError(f"sort layout {layout} not in 0..{len(cands) - 1} (sort_bins.yaml layouts.candidates)")
    sites = cands[int(layout)]
    sx, sy, syaw = (float(v) for v in sc.stance_xy_yaw)
    stance = Pose([sx, sy, 0.0], quat_from_yaw(syaw))
    t, tab = _table(cfg)
    front = float(t.center_xy[0] - t.top_size[0] / 2)
    objs: list[SceneObjectSpec] = [tab]
    containers: dict[str, dict[str, Any]] = {}
    bk = bins.bucket
    wt, ft = float(bk.wall_thickness_m), float(bk.floor_thickness_m)
    color_of_site = [sc.colors[(i + (int(layout) if sc.rotate_colors else 0)) % len(sc.colors)] for i in range(len(sites))]
    for i, site in enumerate(sites):
        col = color_of_site[i]
        hs = float(site.get("stand_m", sc.stand_m))  # per site (reach map v9: 0.3 / 0.5 m stands)
        c = stance.apply(np.array([float(site["xy_rb"][0]), float(site["xy_rb"][1]), 0.0]))
        b, aabb = basket_object(BasketConfig(center_xy=(float(c[0]), float(c[1])), inner_size=tuple(bk.inner_size), wall_thickness_m=wt,
                                             floor_thickness_m=ft, color_name=col), object_id=f"bucket_{col}")  # fmt: skip
        if hs > 0:
            ox, oy = float(bk.inner_size[0]) + 2 * wt, float(bk.inner_size[1]) + 2 * wt
            objs.append(SceneObjectSpec(object_id=f"stand_{col}", class_name="stand", color_name=sc.stand_color_name, shape="box",
                                        size=(ox, oy, hs), pos=(float(c[0]), float(c[1]), hs / 2), static=True))  # fmt: skip
            b = b.model_copy(update={"pos": (b.pos[0], b.pos[1], b.pos[2] + hs)})
            aabb = [[aabb[0][0], aabb[0][1], aabb[0][2] + hs], [aabb[1][0], aabb[1][1], aabb[1][2] + hs]]
        objs.append(b)
        containers[b.object_id] = {"inner_aabb": [[round(float(v), 6) for v in p] for p in aabb], "color": col, "hand": site["hand"],
                                   "site": i, "xy_rb": [float(v) for v in site["xy_rb"]], "stand_m": hs, "wall_m": wt}  # fmt: skip
    # cubes: on the side of their bucket's hand; the side with two buckets gets an outer (picked first) and an inner cube
    rng = np.random.default_rng(int(layout))
    by_side: dict[str, list[str]] = {"right": [], "left": []}
    for i, site in enumerate(sites):
        by_side[site["hand"]].append(color_of_site[i])
    slots: list[tuple[str, str, tuple[float, float]]] = []  # (colour, hand, |y| band) in pick order
    for hand in sorted(by_side, key=lambda h: -len(by_side[h])):
        cols = by_side[hand]
        bands = [sc.single_y_abs] if len(cols) == 1 else [sc.outer_y_abs] + [sc.inner_y_abs] * (len(cols) - 1)
        slots += [(col, hand, tuple(bands[k])) for k, col in enumerate(cols)]
    x_lo, x_hi = front + cfg.scenes.strip_x[0], front + cfg.scenes.strip_x[1]
    cubes: dict[str, SceneObjectSpec] = {}
    taken: list[tuple[np.ndarray, float]] = []
    for col, hand, band in slots:
        o = object_spec(cfg, f"cube_{col}").model_copy(update={"size": tuple(float(v) for v in sc.cube_size)})
        r = footprint_radius(o)
        sgn = -1.0 if hand == "right" else 1.0
        for _ in range(4000):
            p = stance.apply(np.array([rng.uniform(x_lo, x_hi) - sx, sgn * rng.uniform(*band), 0.0]))[:2]
            if all(np.linalg.norm(p - q) >= r + rq + sc.min_gap_m for q, rq in taken):
                break
        else:  # pragma: no cover - bands too tight
            raise ValueError(f"sort layout {layout}: no free spot for cube_{col}")
        yaw = float(rng.uniform(*cfg.scenes.yaw_range_rad))
        z = t.height_m + object_half_height(o) + SPAWN_CLEARANCE_M
        cubes[o.object_id] = o.model_copy(update={"pos": (float(p[0]), float(p[1]), z), "yaw": yaw})
        taken.append((p, r))
    objs += [cubes[f"cube_{c}"] for c in sc.colors if f"cube_{c}" in cubes]  # stable prop order across layouts
    extras: dict[str, Any] = {"table_top_z": t.height_m, "support_top_z": t.height_m, "front_edge_x": front, "layout": int(layout),
                              "containers": containers,
                              "sort": {"stance_xy_yaw": [sx, sy, syaw], "spawn_xy_yaw": list(sort_spawn_xy_yaw(cfg)),
                                       "standoff_back_m": float(sc.standoff_back_m), "order": [f"cube_{col}" for col, _, _ in slots],
                                       "target": {f"cube_{col}": f"bucket_{col}" for col, _, _ in slots},
                                       "hand": {f"cube_{col}": hand for col, hand, _ in slots}}}  # fmt: skip
    return SceneSpec(name="pick_sort", seed=int(layout), objects=objs, extras=extras)


def sort_spawn_xy_yaw(cfg: PickConfig) -> tuple[float, float, float]:
    """Nominal spawn of a sort episode: ``sort.stance_xy_yaw`` moved ``sort.standoff_back_m`` back along its heading
    (the robot leans onto the pick posture's legs and ends up nearer the table; buckets and table stay at the stance).
    Default standoff 0 (the spawn is the stance; the only value that sorted 3/3 in the Isaac A/B, pick/README.md).

    Example:
        >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
        >>> sort_spawn_xy_yaw(load_pick_config(["sort.standoff_back_m=0.045"])), sort_spawn_xy_yaw(load_pick_config())
        ((0.235, 0.0, 0.0), (0.28, 0.0, 0.0))
        >>> c = load_pick_config(["sort.stance_xy_yaw=[0.0,0.0,1.5707963]", "sort.standoff_back_m=0.045"])
        >>> [round(v, 4) + 0.0 for v in sort_spawn_xy_yaw(c)]
        [0.0, -0.045, 1.5708]
    """
    x, y, yaw = (float(v) for v in cfg.sort.stance_xy_yaw)
    d = float(cfg.sort.standoff_back_m)
    return (round(x - d * float(np.cos(yaw)), 6), round(y - d * float(np.sin(yaw)), 6), yaw)


def task_spawn_xy_yaw(cfg: PickConfig, task: str) -> tuple[float, float, float]:
    """Nominal (seed 0) spawn of a task: :func:`sort_spawn_xy_yaw` for a ``sort`` scene, else ``tasks.<task>.spawn_xy_yaw``
    (per-seed perturbation: :func:`spawn_for_seed`).

    Example:
        >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
        >>> c = load_pick_config(); task_spawn_xy_yaw(c, "t200_sort"), task_spawn_xy_yaw(c, "t061")
        ((0.28, 0.0, 0.0), (-0.5, 0.0, 0.0))
    """
    tc = cfg.tasks[task]
    if tc.scene == "sort":
        return sort_spawn_xy_yaw(cfg)
    return tuple(float(v) for v in tc.spawn_xy_yaw)  # type: ignore[return-value]


def ground_scene(cfg: PickConfig, ball_id: str, xy, name: str = "pick_ground", height_m: float | None = None) -> SceneSpec:
    """Ball on a low static stand at ``xy`` (062); ``height_m`` overrides the stand height of ``scenes.platform``.

    Example:
        >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
        >>> s = ground_scene(load_pick_config(), "ball_red", [0.6, -0.1]); [o.object_id for o in s.objects]
        ['stand', 'ball_red']
        >>> ground_scene(load_pick_config(), "ball_red", [0.6, -0.1], height_m=0.36).extras["support_top_z"]
        0.36
    """
    pc = cfg.scenes.platform
    sx, sy, sz = (float(v) for v in pc["size"])
    sz = sz if height_m is None else float(height_m)
    stand = SceneObjectSpec(object_id="stand", class_name="stand", color_name=pc.get("color_name", "gray"), shape="box",
                            size=(sx, sy, sz), pos=(float(xy[0]), float(xy[1]), sz / 2), static=True)  # fmt: skip
    ball = object_spec(cfg, ball_id)
    ball = ball.model_copy(update={"pos": (float(xy[0]), float(xy[1]), sz + object_half_height(ball) + SPAWN_CLEARANCE_M)})
    return SceneSpec(name=name, seed=0, objects=[stand, ball], extras={"support_top_z": sz, "front_edge_x": float(xy[0]) - sx / 2})


def task_scene(cfg: PickConfig, task: str, *, layout: int = 0, position=None) -> SceneSpec:
    """Layout of a configured task (``tasks.<task>``): table tasks by ``layout``, the ground task by ``position``.

    Example:
        >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
        >>> s = task_scene(load_pick_config(), "t083", layout=1); [o.object_id for o in s.objects]
        ['table', 'ball_red', 'mug_green', 'basket']
    """
    tc = cfg.tasks[task]
    if tc.scene == "sort":
        return sort_scene(cfg, layout)
    if tc.scene == "ground":
        pos = position if position is not None else tc.positions[0]
        return ground_scene(cfg, tc.ball or "ball_red", pos, height_m=tc.platform_height_m)
    first, fyr = target_of(cfg, task, layout)
    return table_scene(cfg, tc.objects, layout, tc.y_range, first=first, first_y_range=fyr,
                       basket=tc.scene == "ball_basket", name=f"pick_{task}")  # fmt: skip


def target_of(cfg: PickConfig, task: str, layout: int) -> tuple[str | None, tuple[float, float] | None]:
    """Pick target of a table layout and its lateral range: ``targets`` cycle over layouts (else ``target``); the side
    alternates with the layout (even: right of the robot, odd: left) inside ``target_y_abs``, unless ``ball_y_range``.

    Example:
        >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
        >>> c = load_pick_config(); target_of(c, "t061", 1), target_of(c, "t083", 0)
        (('box_blue', (0.06, 0.2)), ('ball_red', (-0.2, -0.06)))
    """
    tc = cfg.tasks[task]
    tgt = tc.targets[int(layout) % len(tc.targets)] if tc.targets else tc.target
    if tc.ball_y_range is not None:
        return tgt, tuple(tc.ball_y_range)
    lo, hi = tc.target_y_abs
    return tgt, ((-hi, -lo) if int(layout) % 2 == 0 else (lo, hi))


def union_spec(specs: Sequence[SceneSpec]) -> SceneSpec:
    """The first layout (all layouts of a task share their props); used to build the Isaac prop set once.

    Example:
        >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
        >>> union_spec([task_scene(load_pick_config(), "t061", layout=k) for k in range(2)]).seed
        0
    """
    names = [sorted(p.name for p in s.prop_specs()) for s in specs]
    if any(n != names[0] for n in names):
        raise ValueError("layouts of one task must share the same props")
    return specs[0]


def spawn_for_seed(cfg: PickConfig, nominal: Sequence[float], seed: int) -> tuple[float, float, float]:
    """Spawn pose for a seed: seed 0 = nominal; seed >= 1 = xy in a disc + yaw jitter (rng ``rng_offset + seed``).

    Example:
        >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
        >>> x, y, yaw = spawn_for_seed(load_pick_config(), (-0.5, 0.0, 0.0), 2); abs(x + 0.5) <= 0.05, abs(yaw) <= 0.1
        (True, True)
    """
    x0, y0, yaw0 = (float(v) for v in nominal)
    if int(seed) == 0:
        return (x0, y0, yaw0)
    ec = cfg.experiment
    rng = np.random.default_rng(ec.rng_offset + int(seed))
    r, th = ec.perturb_xy_m * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)
    return (x0 + float(r * np.cos(th)), y0 + float(r * np.sin(th)), yaw0 + float(rng.uniform(-ec.perturb_yaw_rad, ec.perturb_yaw_rad)))
