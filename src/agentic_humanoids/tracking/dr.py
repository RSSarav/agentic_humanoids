"""Per-reset domain randomization (DR) for :class:`~agentic_humanoids.tracking.sonic_tracker.SonicTracker`.

SONIC's DR (``domain_randomization: true``) is four Isaac Lab ``startup`` event terms (``DR_TERMS``): link friction /
restitution (``physics_material``), default joint position offsets (``add_joint_default_pos``), torso COM offset
(``base_com``) and wrist/torso mass scale (``randomize_rigid_body_mass``).  Isaac Lab applies them once, when the env is
built.  With ``dr_per_reset: true`` the tracker re-draws them on every ``reset(seed)``:

1. re-create the PhysX scene (``sim.reset(soft=False)``): masses, COMs and materials go back to the USD values and Isaac
   Lab re-creates the articulation data (nominal default joint positions), so the previous draw is gone (two of the
   SONIC terms add to the current value, so re-applying them without this would accumulate);
2. seed python/numpy/torch with the DR seed and call :func:`redraw_startup_dr`: class-based terms are re-initialised
   (the material term samples its friction buckets in ``__init__``) and ``event_manager.apply(mode="startup")`` runs
   every startup term again, exactly as at env creation;
3. the drawn values are read back from PhysX (:func:`read_physics`) and summarised (:func:`describe_draw`); the tracker
   stores them in telemetry metadata (``meta.json`` key ``dr``).

Same seed -> same draw and a bitwise-identical episode; different seeds -> independent draws.  :func:`reset_plan` is the
decision table (pure python); DR off keeps the old behaviour exactly.

Example:
    >>> reset_plan(domain_randomization=False, reset_physics=True, dr_per_reset=True, n_resets=0)
    (False, False)
    >>> reset_plan(domain_randomization=True, reset_physics=True, dr_per_reset=True, n_resets=0)
    (True, True)
"""

from __future__ import annotations

import hashlib

import numpy as np

#: SONIC startup DR terms switched by ``domain_randomization`` (``launch.hydra_overrides`` removes them when off)
DR_TERMS = ("physics_material", "add_joint_default_pos", "base_com", "randomize_rigid_body_mass")


def reset_plan(domain_randomization: bool, reset_physics: bool, dr_per_reset: bool, n_resets: int) -> tuple[bool, bool]:
    """What ``reset()`` does before restoring the robot: ``(hard_reset, redraw_dr)``.

    * DR off: hard reset (PhysX re-created) from the 2nd reset on when ``reset_physics`` (unchanged behaviour); no draw.
    * DR on, ``dr_per_reset``: hard reset AND a fresh DR draw on every reset, the first one included (the launch-time
      draw depends on the launch seed and process history, so it is replaced too).
    * DR on, not ``dr_per_reset`` (legacy): nothing; the single launch-time draw is kept for the whole process.

    Example:
        >>> [reset_plan(False, True, True, n) for n in (0, 1)]
        [(False, False), (True, False)]
        >>> reset_plan(False, False, True, 3), reset_plan(True, False, True, 0), reset_plan(True, True, False, 2)
        ((False, False), (True, True), (False, False))
    """
    if domain_randomization:
        return (True, True) if dr_per_reset else (False, False)
    return bool(reset_physics and n_resets > 0), False


def _np(x) -> np.ndarray:
    """torch tensor (any device) or array-like -> float64 numpy."""
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64)


def read_physics(robot, il2mj) -> dict:
    """Env-0 physical properties that DR changes, read back from PhysX / the articulation data.

    Args:
        robot: Isaac Lab ``Articulation`` (anything with ``root_physx_view.get_masses/get_coms/get_material_properties``
            and ``data.default_joint_pos``).
        il2mj: index array, ``q_mujoco = q_isaaclab[il2mj]``.

    Returns:
        ``{"mass": (B,), "com": (B, 3) body-frame COM position, "material": (S, 3) static friction, dynamic friction,
        restitution per collision shape, "default_joint_pos": (29,) MuJoCo order}`` (float64).

    Example:
        >>> from types import SimpleNamespace as N
        >>> view = N(get_masses=lambda: np.ones((1, 2)), get_coms=lambda: np.zeros((1, 2, 7)),
        ...          get_material_properties=lambda: np.full((1, 3, 3), 0.5))
        >>> r = read_physics(N(root_physx_view=view, data=N(default_joint_pos=np.array([[0.1, 0.2]]))), [1, 0])
        >>> r["mass"].shape, r["com"].shape, r["material"].shape, r["default_joint_pos"].tolist()
        ((2,), (2, 3), (3, 3), [0.2, 0.1])
    """
    v = robot.root_physx_view
    return {
        "mass": _np(v.get_masses())[0],
        "com": _np(v.get_coms())[0, :, :3],
        "material": _np(v.get_material_properties())[0],
        "default_joint_pos": _np(robot.data.default_joint_pos)[0][np.asarray(il2mj)],
    }


def array_hash(*arrays) -> str:
    """Short SHA-256 (16 hex) of float64 arrays; equal values give equal hashes (draw identity in telemetry meta).

    Example:
        >>> array_hash(np.zeros(3)) == array_hash([0.0, 0.0, 0.0]), array_hash(np.zeros(3)) == array_hash(np.ones(3))
        (True, False)
        >>> len(array_hash(np.zeros(2), np.ones((2, 2))))
        16
    """
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(np.asarray(a, dtype=np.float64))
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()[:16]


def _phys_hash(p: dict) -> str:
    return array_hash(p["mass"], p["com"], p["material"], p["default_joint_pos"])


def describe_draw(nominal: dict, drawn: dict, body_names: list[str], joint_names: list[str], tol: float = 1e-9) -> dict:
    """JSON-ready summary of one DR draw (``drawn``) relative to the nominal properties (``nominal``, both from
    :func:`read_physics`).

    Returns:
        ``mass_scale`` {body: drawn/nominal} and ``com_offset_m`` {body: [dx, dy, dz]} for the bodies that changed;
        ``joint_default_offset_rad`` {joint: offset} (MuJoCo order, all joints); per-shape ``friction_static``,
        ``friction_dynamic``, ``restitution`` lists (after the draw); their ``*_range`` [min, max]; ``nominal_hash``
        (identical on every reset = nothing accumulated) and ``draw_hash`` (the draw's identity).

    Example:
        >>> nom = dict(mass=np.array([2.0, 1.0]), com=np.zeros((2, 3)), material=np.full((1, 3), 0.8),
        ...            default_joint_pos=np.zeros(2))
        >>> drw = dict(mass=np.array([3.0, 1.0]), com=np.array([[0.0, 0.0, 0.0], [0.01, 0.0, -0.02]]),
        ...            material=np.array([[1.2, 0.9, 0.1]]), default_joint_pos=np.array([0.005, -0.003]))
        >>> d = describe_draw(nom, drw, ["torso_link", "pelvis"], ["j0", "j1"])
        >>> d["mass_scale"], d["com_offset_m"], d["joint_default_offset_rad"]
        ({'torso_link': 1.5}, {'pelvis': [0.01, 0.0, -0.02]}, {'j0': 0.005, 'j1': -0.003})
        >>> d["friction_static"], d["restitution_range"], d["nominal_hash"] != d["draw_hash"]
        ([1.2], [0.1, 0.1], True)
    """
    scale = drawn["mass"] / np.where(nominal["mass"] == 0, 1.0, nominal["mass"])
    dcom = drawn["com"] - nominal["com"]
    djp = drawn["default_joint_pos"] - nominal["default_joint_pos"]
    mat = drawn["material"]
    r6 = lambda x: round(float(x), 6)  # noqa: E731
    out = {
        "mass_scale": {body_names[i]: r6(scale[i]) for i in np.nonzero(np.abs(scale - 1.0) > tol)[0]},
        "com_offset_m": {body_names[i]: [r6(v) for v in dcom[i]] for i in np.nonzero(np.abs(dcom).max(-1) > tol)[0]},
        "joint_default_offset_rad": {joint_names[i]: r6(djp[i]) for i in range(len(djp))},
    }
    for j, k in enumerate(("friction_static", "friction_dynamic", "restitution")):
        out[k] = [r6(v) for v in mat[:, j]]
        out[f"{k}_range"] = [r6(mat[:, j].min()), r6(mat[:, j].max())] if len(mat) else [None, None]
    out["nominal_hash"] = _phys_hash(nominal)
    out["draw_hash"] = _phys_hash(drawn)
    return out


def _is_class_term(func) -> bool:
    """Isaac Lab ``ManagerTermBase`` instance (class-based term, initialised once at play) vs a plain function."""
    return hasattr(func, "_env") and hasattr(func, "cfg") and callable(func)


def redraw_startup_dr(isaac_env, robot, il2mj, joint_names: list[str]) -> dict:
    """Apply every ``startup`` event term of the Isaac Lab env again (a fresh DR draw) and describe it.

    Call right after a hard PhysX reset (nominal properties) and after seeding python/numpy/torch with the DR seed.
    Class-based terms are re-initialised first (``randomize_rigid_body_material`` samples its friction buckets in
    ``__init__``), so the whole draw depends only on the seed, as at env creation.

    Args:
        isaac_env: Isaac Lab ``ManagerBasedRLEnv`` (``event_manager``, ``action_manager``).
        robot: the robot ``Articulation``.
        il2mj: ``q_mujoco = q_isaaclab[il2mj]``.
        joint_names: 29 joint names, MuJoCo order.

    Returns:
        :func:`describe_draw` dict plus ``terms`` (startup term names applied) and ``action_offset_err_rad`` (max
        |joint_pos action offset - default joint pos|, 0 when SONIC's offset update ran; ``None`` if unavailable).

    Example (sonic env + GPU, inside ``SonicTracker.reset``)::

        d = redraw_startup_dr(tr.mc._env, tr.robot, tr._il2mj, list(G1_JOINT_NAMES))
        d["terms"], d["mass_scale"]["torso_link"], d["action_offset_err_rad"]
        # (['physics_material', 'add_joint_default_pos', 'base_com', 'randomize_rigid_body_mass'], 1.23..., 0.0)
    """
    nominal = read_physics(robot, il2mj)
    em = isaac_env.event_manager
    cfgs = list(getattr(em, "_mode_term_cfgs", {}).get("startup", []))
    names = list(getattr(em, "_mode_term_names", {}).get("startup", []))
    for cfg in cfgs:
        if _is_class_term(cfg.func):
            type(cfg.func).__init__(cfg.func, cfg, isaac_env)
    if cfgs:
        em.apply(mode="startup")
    drawn = read_physics(robot, il2mj)
    out = describe_draw(nominal, drawn, [str(b) for b in robot.body_names], list(joint_names))
    out["terms"] = names
    try:
        term = isaac_env.action_manager.get_term("joint_pos")
        off = _np(term._offset)[0]
        idx = [list(robot.joint_names).index(n) for n in term._joint_names]
        djp = _np(robot.data.default_joint_pos)[0][idx]
        out["action_offset_err_rad"] = round(float(np.abs(off - djp).max()), 9)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        out["action_offset_err_rad"] = None
    return out
