"""Online contact on the button cap: a PhysX contact sensor and the per-step :class:`CapContact` record.

The cap link (``/World/envs/env_<e>/ButtonScene/button_cap``) gets an Isaac Lab ``ContactSensor`` whose force matrix is
filtered to the robot's two hand bodies (``left/right_wrist_yaw_link``; each carries its merged Dex3 palm + finger
links, see ``dex3_hulls.py``); its net force covers ANY body (hand, forearm, a prop, ...). Per step and env,
:class:`CapContactReader` turns that into a :class:`CapContact`:

* ``hand_push_n`` - hand force on the cap along the press axis (sum of both hand bodies),
* ``total_push_n`` / ``total_force_n`` - net contact force on the cap from any body (press-axis component / norm),
* ``non_hand_push_n`` / ``non_hand_force_n`` - net minus the hand part (what something else does to the cap),
* ``link_force_n`` - normal force per Dex3 link: every PhysX contact point on a hand body is attributed to the link
  whose collision hull is nearest to it (contact point in the wrist frame), e.g. ``right_hand_index_1_link``.

Live link to the detector: every :class:`~agentic_humanoids.sim.scene_builder.ButtonSceneHandle` registers itself
(:func:`register_live_handle`), so ``ButtonDetector.update`` can read the live cap contact when its caller (e.g. the
orchestrator runtime) passes none (:func:`live_cap_contact`).

Example (pure part):
    >>> c = CapContact(hand_push_n=2.4, total_push_n=2.4, total_force_n=2.5, link_force_n={"right_hand_index_1_link": 2.5})
    >>> c.top_link, c.hand_contact(0.5), round(c.non_hand_push_n, 1)
    ('right_hand_index_1_link', True, 0.0)
"""

from __future__ import annotations

import weakref
from dataclasses import asdict, dataclass, field

import numpy as np

from .dex3_hulls import HAND_BODIES, HAND_LINKS, hand_side, load_link_hulls, nearest_link
from .placement import quat_wxyz_to_matrix

SENSOR_KEY = "button_cap_contact"


@dataclass
class CapContact:
    """Contact on the cap at one control step (forces in N, from the last physics sub-step).

    Attributes:
        hand_push_n: hand bodies' force on the cap along the press axis (>= 0).
        total_push_n: net contact force on the cap from any body, press-axis component (>= 0).
        total_force_n: norm of that net force.
        non_hand_push_n: |(net - hand) . press axis|: what non-hand bodies push.
        non_hand_force_n: |net - hand|.
        hand_body_push_n: press-axis force per hand body (``left/right_wrist_yaw_link``).
        link_force_n: contact normal force per Dex3 link (attributed by nearest hull); links without contact omitted.
        available: False when the scene has no cap sensor (a live simulator without contact data).
        source: ``sensor`` (PhysX), ``synthetic`` (tests) or ``none``.

    Example:
        >>> CapContact.unavailable().available, CapContact().top_link
        (False, '')
    """

    hand_push_n: float = 0.0
    total_push_n: float = 0.0
    total_force_n: float = 0.0
    non_hand_push_n: float = 0.0
    non_hand_force_n: float = 0.0
    hand_body_push_n: dict[str, float] = field(default_factory=dict)
    link_force_n: dict[str, float] = field(default_factory=dict)
    available: bool = True
    source: str = "synthetic"

    @classmethod
    def unavailable(cls) -> CapContact:
        """Record for a live scene without a cap sensor.

        Example:
            >>> CapContact.unavailable().source
            'none'
        """
        return cls(available=False, source="none")

    @property
    def top_link(self) -> str:
        """Dex3 link with the largest normal force ('' if none).

        Example:
            >>> CapContact(link_force_n={"a": 1.0, "b": 2.0}).top_link
            'b'
        """
        return max(self.link_force_n, key=self.link_force_n.get) if self.link_force_n else ""

    def hand_contact(self, min_n: float) -> bool:
        """True when the hand pushes the cap with at least ``min_n`` along the press axis.

        Example:
            >>> CapContact(hand_push_n=0.3).hand_contact(0.5)
            False
        """
        return self.available and self.hand_push_n >= min_n

    def to_dict(self) -> dict:
        """JSON-ready dict.

        Example:
            >>> sorted(CapContact().to_dict())[:2]
            ['available', 'hand_body_push_n']
        """
        return asdict(self)


def cap_contact_sensor_cfg(contact_cfg, cap_prim: str = "{ENV_REGEX_NS}/ButtonScene/button_cap"):
    """Isaac Lab ``ContactSensorCfg`` on the cap, filtered to the hand bodies (sonic env only).

    The button articulation must be spawned with ``activate_contact_sensors=True`` (``scene_builder`` does it).

    Example:
        >>> cap_contact_sensor_cfg(CapContactConfig()).filter_prim_paths_expr      # doctest: +SKIP
        ['{ENV_REGEX_NS}/Robot/left_wrist_yaw_link', '{ENV_REGEX_NS}/Robot/right_wrist_yaw_link']
    """
    from isaaclab.sensors import ContactSensorCfg

    return ContactSensorCfg(
        prim_path=cap_prim,
        filter_prim_paths_expr=[f"{contact_cfg.robot_prim}/{b}" for b in contact_cfg.hand_bodies],
        history_length=0, track_air_time=False, track_contact_points=True,
        max_contact_data_count_per_prim=int(contact_cfg.max_contacts_per_body), debug_vis=False,
    )  # fmt: skip


def contact_from_forces(net_w: np.ndarray, hand_w: np.ndarray, axis: np.ndarray, hand_bodies=HAND_BODIES,
                        link_force_n: dict[str, float] | None = None) -> CapContact:  # fmt: skip
    """Pure: build a :class:`CapContact` from the sensor's net force (3,), the hand force matrix (H, 3) and the press
    axis (3,) (all world frame).

    Example:
        >>> c = contact_from_forces(np.array([3.0, 0, 0.4]), np.array([[0, 0, 0], [1.0, 0, 0.4]]), np.array([1.0, 0, 0]))
        >>> round(c.hand_push_n, 2), round(c.non_hand_push_n, 2), c.hand_body_push_n["right_wrist_yaw_link"]
        (1.0, 2.0, 1.0)
    """
    net_w, hand_w, d = np.asarray(net_w, float), np.atleast_2d(np.asarray(hand_w, float)), np.asarray(axis, float)
    d = d / np.linalg.norm(d)
    rest = net_w - hand_w.sum(axis=0)
    per = {b: float(abs(f @ d)) for b, f in zip(hand_bodies, hand_w)}
    return CapContact(hand_push_n=float(abs(hand_w.sum(axis=0) @ d)), total_push_n=float(abs(net_w @ d)),
                      total_force_n=float(np.linalg.norm(net_w)), non_hand_push_n=float(abs(rest @ d)),
                      non_hand_force_n=float(np.linalg.norm(rest)), hand_body_push_n=per,
                      link_force_n=dict(link_force_n or {}), source="sensor")  # fmt: skip


def attribute_links(points_w: np.ndarray, forces_n: np.ndarray, body: str, wrist_pos_w: np.ndarray,
                    wrist_quat_wxyz: np.ndarray) -> dict[str, float]:  # fmt: skip
    """Pure: sum contact normal forces per Dex3 link of ``body`` (points world frame, wrist pose world, wxyz).

    Example:
        >>> attribute_links(np.array([[0.215, 0.0, 0.03]]), np.array([2.0]), "right_wrist_yaw_link", np.zeros(3),
        ...                 np.array([1.0, 0, 0, 0]))
        {'right_hand_index_1_link': 2.0}
    """
    if len(points_w) == 0:
        return {}
    R = quat_wxyz_to_matrix(np.asarray(wrist_quat_wxyz, float))
    local = (np.asarray(points_w, float) - np.asarray(wrist_pos_w, float)) @ R
    out: dict[str, float] = {}
    for link, f in zip(nearest_link(local, hand_side(body), load_link_hulls()), np.asarray(forces_n, float)):
        out[link] = out.get(link, 0.0) + float(f)
    return out


class CapContactReader:
    """Reads the cap sensor of a live Isaac Lab scene (sonic env only).

    Args:
        scene: the ``InteractiveScene`` (holds ``button_scene``, ``robot`` and :data:`SENSOR_KEY`).
        hand_bodies: robot bodies of the sensor's filters, in filter order.

    Example (GPU)::

        r = CapContactReader(env.scene); r.read(0).hand_push_n        # 0.0 while nothing touches the cap
    """

    def __init__(self, scene, hand_bodies=HAND_BODIES, robot_key: str = "robot") -> None:
        self.sensor = scene[SENSOR_KEY]
        self.art = scene["button_scene"]
        self.robot = scene[robot_key]
        self.hand_bodies = tuple(hand_bodies)
        self.body_idx = [int(i) for i in self.robot.find_bodies(list(self.hand_bodies), preserve_order=True)[0]]

    def _dt(self) -> float:
        dt = getattr(self.sensor, "_sim_physics_dt", None)
        if dt is None:
            import isaaclab.sim as sim_utils

            dt = sim_utils.SimulationContext.instance().get_physics_dt()
        return float(dt)

    def read(self, env_id: int = 0) -> CapContact:
        """Contact on env ``env_id``'s cap after the last physics step.

        Example (GPU)::

            reader.read(0).link_force_n            # {'right_hand_index_1_link': 2.7} during a finger press
        """
        import torch

        e = int(env_id)
        data = self.sensor.data
        net = data.net_forces_w[e, 0].double().cpu().numpy()
        hand = data.force_matrix_w[e, 0].double().cpu().numpy()  # (H, 3) in filter order
        q = self.art.data.root_quat_w[e].double().cpu().numpy()
        axis = quat_wxyz_to_matrix(q)[:, 0]  # wall-frame +x = press direction
        links: dict[str, float] = {}
        if np.linalg.norm(hand) > 0:
            f, pts, _n, _s, cnt, start = self.sensor.contact_physx_view.get_contact_data(dt=self._dt())
            nb = self.sensor.num_bodies
            cnt, start = cnt.view(-1, len(self.hand_bodies)), start.view(-1, len(self.hand_bodies))
            wp = self.robot.data.body_pos_w[e, self.body_idx].double().cpu().numpy()
            wq = self.robot.data.body_quat_w[e, self.body_idx].double().cpu().numpy()
            row = e * nb
            for j, body in enumerate(self.hand_bodies):
                c, s0 = int(cnt[row, j]), int(start[row, j])
                if c <= 0:
                    continue
                sl = slice(s0, s0 + c)
                p_w = torch.as_tensor(pts[sl]).double().cpu().numpy().reshape(-1, 3)
                f_n = torch.as_tensor(f[sl]).double().cpu().numpy().reshape(-1)
                for k, v in attribute_links(p_w, np.abs(f_n), body, wp[j], wq[j]).items():
                    links[k] = links.get(k, 0.0) + v
        return contact_from_forces(net, hand, axis, self.hand_bodies, links)

    def read_arrays(self, env_ids) -> dict[str, np.ndarray]:
        """Per-env telemetry arrays: ``cap_hand_force_n (N,2)`` (press-axis, left/right), ``cap_total_force_n (N,)``,
        ``cap_non_hand_force_n (N,)`` (norms), ``cap_non_hand_push_n (N,)``, ``cap_link_force_n (N,18)``
        (columns = :data:`HAND_LINKS`).

        Example (GPU)::

            reader.read_arrays([0])["cap_link_force_n"].shape     # (1, 18)
        """
        return contact_arrays([self.read(int(e)) for e in env_ids])


def contact_arrays(contacts: list[CapContact]) -> dict[str, np.ndarray]:
    """Pure: stack :class:`CapContact` records into the telemetry arrays (see :meth:`CapContactReader.read_arrays`).

    Example:
        >>> a = contact_arrays([CapContact(hand_body_push_n={"right_wrist_yaw_link": 2.0}, link_force_n={"right_hand_index_1_link": 2.1})])
        >>> a["cap_hand_force_n"].tolist(), float(a["cap_link_force_n"][0, HAND_LINKS.index("right_hand_index_1_link")])
        ([[0.0, 2.0]], 2.1)
    """
    out = {
        "cap_hand_force_n": np.array([[c.hand_body_push_n.get(b, 0.0) for b in HAND_BODIES] for c in contacts], float),
        "cap_total_force_n": np.array([c.total_force_n for c in contacts], float),
        "cap_non_hand_force_n": np.array([c.non_hand_force_n for c in contacts], float),
        "cap_non_hand_push_n": np.array([c.non_hand_push_n for c in contacts], float),
        "cap_link_force_n": np.array([[c.link_force_n.get(n, 0.0) for n in HAND_LINKS] for c in contacts], float),
    }
    return out


def contacts_from_arrays(arrs) -> list[CapContact]:
    """Pure: inverse of :func:`contact_arrays` for recorded telemetry (``cap_*`` keys, one row per step); the total
    press-axis force is not recorded, so ``total_push_n`` = hand + non-hand push.

    Example:
        >>> a = contact_arrays([CapContact(hand_push_n=2.0, hand_body_push_n={"right_wrist_yaw_link": 2.0},
        ...                                link_force_n={"right_hand_index_1_link": 2.1})])
        >>> c = contacts_from_arrays(a)[0]; c.hand_push_n, c.top_link, c.source
        (2.0, 'right_hand_index_1_link', 'sensor')
    """
    hand = np.asarray(arrs["cap_hand_force_n"], float)
    links = np.asarray(arrs["cap_link_force_n"], float)
    tot, nh = np.asarray(arrs["cap_total_force_n"], float), np.asarray(arrs["cap_non_hand_force_n"], float)
    nhp = np.asarray(arrs["cap_non_hand_push_n"], float) if "cap_non_hand_push_n" in arrs else nh
    out = []
    for k in range(len(hand)):
        lf = {n: float(v) for n, v in zip(HAND_LINKS, links[k]) if v > 0}
        out.append(CapContact(hand_push_n=float(hand[k].sum()), total_push_n=float(hand[k].sum() + nhp[k]),
                              total_force_n=float(tot[k]), non_hand_push_n=float(nhp[k]), non_hand_force_n=float(nh[k]),
                              hand_body_push_n={b: float(v) for b, v in zip(HAND_BODIES, hand[k])}, link_force_n=lf,
                              source="sensor"))  # fmt: skip
    return out


# ---------------------------------------------------------------------- live registry (one simulator per process)
_LIVE: list = []


def register_live_handle(handle) -> None:
    """Remember the newest live ``ButtonSceneHandle`` (weakly) so the detector can read its cap sensor.

    Example (GPU)::

        register_live_handle(ButtonSceneHandle(env.scene))     # done by ButtonSceneHandle.__init__
    """
    _LIVE[:] = [weakref.ref(handle)]


def clear_live_handle() -> None:
    """Forget the live handle (tests, or after the simulator closed).

    Example:
        >>> clear_live_handle(); live_cap_contact(0) is None
        True
    """
    _LIVE.clear()


def live_cap_contact(env_id: int = 0) -> CapContact | None:
    """Cap contact of the live handle (``CapContact.unavailable()`` if it has no sensor), or None if no simulator
    handle exists in this process.

    Example:
        >>> clear_live_handle(); live_cap_contact() is None
        True
    """
    h = _LIVE[0]() if _LIVE else None
    if h is None:
        return None
    return h.cap_contact(env_id)
