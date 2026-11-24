"""Button success detector computed from simulator state (issue 085; contact rule = 085 amended).

``ButtonDetector.update(state)`` is called once per control step (50 Hz) with a :class:`SimState` and evaluates two
rules side by side; ``DetectorConfig.require_contact`` picks the one that decides ``pressed`` / ``success``:

* **contact rule (default, ``require_contact: true``)**: pressed iff the cap travel is >= ``press_threshold_m`` for
  >= ``min_consecutive_steps`` consecutive steps AND on each of those steps a hand body pushes the cap with
  >= ``contact_force_min_n`` (PhysX contact sensor on the cap, ``cap_contact.py``) AND no non-hand body pushes it with
  >= ``non_hand_force_max_n``. Contact comes from ``state.contact`` or, when that is None, from the live
  ``ButtonSceneHandle``'s sensor (``live_contact``). ``activating_link`` = the Dex3 link that carried the most force
  over the activating steps (e.g. ``right_hand_index_1_link``).
* **legacy proximity rule (``require_contact: false``)**: travel >= threshold for N steps AND the NEAREST robot
  body/marker to the cap is a hand link (``*_wrist_yaw_link``) within ``hand_attribution_max_m`` - proximity, not
  contact (a forearm or a prop pressing near the hand passes it). Kept selectable; its verdict is always reported
  (``success_legacy``).

When no contact data exists at all (no simulator in the process: kinematic fakes, CPU replays), ``missing_contact``
decides: ``legacy`` (default; verdict = legacy, ``rule = "proximity_fallback_no_contact_data"``) or ``fail``.

Example (contact rule with synthetic contact):
    >>> import numpy as np
    >>> from agentic_humanoids.sim.cap_contact import CapContact, clear_live_handle
    >>> clear_live_handle()
    >>> det = ButtonDetector()
    >>> push = CapContact(hand_push_n=2.6, total_push_n=2.6, total_force_n=2.6,
    ...                   hand_body_push_n={"right_wrist_yaw_link": 2.6}, link_force_n={"right_hand_index_1_link": 2.6})
    >>> names = ["torso_link", "right_wrist_yaw_link"]
    >>> for k, tr in enumerate([0, 0, 0.006, 0.007, 0.007]):
    ...     st = det.update(SimState(step=k, button_travel=tr, button_pos=np.zeros(3), body_names=names,
    ...                              body_pos=np.array([[-0.3, 0, 0], [0.01, 0, 0]]), contact=push if tr else CapContact()))
    >>> r = det.result()
    >>> r["success"], r["rule"], r["activating_link"], r["peak_hand_force_n"], r["success_legacy"]
    (True, 'contact', 'right_hand_index_1_link', 2.6, True)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fnmatch import fnmatch

import numpy as np

from .cap_contact import CapContact, live_cap_contact
from .config import DetectorConfig


@dataclass
class SimState:
    """One control step of simulator state needed by the detector.

    Attributes:
        step: control step index.
        button_travel: cap depression in metres (>= 0).
        button_pos: (3,) world position of the cap's rest-face centre (the target point).
        body_names: names of robot bodies, length B.
        body_pos: (B, 3) world positions of robot body frames.
        extra_points: optional named (3,) marker points (e.g. the hand's front contact point) that are
            treated as part of the body named by ``extra_owner``.
        extra_owner: maps an extra-point name to the body it is rigidly attached to.
        contact: cap contact at this step (:class:`~agentic_humanoids.sim.cap_contact.CapContact`); None = not given
            (the detector then reads the live simulator's cap sensor if there is one).

    Example:
        >>> SimState(0, 0.0, np.zeros(3), ['pelvis'], np.zeros((1, 3))).contact is None
        True
    """

    step: int
    button_travel: float
    button_pos: np.ndarray
    body_names: list[str]
    body_pos: np.ndarray
    extra_points: dict[str, np.ndarray] = field(default_factory=dict)
    extra_owner: dict[str, str] = field(default_factory=dict)
    contact: CapContact | None = None


@dataclass
class PressState:
    """Detector output after an update (API of issue 085, extended).

    Attributes:
        pressed: latched success under the configured rule.
        travel_m: current depression.
        first_press_step: control step at which the successful press began (-1 if none yet).
        min_hand_dist_m: running minimum distance from any hand link/marker to ``button_pos``.
        max_travel_m: running maximum depression regardless of who pressed.
        activating_body: body judged to have activated the cap ('' if none): under the contact rule the hand body
            (``*_wrist_yaw_link``) whose contact pressed it, under the legacy rule the nearest body.
        pressed_contact: contact-rule verdict.
        pressed_legacy: legacy proximity-rule verdict.
        activating_link: Dex3 link that pressed (contact rule; '' if none).
        hand_force_n: hand push on the cap at this step (N; 0 without contact data).

    Example:
        >>> PressState().first_press_step, PressState().pressed_legacy
        (-1, False)
    """

    pressed: bool = False
    travel_m: float = 0.0
    first_press_step: int = -1
    min_hand_dist_m: float = float("inf")
    max_travel_m: float = 0.0
    activating_body: str = ""
    pressed_contact: bool = False
    pressed_legacy: bool = False
    activating_link: str = ""
    hand_force_n: float = 0.0


class ButtonDetector:
    """Stateful detector. See module docstring for the two rules.

    Args:
        cfg: detector config (default ``DetectorConfig()``: contact rule).
        env_id: env whose live cap sensor is read when a state carries no contact.

    Example:
        >>> ButtonDetector().cfg.press_threshold_m, ButtonDetector().cfg.require_contact
        (0.005, True)
    """

    def __init__(self, cfg: DetectorConfig | None = None, env_id: int = 0) -> None:
        """Create a detector.

        Example:
            >>> ButtonDetector().update(SimState(0, 0.0, np.zeros(3), ["pelvis"], np.ones((1, 3)))).pressed
            False
        """
        self.cfg = cfg or DetectorConfig()
        self.env_id = int(env_id)
        self.reset()

    def reset(self) -> None:
        """Clear all state (call at the start of every episode).

        Example:
            >>> d = ButtonDetector(); d.reset(); d.result()['success']
            False
        """
        self._state = PressState()
        # legacy rule
        self._run, self._run_start, self._run_bodies, self._non_hand_steps = 0, -1, [], 0
        self._legacy_first, self._legacy_body = -1, ""
        # contact rule
        self._crun, self._crun_start, self._crun_links, self._crun_bodies = 0, -1, {}, {}
        self._contact_first, self._contact_link, self._contact_body = -1, "", ""
        self._contact_seen, self._contact_available = False, False
        self._peak = {"hand": 0.0, "total": 0.0, "non_hand_push": 0.0, "link": 0.0}
        self._n_contact_steps, self._first_contact_step = 0, -1
        self._non_hand_push_steps, self._uncontacted_steps = 0, 0
        self._trace: list[tuple] = []

    def _is_hand(self, name: str) -> bool:
        return any(fnmatch(name, p) for p in self.cfg.hand_link_patterns)

    def _distances(self, s: SimState) -> tuple[np.ndarray, list[str]]:
        names, d = list(s.body_names), np.linalg.norm(np.asarray(s.body_pos) - s.button_pos, axis=1)
        d = list(d)
        for k, p in s.extra_points.items():  # marker distances count for their owner body
            names.append(s.extra_owner.get(k, k))
            d.append(float(np.linalg.norm(np.asarray(p) - s.button_pos)))
        return np.asarray(d), names

    def _update_legacy(self, state: SimState, d: np.ndarray, names: list[str], over: bool) -> None:
        if self._legacy_first >= 0:
            return
        if over:
            nearest = int(np.argmin(d))
            if self._is_hand(names[nearest]) and d[nearest] <= self.cfg.hand_attribution_max_m:
                if self._run == 0:
                    self._run_start = state.step
                self._run += 1
                self._run_bodies.append(names[nearest])
                if self._run >= self.cfg.min_consecutive_steps:
                    self._legacy_first, self._legacy_body = self._run_start, self._run_bodies[0]
            else:
                self._run, self._run_bodies = 0, []
                self._non_hand_steps += 1
                self._legacy_body = self._legacy_body or names[nearest]
        else:
            self._run, self._run_bodies = 0, []

    def _update_contact(self, state: SimState, c: CapContact | None, over: bool) -> None:
        if c is None:
            return
        self._contact_seen = True
        self._contact_available |= bool(c.available)
        cfg, pk = self.cfg, self._peak
        touching = c.hand_contact(cfg.contact_force_min_n)
        pushed_by_other = c.available and c.non_hand_push_n >= cfg.non_hand_force_max_n
        pk["hand"], pk["total"] = max(pk["hand"], c.hand_push_n), max(pk["total"], c.total_push_n)
        pk["non_hand_push"] = max(pk["non_hand_push"], c.non_hand_push_n)
        if touching:
            self._n_contact_steps += 1
            if self._first_contact_step < 0:
                self._first_contact_step = state.step
        if over:
            self._non_hand_push_steps += int(pushed_by_other)
            self._uncontacted_steps += int(not touching)
        if self._contact_first >= 0:
            return
        if over and touching and not pushed_by_other:
            if self._crun == 0:
                self._crun_start, self._crun_links, self._crun_bodies = state.step, {}, {}
            self._crun += 1
            for k, v in c.link_force_n.items():
                self._crun_links[k] = self._crun_links.get(k, 0.0) + v
            for k, v in c.hand_body_push_n.items():
                self._crun_bodies[k] = self._crun_bodies.get(k, 0.0) + v
            if self._crun >= cfg.min_consecutive_steps:
                self._contact_first = self._crun_start
                self._contact_link = max(self._crun_links, key=self._crun_links.get) if self._crun_links else ""
                self._contact_body = max(self._crun_bodies, key=self._crun_bodies.get) if self._crun_bodies else ""
        else:
            self._crun = 0

    def update(self, state: SimState) -> PressState:
        """Consume one control step and return the current :class:`PressState`.

        Args:
            state: simulator state for this step.

        Returns:
            Snapshot (the same object is mutated and returned each call).

        Example:
            >>> from agentic_humanoids.sim.cap_contact import clear_live_handle; clear_live_handle()
            >>> det = ButtonDetector()
            >>> st = det.update(SimState(0, 0.0, np.zeros(3), ["left_wrist_yaw_link"], np.array([[0.0, 0.0, 0.2]])))
            >>> round(st.min_hand_dist_m, 2), st.pressed
            (0.2, False)
        """
        contact = state.contact
        if contact is None and self.cfg.live_contact:
            contact = live_cap_contact(self.env_id)
        d, names = self._distances(state)
        st = self._state
        hand_idx = [i for i, n in enumerate(names) if self._is_hand(n)]
        if hand_idx:
            st.min_hand_dist_m = min(st.min_hand_dist_m, float(d[hand_idx].min()))
        st.travel_m = float(state.button_travel)
        st.max_travel_m = max(st.max_travel_m, st.travel_m)
        over = st.travel_m >= self.cfg.press_threshold_m
        self._update_legacy(state, d, names, over)
        self._update_contact(state, contact, over)
        if contact is not None:
            self._trace.append((int(state.step), st.travel_m, contact.hand_push_n, contact.total_push_n,
                                contact.non_hand_push_n, contact.top_link))  # fmt: skip
        st.hand_force_n = float(contact.hand_push_n) if contact is not None else 0.0
        st.pressed_legacy, st.pressed_contact = self._legacy_first >= 0, self._contact_first >= 0
        st.activating_link = self._contact_link
        rule = self.rule
        if rule == "contact":
            st.pressed, st.first_press_step = st.pressed_contact, self._contact_first
            st.activating_body = self._contact_body
        elif rule == "no_contact_fail":
            st.pressed, st.first_press_step, st.activating_body = False, -1, ""
        else:  # legacy or proximity_fallback_no_contact_data
            st.pressed, st.first_press_step = st.pressed_legacy, self._legacy_first
            st.activating_body = self._legacy_body
        return st

    @property
    def rule(self) -> str:
        """Rule that decides ``pressed``: ``contact``, ``legacy``, ``proximity_fallback_no_contact_data`` or
        ``no_contact_fail``.

        Example:
            >>> ButtonDetector(DetectorConfig(require_contact=False)).rule
            'legacy'
        """
        if not self.cfg.require_contact:
            return "legacy"
        if self._contact_seen:
            return "contact"
        return "proximity_fallback_no_contact_data" if self.cfg.missing_contact == "legacy" else "no_contact_fail"

    def contact_trace(self) -> dict[str, np.ndarray]:
        """Per-step contact record of every update that had contact data: ``step, travel_m, hand_push_n,
        total_push_n, non_hand_push_n`` (float arrays) and ``top_link`` (str array).

        Example:
            >>> ButtonDetector().contact_trace()["step"].shape
            (0,)
        """
        cols = list(zip(*self._trace)) if self._trace else [[]] * 6
        keys = ("step", "travel_m", "hand_push_n", "total_push_n", "non_hand_push_n")
        out = {k: np.asarray(v, dtype=np.float64) for k, v in zip(keys, cols[:5])}
        out["step"] = out["step"].astype(np.int64)
        out["top_link"] = np.asarray(cols[5], dtype=str)
        return out

    def result(self) -> dict:
        """Final summary dict.

        Keys (085): ``success`` (configured rule), ``first_activation_step``, ``max_depression_m``,
        ``min_hand_button_dist_m``, ``activating_body``, ``non_hand_activation_steps`` (steps over threshold attributed
        to a non-hand body: legacy = nearest body not a hand; contact rule = a non-hand body pushed >= the limit).
        Added (contact rule): ``rule``, ``contact_data`` (``sensor``/``unavailable``/``none``), ``success_contact``,
        ``success_legacy``, ``first_activation_step_contact`` / ``_legacy``, ``activating_link``,
        ``activating_body_legacy``, ``peak_hand_force_n``, ``peak_total_force_n``, ``peak_non_hand_push_n``,
        ``hand_contact_steps``, ``first_hand_contact_step``, ``uncontacted_travel_steps`` (over threshold without hand
        contact), ``contact_force_min_n``.

        Example:
            >>> sorted(ButtonDetector().result())[:2]
            ['activating_body', 'activating_body_legacy']
        """
        s, pk = self._state, self._peak
        rule = self.rule
        contact_rule = rule == "contact"
        return {
            "success": bool(s.pressed),
            "first_activation_step": s.first_press_step,
            "max_depression_m": s.max_travel_m,
            "min_hand_button_dist_m": s.min_hand_dist_m if np.isfinite(s.min_hand_dist_m) else None,
            "activating_body": s.activating_body,
            "non_hand_activation_steps": self._non_hand_push_steps if contact_rule else self._non_hand_steps,
            "rule": rule,
            "contact_data": ("sensor" if self._contact_available else "unavailable") if self._contact_seen else "none",
            "success_contact": bool(self._contact_first >= 0),
            "success_legacy": bool(self._legacy_first >= 0),
            "first_activation_step_contact": self._contact_first,
            "first_activation_step_legacy": self._legacy_first,
            "activating_link": self._contact_link,
            "activating_body_legacy": self._legacy_body,
            "peak_hand_force_n": round(pk["hand"], 4),
            "peak_total_force_n": round(pk["total"], 4),
            "peak_non_hand_push_n": round(pk["non_hand_push"], 4),
            "hand_contact_steps": self._n_contact_steps,
            "first_hand_contact_step": self._first_contact_step,
            "uncontacted_travel_steps": self._uncontacted_steps,
            "contact_force_min_n": self.cfg.contact_force_min_n,
        }
