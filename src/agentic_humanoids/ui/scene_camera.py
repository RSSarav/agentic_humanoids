"""The real page's "Scene camera (sim)" panel source: a third-person camera of the robot, only with the sim profile.

The sim robot (``scripts/real/sim/sim_robot.py --scene-cam-port``) renders a tracking three-quarter view of the robot
and the box and serves it with the ``rs_stream_server.py`` protocol (colour JPEG, empty depth); ``sim_ui.sh`` writes
``AH_ROBOT_SCENE_CAM=127.0.0.1:<port>`` into the sim hosts profile. The panel appears only when the profile is the sim
(``AH_ROBOT_KIND=sim``) and names that address: a real robot profile never shows it (a physical scene camera could
later feed the same panel through the same protocol, behind its own switch).

Example:
    >>> scene_camera_address({"AH_ROBOT_KIND": "sim", "AH_ROBOT_SCENE_CAM": "127.0.0.1:45106"})
    ('127.0.0.1', 45106)
    >>> scene_camera_address({"AH_ROBOT_SCENE_CAM": "127.0.0.1:45106"}) is None   # not the sim profile
    True
"""

from __future__ import annotations

from typing import Any

__all__ = ["scene_camera_address", "SceneCamera", "scene_camera_from_hosts"]


def scene_camera_address(hosts: dict[str, str]) -> tuple[str, int] | None:
    """``(host, port)`` of the scene camera in a hosts profile; None unless ``AH_ROBOT_KIND=sim`` and
    ``AH_ROBOT_SCENE_CAM=host:port`` is well formed.

    Example: see the module docstring; a bad value is ignored:
        >>> scene_camera_address({"AH_ROBOT_KIND": "sim", "AH_ROBOT_SCENE_CAM": "nohost"}) is None
        True
    """
    if (hosts.get("AH_ROBOT_KIND") or "").strip() != "sim":
        return None
    v = (hosts.get("AH_ROBOT_SCENE_CAM") or "").strip()
    host, _, port = v.rpartition(":")
    if not host or not port.isdigit() or not (0 < int(port) < 65536):
        return None
    return host, int(port)


class SceneCamera:
    """The scene camera stream: ``latest_jpeg()`` / ``describe()`` / ``close()`` like the head camera (the panel's MJPEG
    route serves either). ``reader`` is the rs_stream client (default :class:`agentic_humanoids.real.head_camera.
    RsStreamHeadCamera`).

    Example (nothing listens: no frame, the panel says why)::

        cam = SceneCamera("127.0.0.1", 9); time.sleep(0.5)
        cam.latest_jpeg(), cam.describe()["source"]    # (None, 'sim scene camera (127.0.0.1:9)')
    """

    def __init__(self, host: str, port: int, stale_s: float = 5.0, reader: Any = None) -> None:
        if reader is None:
            from agentic_humanoids.real.head_camera import RsStreamHeadCamera

            reader = RsStreamHeadCamera(host, port, stale_s=stale_s)
        self.host, self.port, self.reader = host, int(port), reader

    def latest_jpeg(self) -> bytes | None:
        """Newest JPEG (None when none or stale).

        Example: see the class docstring.
        """
        return self.reader.latest_jpeg()

    def describe(self) -> dict[str, Any]:
        """Source, measured rate, age, last error (the reader's), named as the sim scene camera.

        Example: see the class docstring.
        """
        d = dict(self.reader.describe())
        d["source"] = f"sim scene camera ({self.host}:{self.port})"
        d["kind"] = "sim"
        return d

    def close(self) -> None:
        """Stop the reader.

        Example: see the class docstring.
        """
        self.reader.close()


def scene_camera_from_hosts(hosts: dict[str, str], stale_s: float = 5.0, reader_factory: Any = None) -> SceneCamera | None:
    """The scene camera of a hosts profile (None for a real profile or without ``AH_ROBOT_SCENE_CAM``).

    Example:
        >>> class R:
        ...     def latest_jpeg(self): return b"j"
        ...     def describe(self): return {"source": "x", "measured_fps": 12.0}
        ...     def close(self): pass
        >>> c = scene_camera_from_hosts({"AH_ROBOT_KIND": "sim", "AH_ROBOT_SCENE_CAM": "127.0.0.1:45106"},
        ...                             reader_factory=lambda h, p, s: R())
        >>> c.latest_jpeg(), c.describe()["source"]
        (b'j', 'sim scene camera (127.0.0.1:45106)')
        >>> scene_camera_from_hosts({"AH_ROBOT_KIND": "real", "AH_ROBOT_SCENE_CAM": "127.0.0.1:45106"}) is None
        True
    """
    addr = scene_camera_address(hosts)
    if addr is None:
        return None
    reader = reader_factory(addr[0], addr[1], stale_s) if reader_factory is not None else None
    return SceneCamera(addr[0], addr[1], stale_s, reader)
