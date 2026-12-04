"""Publish a :class:`~agentic_humanoids.deploy.timeline.ReferenceTimeline` as SONIC stream protocol v1.

What the deployment binary does with the stream decides how this publishes (``zmq_endpoint_interface.hpp``,
``streamed_motion_merger.hpp``, ``g1_deploy_onnx_ref.cpp`` at the pinned commit):

* It plays frames at 50 Hz on its own clock and the policy reads up to 45 frames ahead of playback, so every
  message carries frames ``now .. now + lookahead_frames``, not just the current one.
* It keeps only the newest unread message and merges it over what it holds, so one message per tick is enough,
  a lost message is repaired by the next, and a re-plan needs nothing special: the next window simply differs.
* A message that does not end later than the previous one makes it restart playback and re-zero its heading, so
  the same window is never sent twice.

Example (the clock and the socket are injected, so this runs without ZMQ):
    >>> import numpy as np
    >>> from agentic_humanoids.deploy import ReferenceTimeline, unpack
    >>> t, sent = [0.0], []
    >>> pub = ReferencePublisher(ReferenceTimeline(np.zeros(29), [1.0, 0, 0, 0]), send=sent.append, clock=lambda: t[0])
    >>> pub.tick()
    0
    >>> pub.play(np.full((100, 29), 0.1), np.tile([1.0, 0, 0, 0], (100, 1)))   # first and last frame index
    (1, 100)
    >>> t[0] = 0.02; pub.tick()
    1
    >>> _, fields = unpack(sent[-1])
    >>> fields["frame_index"][[0, -1]].tolist(), fields["joint_pos"].shape
    ([1, 61], (61, 29))
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

from agentic_humanoids.deploy.config import StreamConfig, load_stream_config
from agentic_humanoids.deploy.timeline import STREAM_FPS, ReferenceTimeline
from agentic_humanoids.deploy.wire import pack, pack_onboard_command

__all__ = ["ReferencePublisher"]


class ReferencePublisher:
    """Sends one look-ahead window per 50 Hz tick, on a background thread or by calling :meth:`tick`.

    Frame index and wall clock are tied: frame ``k`` is "now" during ``[t0 + k/50, t0 + (k+1)/50)``, where ``t0``
    is the first tick. A late tick therefore skips indices instead of drifting behind the robot.

    Args:
        timeline: the reference to stream; the publisher owns it from here on.
        cfg: stream config, default ``configs/deploy.yaml``.
        send: called with each message's bytes. Default: a ZMQ PUB socket bound to ``cfg.bind_host:cfg.port``,
            opened by :meth:`start` (needs ``pyzmq``).
        clock: monotonic seconds.

    Example:
        >>> import numpy as np
        >>> t, sent = [10.0], []
        >>> pub = ReferencePublisher(ReferenceTimeline(np.zeros(29), [1.0, 0, 0, 0]), send=sent.append, clock=lambda: t[0])
        >>> pub.tick(), pub.tick()            # second call is in the same frame: nothing is re-sent
        (0, 0)
        >>> t[0] += 0.07; pub.tick()          # 3.5 frames later
        3
        >>> pub.sent, pub.skipped
        (2, 2)
    """

    def __init__(
        self,
        timeline: ReferenceTimeline,
        cfg: StreamConfig | None = None,
        *,
        send: Callable[[bytes], object] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.cfg = cfg or load_stream_config()
        self._onboard = self.cfg.wire_format == "onboard_command"
        # The onboard StreamedMotionInput has room for ten consecutive frames.
        self._frames_per_message = 10 if self._onboard else self.cfg.lookahead_frames + 1
        self._timeline = timeline
        self._send = send
        self._clock = clock
        self._lock = threading.Lock()
        self._k0 = timeline.first
        self._t0: float | None = None
        self._last_sent: int | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._socket = None
        #: Messages sent, and frame indices that never started a window because a tick came late.
        self.sent = 0
        self.skipped = 0
        #: Bound TCP port once :meth:`start` has opened the socket.
        self.port: int | None = None

    def now(self) -> int:
        """Frame index of the current clock time.

        Example:
            >>> import numpy as np
            >>> ReferencePublisher(ReferenceTimeline(np.zeros(29), [1.0, 0, 0, 0], start=40), send=print).now()
            40
        """
        if self._t0 is None:
            return self._k0
        return self._k0 + int((self._clock() - self._t0) * STREAM_FPS + 1e-9)

    def play(self, q, root_quat) -> tuple[int, int]:
        """Start a motion on the next frame, replacing whatever was planned from there on.

        The caller is responsible for the motion starting near the pose being held or played: the binary moves
        straight to what the stream holds.

        Args:
            q: (N, 29) joint angles at 50 Hz, MuJoCo order, rad.
            root_quat: (N, 4) pelvis orientation, wxyz.

        Returns:
            Frame indices of the motion's first and last frame. The motion has played once ``now() >= last``.

        Example:
            >>> import numpy as np
            >>> pub = ReferencePublisher(ReferenceTimeline(np.zeros(29), [1.0, 0, 0, 0]), send=lambda m: None)
            >>> pub.play(np.zeros((50, 29)), np.tile([1.0, 0, 0, 0], (50, 1)))
            (1, 50)
        """
        with self._lock:
            at = self.now() + 1
            self._timeline.splice(at, q, root_quat)
            return at, self._timeline.last

    def tick(self) -> int:
        """Send the window for the current frame unless it was already sent; return that frame index.

        Example:
            >>> import numpy as np
            >>> sent = []
            >>> pub = ReferencePublisher(ReferenceTimeline(np.zeros(29), [1.0, 0, 0, 0]), send=sent.append)
            >>> pub.tick(), len(sent)
            (0, 1)
        """
        if self._send is None:
            raise RuntimeError("no socket: call start() first, or pass send=")
        with self._lock:
            if self._t0 is None:
                self._t0 = self._clock()
            k = self.now()
            if self._last_sent is not None and k <= self._last_sent:
                return k
            fields = self._timeline.window(k, self._frames_per_message)
            self._timeline.drop_before(k)
            if self._last_sent is not None:
                self.skipped += k - self._last_sent - 1
            self._last_sent = k
            self.sent += 1
        encode = pack_onboard_command if self._onboard else pack
        self._send(encode(fields, topic=self.cfg.topic))
        return k

    def start(self) -> ReferencePublisher:
        """Open the socket if none was injected and start ticking at 50 Hz on a daemon thread.

        Example:
            >>> import numpy as np, time
            >>> sent = []
            >>> pub = ReferencePublisher(ReferenceTimeline(np.zeros(29), [1.0, 0, 0, 0]), send=sent.append).start()
            >>> time.sleep(0.1); pub.stop()
            >>> 1 <= len(sent) <= 7
            True
        """
        if self._thread is not None:
            raise RuntimeError("already started")
        if self._send is None:
            self._open_socket()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="reference-publisher", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        """Stop the thread and close the socket. The binary then holds the last frame it received.

        Example:
            >>> import numpy as np
            >>> pub = ReferencePublisher(ReferenceTimeline(np.zeros(29), [1.0, 0, 0, 0]), send=lambda m: None)
            >>> pub.start().stop(); pub.stop()      # stopping twice is fine
        """
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        if self._socket is not None:
            self._socket.close(linger=0)
            self._socket = None
            self._send = None

    def __enter__(self) -> ReferencePublisher:
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    def _run(self) -> None:
        while not self._stop.is_set():
            k = self.tick()
            next_frame_at = self._t0 + (k - self._k0 + 1) / STREAM_FPS
            self._stop.wait(max(0.0, next_frame_at - self._clock()))

    def _open_socket(self) -> None:
        try:
            import zmq
        except ImportError as e:
            raise ImportError(
                "ReferencePublisher needs pyzmq: pip install 'agentic_humanoids[deploy]'"
            ) from e
        sock = zmq.Context.instance().socket(zmq.PUB)
        sock.setsockopt(zmq.SNDHWM, self.cfg.send_queue_messages)
        endpoint = f"tcp://{self.cfg.bind_host}"
        if self.cfg.port:
            sock.bind(f"{endpoint}:{self.cfg.port}")
            self.port = self.cfg.port
        else:
            self.port = sock.bind_to_random_port(endpoint)
        self._socket, self._send = sock, sock.send
