"""Record what SONIC's deployment binary publishes about the robot, without sending it anything.

The binary binds a ZMQ PUB socket (``--zmq-out-port``, 5557) whatever its input type. This connects a SUB socket
to it, which cannot send, and appends every message to a :class:`~agentic_humanoids.deploy.recording.RawLog`.
The binary sends without blocking from a queue of 10 messages, so a slow or stopped recorder loses messages; it
does not delay the control loop.

Example (the socket and the clocks are injected, so this runs without ZMQ):
    >>> import tempfile
    >>> from pathlib import Path
    >>> from agentic_humanoids.deploy.recording import read_raw
    >>> inbox = [b"robot_config\\x80", b"g1_debug\\x80", None]           # None: nothing arrived in time
    >>> path = Path(tempfile.mkdtemp()) / "state.raw"
    >>> rec = StateRecorder(path, recv=lambda timeout_s: inbox.pop(0), clock=lambda: 2.5, wall_ns=lambda: 99)
    >>> rec.poll(), rec.poll(), rec.poll()
    (True, True, False)
    >>> rec.stop(); rec.state_messages, rec.config_messages
    (1, 1)
    >>> read_raw(path)[1]
    (2.5, 99, b'g1_debug\\x80')
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path

from agentic_humanoids.deploy.config import RecorderConfig, load_recorder_config
from agentic_humanoids.deploy.recording import RawLog

__all__ = ["StateRecorder"]

_POLL_S = 0.1


class StateRecorder:
    """Appends the binary's state and config messages to ``path``, on a background thread or by :meth:`poll`.

    Args:
        path: the raw log to create; it must not exist.
        cfg: recorder config, default ``configs/deploy_recorder.yaml``.
        recv: called with a timeout in seconds, returns the next message or ``None``. Default: a ZMQ SUB
            socket connected to ``cfg.host:cfg.port``, opened by :meth:`start` (needs ``pyzmq``).
        clock: monotonic seconds, stamped on each message as it arrives.
        wall_ns: wall-clock nanoseconds, stamped likewise.

    Example:
        >>> import tempfile, time
        >>> from pathlib import Path
        >>> def recv(timeout_s):
        ...     time.sleep(0.01)
        ...     return b"g1_debug\\x80"
        >>> with StateRecorder(Path(tempfile.mkdtemp()) / "state.raw", recv=recv) as rec:
        ...     time.sleep(0.2)
        >>> rec.state_messages >= 5
        True
    """

    def __init__(
        self,
        path: Path,
        cfg: RecorderConfig | None = None,
        *,
        recv: Callable[[float], bytes | None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        wall_ns: Callable[[], int] = time.time_ns,
    ):
        self.cfg = cfg or load_recorder_config()
        self._log = RawLog(path)
        self._recv = recv
        self._clock = clock
        self._wall_ns = wall_ns
        self._state_prefix = self.cfg.topic.encode()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._socket = None
        #: Messages recorded so far on the state topic and on the config topic.
        self.state_messages = 0
        self.config_messages = 0

    def poll(self, timeout_s: float = _POLL_S) -> bool:
        """Wait up to ``timeout_s`` for one message and record it; ``False`` if none arrived.

        Example:
            >>> import tempfile
            >>> from pathlib import Path
            >>> rec = StateRecorder(Path(tempfile.mkdtemp()) / "state.raw", recv=lambda timeout_s: None)
            >>> rec.poll()
            False
        """
        if self._recv is None:
            raise RuntimeError("no socket: call start() first, or pass recv=")
        message = self._recv(timeout_s)
        if message is None:
            return False
        self._log.append(self._clock(), self._wall_ns(), message)
        if message.startswith(self._state_prefix):
            self.state_messages += 1
        else:
            self.config_messages += 1
        return True

    def start(self) -> StateRecorder:
        """Open the socket if none was injected and record on a daemon thread; see the class example."""
        if self._thread is not None:
            raise RuntimeError("already started")
        if self._recv is None:
            self._open_socket()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="state-recorder", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        """Stop the thread, close the socket and the log.

        Example:
            >>> import tempfile
            >>> from pathlib import Path
            >>> rec = StateRecorder(Path(tempfile.mkdtemp()) / "state.raw", recv=lambda timeout_s: None)
            >>> rec.start().stop(); rec.stop()      # stopping twice is fine
        """
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        if self._socket is not None:
            self._socket.close(linger=0)
            self._socket = None
            self._recv = None
        self._log.close()

    def __enter__(self) -> StateRecorder:
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    def _run(self) -> None:
        while not self._stop.is_set():
            self.poll()

    def _open_socket(self) -> None:
        try:
            import zmq
        except ImportError as e:
            raise ImportError(
                "StateRecorder needs pyzmq: pip install 'agentic_humanoids[deploy]'"
            ) from e
        sock = zmq.Context.instance().socket(zmq.SUB)
        sock.setsockopt(zmq.RCVHWM, self.cfg.receive_queue_messages)
        for topic in (self.cfg.topic, self.cfg.config_topic):
            sock.setsockopt(zmq.SUBSCRIBE, topic.encode())
        sock.connect(f"tcp://{self.cfg.host}:{self.cfg.port}")

        def recv(timeout_s: float) -> bytes | None:
            return sock.recv() if sock.poll(int(timeout_s * 1000)) else None

        self._socket, self._recv = sock, recv
