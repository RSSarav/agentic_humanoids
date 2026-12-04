"""A recorded run of SONIC's deployment binary on disk: the raw log, its decoding, a summary (numpy only).

While its policy runs, the binary publishes one msgpack map per 50 Hz control tick on a ZMQ PUB socket, and its
configuration every 2 s (``zmq_output_handler.hpp`` at the pinned commit). ``state.raw`` keeps each received
message byte for byte with the time it arrived: recording decodes nothing, and a run cut short loses at most the
record being written. :func:`decode_state` turns the log into arrays afterwards.

Example:
    >>> import tempfile
    >>> from pathlib import Path
    >>> from agentic_humanoids.deploy.msgpack_lite import packb
    >>> path = Path(tempfile.mkdtemp()) / "state.raw"
    >>> with RawLog(path) as log:
    ...     for k in (0, 1, 3):
    ...         log.append(10.0 + 0.02 * k, 0, b"g1_debug" + packb({"index": k, "body_q": [0.1 * k, 0.0]}))
    >>> state = decode_state(read_raw(path))
    >>> state["index"].tolist(), state["body_q"].shape
    ([0, 1, 3], (3, 2))
    >>> summarize(state)["missed_messages"]
    1
"""

from __future__ import annotations

import re
import struct
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from agentic_humanoids.deploy.msgpack_lite import unpackb

__all__ = ["RawLog", "decode_config", "decode_state", "read_raw", "session_name", "summarize"]

_MAGIC = b"AHREC1\n"
_RECORD = struct.Struct("<dqI")  # receive time: monotonic seconds, wall-clock ns; message length
_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9.-]*")


class RawLog:
    """Append-only log of received messages: ``AHREC1\\n`` then ``[f64 t_mono][i64 t_wall_ns][u32 n][n bytes]``.

    Every record is flushed to the operating system as it is written.

    Example:
        >>> import tempfile
        >>> from pathlib import Path
        >>> path = Path(tempfile.mkdtemp()) / "state.raw"
        >>> with RawLog(path) as log:
        ...     log.append(1.5, 1_700_000_000_000_000_000, b"g1_debug\\x80")
        >>> read_raw(path)
        [(1.5, 1700000000000000000, b'g1_debug\\x80')]
    """

    def __init__(self, path: Path):
        self._file = open(path, "xb")
        self._file.write(_MAGIC)

    def append(self, t_mono: float, t_wall_ns: int, message: bytes) -> None:
        """Write one record; see the class example."""
        self._file.write(_RECORD.pack(t_mono, t_wall_ns, len(message)) + message)
        self._file.flush()

    def close(self) -> None:
        """Close the file; closing twice is fine."""
        self._file.close()

    def __enter__(self) -> RawLog:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def read_raw(path: Path) -> list[tuple[float, int, bytes]]:
    """Read a :class:`RawLog` file as ``(t_mono, t_wall_ns, message)`` records, dropping a cut-off last record.

    Raises:
        ValueError: the file does not start with the log's magic bytes.

    Example:
        >>> import tempfile
        >>> from pathlib import Path
        >>> path = Path(tempfile.mkdtemp()) / "state.raw"
        >>> with RawLog(path) as log:
        ...     log.append(0.0, 0, b"a"); log.append(0.02, 0, b"bb")
        >>> _ = path.write_bytes(path.read_bytes()[:-1])       # the run died while writing the second record
        >>> [m for _, _, m in read_raw(path)]
        [b'a']
    """
    data = Path(path).read_bytes()
    if not data.startswith(_MAGIC):
        raise ValueError(f"{path} is not a deploy recording (no AHREC1 header)")
    out, i = [], len(_MAGIC)
    while i + _RECORD.size <= len(data):
        t_mono, t_wall_ns, n = _RECORD.unpack_from(data, i)
        i += _RECORD.size
        if i + n > len(data):
            break
        out.append((t_mono, t_wall_ns, data[i : i + n]))
        i += n
    return out


def decode_state(
    records: Iterable[tuple[float, int, bytes]], *, topic: str = "g1_debug"
) -> dict[str, np.ndarray]:
    """Stack the state messages of a log into one array per key, plus the receive times.

    Keys and values are the binary's own (documented in ``zmq_output_handler.hpp``): ``body_q``, ``body_dq``,
    ``last_action`` and ``body_q_target`` are ``(N, 29)`` in MuJoCo order, rad and rad/s; ``motor_temperature``
    is ``(N, 58)``, two values per motor; quaternions are wxyz. ``index`` is the binary's tick counter, int64.
    ``t_mono`` (s) and ``t_wall_ns`` are when the recorder received each message. Everything else is float64,
    with NaN where a message lacked the key. Strings and always-empty arrays are left out.

    Raises:
        ValueError: a message of ``topic`` is not a msgpack map.

    Example:
        >>> from agentic_humanoids.deploy.msgpack_lite import packb
        >>> a = b"g1_debug" + packb({"index": 4, "body_q": [0.5], "token_state": [], "control_loop_type": "cpp"})
        >>> b = b"g1_debug" + packb({"index": 5, "body_q": [0.6], "token_state": [], "delta_heading": 0.1})
        >>> s = decode_state([(1.0, 10, a), (1.02, 20, b), (1.03, 30, b"robot_config\\x80")])
        >>> sorted(s)
        ['body_q', 'delta_heading', 'index', 't_mono', 't_wall_ns']
        >>> s["delta_heading"].tolist(), s["t_wall_ns"].tolist()
        ([nan, 0.1], [10, 20])
    """
    prefix = topic.encode()
    rows, t_mono, t_wall_ns = [], [], []
    for mono, wall, message in records:
        if not message.startswith(prefix):
            continue
        row = unpackb(message[len(prefix) :])
        if not isinstance(row, dict):
            raise ValueError(f"a {topic!r} message is not a msgpack map")
        rows.append(row)
        t_mono.append(mono)
        t_wall_ns.append(wall)

    widths: dict[str, int] = {}  # 0: scalar, n: array of at most n values
    for row in rows:
        for key, value in row.items():
            if isinstance(value, list):
                widths[key] = max(widths.get(key, 0), len(value))
            elif isinstance(value, int | float):
                widths.setdefault(key, 0)
    arrays = {key for row in rows for key, value in row.items() if isinstance(value, list)}
    out: dict[str, np.ndarray] = {
        "t_mono": np.asarray(t_mono, dtype=np.float64),
        "t_wall_ns": np.asarray(t_wall_ns, dtype=np.int64),
    }
    for key, width in widths.items():
        if key in arrays and width == 0:
            continue
        column = np.full((len(rows), width) if key in arrays else len(rows), np.nan)
        for i, row in enumerate(rows):
            value = row.get(key)
            if isinstance(value, list):
                column[i, : len(value)] = value
            elif isinstance(value, int | float):
                column[i] = value
        out[key] = column
    if "index" in out and not np.isnan(out["index"]).any():
        out["index"] = out["index"].astype(np.int64)
    return out


def decode_config(
    records: Iterable[tuple[float, int, bytes]], *, topic: str = "robot_config"
) -> dict | None:
    """The binary's configuration (model paths, rates, precision) from the last config message, or ``None``.

    Example:
        >>> from agentic_humanoids.deploy.msgpack_lite import packb
        >>> msg = b"robot_config" + packb({"model_path": "policy/release/model_decoder.onnx", "policy_fp16": False})
        >>> decode_config([(0.0, 0, msg)])
        {'model_path': 'policy/release/model_decoder.onnx', 'policy_fp16': False}
        >>> decode_config([]) is None
        True
    """
    prefix = topic.encode()
    last = None
    for _, _, message in records:
        if message.startswith(prefix):
            last = message
    return None if last is None else unpackb(last[len(prefix) :])


def summarize(state: dict[str, np.ndarray]) -> dict:
    """Counts and timing of a decoded run, for a first look at whether the recording is usable.

    ``period_ms`` is the spacing of the receive times, so it includes this machine's and the socket's jitter on
    top of the binary's control loop. ``missed_messages`` counts gaps in the binary's tick counter (messages it
    sent that never arrived, or ticks it did not publish); ``restarts`` counts the counter going backwards.

    Example:
        >>> import numpy as np
        >>> s = {"t_mono": np.array([0.0, 0.02, 0.04, 0.08]), "index": np.array([7, 8, 9, 11]),
        ...      "motor_temperature": np.array([[31.0, 30.0]] * 3 + [[33.0, 30.0]])}
        >>> summarize(s)
        {'messages': 4, 'duration_s': 0.08, 'rate_hz': 37.5, 'period_ms': {'median': 20.0, 'p99': 39.6, 'max': 40.0}, 'missed_messages': 1, 'restarts': 0, 'max_motor_temperature': 33.0}
        >>> summarize({"t_mono": np.array([])})
        {'messages': 0}
    """
    t = state["t_mono"]
    if len(t) == 0:
        return {"messages": 0}
    out: dict = {"messages": int(len(t)), "duration_s": round(float(t[-1] - t[0]), 3)}
    if len(t) > 1:
        period = np.diff(t) * 1e3
        out["rate_hz"] = round((len(t) - 1) / float(t[-1] - t[0]), 2)
        out["period_ms"] = {
            "median": round(float(np.median(period)), 2),
            "p99": round(float(np.percentile(period, 99)), 2),
            "max": round(float(period.max()), 2),
        }
    if "index" in state and state["index"].dtype.kind == "i":
        step = np.diff(state["index"])
        out["missed_messages"] = int((step[step > 1] - 1).sum())
        out["restarts"] = int((step <= 0).sum())
    temperature = state.get("motor_temperature")
    if temperature is not None and temperature.size and not np.isnan(temperature).all():
        out["max_motor_temperature"] = float(np.nanmax(temperature))
    return out


def session_name(started_utc: str, unit: str, routine: str, condition: str, repeat: int) -> str:
    """Directory name of one recording: ``<UTC start>_<unit>_<routine>_<condition>_r<repeat>``.

    Labels are letters, digits, ``.`` and ``-`` so the fields split on ``_``.

    Raises:
        ValueError: a label has other characters, or ``repeat`` is below 1.

    Example:
        >>> session_name("20261127T193000Z", "g1-a", "squat", "cold", 3)
        '20261127T193000Z_g1-a_squat_cold_r03'
        >>> session_name("20261127T193000Z", "g1 a", "squat", "cold", 1)
        Traceback (most recent call last):
        ...
        ValueError: unit 'g1 a': use letters, digits, '.' and '-' only
    """
    for name, label in (("unit", unit), ("routine", routine), ("condition", condition)):
        if not _LABEL.fullmatch(label):
            raise ValueError(f"{name} {label!r}: use letters, digits, '.' and '-' only")
    if repeat < 1:
        raise ValueError(f"repeat {repeat}: must be 1 or more")
    return f"{started_utc}_{unit}_{routine}_{condition}_r{repeat:02d}"
