"""SONIC's "packed message" wire format (numpy + json only, no socket).

One ZMQ message is one part: ``[topic][1280-byte JSON header, NUL padded][fields, concatenated]``. The header
names each field with its dtype and shape, in payload order. Source: ``zmq_packed_message_subscriber.hpp`` and
``gear_sonic/utils/teleop/zmq/zmq_planner_sender.py`` in GR00T-WholeBodyControl at the pinned commit.

:func:`pack` writes the same bytes as upstream's ``pack_pose_message`` for the same input, and :func:`unpack`
applies the checks of the C++ subscriber's ``PollOnce``.

Example:
    >>> import numpy as np
    >>> msg = pack({"frame_index": np.arange(3, dtype=np.int64)})
    >>> msg[:4], len(msg) == 4 + HEADER_SIZE + 3 * 8
    (b'pose', True)
    >>> version, fields = unpack(msg)
    >>> version, fields["frame_index"].tolist()
    (1, [0, 1, 2])
"""

from __future__ import annotations

import json
from collections.abc import Mapping

import numpy as np

__all__ = ["HEADER_SIZE", "pack", "unpack"]

#: Size of the JSON header block (``ZMQPackedMessageSubscriber::HEADER_SIZE``).
HEADER_SIZE = 1280

# Wire dtype name -> little-endian numpy dtype. These are the names the C++ decoder sizes correctly.
_WIRE_DTYPES = {"f32": "<f4", "f64": "<f8", "i32": "<i4", "i64": "<i8", "bool": "?", "u8": "u1"}
_NAME_OF = {np.dtype(v): k for k, v in _WIRE_DTYPES.items()}


def pack(fields: Mapping[str, np.ndarray], *, topic: str = "pose", version: int = 1) -> bytes:
    """Serialise named arrays into one packed message.

    Fields are written in mapping order. Upstream silently casts unknown dtypes to float32; this raises instead.

    Raises:
        ValueError: a field's dtype has no wire name, or the header does not fit in ``HEADER_SIZE`` bytes.

    Example:
        >>> import numpy as np
        >>> msg = pack({"joint_pos": np.zeros((2, 29), np.float32)}, topic="pose", version=1)
        >>> msg[4:].split(b"\\x00", 1)[0].decode()
        '{"v":1,"endian":"le","count":1,"fields":[{"name":"joint_pos","dtype":"f32","shape":[2,29]}]}'
        >>> pack({"x": np.zeros(2, np.float16)})
        Traceback (most recent call last):
        ...
        ValueError: field 'x': dtype float16 has no wire name (use one of f32, f64, i32, i64, bool, u8)
    """
    described, payload = [], []
    for name, value in fields.items():
        arr = np.ascontiguousarray(value)
        wire = _NAME_OF.get(arr.dtype.newbyteorder("<"))
        if wire is None:
            raise ValueError(
                f"field {name!r}: dtype {arr.dtype} has no wire name (use one of {', '.join(_WIRE_DTYPES)})"
            )
        described.append({"name": name, "dtype": wire, "shape": list(arr.shape)})
        payload.append(arr.astype(_WIRE_DTYPES[wire], copy=False).tobytes())
    # "count" is 1 in upstream's pose packer whatever the frame count; the decoder reads frames from the shapes.
    header = json.dumps(
        {"v": version, "endian": "le", "count": 1, "fields": described}, separators=(",", ":")
    ).encode()
    if len(header) > HEADER_SIZE:
        raise ValueError(f"header is {len(header)} bytes, limit is {HEADER_SIZE}")
    return topic.encode() + header.ljust(HEADER_SIZE, b"\x00") + b"".join(payload)


def unpack(message: bytes, *, topic: str = "pose") -> tuple[int, dict[str, np.ndarray]]:
    """Parse one packed message into ``(version, {name: array})``, rejecting what the C++ subscriber rejects.

    Raises:
        ValueError: wrong topic prefix, short message, unparsable header, or a field running past the payload.

    Example:
        >>> import numpy as np
        >>> q = np.arange(58, dtype=np.float32).reshape(2, 29)
        >>> version, out = unpack(pack({"joint_pos": q}, version=1))
        >>> out["joint_pos"].shape, bool(np.array_equal(out["joint_pos"], q))
        ((2, 29), True)
        >>> unpack(b"pose" + b"{}")
        Traceback (most recent call last):
        ...
        ValueError: message body is 2 bytes, smaller than the 1280-byte header
    """
    prefix = topic.encode()
    if not message.startswith(prefix):
        raise ValueError(f"message does not start with topic {topic!r}")
    body = message[len(prefix) :]
    if len(body) < HEADER_SIZE:
        raise ValueError(
            f"message body is {len(body)} bytes, smaller than the {HEADER_SIZE}-byte header"
        )
    try:
        header = json.loads(body[:HEADER_SIZE].split(b"\x00", 1)[0])
    except ValueError as e:
        raise ValueError(f"header is not JSON: {e}") from e
    order = "<" if header.get("endian", "le") == "le" else ">"
    out: dict[str, np.ndarray] = {}
    offset = HEADER_SIZE
    for f in header.get("fields", []):
        if f["dtype"] not in _WIRE_DTYPES:
            raise ValueError(f"field {f['name']!r}: unknown wire dtype {f['dtype']!r}")
        dtype = np.dtype(_WIRE_DTYPES[f["dtype"]]).newbyteorder(order)
        count = int(np.prod(f["shape"])) if f["shape"] else 0
        end = offset + count * dtype.itemsize
        if end > len(body):
            raise ValueError(f"field {f['name']!r} runs past the end of the payload")
        out[f["name"]] = np.frombuffer(body[offset:end], dtype=dtype).reshape(f["shape"])
        offset = end
    return int(header.get("v", 0)), out


def pack_onboard_command(fields: Mapping[str, np.ndarray], *, topic: str = "command") -> bytes:
    """Encode a reference for the onboard ZmqCommandMessage streaming input."""
    import msgpack

    command = {
        "encoder_mode": "g1",
        "planner": False,
        "start": False,
        "stop": False,
        "joint_pos": fields["joint_pos"].tolist(),
        "joint_vel": fields["joint_vel"].tolist(),
        "body_quat_w": fields["body_quat"].tolist(),
        "frame_index": fields["frame_index"].tolist(),
    }
    return topic.encode() + msgpack.packb(command, use_bin_type=True)
