"""The part of msgpack that SONIC's deployment binary writes on its state socket (standard library only).

The binary packs maps of strings to numbers, strings, booleans and arrays of doubles. :func:`unpackb` reads
those (and every other msgpack integer, float, string, binary, array and map form; extension types raise), so a
recorded run decodes on any machine without installing ``msgpack``. :func:`packb` writes the same subset; the
tests and examples use it to stand in for the binary.

Example:
    >>> unpackb(packb({"index": 7, "body_q": [0.5, -0.25], "control_loop_type": "cpp"}))
    {'index': 7, 'body_q': [0.5, -0.25], 'control_loop_type': 'cpp'}
"""

from __future__ import annotations

import struct

__all__ = ["packb", "unpackb"]

_SCALARS = {
    0xCA: ">f", 0xCB: ">d", 0xCC: ">B", 0xCD: ">H", 0xCE: ">I", 0xCF: ">Q",
    0xD0: ">b", 0xD1: ">h", 0xD2: ">i", 0xD3: ">q",
}  # fmt: skip
_LENGTHS = {0xC4: ">B", 0xC5: ">H", 0xC6: ">I", 0xD9: ">B", 0xDA: ">H", 0xDB: ">I",
            0xDC: ">H", 0xDD: ">I", 0xDE: ">H", 0xDF: ">I"}  # fmt: skip


def unpackb(data: bytes) -> object:
    """Decode one msgpack value that fills ``data`` exactly.

    Raises:
        ValueError: truncated input, bytes left over, or an extension type.

    Example:
        >>> unpackb(b"\\x82\\xa1a\\x01\\xa1b\\x92\\xcb?\\xf8\\x00\\x00\\x00\\x00\\x00\\x00\\xc3")
        {'a': 1, 'b': [1.5, True]}
        >>> unpackb(b"\\x92\\x01")
        Traceback (most recent call last):
        ...
        ValueError: msgpack data is truncated
    """
    view = memoryview(data)
    try:
        value, end = _read(view, 0)
    except (IndexError, struct.error) as e:
        raise ValueError("msgpack data is truncated") from e
    if end != len(view):
        raise ValueError(f"{len(view) - end} bytes after the msgpack value")
    return value


def _read(b: memoryview, i: int) -> tuple[object, int]:
    t = b[i]
    i += 1
    if t <= 0x7F:
        return t, i
    if t >= 0xE0:
        return t - 0x100, i
    if t <= 0x8F:
        return _map(b, i, t & 0x0F)
    if t <= 0x9F:
        return _array(b, i, t & 0x0F)
    if t <= 0xBF:
        return _bytes(b, i, t & 0x1F, text=True)
    if t in (0xC0, 0xC2, 0xC3):
        return {0xC0: None, 0xC2: False, 0xC3: True}[t], i
    if t in _SCALARS:
        fmt = _SCALARS[t]
        return struct.unpack_from(fmt, b, i)[0], i + struct.calcsize(fmt)
    if t in _LENGTHS:
        fmt = _LENGTHS[t]
        n = struct.unpack_from(fmt, b, i)[0]
        i += struct.calcsize(fmt)
        if t >= 0xDE:
            return _map(b, i, n)
        if t >= 0xDC:
            return _array(b, i, n)
        return _bytes(b, i, n, text=t >= 0xD9)
    raise ValueError(f"unsupported msgpack type 0x{t:02x}")


def _bytes(b: memoryview, i: int, n: int, *, text: bool) -> tuple[object, int]:
    if i + n > len(b):
        raise IndexError
    raw = bytes(b[i : i + n])
    return (raw.decode() if text else raw), i + n


def _array(b: memoryview, i: int, n: int) -> tuple[list, int]:
    # The binary's arrays are all float64: read those in one call.
    if n and i + 9 * n <= len(b) and bytes(b[i : i + 9 * n : 9]) == b"\xcb" * n:
        return list(struct.unpack_from(">" + "xd" * n, b, i)), i + 9 * n
    out = []
    for _ in range(n):
        value, i = _read(b, i)
        out.append(value)
    return out, i


def _map(b: memoryview, i: int, n: int) -> tuple[dict, int]:
    out = {}
    for _ in range(n):
        key, i = _read(b, i)
        out[key], i = _read(b, i)
    return out, i


def packb(value: object) -> bytes:
    """Encode ``None``, ``bool``, ``int``, ``float``, ``str``, lists and dicts as msgpack.

    Floats are written as float64 and integers in their shortest form, as the binary's packer does.

    Raises:
        TypeError: any other type.

    Example:
        >>> packb({"index": 300, "ok": True, "q": [0.5]}).hex()
        '83a5696e646578cd012ca26f6bc3a17191cb3fe0000000000000'
    """
    if value is None:
        return b"\xc0"
    if isinstance(value, bool):
        return b"\xc3" if value else b"\xc2"
    if isinstance(value, int):
        if 0 <= value <= 0x7F:
            return bytes([value])
        if -32 <= value < 0:
            return bytes([value + 0x100])
        for tag, fmt in ((0xCC, ">B"), (0xCD, ">H"), (0xCE, ">I"), (0xCF, ">Q")) if value > 0 else (
            (0xD0, ">b"), (0xD1, ">h"), (0xD2, ">i"), (0xD3, ">q")
        ):  # fmt: skip
            try:
                return bytes([tag]) + struct.pack(fmt, value)
            except struct.error:
                continue
        raise TypeError(f"integer {value} does not fit in 64 bits")
    if isinstance(value, float):
        return b"\xcb" + struct.pack(">d", value)
    if isinstance(value, str):
        raw = value.encode()
        return _head(len(raw), 0xA0, 31, (0xD9, 0xDA, 0xDB)) + raw
    if isinstance(value, list | tuple):
        return _head(len(value), 0x90, 15, (None, 0xDC, 0xDD)) + b"".join(map(packb, value))
    if isinstance(value, dict):
        body = b"".join(packb(k) + packb(v) for k, v in value.items())
        return _head(len(value), 0x80, 15, (None, 0xDE, 0xDF)) + body
    raise TypeError(f"cannot pack {type(value).__name__}")


def _head(n: int, fix: int, fix_max: int, tags: tuple[int | None, int, int]) -> bytes:
    if n <= fix_max:
        return bytes([fix | n])
    for tag, fmt, limit in zip(tags, (">B", ">H", ">I"), (0xFF, 0xFFFF, 0xFFFFFFFF), strict=True):
        if tag is not None and n <= limit:
            return bytes([tag]) + struct.pack(fmt, n)
    raise TypeError(f"length {n} is too large")
