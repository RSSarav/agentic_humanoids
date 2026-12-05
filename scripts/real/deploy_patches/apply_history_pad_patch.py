"""Local patch for gear_sonic_deploy's ``state_logger.cpp``: pad short histories with the oldest real entry, not zeros.

Upstream behaviour: the deploy logs robot state only once the policy runs (CONTROL, after "]"). On the first control
ticks the 10-frame observation histories (joint positions/velocities, gravity direction, angular velocity, last
actions) therefore hold 1..9 real entries and the rest is ``makeZeroEntry_()``, whose ``base_quat`` is (0, 0, 0, 0):
the policy sees a zero gravity vector in up to 9 of 10 frames, which it never saw in training (Isaac Lab's
``CircularBuffer`` fills the whole history with the first sample after a reset). Measured in the MuJoCo sim2sim of a
press reference: a 0.2 s ankle oscillation right after "]" (6.9-18.5 rad/s peak, 70-74 Nm).

This patch repeats the oldest available entry instead (the training-time behaviour). An empty logger still pads with
zeros (never reached in CONTROL: the state is logged before the observation is gathered). Behaviour after the first
10 ticks is unchanged.

Usage (on a *copy* of the deploy tree; never on a submodule)::

    python3 apply_history_pad_patch.py <deploy>/src/g1/g1_deploy_onnx_ref/src/state_logger.cpp

Idempotent: refuses to patch twice. Prints "patched" on success. The binary carries the string "[HistoryPad]" so
``scripts/real/robot/run_real.sh`` can check for it with ``grep -a``.

Example: see ``patch`` (doctest).
"""

from __future__ import annotations

import sys

MARK = "[HistoryPad]"
_PAD = "{ const Entry pad = out.empty() ? makeZeroEntry_() : out.back();  /* " + MARK + " oldest real entry */ "
_OLD_I = "for (size_t i = 0; i < missing; ++i) { out.push_back(makeZeroEntry_()); }"
_OLD_K = "for (size_t k = 0; k < missing; ++k) { out.push_back(makeZeroEntry_()); }"
_TAG = ('\n// Local patch marker (kept in the binary for run_real.sh): history padding = oldest real entry.\n'
        '__attribute__((used)) static const char kHistoryPadMarker[] = "' + MARK + ' pad=oldest";\n')


def patch(src: str) -> str:
    """Return ``src`` with the three "pad with zeros" loops of ``StateLogger::GetLatest`` padding with ``out.back()``.

    ``out`` is newest-first at that point, so ``out.back()`` is the oldest real entry.

    Example:
        >>> s = patch(_OLD_I + "\\n" + _OLD_K + "\\n" + _OLD_K)
        >>> s.count("out.push_back(pad)"), s.count(MARK)
        (3, 4)
    """
    if MARK in src:
        raise SystemExit("already patched")
    if src.count(_OLD_I) != 1 or src.count(_OLD_K) != 2:
        raise SystemExit(f"anchors not found as expected ({src.count(_OLD_I)}x i-loop, {src.count(_OLD_K)}x k-loop)")
    src = src + _TAG
    src = src.replace(_OLD_I, _PAD + "for (size_t i = 0; i < missing; ++i) { out.push_back(pad); } }")
    return src.replace(_OLD_K, _PAD + "for (size_t k = 0; k < missing; ++k) { out.push_back(pad); } }")


def main() -> None:
    """CLI: patch the file given as the only argument in place."""
    path = sys.argv[1]
    with open(path, encoding="utf-8") as f:
        new = patch(f.read())  # raises before the file is opened for writing
    with open(path, "w", encoding="utf-8") as f:
        f.write(new)
    print("patched")


if __name__ == "__main__":
    main()
