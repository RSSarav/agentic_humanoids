"""Local patch for gear_sonic_deploy's ``g1_deploy_onnx_ref.cpp``: per-joint encoder zero corrections.

Why: on the real G1 the leg encoders read the feet tilted while it stands on a flat floor (2026-12-06..10: left foot
about -3.0 deg, right -1.3 deg in pitch, left -0.9 deg in roll; the IMU agrees with the measured ankle torque to
about 0.5 deg, so the offset is in the legs). The policy balances on those readings and holds the whole robot
several cm back on its feet; SONIC does not track the pelvis position, so the hand lands that much short. Replaying
the offsets in the MuJoCo sim2sim reproduces the backward stance and the short touch (``real.sensor_offsets``).

What it does: with the environment variable ``AH_JOINT_OFFSETS`` set to 29 numbers (radians, MuJoCo / SDK motor
order, separated by commas or spaces) = what each encoder reads too much, every received LowState has them
subtracted from ``motor_state[i].q`` before anything uses it (policy, logs, INIT ramp), and every sent LowCmd has them
added to ``motor_cmd[i].q``, so the motors' own PD acts on the corrected angle. Unset (or all zeros): byte-for-byte
the upstream behaviour. A malformed value prints an error and leaves the corrections at zero.

Usage (on a *copy* of the deploy tree; never on a submodule)::

    python3 apply_joint_offset_patch.py <deploy>/src/g1/g1_deploy_onnx_ref/src/g1_deploy_onnx_ref.cpp

Idempotent: refuses to patch twice. Prints "patched" on success. The binary carries the string "[JointOffset]" so
``scripts/real/robot/run_real.sh`` / ``g1_task.sh check`` can look for it with ``grep -a``.

Example: see ``patch`` (doctest).
"""

from __future__ import annotations

import sys

MARK = "[JointOffset]"
_INC = "#include"
_STATE = "      low_state_buffer_.SetData(low_state);"
_CMD = "          dds_low_command.motor_cmd().at(i).q() = mc->q_target.at(i);"
_FN = '''
// ''' + MARK + ''' local patch: encoder zero corrections from $AH_JOINT_OFFSETS (29 rad, MuJoCo motor order).
#include <array>
#include <cstdlib>
#include <cstdio>
#include <sstream>
#include <string>
namespace ah_joint_offset {
inline const std::array<double, 29>& Offsets() {
  static const std::array<double, 29> offsets = [] {
    std::array<double, 29> o{};
    const char* env = std::getenv("AH_JOINT_OFFSETS");
    if (env == nullptr || *env == '\\0') return o;
    std::string s(env);
    for (char& c : s) { if (c == ',') c = ' '; }
    std::istringstream in(s);
    std::array<double, 29> v{};
    size_t n = 0;
    double x = 0.0;
    while (n < 29 && (in >> x)) v[n++] = x;
    std::string rest;
    if (n != 29 || (in >> rest)) {
      std::fprintf(stderr, "''' + MARK + ''' AH_JOINT_OFFSETS needs exactly 29 numbers (rad); ignored, no corrections\\n");
      return o;
    }
    for (size_t i = 0; i < 29; ++i) {
      if (!(v[i] > -0.2 && v[i] < 0.2)) {
        std::fprintf(stderr, "''' + MARK + ''' AH_JOINT_OFFSETS[%zu] = %f rad is above 0.2 rad; ignored, no corrections\\n", i, v[i]);
        return o;
      }
    }
    std::fprintf(stderr, "''' + MARK + ''' encoder zero corrections (rad):");
    for (size_t i = 0; i < 29; ++i) std::fprintf(stderr, " %.4f", v[i]);
    std::fprintf(stderr, "\\n");
    return v;
  }();
  return offsets;
}
}  // namespace ah_joint_offset
__attribute__((used)) static const char kJointOffsetMarker[] = "''' + MARK + ''' AH_JOINT_OFFSETS";
'''
_STATE_NEW = ("      for (int ah_i = 0; ah_i < 29; ++ah_i) {  /* " + MARK + " read = truth + offset */\n"
              "        low_state.motor_state()[ah_i].q() -= static_cast<float>(ah_joint_offset::Offsets()[ah_i]);\n"
              "      }\n" + _STATE)
_CMD_NEW = ("          dds_low_command.motor_cmd().at(i).q() = mc->q_target.at(i) + static_cast<float>(i < 29 ? "
            "ah_joint_offset::Offsets()[i] : 0.0);  /* " + MARK + " */")


def patch(src: str) -> str:
    """Return ``src`` with the corrections on the LowState input and the LowCmd output, and the loader after the
    first ``#include`` line.

    Example:
        >>> s = patch("#include <x>\\n" + _STATE + "\\n" + _CMD + "\\n")
        >>> s.count(MARK) >= 4, "Offsets()[ah_i]" in s, "q_target.at(i) + " in s
        (True, True, True)
    """
    if MARK in src:
        raise SystemExit("already patched")
    if src.count(_STATE) != 1 or src.count(_CMD) != 1 or _INC not in src:
        raise SystemExit(f"anchors not found as expected ({src.count(_STATE)}x state, {src.count(_CMD)}x command)")
    i = src.index("\n", src.index(_INC)) + 1
    src = src[:i] + _FN + src[i:]
    return src.replace(_STATE, _STATE_NEW).replace(_CMD, _CMD_NEW)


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
