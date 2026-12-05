"""Local patch for gear_sonic_deploy's g1_deploy_onnx_ref.cpp: start pose = reference frame.

Upstream behaviour: the 3 s INIT ramp drives every joint to the hard-coded default_angles
(knees 0.669 rad). On "]" the policy then tracks the first reference frame, which stands much
straighter, so the robot snaps there in ~0.3 s (measured on our G1: knees 0.69 -> 0.19 rad,
3.9 rad/s, 34.5 Nm ankle peak).

With --init-pose-from-reference the INIT ramp (and the pose held while waiting for "]") is the
selected reference motion's current frame instead, so "]" starts with almost no jump.
Safety: falls back to default_angles if there is no motion, a value is not finite, or any joint
target is more than 1.2 rad from default_angles. Without the flag behaviour is unchanged.

Usage: python3 apply_initpose_patch.py <path/to/g1_deploy_onnx_ref.cpp>
Idempotent: refuses to patch twice. Prints "patched" on success.
"""
import sys

MARK = "[InitPose]"


def sub_once(text: str, old: str, new: str) -> str:
    n = text.count(old)
    if n != 1:
        sys.exit(f"anchor found {n} times (need exactly 1): {old[:70]!r}")
    return text.replace(old, new)


def main() -> None:
    path = sys.argv[1]
    src = open(path, encoding="utf-8").read()
    if MARK in src:
        sys.exit("already patched")

    # A. global flag
    src = sub_once(src, '#include "../include/dex3_hands.hpp"\n',
                   '#include "../include/dex3_hands.hpp"\n'
                   '\n'
                   '// Local patch: INIT ramp to the selected reference frame instead of default_angles.\n'
                   'static bool g_init_pose_from_reference = false;  // --init-pose-from-reference\n'
                   'static constexpr double kInitPoseMaxDeviation = 1.2;  // rad from default_angles\n')

    # B. per-instance target
    anchor_b = "    std::mutex current_motion_mutex_; // for current motion and frame synchronization\n"
    src = sub_once(src, anchor_b, anchor_b +
                   "    std::array<double, 29> init_target_ = default_angles;  ///< Local patch: INIT ramp target.\n"
                   "    bool init_target_ready_ = false;                         ///< Local patch: target chosen.\n")

    # C. choose the target once, then use it instead of default_angles in InitControl()
    anchor_c = ("      if (!ls) {\n        return false;\n      }\n      MotorCommand motor_command_tmp;\n"
                "      for (int i = 0; i < G1_NUM_MOTOR; ++i) {\n        motor_command_tmp.tau_ff.at(i) = 0.0;\n"
                "        motor_command_tmp.q_target.at(i) = static_cast<float>(default_angles[i]);\n")
    src = sub_once(src, anchor_c, r'''      if (!ls) {
        return false;
      }
      if (!init_target_ready_) { ChooseInitTarget(); }  // local patch: start pose = reference frame
      MotorCommand motor_command_tmp;
      for (int i = 0; i < G1_NUM_MOTOR; ++i) {
        motor_command_tmp.tau_ff.at(i) = 0.0;
        motor_command_tmp.q_target.at(i) = static_cast<float>(init_target_[i]);
''')
    src = sub_once(src, "static_cast<float>(current_pos * (1.0 - ratio) + default_angles[i] * ratio);",
                   "static_cast<float>(current_pos * (1.0 - ratio) + init_target_[i] * ratio);")

    # D. the chooser, placed before the InitControl() doc comment
    anchor_d = "    /**\n     * @brief INIT state handler"
    src = sub_once(src, anchor_d, r'''    /**
     * @brief Local patch: pick the INIT ramp target (once, at the first LowState).
     *
     * default_angles unless --init-pose-from-reference is given; then the current reference
     * motion's current frame (joint positions, IsaacLab order -> motor order), provided every
     * value is finite and within kInitPoseMaxDeviation of default_angles.
     */
    void ChooseInitTarget() {
      init_target_ = default_angles;
      init_target_ready_ = true;
      if (!g_init_pose_from_reference) { return; }
      std::shared_ptr<const MotionSequence> motion;
      int frame = 0;
      {
        std::lock_guard<std::mutex> lock(current_motion_mutex_);
        motion = current_motion_;
        frame = current_frame_;
      }
      if (!motion || motion->timesteps <= 0 || motion->GetNumJoints() < G1_NUM_MOTOR) {
        std::cout << "[InitPose] no usable reference motion; using default_angles" << std::endl;
        return;
      }
      frame = std::clamp(frame, 0, motion->timesteps - 1);
      const double* jp = motion->JointPositions(frame);
      std::array<double, 29> target{};
      double max_dev = 0.0;
      int worst = 0;
      for (int i = 0; i < G1_NUM_MOTOR; ++i) {
        target[i] = jp[isaaclab_to_mujoco[i]];
        if (!std::isfinite(target[i])) {
          std::cout << "[InitPose] non-finite reference value; using default_angles" << std::endl;
          return;
        }
        const double dev = std::abs(target[i] - default_angles[i]);
        if (dev > max_dev) { max_dev = dev; worst = i; }
      }
      if (max_dev > kInitPoseMaxDeviation) {
        std::cout << "[InitPose] reference frame is " << max_dev << " rad from default on motor " << worst
                  << " (limit " << kInitPoseMaxDeviation << "); using default_angles" << std::endl;
        return;
      }
      init_target_ = target;
      std::cout << "[InitPose] INIT ramp target = reference frame " << frame << " (max " << max_dev
                << " rad from default, motor " << worst << "); knees " << target[3] << " / " << target[9]
                << ", hip pitch " << target[0] << " / " << target[6] << std::endl;
    }

''' + anchor_d)

    # E. CLI flag
    anchor_e = '    } else if (std::string(argv[i]) == "--motor-kp-scale") {\n'
    src = sub_once(src, anchor_e,
                   '    } else if (std::string(argv[i]) == "--init-pose-from-reference") {\n'
                   '      g_init_pose_from_reference = true;\n'
                   '      std::cout << "[INFO] [InitPose] INIT ramp goes to the reference frame, not default_angles" << std::endl;\n'
                   + anchor_e)

    open(path, "w", encoding="utf-8").write(src)
    print("patched")


if __name__ == "__main__":
    main()
