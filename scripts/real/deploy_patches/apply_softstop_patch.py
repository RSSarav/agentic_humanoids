"""Local patch for gear_sonic_deploy's g1_deploy_onnx_ref.cpp: a safe Ctrl-C ("soft stop").

Upstream behaviour: Ctrl-C kills the process instantly, so the final damping command is never sent
and the motors are left with their last command. With this patch:
  * 1st Ctrl-C (SIGINT) or SIGTERM: hold the last commanded joint targets and ramp, linearly over
    --soft-stop-seconds (default 3 s): kp -> 0, kd -> 8, tau_ff -> 0 (kp=0/kd=8 is exactly the
    damping command upstream Stop() sends), then run the normal Stop() (damping, threads joined).
  * 2nd Ctrl-C: immediate Stop() (instant damping).
  * SIGPIPE is ignored, so a dead log pipe (e.g. `| tee`) cannot kill the controller.

Usage: python3 apply_softstop_patch.py <path/to/g1_deploy_onnx_ref.cpp>
Idempotent: refuses to patch twice. Prints "patched" on success.
"""
import sys

MARK = "[SoftStop]"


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

    # A. headers (first #include <algorithm> only; the file includes it twice)
    src = src.replace("#include <algorithm>\n", "#include <algorithm>\n#include <atomic>\n#include <csignal>\n", 1)

    # B. global signal state + handler (async-signal-safe: only an atomic increment)
    src = sub_once(src, '#include "../include/dex3_hands.hpp"\n',
                   '#include "../include/dex3_hands.hpp"\n'
                   '\n'
                   '// Local patch: Ctrl-C soft stop. 1st SIGINT/SIGTERM ramps gains to damping, 2nd = immediate damping.\n'
                   'static std::atomic<int> g_soft_stop_signals{0};\n'
                   'static double g_soft_stop_seconds = 3.0;  // --soft-stop-seconds\n'
                   'static void SoftStopSignalHandler(int) { g_soft_stop_signals.fetch_add(1); }\n')

    # C. per-instance soft-stop state
    anchor_c = "    double duration_;      ///< Duration of the INIT ramp-up to default pose (3 s).\n"
    src = sub_once(src, anchor_c, anchor_c +
                   "    bool soft_stopping_ = false;    ///< Local patch: Ctrl-C soft stop in progress.\n"
                   "    double soft_stop_t_ = 0.0;      ///< Local patch: elapsed soft-stop time (s).\n"
                   "    MotorCommand soft_stop_start_;  ///< Local patch: motor command when the soft stop began.\n")

    # D. the soft-stop tick, placed before the Control() doc comment
    anchor_d = "    /**\n     * @brief Control thread body (50 Hz)"
    src = sub_once(src, anchor_d, r'''    /**
     * @brief Local patch: Ctrl-C soft stop. Returns true while a soft stop owns the motor command.
     *
     * 1st SIGINT/SIGTERM: keep the last commanded joint targets and ramp kp -> 0, kd -> 8 and
     * tau_ff -> 0 linearly over g_soft_stop_seconds, then request the normal Stop() (which sends
     * kp=0, kd=8). 2nd signal: request Stop() immediately.
     */
    bool SoftStopTick() {
      const int n = g_soft_stop_signals.load();
      if (n == 0) { return false; }
      if (n >= 2) {
        if (!operator_state.stop) { std::cout << "[SoftStop] second Ctrl-C: immediate damping" << std::endl; }
        operator_state.stop = true;
        return true;
      }
      if (!soft_stopping_) {
        const std::shared_ptr<const MotorCommand> mc = motor_command_buffer_.GetDataWithTime().data;
        if (!mc) {
          std::cout << "[SoftStop] Ctrl-C before any motor command was sent: stopping" << std::endl;
          operator_state.stop = true;
          return true;
        }
        soft_stop_start_ = *mc;
        soft_stop_t_ = 0.0;
        soft_stopping_ = true;
        std::cout << "[SoftStop] Ctrl-C: ramping to damping over " << g_soft_stop_seconds
                  << " s (Ctrl-C again = immediate damping)" << std::endl;
      }
      soft_stop_t_ += control_dt_;
      const double a = g_soft_stop_seconds > 0.0 ? std::clamp(soft_stop_t_ / g_soft_stop_seconds, 0.0, 1.0) : 1.0;
      MotorCommand cmd = soft_stop_start_;
      for (int i = 0; i < G1_NUM_MOTOR; ++i) {
        cmd.dq_target.at(i) = 0.0F;
        cmd.kp.at(i) = static_cast<float>(soft_stop_start_.kp.at(i) * (1.0 - a));
        cmd.kd.at(i) = static_cast<float>(soft_stop_start_.kd.at(i) * (1.0 - a) + 8.0 * a);
        cmd.tau_ff.at(i) = static_cast<float>(soft_stop_start_.tau_ff.at(i) * (1.0 - a));
      }
      motor_command_buffer_.SetData(cmd);
      if (a >= 1.0) {
        std::cout << "[SoftStop] reached damping (kp=0, kd=8); stopping" << std::endl;
        operator_state.stop = true;
      }
      return true;
    }

''' + anchor_d)

    # E. hook it into the 50 Hz control tick, ahead of the state machine
    src = sub_once(src, "    void Control() {\n      if (operator_state.stop) { return; }\n",
                   "    void Control() {\n      if (operator_state.stop) { return; }\n"
                   "      if (SoftStopTick()) { return; }  // local patch: Ctrl-C soft stop\n")

    # F. register handlers at the start of main()
    anchor_f = '  std::cout << "[DEBUG] Arguments validated..." << std::endl;\n'
    src = sub_once(src, anchor_f, anchor_f +
                   "  std::signal(SIGINT, SoftStopSignalHandler);   // local patch: Ctrl-C soft stop\n"
                   "  std::signal(SIGTERM, SoftStopSignalHandler);\n"
                   "  std::signal(SIGPIPE, SIG_IGN);  // a dead log pipe (tee) must not kill the controller\n")

    # G. CLI flag
    anchor_g = '    } else if (std::string(argv[i]) == "--motor-kp-scale") {\n'
    src = sub_once(src, anchor_g,
                   '    } else if (std::string(argv[i]) == "--soft-stop-seconds" && i + 1 < argc) {\n'
                   '      g_soft_stop_seconds = std::clamp(std::stod(argv[++i]), 0.0, 10.0);\n'
                   '      std::cout << "[INFO] Ctrl-C soft stop ramp: " << g_soft_stop_seconds << " s" << std::endl;\n'
                   + anchor_g)

    open(path, "w", encoding="utf-8").write(src)
    print("patched")


if __name__ == "__main__":
    main()
