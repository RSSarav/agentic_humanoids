# `scripts/real/robot/`

Scripts that run on the G1's computer (or next to it). Called from the workstation by `scripts/real/g1_task.sh` and
`scripts/real/hand_task.sh`; walkthroughs in `docs/real_robot.md` and `docs/inspire_hands.md`.

| Script | What it does |
|---|---|
| `capture.sh` | Read-only capture: one head D435i RGB-D frame plus averaged `rt/lowstate` -> `<out_dir>/{rgbd,lowstate}.npz` |
| `capture_rgbd.py` | Read-only: one aligned RGB-D frame from the head RealSense (when `cam_stream.py` is not running) |
| `capture_lowstate.py` | Read-only: averaged joint angles and pelvis IMU quaternion from `rt/lowstate` |
| `lowstate_stream.py` | Read-only: `rt/lowstate` as one `AH_LS {json}` line per sample (25 Hz) for the task loop's state reader and runtime monitors (`real.lowstate_stream`); publishes nothing |
| `cam_stream.py` | Read-only camera server on the robot-network address |
| `run_real.sh` | Runs stock GEAR-SONIC on the Orin. Run it yourself, in an interactive terminal, with the robot on the gantry and the E-stop in hand |
| `inspire_hand.py` | Find, read, move, calibrate and grasp with the Inspire RH56 hands (Python 3.8+ standard library, no SDK) |
| `inspire_hand_sim.py` | Fake Inspire hand for dry runs and `tests/unit/test_inspire_hand.py` |
