# `scripts/real/sim/`

`headless_sim.py`: a headless gear_sonic MuJoCo simulation loop for sim-to-sim checks of an exported SONIC folder
before it goes to the robot, without modifying upstream code. It provides what the upstream viewer's keys normally do.
Used by `scripts/real/sim_gate.sh`; see `docs/real_robot.md`.

`--state-log FILE` (`--state-every 4`: 50 Hz) writes the simulator's true state as CSV
(`wall_s,sim_s,px,py,pz,qw,qx,qy,qz,j0..j28`; pelvis pose wxyz and the 29 joints, MuJoCo order): the world-frame
touch score (`real.touch_eval`, `real.touch_bench.load_state`) reads it.
