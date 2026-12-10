# `scripts/real/sim/`

`headless_sim.py`: a headless gear_sonic MuJoCo simulation loop for sim-to-sim checks of an exported SONIC folder
before it goes to the robot, without modifying upstream code. It provides what the upstream viewer's keys normally do.
Used by `scripts/real/sim_gate.sh`; see `docs/real_robot.md`.
