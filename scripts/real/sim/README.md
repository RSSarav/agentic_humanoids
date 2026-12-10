# `scripts/real/sim/`

`headless_sim.py`: a headless gear_sonic MuJoCo simulation loop for sim-to-sim checks of an exported SONIC folder
before it goes to the robot, without modifying upstream code. It provides what the upstream viewer's keys normally do.
Used by `scripts/real/sim_gate.sh`; see `docs/real_robot.md`.

`--state-log FILE` (`--state-every 4`: 50 Hz) writes the simulator's true state as CSV
(`wall_s,sim_s,px,py,pz,qw,qx,qy,qz,j0..j28`; pelvis pose wxyz and the 29 joints, MuJoCo order): the world-frame
touch score (`real.touch_eval`, `real.touch_bench.load_state`) reads it.

`--scene-objects FILE` adds free objects (today: the chair stand-in of `real.sim_objects.chair_mjcf`). FILE is JSON
`{"objects": [{"name", "type": "chair", "spec", "pose"}], "meshdir": null}`; a wrapper MJCF (FILE with `.xml`) that
includes the upstream scene and appends the objects after the robot is written and loaded in its place, so the robot's
joints, qpos addresses and actuators are unchanged, and the state log still has the 29 motors only. `--object-log FILE`
writes each object's true pose per logged tick (`wall_s,sim_s`, then `<name>:px,py,pz,qw,qx,qy,qz` per object;
`real.sim_objects.load_object_log`). `--object-place FILE`: when FILE appears (`{"<name>": [x, y, z, qw, qx, qy, qz]}`)
the named objects are teleported there at rest between two sim steps and FILE is renamed `FILE.done`. Object names
must not contain the substrings upstream uses to find the robot's motors (`hip`, `knee`, ..., `left_hand`). Without
these flags the scene is upstream's. Used by `scripts/real/push_sim.py`.
