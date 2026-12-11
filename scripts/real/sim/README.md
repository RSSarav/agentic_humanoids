# `scripts/real/sim/`

`headless_sim.py`: a headless gear_sonic MuJoCo simulation loop for sim-to-sim checks of an exported SONIC folder
before it goes to the robot, without modifying upstream code. It provides what the upstream viewer's keys normally do.
Used by `scripts/real/sim_gate.sh`; see `docs/real_robot.md`.

`--state-log FILE` (`--state-every 4`: 50 Hz) writes the simulator's true state as CSV
(`wall_s,sim_s,px,py,pz,qw,qx,qy,qz,j0..j28`; pelvis pose wxyz and the 29 joints, MuJoCo order): the world-frame
touch score (`real.touch_eval`, `real.touch_bench.load_state`) reads it.

`--press-scene SPEC.json` (`press_scene.py`, spec from `real.press_sim.scene_spec`): the scene is rebuilt with a solid
press target: a spring-loaded button (cap on a slide joint in front of a housing) and a table, both moved to where
`SPEC.json.place` says, and one box per wrist of the mounted Inspire hand's size (the upstream model's Dex3 finger
geoms stop colliding and are hidden; the robot's joints, masses and actuators are unchanged). Contacts with cap,
housing and table, the cap's travel and both hand boxes' front-face centres go to `SPEC.csv`, one row per state-log
row. Used by `scripts/real/press_point_sim.py`.
