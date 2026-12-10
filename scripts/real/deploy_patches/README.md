# `scripts/real/deploy_patches/`

Local patches for ONE gear_sonic_deploy copy (on the robot or the planning machine; never applied to `submodules/`).
`apply_all.sh` applies all of them. See `docs/real_robot.md`.

| Patch | Effect |
|---|---|
| `apply_softstop_patch.py` | Ctrl-C triggers a 3 s soft stop to damping instead of killing the process (`run_real.sh` refuses a binary without it) |
| `apply_initpose_patch.py` | The INIT ramp goes to the reference's first frame instead of the hard-coded default angles |
| `apply_history_pad_patch.py` | `state_logger.cpp` pads short histories with the oldest real entry instead of zeros |
| `apply_joint_offset_patch.py` | With `AH_JOINT_OFFSETS` (29 rad, MuJoCo order) set, subtracts the encoder zero offsets from every received joint angle and adds them to every commanded one (policy, logs and motor PD use the true angle); unset = upstream. `run_real.sh` sets it from `encoder_offsets.env` (`real.encoder_offsets`) |
