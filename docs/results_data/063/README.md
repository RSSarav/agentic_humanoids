# Ticket 063: native vs DreamControl reference tracking (one metric implementation)

Source recording: `runs/compat_investigation/experiment/run2_unlocked/traj.npz` (pretrained SONIC, 29-DoF robot
unlocked, startup domain randomisation as in SONIC's eval, one seed, Isaac Lab). Metrics: `eval.metrics.tracking_per_frame`
(the same implementation as every other result); per-motion frame means, then the mean over motions.

| set | motions | survived | mpjpe_l mm (range) | mpjpe_g mm |
|---|---|---|---|---|
| native SONIC examples (`EX__`) | 13 | 13/13 | 29.64 (21.16-36.72) | 136.48 |
| shipped DreamControl clips, 27 -> 29 DoF (`F29__`) | 14 | 14/14 | 21.6 (15.15-39.65) | 310.73 |
| API-1-generated references | - | - | not run here | - |

Per-body root-relative error (mm, mean over motions):

| body | native | shipped DC |
|---|---|---|
| `left_hip_roll_link` | 8.9 | 8.7 |
| `left_knee_link` | 34.7 | 32.0 |
| `left_ankle_roll_link` | 46.4 | 49.9 |
| `right_hip_roll_link` | 8.5 | 8.8 |
| `right_knee_link` | 33.6 | 35.9 |
| `right_ankle_roll_link` | 43.5 | 51.4 |
| `torso_link` | 2.7 | 2.0 |
| `left_shoulder_roll_link` | 45.2 | 15.9 |
| `left_elbow_link` | 37.3 | 19.4 |
| `left_wrist_yaw_link` | 38.3 | 23.9 |
| `right_shoulder_roll_link` | 42.8 | 16.1 |
| `right_elbow_link` | 35.4 | 16.9 |
| `right_wrist_yaw_link` | 37.5 | 21.3 |

Reading: SONIC tracks DreamControl's joint motion at least as well as its own example motions (local error 21.6 vs
29.6 mm). Arms are tracked better on DreamControl clips (16-24 vs 35-45 mm), consistent with their slower arm motion;
legs are similar, ankles slightly worse. The global error is larger for DreamControl (311 vs 136 mm) because the walking
clips accumulate root drift (SONIC takes no root-position input). This is one seed and the native set mixes dynamic
motions (dances, jumps); it is a comparison, not a benchmark claim.

Re-run (CPU, seconds):
```bash
.envs/sonic/bin/python scripts/eval/native_vs_dc_tracking.py runs/compat_investigation/experiment/run2_unlocked/traj.npz \
  --group native=EX__ --group shipped_dc=F29__ --out docs/results_data/063/native_vs_dc.json
```
The API-1-generated row needs a SONIC run of generated references with the in-repo recorder
(`scripts/sonic/run_sonic_eval_record.sh`), then the same script with that run's `traj.npz`.
