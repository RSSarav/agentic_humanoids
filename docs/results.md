# Measured results so far

Everything here was **measured in simulation**. The setup: Isaac Sim 5.1 / Isaac Lab 2.3.2, the pretrained SONIC
checkpoint (`last.pt`, unmodified), one RTX 3090 per job, domain randomization **off**, and the simulator's
pelvis pose (no perception) unless stated otherwise. Rates come with Wilson 95 % intervals. Most success rates use
n = 10-18 per arm, below the protocol's n >= 50 for task claims: they show that the pipeline works, and they are
**not benchmark claims**. The pre-registered experiments (E1-E4, E6, R153) are running and are not reported yet.

Re-run commands are run from the repository root. `<gpu>` is an idle GPU index, and
`services/motiongen_server/run_gpu.sh` is the job runner ([getting_started](getting_started.md#4-running-on-a-gpu)).
Most simulator experiments need the local banks from
[getting_started step 3](getting_started.md#3-local-data-some-modules-read-built-from-the-submodules).

## Button press, open loop vs closed loop (API-2)

The source clip is the DreamControl stand-in-place bank, followed by arm IK and the press stroke. "Hand err" is
the median world hand-to-target distance at contact.

| scenario | condition | pressed | Wilson 95 % | hand err | drift |
|---|---|---|---|---|---|
| walk-up, 6 targets x 3 seeds | first open-loop sim (n = 6) | 1/6 | [0.03, 0.56] | 55-694 mm (range) | - |
| | C1: open loop | **0/18** | [0.00, 0.18] | 533.0 mm | 537.7 mm |
| | C3: re-ground + IK | **15/18** | [0.61, 0.94] | 43.2 mm | 19.8 mm |
| | C3+S2: C3 + arm servo | **16/18** | [0.67, 0.97] | 19.5 mm | 25.3 mm |
| stand-in-place, 5 targets (z 0.90-1.25 m) x 3 seeds | C1b: open loop | **3/15** | [0.07, 0.45] | 79.5 mm | 15.8 mm |
| | C3 | **5/15** | [0.15, 0.58] | 76.3 mm | 17.8 mm |
| | C3+S2 | **15/15** | [0.80, 1.00] | 24.3 mm | 15.8 mm |

* Walking, open loop fails on drift alone: SONIC walks 0.4-0.7 of the commanded distance. Re-grounding brings
  drift down to 20-25 mm.
* Standing, the pelvis drifts only 13-28 mm, so re-grounding alone barely helps. The misses come from SONIC's arm
  tracking error, 50-120 mm for buttons at 1.0 m and above. The arm servo (S2) removes most of it. That is why
  C3+S2 is the API default.
* Drift warp without re-grounding (C2, seed 0, 3 targets each): stand 2/3 for both warps, walk-up 0/3. A warp
  cannot absorb 0.47-0.61 m of walk-up drift.
* The 2 falls (walk-up) happened during the approach walk, not during the reach or a hold.

```bash
services/motiongen_server/run_gpu.sh <gpu> logs/orch_walkup.log scripts/orchestrator/run_m2e_m3d.sh v4 walkup            # ~2 h
services/motiongen_server/run_gpu.sh <gpu> logs/orch_stand.log  scripts/orchestrator/run_m2e_m3d.sh v4 stand hold warp   # ~1.2 h
.envs/sonic/bin/python scripts/orchestrator/summarize_runs.py runs/integration/closed_loop_button/{walkup,stand}_v4/summary.json
```

## Natural-language button press (API-3)

This is "Press the elevator button" with the **replayed** agent (pre-built outputs), the `gt` perception tier,
retries off, 10 seeded button positions at z 1.00-1.30 m, and the robot starting 1.5-1.8 m from the wall.

| version | condition | SUCCEEDED | Wilson 95 % |
|---|---|---|---|
| current (approach fixes + reach escalation to a 0.30 m IK radius, then API-1) | C3+S2 (default) | **9/10** | [0.60, 0.98] |
| earlier pass | C3+S2 | 6/10 | |
| earlier pass | C3 | 1/10 | |

The agent chose `press_button(button_1)` on every seed. The remaining failure is a button 0.3 m to the left: after
the first walk it is about 0.4 m to the side, and the walk clips only walk forward.

```bash
services/motiongen_server/run_gpu.sh <gpu> logs/orch_nl.log .envs/sonic/bin/python scripts/orchestrator/run_nl_button.py \
  --benchmark --out runs/orchestrator/m3d/nl_button          # add --condition C3 for the pre-registered C3
```

Agent replay (CPU, no simulator): all 101 golden cases match their expected pipeline outcome (0 mismatches). This
covers direct, spatial, ambiguous, multi-step, infeasible and fault-injection cases. Re-run:
`.envs/sonic/bin/python scripts/agent/run_demo.py`.

## Generation (API-1)

The benchmark covers 3 seeds, K = 8 and ddim100, under host CPU load:

* **81/81** reachable requests SUCCEEDED (stand 63/63, walk-up 18/18). Post-IK FK contact error was at most
  1.01 mm (stand at most 0.04 mm). Out-of-workspace cells were answered `TARGET_UNREACHABLE` in about 0.05 s.
* Before IK, the selected candidate missed by 8.1 cm median (stand) and 5.0 cm (walk-up). Best-of-8 vs a single
  candidate: 6.6 vs 10.0 cm (stand) and 3.5 vs 12.6 cm (walk-up).
* Latency per live K = 8 request: stand **133.1 s** median (p90 139.8: sample 61.0, retarget 10.1, refine 58.7),
  walk-up **76.1 s**. The first retarget in a process compiles JAX for about 147 s. A cache hit takes 0.09 s, and
  `bank_only` 0.13 s.
* HTTP service: cold start 17.1 s. Refusals at POST take about 0.1 s. Stand K = 4 ddim50: the first job took
  294.5 s (JAX compile) and the second 150.6 s. All 4 candidates were valid, with 0.0013 mm hand error after IK.
  Default mode is not byte-identical between identical requests; `--deterministic` is.
* Pick skills (K = 8, kinematic only, attachment grasp, not executed in SONIC): side grasp standing 8/8, walk-up
  6/6, top grasp 10/10 with the palm-down IK fallback (0/10 from diffusion alone), ground pick 6/10 (fails for
  x >= 0.9 m).

```bash
services/motiongen_server/run_gpu.sh <gpu> logs/motiongen_bench.log .envs/trajgen/bin/python scripts/motiongen/bench_generation.py \
  --out runs/bench/generation/v1 --seeds 0 1 2
.envs/sonic/bin/python scripts/motiongen/bench_generation.py --out runs/bench/generation/v1 --rebuild --summarize-only
.envs/sonic/bin/python services/motiongen_server/smoke.py --url http://127.0.0.1:8765 --target 0.30 -0.15 1.0 --k 4 --respacing ddim50
services/motiongen_server/run_gpu.sh <gpu> logs/pick_experiments.log .envs/trajgen/bin/python scripts/motiongen/pick_experiments.py \
  --out runs/motiongen/pick/v1 --stages calib,bench,bank,bank_eval
```

## Reachability and arm IK

* Reachable button set (hand tip 0.30 m ahead, y -0.4..0.4, z 0.9..1.5 m): **19 of 35** cells reachable
  (z 0.9-1.3). The other 16 are reported as out of workspace, never as failures.
* Gate G2A (kinematic error <= 2 cm on >= 80 % of reachable cells, generated stand references, best of 4): with
  correction radius 0.15 m, 13/19 (FAIL); 0.25 m, 16/19; **0.30 m (configured), 19/19, max error 0.05 mm**.
  Before IK, the best-of-4 miss was 124.5 mm (median).
* Those 19 IK-corrected references tracked by SONIC: 19/19 without a fall. Pelvis-relative hand error was 19.9 mm
  median (p90 48.7, max 66.0), and world hand error 47.3 mm median. This SONIC step
  (`scripts/motiongen_ik/exp_radius_sonic.py`) still calls an evaluation wrapper that is not in the repository,
  so it cannot be re-run from a clone yet.
* IK sweep over 40 shipped clips (4,800 solves): residual < 5 mm on 99.6 % (stand) / 98.9 % (walk) of in-workspace
  solves up to 15 cm.

```bash
.envs/trajgen/bin/python scripts/motiongen_ik/reachable_set_report.py [--g2a runs/ik/g2a_generated/summary.json]
services/motiongen_server/run_gpu.sh <gpu> logs/ik_gen.log env OMP_NUM_THREADS=4 .envs/trajgen/bin/python \
  scripts/motiongen_ik/gen_reachable_grid.py --k 4 --respacing ddim50 --out runs/ik/gen
OMP_NUM_THREADS=1 .envs/trajgen/bin/python scripts/motiongen_ik/eval_reachable_grid.py --source generated --gen-dir runs/ik/gen \
  --out runs/ik/g2a_generated --radii 0.15 0.25 0.30 0.35
OMP_NUM_THREADS=1 .envs/trajgen/bin/python scripts/motiongen_ik/exp_ik_correct.py --workers 8 --max-correction 0.5 --out runs/ik/exp_ik_correct
```

## Tracking (SONIC runtime)

* Native SONIC clips (mpjpe_l): kick 25.5 mm, squat 36.3 mm, walking 20.0 mm.
* Two DreamControl references chained in one episode **without reset** (stand -> Kick -> Button_Press, in the
  button scene): kick 20.6 mm, press 18.6 mm, button pressed (10 mm travel). Two fresh processes with the same
  seed were bitwise identical on all 32 telemetry channels.
* 14 DreamControl clips re-tracked: mean mpjpe_l 21.23 mm, 0 falls, with the +0.035 m ground fix. **14/14 fall**
  without it.
* Our step loop vs SONIC's own eval loop: max action difference 0.0. Speed is about 15 control steps/s.

```bash
services/motiongen_server/run_gpu.sh <gpu> logs/tracking_final.log scripts/tracking/run_final_validation.sh      # ~75 min, all stages + clips
.envs/sonic/bin/python -m agentic_humanoids.eval.regression --launch-sim <gpu>   # re-tracks the 14 clips with and without the fix
scripts/eval/run_regression.sh            # then the suite; with --mutate no_height_fix it must FAIL
```

## Perception

3D error of the button estimate vs ground truth, Isaac RTX torso camera, median / p95 / max in mm:

| backend | grid set (33 captures, z 0.9-1.3 m) | proposal set (30 captures, z 1.0-1.5 m, y +-0.4 m) |
|---|---|---|
| oracle (renderer segmentation + sim depth) | 0.3 / 0.8 / 1.2 | 0.2 / 0.4 / 0.5 |
| hybrid (OWLv2 + SAM 2.1, sim depth) | 0.5 / 1.0 / 1.2 | 0.3 / 0.7 / 0.9 |
| hybrid (Grounding DINO + SAM 2.1) | 0.4 / 0.8 / 1.2 | 0.2 / 0.4 / 0.5 |
| learned (monocular depth) | 234.2 / 444.3 / 485.9 | 293.3 / 460.3 / 523.3 |

All backends detected the button in every RTX capture. Most of the learned backend's error is depth along the
optical axis (grid median 228 mm depth vs 55 mm lateral).
* Tabletop grasp point vs the ground-truth rule, p95: oracle 1.7 mm, hybrid 3.7 mm, learned 131 mm. Table height
  error at most 0.8 mm (oracle and hybrid).
* Camera back-projection, p95: 0.003 mm standing, and 0.005 mm after a 30 deg waist yaw.
* Perceived pelvis from a wall fiducial (oracle): position p95 1.2-1.4 mm, yaw p95 0.003 deg.

```bash
scripts/perception/run_m3b.sh <gpu>             # button captures, all backends, tables, clip (~8 min)
scripts/perception/run_m3b_tabletop.sh <gpu>    # tabletop, waist-yaw calibration, perceived pelvis (~8 min)
```

## Adapter

* Imported DreamControl motions (regenerated with the upstream pipeline): Button_Press 98/98 imported and 97/98
  passed validation; Kick 68/68 imported, 58/68 passed (sole penetration warnings); Pick 68/68 imported, 55/68
  passed. Open_Drawer files with mismatched lengths: 201/201 rejected by design.
* Strict waist contract with arm re-IK: 121/121 clips pass at a typical SONIC waist (0.045, 0.037 rad). The
  residual at contact was 0.02 mm median (max 6.8 mm), compared with up to 30 mm hand drop when the waist is
  simply zeroed.

```bash
JAX_PLATFORMS=cpu .envs/trajgen/bin/python scripts/adapter/run_adapter_report.py      # reads runs/trajgen/baseline (regenerated motions)
```
