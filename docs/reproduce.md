# Reproduction guide

This guide goes from a fresh machine to a working setup, then lists the command that re-runs each measured result.
Run every command **from the repository root**. Paths are relative to the root, to `~`, or to `$HF_HOME`.
[getting_started.md](getting_started.md) is the short version; this page adds the details and every re-run.
Measured numbers are in [results.md](results.md).

## 0. Conventions

* **GPU jobs** go through the job runner: `services/motiongen_server/run_gpu.sh <gpu> <log> <command...>`. It is a
  host-neutral alias of `scripts/remote/clifford/run_job.sh`. `<gpu>` is one idle index from `nvidia-smi`. The
  runner refuses a busy GPU (there is no override). It exports the one-GPU variables (`CUDA_VISIBLE_DEVICES`,
  `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `OMNI_KIT_ACCEPT_EULA=YES`, `XLA_PYTHON_CLIENT_PREALLOCATE=false`, `MUJOCO_GL`,
  `TMPDIR=.tmp`), detaches, and ends the log with `[run_job] EXIT_CODE=<n>`. `AH_ISOLATE=bwrap` also runs the job in
  a mount namespace that exposes only that GPU; Isaac RTX camera jobs require it.
* Everything runs headless. Clips are written to files. Long output goes to `logs/`; read it with `tail` and
  `grep`.
* `submodules/` is never modified.

## 1. Machine prerequisites

The measured reference machine was Ubuntu 22.04 with RTX 3090 GPUs (24 GB) and NVIDIA driver 570.133.07 (CUDA
12.8, Vulkan ICD present).

| Item | Why it matters |
|---|---|
| NVIDIA driver | Isaac RTX rendering worked on 570.133.07 and segfaulted in Kit's scenedb plugin on 595.91. Physics-only jobs did not depend on it |
| >= 45 GB free disk | `02_setup_envs.sh` refuses to start below that. About 27 GB of wheels are downloaded (sonic 19 GB, trajgen 8 GB) |
| `git`, `curl`, `tar`; `bwrap` (unprivileged user namespaces) | bwrap is needed only for `AH_ISOLATE=bwrap` |
| network at install time | github.com, huggingface.co, drive.google.com, pypi.org, pypi.nvidia.com, download.pytorch.org, astral.sh |

Read-only setup report: `bash scripts/setup/check_setup.sh` (or `scripts/ah setup`); it logs to `logs/check_setup*.log`.

If `uv` and `git-lfs` are missing, install them user-locally, without root:

```bash
mkdir -p ~/.local/bin .tmp
curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 INSTALLER_NO_MODIFY_PATH=1 sh
V=3.8.1; (cd .tmp && curl -LO https://github.com/git-lfs/git-lfs/releases/download/v$V/git-lfs-linux-amd64-v$V.tar.gz \
  && curl -LO https://github.com/git-lfs/git-lfs/releases/download/v$V/sha256sums.asc \
  && grep "git-lfs-linux-amd64-v$V.tar.gz" sha256sums.asc | sha256sum -c - \
  && tar xzf git-lfs-linux-amd64-v$V.tar.gz && install -m 755 git-lfs-$V/git-lfs ~/.local/bin/git-lfs)
export PATH="$HOME/.local/bin:$PATH"
uv --version && git lfs version     # no global `git lfs install`; the setup script runs `--local` per clone
```

## 2. Upstream clones

The upstream pins are in `scripts/remote/clifford/submodules.pins`: DreamControl
`ec28b508313d6837de52c68247fbc8cf81fe4935` and GR00T-WholeBodyControl (SONIC)
`1e1ec4f5f27e6c3e03048f693bd7c60cce04afda`. The setup script (next step) fetches both at those commits and runs
`git lfs pull`. Four LFS files in GR00T-WholeBodyControl (`motionbricks/out/...ckpt`) are pointer stubs that this
project does not use; `check_setup.sh` reports them as WARN. Always rebuild the envs: never copy `.envs/`, because
a virtualenv holds absolute paths.

## 3. Build the environments

```bash
export PATH="$HOME/.local/bin:$PATH" UV_PYTHON_PREFERENCE=only-managed TMPDIR="$PWD/.tmp"
scripts/remote/clifford/02_setup_envs.sh all     # idempotent; logs/install_{trajgen,sonic}_env_clifford.log; FORCE=1 redoes one
```

The script runs a preflight (tools, disk), installs uv if missing, fetches the pinned clones and pulls LFS, runs
`scripts/env/install_trajgen_env.sh` and `scripts/env/install_sonic_env.sh`, and installs `agentic_humanoids`
editable with `--no-deps` into each env. It prints `SETUP_ENVS_DONE (all)` at the end.

Known fixes:
1. `UV_PYTHON_PREFERENCE=only-managed` is required for `trajgen`. Without it, `uv venv --python 3.10` may pick a
   system Python without `Python.h`, and `pyroki -> pyliblzfse` then fails to build from source.
2. The sonic installer re-pins numpy 1.26.4, pyarrow, warp-lang and torch 2.7.0 after installing Isaac Lab, and
   downloads SONIC with `--no-smpl`, which skips the 32 GB SMPL archive.
3. The `dreamcontrol` env (Isaac Sim 4.5, about 17 GB) is not needed. If you want it, run
   `scripts/env/install_dreamcontrol_env.sh`.
4. On a shared machine, `/tmp/isaaclab_app_launcher.lock` must stay mode 666. `scripts/env/host_env.sh` and the
   runner restore it.

Measured result: `trajgen` = CPython 3.10.22, torch 2.8.0+cu126, jax 0.6.2, numpy 1.26.4; `sonic` = CPython
3.11.18, isaacsim 5.1.0.0, isaaclab 2.3.2.post1, torch 2.7.0, numpy 1.26.4, gear_sonic 0.1.0. The full freeze is in
`configs/versions.yaml`.

## 4. Checkpoints and models

| Artifact | Where it lands | How |
|---|---|---|
| SONIC `last.pt` (469 MB) + `config.yaml` + sample motions | `submodules/GR00T-WholeBodyControl/sonic_release/` | `install_sonic_env.sh`: `download_from_hf.py --training --no-smpl`, then `--sample` |
| OmniControl `model_humanml3d.pt` (175 MB) | `assets/dreamcontrol/omnicontrol_ckpt/` | `scripts/dreamcontrol/stage_trajgen_workspace.sh` (gdown, Google Drive id from the DreamControl README) |
| GloVe subset | `assets/dreamcontrol/glove/` | same script |
| CLIP ViT-B/32 (354 MB) | `~/.cache/clip/` | downloaded by clip-anytorch the first time OmniControl loads |
| arm workspace maps | `assets/workspace/` | generated on first use, or `JAX_PLATFORMS=cpu .envs/trajgen/bin/python scripts/motiongen_ik/build_workspace.py` |
| learned-perception models (about 1.7 GB) | `$HF_HOME` (default `~/.cache/hf`) | snippet below; used offline at runtime |

```bash
export HF_HOME="$HOME/.cache/hf"
.envs/sonic/bin/python - > logs/dl_perception_models.log 2>&1 <<'EOF'
from huggingface_hub import snapshot_download
for repo in ["google/owlv2-base-patch16-ensemble", "IDEA-Research/grounding-dino-tiny", "facebook/sam2.1-hiera-small",
             "depth-anything/Depth-Anything-V2-Small-hf", "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"]:
    print("OK", repo, snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.yaml"]))
EOF
```

This downloads `main`. The revisions recorded in `configs/versions.yaml` (`hf_models`) are the ones that were
measured. Verify everything (checkpoint and model hashes, env versions, pins):

```bash
python3 scripts/tools/versions_manifest.py --check            # hashes ~3.2 GB; --fast compares sizes only
```

## 5. Verify the setup

```bash
scripts/setup/check_setup.sh                 # tools, pins + LFS, env imports, manifest, GPUs (nvidia-smi only), CPU tests (~40 s)
scripts/setup/check_setup.sh --gpu <gpu>     # + a torch CUDA probe through the runner
services/motiongen_server/run_gpu.sh <gpu> logs/smoke_sonic.log .envs/sonic/bin/python scripts/sim/smoke_test_isaacsim.py \
  --experience .envs/sonic/lib/python3.11/site-packages/isaaclab/apps/isaaclab.python.headless.kit       # -> SMOKE_OK
services/motiongen_server/run_gpu.sh <gpu> logs/sonic_eval_sample.log scripts/sonic/run_sonic_eval.sh sample_data/robot_filtered \
  runs/sonic_eval_sample 2 "++manager_env.commands.motion.motion_lib_cfg.smpl_motion_file=sample_data/smpl_filtered" "++use_encoder=g1"
#  measured: success_rate 1.00, mpjpe_l 16.2 mm, mpjpe_g 90.2 mm, mpjpe_pa 11.2 mm (3.4 min)
AH_ISOLATE=bwrap services/motiongen_server/run_gpu.sh <gpu> logs/rtx_camera_probe.log .envs/sonic/bin/python \
  scripts/remote/clifford/rtx_camera_probe.py --vulkan-gpu 0 \
  --experience .envs/sonic/lib/python3.11/site-packages/isaaclab/apps/isaaclab.python.headless.rendering.kit
#  measured: RTX_CAMERA_PROBE: PASS (640x480 RGB-D, ~22 ms/frame, about 3 min incl. Kit start + shader compile)
scripts/ci/run_checks.sh                     # lint + pytest -m "not sim and not llm" in both envs (compileall if ruff is absent)
```

## 6. Local data built from the submodules

The steps are in [getting_started step 3](getting_started.md#3-local-data-some-modules-read-built-from-the-submodules):
DreamControl clips imported to `runs/import_dc/<Task>` and the stand-in-place press bank. The measured adapter
numbers used DreamControl motions **regenerated** with the upstream pipeline:
`scripts/dreamcontrol/stage_trajgen_workspace.sh baseline`, then `scripts/dreamcontrol/run_trajgen_task.sh` per
task. The outputs land in `runs/trajgen/baseline/TrajGen/sample/<Task>_sim2/`.

## 7. Re-runs per stage

The commands that produce the measured results are in [results.md](results.md), one block per area. The rest:

```bash
# foundation (CPU, both envs): 227 tests + doctests were measured passing
for e in trajgen sonic; do CUDA_VISIBLE_DEVICES= .envs/$e/bin/python -m pytest tests/unit/test_errors.py tests/unit/test_motion.py \
  tests/unit/test_frames.py tests/unit/test_schemas.py tests/unit/test_common_infra.py --doctest-modules \
  src/agentic_humanoids/common src/agentic_humanoids/schemas src/agentic_humanoids/frames -q; done
.envs/sonic/bin/python scripts/tools/gen_g1_constants.py --check
for e in trajgen sonic; do .envs/$e/bin/python scripts/tools/export_json_schemas.py --check; done
# adapter (CPU): import + validation report, shipped-sample validation, SONIC loader check
JAX_PLATFORMS=cpu .envs/trajgen/bin/python scripts/adapter/run_adapter_report.py > logs/adapter_report.log 2>&1
JAX_PLATFORMS=cpu .envs/trajgen/bin/python scripts/adapter/validate_shipped.py --root submodules/DreamControl/TrajGen/sample --out runs/validate_shipped/shipped
CUDA_VISIBLE_DEVICES= .envs/sonic/bin/python scripts/adapter/sonic_loader_check.py > logs/adapter_loader.log 2>&1
# first open-loop DreamControl -> SONIC button sim (~5 min on one GPU)
scripts/integration/run_open_loop_button.sh open_loop_v1 0 10 11 12 7 15
# scenes, grasp, detectors (8 Isaac launches, ~17 min)
services/motiongen_server/run_gpu.sh <gpu> logs/sim_m3a_smoke.log scripts/sim/run_m3a_smoke.sh
# orchestrator control flow on the kinematic fake (CPU, ~40 s)
CUDA_VISIBLE_DEVICES= .envs/sonic/bin/python scripts/orchestrator/smoke_stream1.py --group main --fake --out runs/orchestrator/stream1/fake_main
# evaluation infrastructure: plan expansion, cell list, a real sweep, figures, regression suite
.envs/sonic/bin/python -m agentic_humanoids.eval.sweep plan all --profile smoke --strict
.envs/sonic/bin/python scripts/eval/build_protocol_cells.py --check
scripts/eval/run_sweep.sh E1 smoke && scripts/eval/make_figures.sh runs/E1_smoke --dr all
.envs/sonic/bin/python -m agentic_humanoids.eval.regression --launch-sim <gpu>    # Isaac, ~12 min; then scripts/eval/run_regression.sh
# demo video assembled from existing clips
.envs/sonic/bin/python scripts/demo/build_demo.py --config configs/demo_v1.yaml
```

Some report and clip scripts default to writing into `internal/`, a git-ignored folder that a fresh clone does not
have. Where a script takes `--out`, point it under `runs/`.

## 8. Measured wall-clock

| Step | Wall-clock |
|---|---|
| `check_setup.sh` incl. CPU tests | 37 s |
| SONIC sample eval (2 envs, 2002 frames) | 3.4 min |
| RTX camera probe incl. Kit start + shader compile | about 3 min |
| API-1 model load / one warm job | 17-41 s / 2-3 min |
| arm IK reachable-grid generation (19 cells) | about 25 min |
| tracking full validation (all stages + clips) | about 75 min |
| API-2 walk-up grid / stand + hold + warp | about 2 h / about 1.2 h |
| scene smoke runs (8 Isaac launches) | about 17 min |
| perception run incl. clip | about 8 min |
| API-3 benchmark (10 seeds) | about 24 min |
| env install | not measured (download-bound) |

## 9. Known issues

* `scripts/remote/clifford/03_rtx_probe.sh` can report a false FAIL, because the headless rendering kit does not
  enable `isaacsim.sensors.camera`. Use `scripts/remote/clifford/rtx_camera_probe.py` (section 5) instead.
* Under bwrap, the RTX kit sometimes does not exit after `close()`. Kill the process once it prints "done".
* "GPU Foundation: No device could be created" lines in physics-only Isaac logs are harmless.
* Keep `TMPDIR` on `.tmp/` if `/tmp` is small (the runner does this).
* `scripts/motiongen_ik/exp_radius_sonic.py` (SONIC tracking of IK-corrected references) still calls an evaluation
  wrapper that is not in the repository.

## 10. Open items

* Nobody has yet run this guide end to end on a fresh machine, and no rebuild-and-diff check against the freeze in
  `configs/versions.yaml` has been done.
* There is no single `ah setup | smoke | test` entry point. `02_setup_envs.sh`, `scripts/setup/check_setup.sh`,
  `scripts/ci/run_checks.sh` and `scripts/orchestrator/ah.sh` cover those roles.
* Path check for this page: `python3 scripts/setup/check_doc_paths.py docs/reproduce.md`.
