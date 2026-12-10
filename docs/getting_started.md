# Getting started

Run every command from the repository root. Logs go to `logs/` and outputs go to `runs/`. Both folders are
git-ignored and created on demand.

## Requirements

* Linux x86_64 with an NVIDIA GPU. All measurements here are from RTX 3090s (24 GB). One process uses one GPU.
* `git`, `git-lfs`, `curl` and `tar`. [uv](https://github.com/astral-sh/uv) is taken from `$UV`, then `PATH`, then
  `~/.local/bin/uv`. The reference installer installs it into `~/.local/bin` if it is missing.
* About 45 GB of free disk. The installer checks this.
* Network access to github.com, pypi.org, pypi.nvidia.com, download.pytorch.org, huggingface.co and
  drive.google.com (OmniControl checkpoint).
* Isaac RTX rendering, which only the perception camera needs, crashed with a segfault in `librtx.scenedb` on
  NVIDIA driver 595.91 and worked on 570.133.07 (both measured). Physics-only jobs did not depend on the driver.

## Python environments (never merge them)

| Env | Python | Holds | Used for |
|---|---|---|---|
| `.envs/trajgen` | 3.10 | torch 2.8 (cu126), JAX (CUDA 12), PyRoki, OmniControl deps | API-1 generation (diffusion + retarget), DreamControl pickle import |
| `.envs/sonic` | 3.11 | Isaac Sim 5.1 / Isaac Lab 2.3.2, torch 2.7, `gear_sonic`, MuJoCo, transformers | tracking, sim, perception, render, orchestrator (API-2/3), eval |
| `dreamcontrol` (not built by default) | 3.10 | Isaac Sim 4.5 (17 GB) | optional; only for reading upstream RL envs; not needed |

The package `agentic_humanoids` is pure Python (pydantic v2, numpy, pyyaml). It is installed editable with
`--no-deps` into each env. **Data crosses envs only as `CanonicalMotion` `.npz` plus JSON**, never as pickled
torch or JAX objects. Pure-Python modules (common, schemas, frames, agent, eval, most of adapter and motiongen)
import in both envs.

## 1. Build the environments

The reference installer clones the two upstream repositories at their pinned commits, builds both envs and
installs the package:

```bash
UV_PYTHON_PREFERENCE=only-managed scripts/remote/clifford/02_setup_envs.sh all   # or: trajgen | sonic ; 30-60 min, no GPU
FORCE=1 scripts/remote/clifford/02_setup_envs.sh sonic                           # rebuild one env
scripts/setup/check_setup.sh             # read-only check of tools, pins, envs, manifest, CPU tests (~1 min); --gpu N adds a torch probe
```

`UV_PYTHON_PREFERENCE=only-managed` makes uv use its own Python builds instead of the system Python. The folder
name `scripts/remote/clifford/` is historical: the scripts take every path from the repository root. Expected
versions, pins and checkpoint hashes are listed in `configs/versions.yaml`
(`scripts/tools/versions_manifest.py --check` compares them with your setup).

What it does (idempotent and safe to re-run):

1. Checks the repo layout, the tools and free disk, then installs `uv` if it is missing.
2. Clones `submodules/DreamControl` and `submodules/GR00T-WholeBodyControl` (SONIC) at the commits in
   `scripts/remote/clifford/submodules.pins`, then runs `git lfs pull` in each. Nothing under `submodules/` is
   ever edited.
3. Runs `scripts/env/install_trajgen_env.sh` and `scripts/env/install_sonic_env.sh`. Each writes its log to
   `logs/install_<env>_env_clifford.log`. These scripts carry the known fixes: constraint files in
   `scripts/env/constraints/`, re-pinning numpy 1.26.4 / pyarrow / warp-lang / torch 2.7.0 in `sonic` after Isaac
   Lab is installed, and the SONIC download with `--no-smpl`, which skips SONIC's 32 GB SMPL archive.
4. Runs `uv pip install --python .envs/<env>/bin/python --no-deps -e .` and checks `import agentic_humanoids`.

Do not copy `.envs/` from another machine: a virtualenv holds absolute paths. To build by hand, run the two
`scripts/env/install_*_env.sh` scripts after cloning the submodules yourself, then do the editable install.

**Blackwell GPUs (RTX 50xx, sm_120).** The default torch builds (cu126 in `trajgen`, the PyPI build in `sonic`)
have no kernels for these GPUs. Set `AH_TORCH_CUDA` to pick another CUDA build of the same torch versions from
`https://download.pytorch.org/whl/<AH_TORCH_CUDA>`:

```bash
AH_TORCH_CUDA=cu128 UV_PYTHON_PREFERENCE=only-managed scripts/remote/clifford/02_setup_envs.sh sonic
AH_TORCH_CUDA=cu128 UV_PYTHON_PREFERENCE=only-managed scripts/remote/clifford/02_setup_envs.sh trajgen
```

`sonic` then holds torch 2.7.0+cu128 / torchvision 0.22.0+cu128 (swapped in after the re-pin step) and `trajgen`
torch 2.8.0+cu128 / torchvision 0.23.0+cu128. Unset, nothing changes. The NVIDIA driver must support CUDA 12.8
(driver 570 or newer). `scripts/tools/versions_manifest.py --check` reports the `+cu128` local versions as a
difference from `configs/versions.yaml`, which records the cu126 reference build.

## 2. External assets a clone must fetch

| Asset | Where it goes | How |
|---|---|---|
| DreamControl and SONIC sources (pinned SHAs) | `submodules/` | step 1, or clone each URL in `scripts/remote/clifford/submodules.pins`, check out the SHA, `git lfs pull` |
| SONIC checkpoint (`sonic_release/last.pt`, 469 MB) and sample motions | `submodules/GR00T-WholeBodyControl/` | done by `install_sonic_env.sh`: `download_from_hf.py --training --no-smpl` and `--sample` (run inside that folder) |
| CLIP ViT-B/32 (354 MB) | `~/.cache/clip/` | downloaded by clip-anytorch the first time OmniControl loads (needs network on that first run) |
| OmniControl checkpoint (`model_humanml3d.pt`) and GloVe vectors | `assets/dreamcontrol/{omnicontrol_ckpt,glove}/` | `scripts/dreamcontrol/stage_trajgen_workspace.sh` (uses `gdown` from the trajgen env; also stages a TrajGen working copy under `runs/trajgen/<name>`). The generator reads the path from `configs/motiongen/motiongen.yaml` (`paths.checkpoint`) |
| Hugging Face perception models (only for the `hybrid` / `learned` perception backends) | `HF_HOME` (default `~/.cache/hf`) | see below; they are loaded offline afterwards (`HF_HUB_OFFLINE=1` is set automatically) |
| IK reachability maps | `assets/workspace/*.npz` | built automatically on first use (CPU, about 1 min per map) or ahead of time: `JAX_PLATFORMS=cpu .envs/trajgen/bin/python scripts/motiongen_ik/build_workspace.py` |

Perception models (ids from `configs/perception.yaml`, section `learned`):

```bash
HF_HOME=$HOME/.cache/hf .envs/sonic/bin/python -c "from huggingface_hub import snapshot_download as d; \
[d(m, allow_patterns=['*.json', '*.safetensors', '*.txt', '*.yaml']) for m in ['google/owlv2-base-patch16-ensemble', \
'IDEA-Research/grounding-dino-tiny', 'facebook/sam2.1-hiera-small', 'depth-anything/Depth-Anything-V2-Small-hf', \
'depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf']]" > logs/dl_perception_models.log 2>&1
```

Then verify checkpoints, models, env versions and pins against `configs/versions.yaml`:
`python3 scripts/tools/versions_manifest.py --check` (add `--fast` to compare sizes only).

## 3. Local data some modules read (built from the submodules)

These live under the git-ignored `runs/`, so a fresh clone has to build them before the simulator experiments:

```bash
# DreamControl clips -> CanonicalMotion .npz (trajgen env, CPU). The orchestrator's walk-up bank reads
# runs/import_dc/Button_Press; the scene demos read Kick and Sit.
for t in Button_Press Kick Sit Pick; do
  JAX_PLATFORMS=cpu .envs/trajgen/bin/python -m agentic_humanoids.adapter.import_dc \
    submodules/DreamControl/TrajGen/sample/${t}_sim2 runs/import_dc/${t} --task ${t} > logs/import_${t}.log 2>&1
done
# Stand-in-place press bank used by API-2 (501 shipped clips, about 1-2 min)
JAX_PLATFORMS=cpu .envs/trajgen/bin/python scripts/orchestrator/build_press_bank.py \
  --out runs/orchestrator/bank/press_stand > logs/build_press_bank.log 2>&1
```

The results in [results.md](results.md) were imported from DreamControl motions regenerated with the upstream
pipeline (`scripts/dreamcontrol/`). The shipped samples above have the same format. The API-1 motion bank
(`options.mode = "bank_only"`) is built from a generation benchmark run (see
[motiongen](modules/motiongen.md#modes)).

## 4. Running on a GPU

Use the job runner for every GPU job. It refuses a busy GPU, pins exactly one GPU, sets the headless variables
(`CUDA_VISIBLE_DEVICES`, `OMNI_KIT_ACCEPT_EULA=YES`, `XLA_PYTHON_CLIENT_PREALLOCATE=false`, `MUJOCO_GL=egl`,
`TMPDIR=.tmp`), starts the command with `nohup`, and ends the log with `[run_job] EXIT_CODE=<n>`:

```bash
services/motiongen_server/run_gpu.sh <gpu> logs/x.log <command...>   # host-neutral alias of scripts/remote/*/run_job.sh
AH_ISOLATE=bwrap services/motiongen_server/run_gpu.sh <gpu> logs/x.log <command...>   # Isaac RTX camera jobs only
```

`AH_ISOLATE=bwrap` runs the job in a bubblewrap mount namespace that exposes only that GPU's device node. The
Isaac RTX torso camera needs it. Simulators are always headless. Do not stream long logs; use `tail` and `grep`
on the log file instead.

## 5. First smoke run

CPU tests (no GPU; marker `sim` and `gpu` tests are deselected):

```bash
.envs/sonic/bin/python -m pytest tests/unit/test_errors.py tests/unit/test_motion.py tests/unit/test_frames.py \
  tests/unit/test_schemas.py tests/unit/test_agent_golden.py -q
scripts/ci/run_checks.sh            # the local quality gate: lint, then unit tests in trajgen and sonic; details in logs/ci_<ts>.log
```

CPU smoke of all three APIs. It uses API-1's fake generator backend and the orchestrator's kinematic fake
simulator, so it makes no physics claim. It was verified on this snapshot:

```python
# .envs/sonic/bin/python  (CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1)
from agentic_humanoids.motiongen.api import generate_motion
r = generate_motion({"skill_id": "press_button_stand", "target": {"position": [3.0, 0, 1.2], "frame": "robot_base",
                     "frame_pose_world": {"pos": [0, 0, 0]}}})
r.state.value, r.error.code.value                       # ('FAILED', 'TARGET_UNREACHABLE')  answered before any sampling

from agentic_humanoids.orchestrator.fakes import make_fake_runtime
from agentic_humanoids.orchestrator.execute_skill import execute_skill
from agentic_humanoids.orchestrator.execute_instruction import InstructionRuntime, execute_instruction
from agentic_humanoids.schemas import SkillRequest
orch = make_fake_runtime(); orch.sim.place_button([0.47, -0.17, 0.97], 0.0)
res = execute_skill(SkillRequest(skill_id="press_button_stand", seed=0,
                                 target={"position": [0.47, -0.17, 0.97], "frame": "world"}), orch)
res.status.value, res.provenance.extra["condition"]     # ('SUCCEEDED', 'C3+S2')
orch = make_fake_runtime(); orch.sim.place_button([0.47, -0.17, 0.97], 0.0)
task = execute_instruction("Press the button", None, InstructionRuntime.from_orchestrator(orch), {"case_id": "direct_002"})
task.status.value, [(d.skill_id, d.object_id) for d in task.decisions]   # ('SUCCEEDED', [('press_button_stand', 'button_1')])
```

GPU smoke (after steps 1-3):

```bash
# API-1: warm generation server (trajgen, one GPU) + client-side smoke (sonic)
services/motiongen_server/start_server.sh <gpu> 8765                 # log: logs/api1_server_8765.log
curl -s http://127.0.0.1:8765/healthz                                # "ready": true after the models load
.envs/sonic/bin/python services/motiongen_server/smoke.py --url http://127.0.0.1:8765 --target 0.30 -0.15 1.0 \
  --k 4 --respacing ddim50 > logs/api1_smoke.log 2>&1                # minutes: the first job compiles JAX
services/motiongen_server/stop_server.sh 8765
# API-2: validate without a simulator, then one press in Isaac Lab (about 40 s start-up + the run)
scripts/orchestrator/ah.sh run-skill --skill press_button_stand --target 0.5 -0.2 1.0 --dry-run
services/motiongen_server/run_gpu.sh <gpu> logs/orch_cli.log scripts/orchestrator/ah.sh run-skill \
  --skill press_button_stand --target 0.5 -0.2 1.0 --out runs/orchestrator/cli
tail -2 logs/orch_cli.log     # one JSON line; exit code 0 = SUCCEEDED, 1 = TASK_FAILED, 3 = ERROR, 4 = ABORTED
```

## 6. The whole pipeline, end to end

Typed instruction -> agent -> perception -> API-2 skills -> SONIC. One runner, `scripts/orchestrator/run_nl_demo.py`,
takes its stages from `configs/pipeline.yaml` (`orchestrator.pipeline`): `agent.provider` (`replay` | `mock` |
`claude` | your own), `perception.backend` (`gt` | a live-camera backend) and `motion.source` (bank | `ik` | `api1`).
The instructions come from the golden cases listed in `configs/demo_nl_skills.yaml`; `--cases` picks some.

```bash
# 1. CPU, no GPU: kinematic fake simulator, replayed agent. "Dance" needs nothing else; the press cases need step 3.
.envs/sonic/bin/python scripts/orchestrator/run_nl_demo.py --fake --cases play_001 --out runs/orchestrator/e2e_cpu
# 2. Isaac Lab on one GPU: the robot dances (SONIC example clip), then the other demo instructions
services/motiongen_server/run_gpu.sh <gpu> logs/e2e_dance.log .envs/sonic/bin/python scripts/orchestrator/run_nl_demo.py \
    --cases play_001 --out runs/orchestrator/e2e_dance
MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=<gpu> .envs/sonic/bin/python scripts/orchestrator/render_nl_demo.py \
    --run-dir runs/orchestrator/e2e_dance --out runs/orchestrator/e2e_dance/demo.mp4
# 3. Live agent: Claude decides (pip install -e '.[llm]' in the sonic env; key in ANTHROPIC_API_KEY or a key file)
... run_nl_demo.py --pipeline configs/pipeline_full.yaml --set perception.backend=gt motion.source=auto --cases play_001
# 4. Everything live (Claude, live torso camera, API-1 generation): starts and stops the API-1 service itself
nohup scripts/orchestrator/run_full_pipeline.sh <gpu> > logs/full_pipeline_launcher.log 2>&1 &
```

**Adding a skill** (for example `walk_to`, `carry_to` or a hand `open` / `close` for a pick -> carry -> place task):
write its executor `run(req, runtime, *, run_dir) -> ExecutionResult`, register it with
`orchestrator.skill_executors.register_skill_executor(skill_id, run, validate=None)`, and add it to
`configs/skills.yaml` (with its `agent` and `semantics` sections) so the agent can choose it. API-2 and API-3 then dispatch to it
unchanged; a multi-step plan runs its steps in order and stops at the first failed step.

## 7. Watch a live agent sort from a laptop browser

**Easiest: the harness page** (type the task in the browser, it starts the run). On the GPU host, in the repository
root, with the `claude` CLI on `PATH` (the job inherits the server's environment):

```bash
export PATH="$(ls -d $HOME/.vscode-server/extensions/anthropic.claude-code-*/resources/native-binary | tail -1):$PATH"
.envs/sonic/bin/python scripts/ui/serve.py --harness          # -> ui: harness (claude_cli sort runs on GPUs [8, 9] ...)
# on the laptop:
ssh -N -L 8200:localhost:8200 <cluster>                        # then open http://localhost:8200
```

Type "sort the cubes into the buckets by colour", choose the layout, press **Start**. The server launches the run on the
first idle GPU of `harness.gpus` (`configs/ui.yaml`, default `[8, 9]`; change with `--set "harness.gpus=[3]"`) through
`run_job.sh` with `AH_ISOLATE=bwrap` (RTX cameras), into `runs/ui/harness/<time>_L<layout>/`. Isaac takes a minute or
two to start before the first prompt appears. **Stop run** kills only that job. Afterwards the folder replays like any
other run (`serve.py --replay runs/ui/harness/<run>`). To record the page itself: `scripts/ui/capture_page.py`
(Playwright in its own venv; see its docstring).

**By hand** (start the run from a shell, the page only watches):

The agent UI (`src/agentic_humanoids/ui/`) watches a run while Isaac writes it: Claude's decisions appear as chat cards
as they happen, with the Isaac RTX camera frames streamed next to them. Everything runs on the GPU host; the laptop only
opens an SSH tunnel and a browser. `<cluster>` is your SSH alias of the GPU host and `<gpu>` an idle GPU. The `claude`
CLI must be on `PATH` for `--agent claude_cli` (on a host where only the VS Code extension installed it, it is under
`$HOME/.vscode-server/extensions/anthropic.claude-code-*/resources/native-binary`).

```bash
# on the GPU host, in the repository root. Shell 1: the UI server (CPU only; the run folder may not exist yet)
.envs/sonic/bin/python scripts/ui/serve.py --live runs/ui/live_sort/t200_sort_L0_s0
# shell 2: the live sort (the agent chooses every skill call; perception = simulator ground truth, disclosed)
AH_ISOLATE=bwrap scripts/remote/clifford/run_job.sh <gpu> logs/live_sort.log bash -c \
  'export PATH="$(ls -d $HOME/.vscode-server/extensions/anthropic.claude-code-*/resources/native-binary | tail -1):$PATH";
   exec env PYTHONPATH=src .envs/sonic/bin/python scripts/ui/run_episode.py --isaac --agent claude_cli \
     --out runs/ui/live_sort --layouts 0 --hard-exit --run-timeout-s 1800'

# on the laptop: forward the UI port, then open http://localhost:8200
ssh -N -L 8200:localhost:8200 <cluster>
```

The server binds `127.0.0.1` only (`server.host` in `configs/ui.yaml`), so the tunnel is the only way in. Another port:
`serve.py --live ... --port 8300` and `ssh -N -L 8300:localhost:8300 <cluster>`. While the run records, the video panel
shows the live camera (`world`, `closeup`, `hand`); once the run has finished, the page switches to the encoded mp4s.
After the run the same folder replays: `serve.py --replay runs/ui/live_sort/t200_sort_L0_s0`, or on the laptop after
fetching `events.jsonl` and `state.jsonl` (`scripts/cluster/ah_remote.sh fetch runs/ui/live_sort/<run>/events.jsonl ...`).
`scripts/ui/measure_live.py` is a headless client that measures what a browser would get (event latency, camera fps).

## Shared-host habits

* Keep each process on one GPU. JAX must not preallocate. Cap BLAS threads (`OMP_NUM_THREADS`,
  `OPENBLAS_NUM_THREADS`), because the IK's small solves oversubscribe a busy many-core host.
* Isaac Lab needs `/tmp/isaaclab_app_launcher.lock` to be writable. `source scripts/env/host_env.sh isaac <gpu>`
  restores its mode.
* Only one `SonicTracker` (one Isaac app) can run per process.
