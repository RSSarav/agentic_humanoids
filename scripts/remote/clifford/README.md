# Running jobs on the GPU host (operated by you, by hand)

> **Everything in this folder is> cannot log in to the GPU host (no keys, and you chose not to give any). What was checked on another host:
> `bash -n` and `shellcheck` are clean on every script; the idle-GPU refusal ran against the real
> another host GPUs (all busy, so it refused as intended); the install, probe and job-runner logic ran
> against stub tools in a scratch copy. What has **never** run: anything on the GPU host's real driver,
> network, or GPUs. The "Expected" blocks below are predictions, not recordings. If a real output
> differs, paste it back; do not fight the script.

Why this exists: another host' driver (595.91) crashes Isaac Sim's RTX renderer, and its GPUs are busy.
the GPU host has 10 RTX 3090 (24 GB), driver 570.133.07, a large data disk. Two uses:
(a) find out whether Isaac Sim 5.1 RTX rendering works there (`03_rtx_probe.sh`), (b) run extra
GPU jobs (`run_job.sh`). GPU 0 on the GPU host was busy (16.5 GB, 89 %) at your last check: never use it.
The scripts refuse any GPU that is not idle anyway. another host is out of scope here.

## What is in the folder

| File | Run where | What it does |
|---|---|---|
| `00_check_host.sh` | piped from laptop to the GPU host | read-only report: GPUs, driver, Vulkan, disk, tools, network reachability, repo copy |
| `01_sync_repo.md` | laptop | how to copy the repo (5 MB) without agent access |
| `02_setup_envs.sh` | the GPU host | uv + submodule clones + the repo's own installers for the `trajgen` and `sonic` envs |
| `03_rtx_probe.sh <gpu>` | the GPU host | Isaac Sim 5.1 RTX render test on one idle GPU; prints `RTX_PROBE_RESULT: PASS/FAIL/REFUSED` |
| `run_job.sh <gpu> <log> <cmd...>` | the GPU host | runs a command in the background on one idle GPU, logs to a file; opt-in `AH_GPU_SHARE=<n>` packs up to n of this repo's jobs on one GPU (Step 6b) |
| `04_fetch_results.md` | laptop | bring `runs/` and `internal/results/` back to another host |
| `lib.sh` | (sourced) | shared idle-GPU check, opt-in sharing check (`ah_gpu_check_share`), one-GPU namespace, env vars |

## Step 0. Variables (laptop terminal, once per window)

```bash
BLUES=<user>@<old-host>     # ASSUMED: use the address you ssh to
CLIFF=<user>@<gpu-host>
BROOT=<repo-root>
```

Expected: no output.

## Step 1. Check the host (read-only, ~20 s)

```bash
ssh "$BLUES" "cat $BROOT/scripts/remote/clifford/00_check_host.sh" | ssh "$CLIFF" 'bash -s'
```

Expected: about 90 lines in sections `HOST`, `GPUS`, `DRIVER / VULKAN`, `ISOLATION`, `TOOLS`, `DISK`,
`NETWORK`, `REPO COPY`, ending with `CHECK_HOST_DONE`. GPU lines look like
`1 |NVIDIA GeForce RTX 3090 | 1/24576 | 0% | 00000000:xx:00.0 | minor=1 | IDLE`.
**Paste the whole output back to the agents** (it is plain text, ~5 KB). In particular the agents need:
the `DRIVER` lines, `bwrap smoke (no GPU)`, `git-lfs`, `uv` and every `NETWORK` line. Pick an `IDLE` GPU
for later steps (this README uses GPU 1; change it if 1 is busy). Nothing was changed on the GPU host.

## Step 2. Copy the repo (about 1 minute)

Follow `01_sync_repo.md`, method 1 (one pipeline command, ~5 MB, nothing stored on the laptop).
Expected afterwards: `ssh "$CLIFF" "ls ~/Agentic_Humanoids"` prints
`configs internal pyproject.toml schemas scripts services src submodules tests`.

From here on, commands run **on the GPU host**. Open a persistent session so a dropped Wi-Fi does not kill it:

```bash
ssh -t "$CLIFF" 'cd ~/Agentic_Humanoids && tmux new -A -s ah'
```

(Detach with Ctrl-b then d; come back with the same command.)

## Step 3. Build the environments (on the GPU host, in tmux; long)

```bash
scripts/remote/clifford/02_setup_envs.sh all
```

Needs network egress: GitHub (submodule clones at the pinned commits, PyRoki, uv's Python builds),
PyPI + `pypi.nvidia.com` + `download.pytorch.org` (about 27 GB of wheels for sonic 19 GB + trajgen 8 GB),
Hugging Face (SONIC checkpoint 0.9 GB + sample motions). The OmniControl checkpoint / GloVe come from
Google Drive later, on first generation run, or copy them (`01_sync_repo.md` section 4).
Duration is unmeasured; it is download-bound (guess: 20-60 min).

Expected output (progress lines; pip noise goes to log files):

```
[...] repo /home/.../Agentic_Humanoids; free disk 3000 GB
[...] uv present: uv 0.x.y        (or: Installing uv ...)
[...] submodule DreamControl: fetching ec28b50831 from https://github.com/GenRobo/DreamControl.git ...
[...] submodule GR00T-WholeBodyControl: ... at 1e1ec4f
[...] env trajgen: installing; log .../logs/install_trajgen_env_clifford.log (watch: tail -f ...)
[...] env trajgen: DONE
[...] env sonic: DONE
[...] SETUP_ENVS_DONE (all). ...
```

It is safe to re-run if it stops (finished envs and submodules are skipped; `FORCE=1` redoes an env).
If it fails it prints the last 25 log lines and the log path; paste those back. Do not copy `.envs/`
from another host (it would not work and is 43 GB).

## Step 4. Sanity: do the GPU and torch work? (on the GPU host, ~1 min)

```bash
scripts/remote/clifford/run_job.sh 1 logs/torch_check.log .envs/sonic/bin/python -c \
  "import torch; print(torch.__version__, torch.cuda.device_count(), torch.cuda.get_device_name(0))"
sleep 20; cat logs/torch_check.log
```

Expected: the runner prints `log:`, `pid:`, `follow:` lines; the log shows `[run_job] start ...`, then
`2.7.0+cu126 1 NVIDIA GeForce RTX 3090`, then `[run_job] EXIT_CODE=0`. The `1` is the number of visible
GPUs: it must be 1. If the runner prints `REFUSING: GPU 1 ...`, someone is using that GPU; pick another.

Optional physics-only Isaac check (no rendering):

```bash
scripts/remote/clifford/run_job.sh 1 logs/smoke_physics_gpu1.log .envs/sonic/bin/python \
  scripts/sim/smoke_test_isaacsim.py --experience \
  .envs/sonic/lib/python3.11/site-packages/isaaclab/apps/isaaclab.python.headless.kit
sleep 120; tail -n 3 logs/smoke_physics_gpu1.log
```

Expected last lines: `SMOKE_OK torch=2.7.0 ... render=False` and `[run_job] EXIT_CODE=0` (first start compiles
caches and can take several minutes: `tail` again later).

## Step 5. The RTX render probe (on the GPU host; the important one)

```bash
nohup scripts/remote/clifford/03_rtx_probe.sh 1 >/dev/null 2>&1 &
sleep 60; tail -n 3 logs/rtx_probe_gpu1_*.log
```

It exposes only GPU 1 to Isaac (a private mount namespace), refuses if GPU 1 is not idle, and has a
40-minute limit. First run compiles RTX shaders: allow 10+ minutes. The result is the last line of the log:

```bash
grep -h RTX_PROBE_RESULT logs/rtx_probe_gpu1_*.log
```

Expected, one of:
- `RTX_PROBE_RESULT: PASS gpu=1 driver=570.133.07 exit=0 log=...` and, above it in the log,
  `render: frame shape=(240, 320, 4)` and `SMOKE_OK ... render=True`: RTX rendering works on the GPU host.
- `RTX_PROBE_RESULT: FAIL ... segfault in librtx.scenedb ...`: same crash as on another host; driver 570 does
  not fix it.
- `RTX_PROBE_RESULT: FAIL ... timeout` / `no SMOKE_OK marker`: something else; paste the log tail.
- `RTX_PROBE_RESULT: REFUSED ...`: GPU not idle, no `bwrap`, or the namespace showed more than one GPU.
  Nothing was started.

**Paste back:** that one result line, plus `grep -E "Active GPU|render: frame|SMOKE_OK" logs/rtx_probe_gpu1_*.log`
and `tail -n 30` of the log if it failed. A PASS means "a frame came back"; it does not check the image
content. Agents then decide whether to move perception rendering there.

## Step 6. Run real jobs (when the agents give you a command)

```bash
scripts/remote/clifford/run_job.sh <gpu> logs/<name>.log <command...>
tail -n 20 logs/<name>.log          # progress
cat logs/<name>.log.pid             # kill the job: kill -- -$(cat logs/<name>.log.pid)
```

The runner pins one GPU (CUDA_VISIBLE_DEVICES, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `OMNI_KIT_ACCEPT_EULA=YES`,
`WANDB_MODE=disabled`, `XLA_PYTHON_CLIENT_PREALLOCATE=false`, `MUJOCO_GL=egl`, `TMPDIR=<repo>/.tmp`, plus
`AH_GPU/SONIC_GPU/TRAJGEN_GPU/DC_GPU` so the repo's wrappers do not fall back to another host' GPU 8),
refuses a busy GPU, starts the job with `nohup` (it survives logout), and ends the log with
`[run_job] EXIT_CODE=<n>`. The job's working directory is the repo root. Use different GPUs for parallel jobs.
`AH_ISOLATE=bwrap scripts/remote/clifford/run_job.sh ...` runs the job inside the one-GPU namespace instead
of using CUDA_VISIBLE_DEVICES (only needed for Isaac RTX).

## Step 6b. Packing several of OUR jobs on one GPU (opt-in, off by default)

One sim job uses a fraction of a 3090, so long benchmarks can run two or three jobs per GPU. Without the
variable nothing changes: `run_job.sh` still demands an idle GPU (same output, same exit codes).

```bash
AH_GPU_SHARE=2 scripts/remote/clifford/run_job.sh 4 logs/a.log <command...>   # GPU 4 idle -> starts
AH_GPU_SHARE=2 scripts/remote/clifford/run_job.sh 4 logs/b.log <command...>   # only our job a on it -> starts
AH_GPU_SHARE=2 scripts/remote/clifford/run_job.sh 4 logs/c.log <command...>   # exit 3: "already has 2 of our jobs"
AH_GPU_SHARE=2 scripts/remote/clifford/run_job.sh 8 logs/d.log <command...>   # exit 3: "has a process that is not ours"
```

| Setting | Meaning |
|---|---|
| `AH_GPU_SHARE=<n>` | at most n of our jobs per GPU (positive integer; anything else exits 2). Unset or empty = idle-only, as before |
| `AH_GPU_MIN_FREE_MIB=<MiB>` | start only if this much GPU memory is free, after reserving the same amount for each of our jobs that is still starting (default 6000) |

A GPU is accepted only if **every** compute process on it is a job of this checkout. Because the
`other_job` runs use the same unix user, the owner (uid) is not used. A process counts as ours only if
**both** hold: its working directory (`/proc/<pid>/cwd`) is the repo root or a folder inside it, or a folder
that one of the root's own top-level symlinks points to or a folder inside that one (a code snapshot's `runs/`, `submodules/`, ... link back to the
repository; a link to `/` or to a parent of the root does not count), and its environment has `AH_ROOT` set to this
repo root. `AH_ROOT` is what keeps checkouts apart: a snapshot's jobs and the repository's jobs can both work under the
repository's `runs/`, but each is foreign to the other. `run_job.sh` exports `AH_ROOT` and `cd`s to the root, so
every job it started qualifies, including jobs started before this option existed. Anything that cannot
be inspected (other user, other container, pid gone, `[N/A]`) is treated as foreign, and the GPU is
refused. Further refusals (exit 3): memory used on the GPU exceeds what its listed processes use by more
than 512 MiB (an unlisted process may be there); no process is listed but utilisation is above 5 %; the
job cap is reached; not enough free memory. Utilisation of our own jobs is not checked.

Jobs count per session (`setsid` in `run_job.sh`), so a job with two CUDA processes counts once. A job
that has not created its CUDA context yet also counts: every launch, shared or not, writes
`.tmp/run_job/gpu<N>/<pid>` (start time + log path; stale entries are pruned). Shared launches on one GPU
take the lock `.tmp/run_job/gpu<N>.lock`, so back-to-back launches see each other. The job does not
inherit the lock.

How it was checked on the GPU host: `tests/unit/test_run_job_share.py` (stub `nvidia-smi`, fake `/proc`,
real launches of `true`/`sleep`); the default mode produced output identical to the previous script in 7
scenarios; a read-only dry run of `ah_gpu_check_share` against the real GPUs refused the two GPUs running
`other_job` (cwd outside the repo) and accepted the GPUs running only this repo's jobs.

## Step 7. Bring results back

`04_fetch_results.md` (streams `runs/` and `internal/results/` into `from_clifford/<stamp>/` folders on
another host; nothing existing is overwritten).

## Troubleshooting

| Symptom | Likely cause / action |
|---|---|
| `02_setup_envs.sh`: `git-lfs is missing` | ask admin, or use `01_sync_repo.md` section 3 to copy the submodules |
| `curl: (6)` / HTTP 000 in step 1 for a host | no outbound access to it; paste the NETWORK block; agents pick a fallback |
| `REFUSING: GPU n has running compute processes` | working as designed; choose another idle GPU (or, for this repo's own jobs, Step 6b) |
| `REFUSING: GPU n has a process that is not ours: pid ...` | with `AH_GPU_SHARE`: another project or user is on that GPU; working as designed |
| `REFUSING: GPU n already has k of our jobs` / `need 6000 MiB (AH_GPU_MIN_FREE_MIB)` | sharing cap or memory floor reached; use another GPU or wait |
| `REFUSING: ... an unlisted process may be running` | GPU memory not explained by the processes nvidia-smi lists; treated as foreign |
| `bwrap: ... Operation not permitted` | unprivileged user namespaces disabled; RTX probe impossible there, physics jobs fine |
| `Permission denied` on `/tmp/isaaclab_app_launcher.lock` | another user's lock file; tell the agents (they use `.tmp` for caches) |
| Disk full | `du -sh ~/Agentic_Humanoids/{.envs,runs,logs,.tmp} ~/.cache/uv` and tell the agents |
