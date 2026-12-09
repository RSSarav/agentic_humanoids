# `scripts/cluster/`: develop locally, run on the GPU cluster

Code is only ever written in the local checkout. It reaches the cluster through GitHub: commit, push, and
`git pull --ff-only` in the cluster's checkout. Nothing is copied by hand. Outputs come back into `outputs/<cluster>/` (`<cluster>` = the ssh alias up to the first `-`, e.g. `bluesclues`)
(git-ignored).

Setup, once (a local git worktree can reuse the main checkout's file with `AH_CLUSTER_ENV=<abs path>`): copy `configs/cluster.example.env` to `configs/cluster.env` (git-ignored) and set the ssh alias and the
checkout path. The cluster checkout needs the envs built (`scripts/env/`) and must have no local edits to tracked files;
`sync` refuses otherwise.

| Command | What it does |
|---|---|
| `ah_remote.sh sync` | Push the current branch; on the cluster: fetch, check out the same branch, fast-forward, and verify HEAD equals the local commit |
| `ah_remote.sh gpus` | Idle/busy GPUs (same rule as `run_job.sh`: at most 100 MiB used and at most 5 % utilisation) |
| `ah_remote.sh exec <cmd...>` | Run a CPU command in the cluster checkout (e.g. the CPU tests) |
| `ah_remote.sh run <name> [--gpu N\|auto] -- <cmd...>` | `sync`, then `scripts/remote/clifford/run_job.sh <gpu> logs/<name>.log <cmd...>` on the highest-numbered idle GPU; appends to `logs/jobs.tsv` there |
| `ah_remote.sh status <name>` / `wait <name> [timeout_s]` | Tail the log / block until `[run_job] EXIT_CODE=` (exit 0 only if the job exited 0) |
| `ah_remote.sh jobs [hours]` | Every `run_job.sh` job in the last N hours (default 24) in the main checkout and every branch worktree: exit code or `running`, plus its last result line |
| `ah_remote.sh media` | Every video/image (`*.mp4 *.gif *.png`, not raw `frames/`) under `runs/` of the main checkout and every branch worktree into `outputs/<cluster>/<worktree>/runs/`; prints counts per worktree |
| `ah_remote.sh fetch [path...]` | rsync paths (default `logs/` and `runs/ui/`) into `outputs/<cluster>/`, skipping files over `AH_FETCH_MAX_SIZE` (default 500M) |

Example:

```bash
scripts/cluster/ah_remote.sh run cpu_tests --gpu auto -- .envs/sonic/bin/python -m pytest -q -m "not sim and not gpu" tests/unit
scripts/cluster/ah_remote.sh wait cpu_tests        # -> [run_job] EXIT_CODE=0
scripts/cluster/ah_remote.sh fetch logs/cpu_tests.log
```

**Branches and parallel work.** `main` runs in the cluster checkout itself. Every other branch gets its own git
worktree next to it, `<repo>.wt/<branch>`, created by the first `sync` of that branch. Each worktree symlinks the
git-ignored heavy directories (`.envs`, `assets`, `submodules`) to the main checkout, so nothing is rebuilt. Two agents on
two branches can therefore sync and run at the same time without switching a checkout under a running job. Outputs of a
branch land in `outputs/<cluster>/<branch>/`. `AH_BRANCH=<b>` points `status`/`wait`/`fetch`/`exec` at a branch other
than the checked-out one; `worktrees` lists them. Remove a finished one with
`ah_remote.sh exec git worktree remove ../<repo>.wt/<branch>`.

Select a second cluster with `AH_CLUSTER=<name>`, which reads `AH_CLUSTER_<NAME>_HOST` and `AH_CLUSTER_<NAME>_REPO`.
