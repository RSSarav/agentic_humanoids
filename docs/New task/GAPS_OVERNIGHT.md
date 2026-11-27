# Unattended run: close the gap experiments (branch `gaps-overnight`)

You are running **unattended** (the user is away) in a tmux session, resumed in rounds by
`scripts/ops/run_gaps_overnight.sh`. Each round: read this file and `docs/New task/PROGRESS.md`, do the next unit of work,
record it, and stop. Read `CLAUDE.md` and `docs/New task/README.md` first (rules and context).

## Hard rules
1. Work only on branch `gaps-overnight`. Never commit to, merge into, or push `main`. Commit after each finished unit
   with a plain, clear message, then `git push origin gaps-overnight` (that branch only). **Never add a Co-Authored-By
   line, and never mention Claude, Anthropic or AI assistance in commit messages, code, comments or docs.**
2. GPUs: only 8 and 9. Before **every** GPU launch run `nvidia-smi` and
   `ps -eo args | grep -v -e grep -e shell-snapshots | grep -c "[0]_projects/rl_tacmap/"` (a count > 0 means the user's
   `rl_tacmap` training is running; it has priority). If any rl_tacmap process exists or the GPU shows another user's job, do not use
   that GPU; if rl_tacmap starts while you run, stop your job on that GPU. One GPU per process, headless, logs to `logs/`.
   Never touch other users' processes. Never use GPUs 0-7.
3. Nothing is "accepted": the user approves modules. Record each finished item as **built, awaiting approval** in
   `docs/New task/PROGRESS.md` with: ticket, what changed (one line per file), decisions made, measured numbers, the
   exact re-run command, and open questions with your best suggestion.
4. Do not decide user-level questions (license choices, thresholds marked "to confirm", protocol freeze). Write the
   question into PROGRESS.md under "Questions for the user" with a suggestion, and move on to other work.
5. Never report a number you did not measure. Never delete or overwrite existing results; write new run directories.
6. Keep each round focused; stop the round after one ticket (or one meaningful chunk of a long one) is recorded.

## Inputs
- Ticket audits (verdict per ticket + what remains): `internal/Docs/ticket_audit/{A,B,C,D,E}_*.md`.
- Ticket specs with acceptance criteria: `internal/Plans/_work/spec_M*.md` (`grep -n "^### <ID> "`).
- Measured results so far: `docs/results.md`.
- Clifford-side run outputs are NOT on this host (`runs/` is git-ignored); rebuild local data banks per
  `docs/getting_started.md` step 3 when an experiment needs them.

## Work queue (in order; skip an item if blocked and say why in PROGRESS.md)
1. **153** retarget robustness study: native free-waist vs 27+zeros, noise sweep on the unused joints (configs/experiments/R153.yaml).
2. **148 / E6** SMPL-encoder (mode 2) vs mode 0: verdict table.
3. **130** SONIC success vs IK displacement {0,5,10,15,25} cm; restore the missing evaluation wrapper inside the repo so it re-runs from a clone.
4. **034** button target-range sweep (heatmaps, supported-range table).
5. **059** time-scaled tracking sweep.
6. **063** native vs shipped-DreamControl vs API-1-generated tracking, per-body error table.
7. **031.2** human→robot target calibration report (with explicit pass/fail).
8. **012** safety/feasibility spec + `configs/safety.yaml` + loader test; make the two failing safety tests pass.
9. Unrun benchmark arms listed in `docs/results.md` → "Not run": C2 drift warp, C4 no-IK, left-hand cells, DR-off for E2/E4.
10. Re-record evidence for PARTIAL tickets whose only gap is a missing recorded output (see the audits): run the check and save a small result file under `docs/results_data/` (tracked) so it is verifiable from a clone.
11. Only after 1-10: skill tickets 155-168 from `docs/New task/README.md`, in its recommended order.

When everything you can do is done, write `docs/New task/GAPS_DONE` containing a short summary, commit, push the branch, and stop.
