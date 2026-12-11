#!/usr/bin/env bash
# Freeze the code for a benchmark: copy src/, configs/, library/, scripts/, tests/, schemas/ and pyproject.toml into
# .snapshots/m4_<hash>/ and link the data dirs (runs, logs, assets, submodules, .envs, .tmp, internal, docs, services) back to
# the repo. <hash> = first 12 hex of the sha256 of the sorted "sha256  path" list of EVERY copied file (__pycache__/ and *.pyc
# excluded), so a change in any copied tree gives a new snapshot name. The repo can keep changing; runs started from the
# snapshot (its own scripts/eval/run_m4_benchmarks.sh sets AH_ROOT + PYTHONPATH to it and exports AH_CODE_SNAPSHOT) all use
# the same code.
#
# Atomic build: the copy goes to .snapshots/m4_<hash>.partial.<pid>/ (removed again when the build fails or gets HUP/INT/TERM),
# is hashed again (a file edited during the copy is refused), gets the links, and SNAPSHOT.json is written LAST, then the
# directory is renamed into place. SNAPSHOT.json doubles as the completion marker:
#   {"id": "m4_<hash>", "hash": "<hash>", "trees": ["src", ...], "parent_git_sha": <repo HEAD or null>,
#    "parent_git_dirty": <git status --porcelain non-empty, or null>, "created_utc": "<ISO 8601 Z>"}
# An existing .snapshots/m4_<hash>/ is reused only when its SNAPSHOT.json records the same hash, its files still hash to it
# and its data links are intact; anything else at that path is refused (exit 1), never reused or overwritten.
#
# Usage: scripts/eval/snapshot_code.sh            -> prints the snapshot dir, e.g. ".snapshots/m4_<hash>" (messages on stderr)
#        .snapshots/m4_<hash>/scripts/eval/run_m4_benchmarks.sh --variant all --seeds 3      (stages CAND E1 E3 E2 E4 ABL)
# Packed jobs (run_job.sh AH_GPU_SHARE) count as "ours" only within one checkout: the snapshot sets AH_ROOT to its own root,
# so its sweep jobs share GPUs with each other but never with jobs started from the repo itself (those are refused as foreign).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"
TREES=(src configs library scripts tests schemas pyproject.toml)
LINKS=(assets submodules .envs runs logs .tmp internal docs services)

die() { echo "snapshot_code.sh: $*" >&2; exit 1; }
tree_hash() {  # tree_hash DIR -> 12 hex over every file of TREES under DIR
  local t have=()
  for t in "${TREES[@]}"; do if [[ -e "$1/${t}" ]]; then have+=("${t}"); fi; done  # a tree absent from DIR adds no file
  (cd "$1" && find "${have[@]}" -type f ! -path "*/__pycache__/*" ! -name "*.pyc" -print0 | LC_ALL=C sort -z \
    | xargs -0 sha256sum | sha256sum | cut -c1-12)
}
recorded_hash() {  # recorded_hash DIR -> the "hash" in DIR/SNAPSHOT.json (empty when there is none)
  [[ -f "$1/SNAPSHOT.json" ]] || return 0
  sed -n 's/.*"hash": *"\([0-9a-f]*\)".*/\1/p' "$1/SNAPSHOT.json" | head -n 1
}
reuse_or_refuse() {  # ${SNAP} exists: print it and exit 0 when it is the complete snapshot of ${H}, else refuse
  local h now d
  [[ ! -L "${SNAP}" ]] || die "${SNAP} is a symlink, not a snapshot directory; move it away and re-run"
  [[ -f "${SNAP}/SNAPSHOT.json" ]] \
    || die "${SNAP} exists but has no SNAPSHOT.json (incomplete, or made by an older snapshot_code.sh); move it away and re-run"
  h="$(recorded_hash "${SNAP}")"
  [[ "${h}" == "${H}" ]] || die "${SNAP}/SNAPSHOT.json records hash '${h}', not ${H}; move ${SNAP} away and re-run"
  now="$(tree_hash "${SNAP}")" || die "could not hash the files of ${SNAP}"
  [[ "${now}" == "${H}" ]] || die "the files of ${SNAP} hash to ${now}, not ${H} (modified after it was made); move it away and re-run"
  for d in "${LINKS[@]}"; do
    [[ "$(readlink "${SNAP}/${d}")" == "../../${d}" ]] || die "${SNAP}/${d} is not the link ../../${d}; move ${SNAP} away and re-run"
  done
  echo "${SNAP}"
  exit 0
}

[[ ! -e SNAPSHOT.json ]] || die "${ROOT} is itself a code snapshot; run the repository's own scripts/eval/snapshot_code.sh"
for t in "${TREES[@]}"; do [[ -e "${t}" ]] || die "${ROOT}/${t} is missing"; done
H="$(tree_hash .)" || die "could not hash ${TREES[*]} (a file changed while hashing?); re-run"
[[ "${H}" =~ ^[0-9a-f]{12}$ ]] || die "could not hash ${TREES[*]}"
ID="m4_${H}"
SNAP=".snapshots/${ID}"
if [[ -e "${SNAP}" || -L "${SNAP}" ]]; then reuse_or_refuse; fi

# Parent checkout at snapshot time: null unless ROOT is the top level of a git work tree with a HEAD. The snapshot itself has
# no .git, so git asked from inside it would answer for the parent's CURRENT worktree instead.
PSHA=null
PDIRTY=null
if top="$(git -C "${ROOT}" rev-parse --show-toplevel 2>/dev/null)" && [[ "$(cd "${top}" && pwd -P)" == "$(pwd -P)" ]] \
  && sha="$(git -C "${ROOT}" rev-parse --verify -q HEAD 2>/dev/null)"; then
  PSHA="\"${sha}\""
  if st="$(git -C "${ROOT}" --no-optional-locks status --porcelain 2>/dev/null)"; then
    if [[ -n "${st}" ]]; then PDIRTY=true; else PDIRTY=false; fi
  fi
fi

T="${SNAP}.partial.$$"  # same depth as ${SNAP}: the ../../<dir> links stay valid after the rename
[[ ! -e "${T}" && ! -L "${T}" ]] || die "${T} already exists (left by a killed run?); remove it and re-run"
mkdir -p .snapshots
# Create the partial dir BEFORE arming the cleanup trap: if another process created ${T} in between, mkdir fails and that
# process's dir is left alone (the trap only ever removes a dir this run created).
mkdir "${T}" || die "could not create ${T} (created by another run in the meantime?); re-run"
cleanup() { rm -rf -- "${T}"; }
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
rsync -a --exclude __pycache__ --exclude "*.pyc" "${TREES[@]}" "${T}/" || die "copying the code into ${T} failed"
H2="$(tree_hash "${T}")" || die "could not hash the copy in ${T}"
[[ "${H2}" == "${H}" ]] || die "the code changed while it was copied (hash ${H} -> ${H2}); re-run"
for d in "${LINKS[@]}"; do ln -sfn "../../${d}" "${T}/${d}"; done
TREES_JSON="$(printf '"%s", ' "${TREES[@]}")"
cat >"${T}/SNAPSHOT.json" <<EOF
{
  "id": "${ID}",
  "hash": "${H}",
  "trees": [${TREES_JSON%, }],
  "parent_git_sha": ${PSHA},
  "parent_git_dirty": ${PDIRTY},
  "created_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
EOF
if ! err="$(mv -T -- "${T}" "${SNAP}" 2>&1)"; then
  if [[ -e "${SNAP}" || -L "${SNAP}" ]]; then reuse_or_refuse; fi  # another run published the same hash first
  die "could not rename ${T} to ${SNAP}: ${err}"
fi
trap - EXIT
echo "${SNAP}"
