#!/usr/bin/env bash
# Derive a code snapshot from an EARLIER one: the base snapshot's code trees plus ONLY the listed repository paths. New runs then
# use the code of the runs made from the base, without the unrelated changes the repository received since (post hoc E1W: its
# new arms pair with E1's runs, which ran from E1's snapshot, while the repository's API-2 code has moved on).
#
# Usage: scripts/eval/derive_snapshot.sh BASE_SNAPSHOT PATH...   -> prints ".snapshots/m4_<hash>" (messages on stderr)
#   BASE_SNAPSHOT  a complete, unmodified snapshot made by snapshot_code.sh or by this script (e.g. .snapshots/m4_908ee7322708):
#                  its SNAPSHOT.json records an id and a hash, and its files still hash to it; anything else is refused.
#   PATH           a file or directory below src/, configs/, library/, scripts/, tests/ or schemas/ (not a whole tree), copied from the
#                  repository over the base copy; a directory replaces the base's directory at that path entirely.
#   Relative BASE_SNAPSHOT and PATH arguments are relative to the repository root.
# Built like scripts/eval/snapshot_code.sh: <hash> = first 12 hex of the sha256 of the sorted "sha256  path" list of every copied
# file (__pycache__/ and *.pyc excluded), the same ../../<dir> data links, a partial dir (.snapshots/derived.partial.<pid>/) removed
# on failure or HUP/INT/TERM, SNAPSHOT.json written LAST, then an atomic rename. An existing complete and unmodified
# .snapshots/m4_<hash>/ is reused; anything else at that path is refused (exit 1). SNAPSHOT.json has snapshot_code.sh's keys
# (parent_git_sha / parent_git_dirty = this repository's HEAD and dirty flag, where the overlay came from) plus
#   "base": {"id": "m4_<base hash>", "hash": "<base hash>"}, "overlay": ["<path>", ...]
# Check before launching from it (must list exactly the overlay paths):
#   for t in src configs library scripts tests schemas; do diff -rq -x __pycache__ -x '*.pyc' BASE_SNAPSHOT/$t "$SNAP/$t"; done
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"
TREES=(src configs library scripts tests schemas pyproject.toml)
OVERLAY_TREES=(src configs library scripts tests schemas)
LINKS=(assets submodules .envs runs logs .tmp internal docs services)

die() { echo "derive_snapshot.sh: $*" >&2; exit 1; }
tree_hash() {  # tree_hash DIR -> 12 hex over every file of TREES under DIR (the snapshot_code.sh rule)
  local t have=()
  for t in "${TREES[@]}"; do if [[ -e "$1/${t}" ]]; then have+=("${t}"); fi; done  # a tree absent from DIR adds no file
  (cd "$1" && find "${have[@]}" -type f ! -path "*/__pycache__/*" ! -name "*.pyc" -print0 | LC_ALL=C sort -z \
    | xargs -0 sha256sum | sha256sum | cut -c1-12)
}
recorded() {  # recorded DIR KEY -> the first string value of KEY in DIR/SNAPSHOT.json (the top-level one; empty when none)
  [[ -f "$1/SNAPSHOT.json" ]] || return 0
  sed -n "s/.*\"$2\": *\"\\([^\"]*\\)\".*/\\1/p" "$1/SNAPSHOT.json" | head -n 1
}
reuse_or_refuse() {  # ${SNAP} exists: print it and exit 0 when it is the complete snapshot of ${H}, else refuse
  local h now d
  [[ ! -L "${SNAP}" ]] || die "${SNAP} is a symlink, not a snapshot directory; move it away and re-run"
  [[ -f "${SNAP}/SNAPSHOT.json" ]] || die "${SNAP} exists but has no SNAPSHOT.json (incomplete); move it away and re-run"
  h="$(recorded "${SNAP}" hash)"
  [[ "${h}" == "${H}" ]] || die "${SNAP}/SNAPSHOT.json records hash '${h}', not ${H}; move ${SNAP} away and re-run"
  now="$(tree_hash "${SNAP}")" || die "could not hash the files of ${SNAP}"
  [[ "${now}" == "${H}" ]] || die "the files of ${SNAP} hash to ${now}, not ${H} (modified after it was made); move it away and re-run"
  for d in "${LINKS[@]}"; do
    [[ "$(readlink "${SNAP}/${d}")" == "../../${d}" ]] || die "${SNAP}/${d} is not the link ../../${d}; move ${SNAP} away and re-run"
  done
  echo "${SNAP}"
  exit 0
}

[[ ! -e SNAPSHOT.json ]] || die "${ROOT} is itself a code snapshot; run the repository's own scripts/eval/derive_snapshot.sh"
[[ $# -ge 2 ]] || die "usage: scripts/eval/derive_snapshot.sh BASE_SNAPSHOT PATH...  (paths relative to the repository root)"

# ---- the base: a complete snapshot whose files still hash to its record
BASE="${1%/}"
shift
[[ -d "${BASE}" && ! -L "${BASE}" ]] || die "base ${BASE} is not a snapshot directory"
BID="$(recorded "${BASE}" id)"
BH="$(recorded "${BASE}" hash)"
[[ "${BH}" =~ ^[0-9a-f]{12}$ && "${BID}" =~ ^m4_[0-9a-f]{12}$ ]] \
  || die "base ${BASE}/SNAPSHOT.json records no snapshot id and hash (incomplete, or not a snapshot)"
# library/ joined the trees later: a base made before it has none (its hash never covered one), every other tree is required.
BASE_TREES=()
for t in "${TREES[@]}"; do
  if [[ -e "${BASE}/${t}" ]]; then BASE_TREES+=("${t}"); elif [[ "${t}" != library ]]; then die "base ${BASE}/${t} is missing"; fi
done
BNOW="$(tree_hash "${BASE}")" || die "could not hash the files of base ${BASE}"
[[ "${BNOW}" == "${BH}" ]] || die "the files of base ${BASE} hash to ${BNOW}, not ${BH} (modified after it was made); not deriving from it"

# ---- the overlay: existing repository paths strictly below the code trees
OVERLAY=()
declare -A SEEN=()
for p in "$@"; do
  p="${p%/}"
  [[ "${p}" =~ ^[A-Za-z0-9._+-]+(/[A-Za-z0-9._+-]+)+$ ]] \
    || die "overlay path '${p}' must be a repository-relative path below one of ${OVERLAY_TREES[*]} (not a whole tree)"
  case "/${p}/" in */../*|*/./*) die "overlay path '${p}' must not contain '.' or '..' components" ;; esac
  top="${p%%/*}"
  ok=0
  for t in "${OVERLAY_TREES[@]}"; do [[ "${top}" == "${t}" ]] && ok=1; done
  [[ "${ok}" -eq 1 ]] || die "overlay path '${p}' is outside the snapshot trees (${OVERLAY_TREES[*]})"
  [[ -e "${p}" && ! -L "${p}" ]] || die "overlay path '${p}' does not exist in the repository (or is a symlink)"
  if [[ -e "${BASE}/${p}" ]] && ! { [[ -d "${p}" && -d "${BASE}/${p}" ]] || [[ -f "${p}" && -f "${BASE}/${p}" ]]; }; then
    die "overlay path '${p}' is a file in one of the repository and the base and a directory in the other"
  fi
  [[ -n "${SEEN[${p}]:-}" ]] && continue
  SEEN[${p}]=1
  OVERLAY+=("${p}")
done

# ---- build: base trees, then the overlay, in a partial dir at the final depth (the ../../<dir> links stay valid after the rename)
mkdir -p .snapshots
T=".snapshots/derived.partial.$$"
[[ ! -e "${T}" && ! -L "${T}" ]] || die "${T} already exists (left by a killed run?); remove it and re-run"
# Create the partial dir BEFORE arming the cleanup trap, so the trap only ever removes a dir this run created.
mkdir "${T}" || die "could not create ${T} (created by another run in the meantime?); re-run"
cleanup() { rm -rf -- "${T}"; }
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
(cd "${BASE}" && rsync -a --exclude __pycache__ --exclude "*.pyc" "${BASE_TREES[@]}" "${ROOT}/${T}/") || die "copying base ${BASE} into ${T} failed"
H0="$(tree_hash "${T}")" || die "could not hash the base copy in ${T}"
[[ "${H0}" == "${BH}" ]] || die "base ${BASE} changed while it was copied (hash ${BH} -> ${H0}); re-run"
# --ignore-times: always transfer. The base copy keeps the base's mtimes, so rsync's size + mtime quick check could otherwise
# skip a repository file edited within the same second at the same size (the diff below would then refuse the build).
for p in "${OVERLAY[@]}"; do
  mkdir -p "${T}/$(dirname "${p}")"
  if [[ -d "${p}" ]]; then
    rsync -a --ignore-times --delete --exclude __pycache__ --exclude "*.pyc" "${p}/" "${T}/${p}/" || die "copying ${p} into ${T} failed"
  else
    rsync -a --ignore-times "${p}" "${T}/${p}" || die "copying ${p} into ${T} failed"
  fi
done
for p in "${OVERLAY[@]}"; do
  diff -rq -x __pycache__ -x "*.pyc" "${p}" "${T}/${p}" >/dev/null || die "${p} changed while it was copied; re-run"
done
H="$(tree_hash "${T}")" || die "could not hash ${T}"
[[ "${H}" =~ ^[0-9a-f]{12}$ ]] || die "could not hash ${T}"
ID="m4_${H}"
SNAP=".snapshots/${ID}"
if [[ -e "${SNAP}" || -L "${SNAP}" ]]; then reuse_or_refuse; fi

# Parent checkout (where the overlay came from): null unless ROOT is the top level of a git work tree with a HEAD.
PSHA=null
PDIRTY=null
if top="$(git -C "${ROOT}" rev-parse --show-toplevel 2>/dev/null)" && [[ "$(cd "${top}" && pwd -P)" == "$(pwd -P)" ]] \
  && sha="$(git -C "${ROOT}" rev-parse --verify -q HEAD 2>/dev/null)"; then
  PSHA="\"${sha}\""
  if st="$(git -C "${ROOT}" --no-optional-locks status --porcelain 2>/dev/null)"; then
    if [[ -n "${st}" ]]; then PDIRTY=true; else PDIRTY=false; fi
  fi
fi

for d in "${LINKS[@]}"; do ln -sfn "../../${d}" "${T}/${d}"; done
HAVE_TREES=()
for t in "${TREES[@]}"; do if [[ -e "${T}/${t}" ]]; then HAVE_TREES+=("${t}"); fi; done
TREES_JSON="$(printf '"%s", ' "${HAVE_TREES[@]}")"
OVERLAY_JSON="$(printf '"%s", ' "${OVERLAY[@]}")"
# The top-level "id" / "hash" lines come first: line-based readers (snapshot_code.sh, run_m4_benchmarks.sh) take the first match.
cat >"${T}/SNAPSHOT.json" <<EOF
{
  "id": "${ID}",
  "hash": "${H}",
  "trees": [${TREES_JSON%, }],
  "parent_git_sha": ${PSHA},
  "parent_git_dirty": ${PDIRTY},
  "created_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "base": {"id": "${BID}", "hash": "${BH}"},
  "overlay": [${OVERLAY_JSON%, }]
}
EOF
if ! err="$(mv -T -- "${T}" "${SNAP}" 2>&1)"; then
  if [[ -e "${SNAP}" || -L "${SNAP}" ]]; then reuse_or_refuse; fi  # another run published the same hash first
  die "could not rename ${T} to ${SNAP}: ${err}"
fi
trap - EXIT
echo "${SNAP}"
