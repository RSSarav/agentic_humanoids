#!/usr/bin/env bash
#
# ah_job_tmpdir ROOT: print (and create) the TMPDIR for a job of the checkout at ROOT. Source this file; do not run it.
#
# Python's multiprocessing binds AF_UNIX sockets at $TMPDIR/pymp-XXXXXXXX/listener-XXXXXXXX, and Linux limits a socket
# path to 107 bytes, so TMPDIR may be at most 75 bytes long (SONIC's mp.Manager() fails with "AF_UNIX path too long"
# otherwise). The length is counted in bytes in any locale (a non-ASCII path has more bytes than characters).
# The default is ROOT/.tmp with symlinks resolved: a code snapshot (.snapshots/<hash>/) links its .tmp back
# to the repository's, so its jobs get the repository's short path. If that path is still too long (a deeply nested
# checkout), a private per-user folder /tmp/ah-<uid> is used instead.
# Python counterpart: agentic_humanoids.common.gpu.job_tmpdir (same rule, same limit).
#
# Example:
#   source scripts/env/tmpdir.sh
#   export TMPDIR="$(ah_job_tmpdir .snapshots/m4_<hash>)"   # -> <repo>/.tmp (the snapshot's link resolved)

AH_TMPDIR_MAX_LEN=75 # 107-byte socket limit - len("/pymp-XXXXXXXX/listener-XXXXXXXX"); not readonly, so sourcing twice is safe

ah_job_tmpdir() {
  # Function-local LC_ALL=C makes ${#tmp} count bytes, as the kernel does; the caller's locale is back on return.
  local root="$1" tmp LC_ALL=C
  tmp="$(readlink -m -- "${root}/.tmp")" || return 1 # follows the snapshot's link even before its target exists
  if ((${#tmp} <= AH_TMPDIR_MAX_LEN)); then
    mkdir -p "${tmp}" || return 1
  else
    tmp="/tmp/ah-$(id -u)"
    mkdir -p -m 700 "${tmp}" || return 1
    if [[ ! -O "${tmp}" ]]; then
      echo "ah_job_tmpdir: ${tmp} exists but belongs to another user" >&2
      return 1
    fi
  fi
  echo "${tmp}"
}
