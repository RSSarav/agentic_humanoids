#!/usr/bin/env bash
# Runs the unattended gap-closing session in rounds (each round = one `claude -p` call, resuming the same conversation).
# Stops when docs/New task/GAPS_DONE exists or after MAX_ROUNDS. Start inside tmux:
#   tmux new -d -s ah_gaps 'bash scripts/ops/run_gaps_overnight.sh'      # attach: tmux attach -t ah_gaps
# Logs: logs/gaps_overnight/round_<n>.log. Stop early: touch logs/gaps_overnight/STOP
set -u
# The VS Code SSH-agent socket goes stale when the laptop disconnects and makes git/ssh hang; use the local key instead.
export SSH_AUTH_SOCK=
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"; cd "$ROOT"
CLAUDE_BIN="${CLAUDE_BIN:-$(ls -d "$HOME"/.vscode-server/extensions/anthropic.claude-code-*-linux-x64/resources/native-binary/claude 2>/dev/null | sort -V | tail -1)}"
MAX_ROUNDS="${MAX_ROUNDS:-30}"
MODEL="${MODEL:-claude-opus-5-5}"
LOGD="$ROOT/logs/gaps_overnight"; mkdir -p "$LOGD"
[ -x "$CLAUDE_BIN" ] || { echo "claude binary not found; set CLAUDE_BIN"; exit 1; }
[ "$(git branch --show-current)" = gaps-overnight ] || { echo "not on branch gaps-overnight"; exit 1; }
FIRST="Read docs/New task/GAPS_OVERNIGHT.md fully and follow it. Start the work queue. Create docs/New task/PROGRESS.md if it does not exist."
NEXT="Continue per docs/New task/GAPS_OVERNIGHT.md: re-read docs/New task/PROGRESS.md, do the next unit of work, record it, commit, push the branch, then stop this round."
for n in $(seq 1 "$MAX_ROUNDS"); do
  [ -f "docs/New task/GAPS_DONE" ] && { echo "$(date -Is) GAPS_DONE present, stopping" >> "$LOGD/runner.log"; break; }
  [ -f "$LOGD/STOP" ] && { echo "$(date -Is) STOP file, stopping" >> "$LOGD/runner.log"; break; }
  if [ "$n" -eq 1 ] && [ ! -f "$LOGD/started" ]; then PROMPT="$FIRST"; ARGS=(); touch "$LOGD/started"; else PROMPT="$NEXT"; ARGS=(--continue); fi
  echo "$(date -Is) round $n start" >> "$LOGD/runner.log"
  "$CLAUDE_BIN" -p "$PROMPT" "${ARGS[@]}" --permission-mode auto --model "$MODEL" > "$LOGD/round_$n.log" 2>&1
  echo "$(date -Is) round $n exit=$?" >> "$LOGD/runner.log"
  sleep 20
done
echo "$(date -Is) runner finished" >> "$LOGD/runner.log"
