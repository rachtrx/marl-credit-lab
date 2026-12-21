#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
codex_bin=${CODEX_BIN:-/home/rachmiel/.local/bin/codex}
max_rounds=${MAX_ROUNDS:-7}
pause_seconds=${PAUSE_SECONDS:-3600}
initial_pause_seconds=${INITIAL_PAUSE_SECONDS:-0}
log_root="$repo_root/.codex-runs"
stop_file="$repo_root/.codex-stop"
account_user=$(id -un)

ssh_session_active() {
  # `who` misses VS Code's notty SSH sessions on this host.
  if pgrep -u "$account_user" -f "^sshd: ${account_user}(@|$)" >/dev/null; then
    return 0
  else
    pgrep_status=$?
    if ((pgrep_status == 1)); then
      return 1
    fi
    printf 'SSH presence check failed; skipping this slot.\n' >&2
    return 0
  fi
}

if [[ ! "$max_rounds" =~ ^[1-9][0-9]*$ ]]; then
  printf 'MAX_ROUNDS must be a positive integer\n' >&2
  exit 2
fi
if [[ ! "$pause_seconds" =~ ^[0-9]+$ ]]; then
  printf 'PAUSE_SECONDS must be a nonnegative integer\n' >&2
  exit 2
fi
if [[ ! "$initial_pause_seconds" =~ ^[0-9]+$ ]]; then
  printf 'INITIAL_PAUSE_SECONDS must be a nonnegative integer\n' >&2
  exit 2
fi
if [[ ! -x "$codex_bin" ]]; then
  printf 'Codex binary is not executable: %s\n' "$codex_bin" >&2
  exit 2
fi

mkdir -p "$log_root"
exec 9>"$log_root/runner.lock"
if ! flock -n 9; then
  printf 'Another Codex runner is already active.\n' >&2
  exit 2
fi

run_dir="$log_root/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$run_dir"
printf '%s\n' "$$" > "$log_root/runner.pid"
child_pid=
watcher_pid=
stop_runner() {
  trap - INT TERM
  if [[ -n "$watcher_pid" ]]; then
    kill "$watcher_pid" 2>/dev/null || true
    wait "$watcher_pid" 2>/dev/null || true
  fi
  if [[ -n "$child_pid" ]]; then
    kill "$child_pid" 2>/dev/null || true
    wait "$child_pid" 2>/dev/null || true
  fi
  exit 143
}
trap stop_runner INT TERM
trap 'rm -f "$log_root/runner.pid"' EXIT
printf 'Logs: %s\n' "$run_dir"
if ((initial_pause_seconds > 0)); then
  printf 'Initial pause: %d seconds before the first SSH check.\n' "$initial_pause_seconds"
  sleep "$initial_pause_seconds" &
  child_pid=$!
  wait "$child_pid"
  child_pid=
fi
round=0
while ((round < max_rounds)); do
  if [[ -e "$stop_file" ]]; then
    printf 'Stop file found. Ending before round %d.\n' "$((round + 1))"
    break
  fi
  if ssh_session_active; then
    printf 'SSH session active for %s; skipped this hour.\n' "$account_user"
  else
    round=$((round + 1))
    printf 'Starting round %d of %d\n' "$round" "$max_rounds"
    "$codex_bin" exec --approve-for-me --cd "$repo_root" \
        --output-last-message "$run_dir/round-$round-last.md" - \
        < "$repo_root/automation/PROMPT.md" \
        > "$run_dir/round-$round.log" 2>&1 &
    child_pid=$!
    (
      while kill -0 "$child_pid" 2>/dev/null; do
        sleep 10
        kill -0 "$child_pid" 2>/dev/null || break
        if ssh_session_active; then
          printf 'SSH login detected during round %d.\n' "$round" > "$run_dir/round-$round-interrupted"
          kill "$child_pid" 2>/dev/null || true
          break
        fi
      done
    ) &
    watcher_pid=$!
    if wait "$child_pid"; then
      child_status=0
    else
      child_status=$?
    fi
    child_pid=
    kill "$watcher_pid" 2>/dev/null || true
    wait "$watcher_pid" 2>/dev/null || true
    watcher_pid=
    if [[ -e "$run_dir/round-$round-interrupted" ]]; then
      printf 'Stopped active Codex round after SSH login; review partial edits.\n'
      break
    fi
    if ((child_status != 0)); then
      printf 'Codex failed in round %d; inspect the log.\n' "$round" >&2
      break
    fi
    status=$(sed -n 's/^RUN_STATUS: //p' "$run_dir/round-$round-last.md" | tail -1)
    printf 'Round %d status: %s\n' "$round" "${status:-missing}"
    if [[ "$status" != step-complete && "$status" != task-complete ]]; then
      printf 'Stopping after blocked, no-work, or unrecognized status.\n'
      break
    fi
    if [[ "$status" == step-complete ]]; then
      printf 'The current task is still unchecked; another round can continue it.\n'
    fi
  fi
  if ((round < max_rounds)); then
    printf 'Next SSH check in %d seconds.\n' "$pause_seconds"
    sleep "$pause_seconds" &
    child_pid=$!
    wait "$child_pid"
    child_pid=
  fi
done
printf 'Runner finished.\n'
