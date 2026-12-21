# Paused Codex task runner

This folder is optional. Training, evaluation, the viewer, and the repository work without it. The old repository's hourly tmux session was stopped. This copy is paused by the repository-root `.codex-stop` file and has not been launched.

The runner uses its own location to find the repository root. Each round reads root `AGENTS.md`, `TASKS.md`, and `experiments/RESEARCH_PROGRESS.md`; works on the first unchecked task; writes logs under ignored `.codex-runs/`; and stops on a blocker, error, stop file, or `MAX_ROUNDS`. It skips an hourly slot while your SSH session is active and interrupts an active round if you log in. A skipped slot does not consume a round.

Inspect `TASKS.md` first. To allow four rounds, at most one started round per hourly check, run from the new repository root:

```bash
cd /home/rachmiel/fyp/marl-credit-lab
rm .codex-stop
tmux -L codex-lab new-session -d -s hourly \
  'MAX_ROUNDS=4 PAUSE_SECONDS=3600 bash automation/run_codex_rounds.sh > .codex-runner.log 2>&1'
```

Check status and logs:

```bash
tmux -L codex-lab list-sessions
tail -40 .codex-runner.log
ls .codex-runs/
```

To stop future rounds, run `touch .codex-stop`. A round already running is interrupted only if you reconnect over SSH or stop the tmux session. `MAX_ROUNDS` counts started Codex sessions, not retries. This runner never commits or pushes. It cannot automatically enforce a weekly usage percentage; check usage interactively before launching.
