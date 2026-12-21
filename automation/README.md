# Delayed Codex task runner

This folder is optional. Training, evaluation, the viewer, and the repository work without it. The old repository's hourly tmux session is stopped.

The runner uses its own location to find the repository root. Each round reads root `AGENTS.md`, `TASKS.md`, and `experiments/RESEARCH_PROGRESS.md`; works on the first unchecked task; writes logs under ignored `.codex-runs/`; and stops on a blocker, error, stop file, or `MAX_ROUNDS`. It skips an hourly slot while your SSH session is active and interrupts an active round if you log in. A skipped slot does not consume a round.

The queued run waits four hours before its first SSH check, then allows **one** Codex round. An active SSH login skips the slot; with a skipped slot the runner checks again one hour later. `MAX_ROUNDS` counts started Codex sessions, not retries. No Codex usage is consumed during the initial pause or a skipped slot. To launch this same bounded schedule from the new repository root:

```bash
cd /home/rachmiel/fyp/marl-credit-lab
rm .codex-stop
tmux -L codex-lab new-session -d -s delayed \
  'INITIAL_PAUSE_SECONDS=14400 MAX_ROUNDS=1 PAUSE_SECONDS=3600 bash automation/run_codex_rounds.sh > .codex-runner.log 2>&1'
```

Check status and logs:

```bash
tmux -L codex-lab list-sessions
tail -40 .codex-runner.log
ls .codex-runs/
```

To cancel a queued round, run `touch .codex-stop`. To stop the delay immediately, run `tmux -L codex-lab kill-session -t delayed`. A round already running is interrupted if you reconnect over SSH or stop the tmux session. The runner never commits or pushes. It cannot automatically enforce a weekly usage percentage; check usage interactively before launching.
