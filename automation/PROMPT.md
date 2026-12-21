Read AGENTS.md, experiments/RESEARCH_PROGRESS.md, and the repository-root TASKS.md. Inspect `git status --short` before editing; preserve all user changes.

Choose only the first unchecked task in root TASKS.md. Complete one small, reviewable step, then stop. State the question, input/output data, and exact files before changing an experiment. Run a focused check. Update TASKS.md and RESEARCH_PROGRESS.md with observations; leave a task unchecked while any acceptance criterion is open.

Do not overwrite result files, launch long training, install dependencies, push, deploy, or commit. If blocked, record the blocker and stop. Do not invent new tasks to consume usage.

End the final message with exactly one line:
RUN_STATUS: step-complete
RUN_STATUS: task-complete
RUN_STATUS: blocked
RUN_STATUS: no-work

Use `task-complete` only when the checkbox was checked; use `step-complete` for verified progress on an open task.
