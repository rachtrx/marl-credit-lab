# Research collaboration

Read `experiments/FYP_Research_Proposal_Expanded.tex`, `experiments/RESEARCH_PROGRESS.md`, and `TASKS.md` before proposing research experiments. Treat the proposal as a plan, not an observed result.

Work in small, reviewable steps. For unfamiliar code, trace one concrete trajectory through environment, buffer, reward model, and policy update. Name tensor axes at each reshape and reduction. Record each run's command, code and external-source revisions, seed, reward definition, method/config, output path, metrics, and whether results were observed. Keep planned work separate from measured results. Do not overwrite existing results.

Use `marl-credit` for the viewer's Python exporter and Node/npm tooling. Keep npm dependencies inside `visualisation/`. External algorithm sources belong in ignored `external/`; see `SOURCES.md`. Do not copy third-party source into the public repo without checking its license. Update `experiments/RESEARCH_PROGRESS.md` after meaningful research work. Run focused checks before long training.

Keep `TASKS.md` current after a run starts or completes. Never mark an ongoing run as observed through its final checkpoint. The old hourly automation is stopped; do not restart unattended Codex rounds without an explicit task and launch instruction.
