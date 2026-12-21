# MARL credit assignment lab

Research workspace for inspecting agent and temporal credit under sparse team rewards. The first supported online comparison is Alice and Bob with a terminal-reward PPO baseline, STAS, and TAR². LBF scripts have been moved here for the next experiment; their source paths have been rebased, but training has not been reverified in this repository. GRF and pySaga are future adapters.

## Start here

Use the existing `marl-credit` Conda environment. From this repository root:

```bash
./setup_sources.sh
conda activate marl-credit
python experiments/A_and_B/train_online_credit.py --help
cd visualisation
npm ci
npm run dev -- --port 8765
```

Open `http://localhost:8765/` through VS Code port forwarding. Four historical Alice and Bob replay bundles are included for inspecting the viewer. Their run paths were made relative for publication; see each bundle's source revision and hashes for provenance. Training outputs belong in `results/`, which Git ignores. Do not publish checkpoints or results without reviewing their provenance.

## Project layout

- `experiments/A_and_B/`: online Alice and Bob PPO, STAS, TAR² and checkpoint evaluation. Its optional scripted bootstrap is a functional check, not evidence of sparse-reward discovery.
- `experiments/lbf/`: existing LBF runners and analysis scripts. Inspect and verify one concrete LBF rollout before a long run.
- `visualisation/`: React replay viewer, shared evidence schema, and Alice and Bob exporter. The timeline is shared; the map renderer is still specific to Alice and Bob.
- `experiments/RESEARCH_PROGRESS.md`: observed runs and limitations.
- `SOURCES.md`: upstream algorithm and environment sources, revisions, and redistribution status.

External source code is fetched into ignored `external/` by `setup_sources.sh`. It is deliberately absent from this public repository. The scripts use the original upstream implementations by import; this repo's experiments are integrations, not official reproductions of their complete training pipelines.

## First research run

Start with the terminal-only baseline and a small, new output directory. Read `experiments/A_and_B/README.md` and `experiments/CREDIT_EVAL_DESIGN.md` before increasing the budget. Keep the same seed list, environment reward, interaction budget, and evaluation protocol for each method. Record the command and observed metrics in `experiments/RESEARCH_PROGRESS.md`.
