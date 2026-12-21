# Research progress

## Question

Can a method assign useful agent and time credit to trajectories with the
same terminal outcome, especially failed trajectories? Compare allocations
with held-out diagnostic events or controlled action changes; do not give
those diagnostic signals to the learner.

## Verified repository orientation (2026-12-21)

- Proposal: `FYP_Research_Proposal_Expanded.tex`.
- `MAPPO/train_agent_multi_proc.py` runs the multiprocess StarCraft and
  Football path. It collects environment steps, converts rewards for the
  selected experiment, fills rollout buffers, trains a reward model when
  enabled, then updates the policy.
- `MAPPO/train_agent.py` has an Alice and Bob branch, but its import points
  to an absent `environments/alice_and_bob` path. A candidate environment
  exists in the sibling `/home/rachmiel/fyp/STAS/envs/alice_and_bob` checkout.
- `MAPPO/agent.py` and its current reward models require compatibility work
  before claiming an Alice and Bob MAPPO + AREL/STAS/TAR² run works.
- This repository contains MAPPO reward-model code for AREL, STAS, and TAR².
  Other methods named in the proposal have not been established as runnable
  here. Existing LBF scripts and results are separate experiments; inspect
  their run provenance before using them as evidence.
- The working tree already contains modified and untracked research files.
  Preserve those changes while orienting.
- Alice and Bob scripts now live in `experiments/A_and_B/`; LBF scripts live
  in `experiments/lbf/`. Shared proposal and research Markdown files remain
  in `experiments/`. Existing Alice and Bob outputs remain in `results/`.

## Next small step

For the viewer, start at phase 0 of `REPLAY_VIEWER_PLAN.md`: export one
complete `T+1`-frame Alice and Bob episode and validate time alignment.
For the research comparison, run an unassisted sparse-reward baseline and
address exploration separately; the bootstrap checks below establish
functionality, not method superiority.

## Run log

2026-12-21: Ran a five-step, fixed-action Alice and Bob teaching rollout
from `/home/rachmiel/fyp/STAS/envs/alice_and_bob/alice_and_bob.py`. Used the
current Python with no training, and supplied a plotting-module stub because
`matplotlib` is absent; no plotting was called. Actions by step were
`[1,0], [0,1], [3,3], [3,3], [0,1]`. Step 1 hit two walls (`info=[-1,-1]`,
team reward `-0.2`); step 5 had Bob pick up key 0 (`info=[0,2]`, team reward
`0`). The five-step team return was `-0.2`. Observations were `(2,19)` and
the global state was `(81,)`; each reward and done list had length 2.
Neither agent was done after step 5, so this is a time-limited trace, not a
completed environment episode or a training result. The source environment
has a wall penalty and is not terminal-only as written.

2026-12-21: Drafted `CREDIT_EVAL_DESIGN.md` for a shared trajectory and
credit-output contract, fixed-trajectory diagnostics, and later policy
learning comparisons. This is a plan, not an implemented framework.

2026-12-21: Created `collect_alice_bob_fixtures.py` and ran
`XDG_CACHE_HOME=/tmp/alice-xdg MPLCONFIGDIR=/tmp/alice-mpl /home/rachmiel/miniconda3/envs/stas/bin/python experiments/collect_alice_bob_fixtures.py`
from the repository root at Git HEAD `883173c` with a dirty working tree.
The source environment was the sibling STAS `alice_and_bob.py`, SHA256
`804792d72d6b8a212d4d6a62d3d3ead75f29c88355d50108ba3b356c53ed4d2f`.
Fixed scripts (no RNG seed or training) use a 25-step cap; reward is 1 only
on treasure termination and 0 otherwise. Timeouts are truncated. Native
wall penalties and event codes are diagnostics only. Four episodes were saved
as `results/alice_bob_fixtures_v0/episodes.npz`, with manifest and summary.
Observed: success at step 14 (Bob key 0 at 4, Alice key 1 at 8, Bob treasure
at 14); failures with zero, one, and two keys each timed out at step 25 with
return 0. Independent replay matched every saved observation, state, action,
next observation, and event code. This is a deterministic fixture, not a
trained-policy result or a held-out evaluation dataset. Raw observations
include an event/status feature, so the event label is not fully hidden from
a model using the raw observation.

2026-12-21: Checked the STAS Alice and Bob source model and local TAR² model
on padded fixture tensors. With two episodes and 25 steps, STAS returned
`[batch, agent, time] = [2,2,25]`; TAR² returned redistributed rewards
`[batch, time, agent] = [2,25,2]` plus attention tensors and action logits.
The local TAR² reward was exactly zero on a zero-return episode. Its returned
temporal and agent weights are attention weights; they must not be labeled
as causal contribution weights.

2026-12-21: Created `train_alice_bob_credit_smoke.py` and ran it from the
repository root with
`XDG_CACHE_HOME=/tmp/alice-xdg MPLCONFIGDIR=/tmp/alice-mpl /home/rachmiel/miniconda3/envs/stas/bin/python experiments/train_alice_bob_credit_smoke.py`.
Git HEAD was `883173c`, with a dirty working tree. The environment source
and SHA256 are the same as the fixture run above. This was offline reward
model training only: seed 123, 256 distinct training trajectories, 64
distinct held-out trajectories, balanced 128/128 and 32/32 success/failure,
25-step cap, reward 1 on treasure and 0 otherwise, 200 updates, batch 16,
learning rate 0.001, CPU. Outputs are in
`results/alice_bob_credit_smoke_v1/`: source dataset, STAS and TAR² reward
model checkpoints, fixture credit arrays, metrics, manifest, credit CSV,
and interactive local HTML viewer. The STAS checkpoint comes from the
sibling STAS implementation; TAR² comes from this repository. Held-out
reconstruction MSE was 0.2316 for STAS and 0.00208 for TAR². These numbers
are not a fair method comparison: TAR² is given the terminal return as input,
the models receive different observations, and their intended training
protocols differ. On the four fixed fixtures, STAS credit sums were about
1.82 to 2.00 regardless of outcome, so its allocations do not yet reliably
reconstruct the terminal return. TAR² credit summed to 0 on all failures
and 0.983 on success. No policy was trained; no learning-curve claim follows.
An earlier unbalanced 30-update exploratory run was saved separately in
`results/alice_bob_credit_smoke_v0/` (5/256 training successes and 2/64
held-out successes); it was superseded for interface inspection by v1.
Ran
`XDG_CACHE_HOME=/tmp/alice-xdg MPLCONFIGDIR=/tmp/alice-mpl /home/rachmiel/miniconda3/envs/stas/bin/python experiments/view_alice_bob_credit.py --include-eval`
to produce `credit_view_all.html` and `credit_rows_all.csv` in v1. The viewer
can select the four fixtures and any of the 64 saved held-out episodes,
showing each step's actions, event flags, and Alice/Bob credit for terminal,
uniform, STAS, and TAR². Credit is rescored from saved model checkpoints
for held-out episodes. It shows the sum of credit and its difference from
the terminal return. The viewer produced 11,048 agent/step/method rows.

2026-12-21: Moved `collect_alice_bob_fixtures.py`,
`train_alice_bob_credit_smoke.py`, and `view_alice_bob_credit.py` into
`experiments/A_and_B/`. Earlier commands above record the original paths;
new invocations use the `experiments/A_and_B/` prefix. Updated default
repository, STAS source, fixture, and run paths. Verified a fresh fixture
collection, 2-train/2-eval and 1-update reward-model smoke run, and the
all-episodes viewer in `/tmp/alice_move_check_20261221_1840/`. All three
commands exited successfully. This was a path smoke test, not a new research
result; the existing `results/` data was not overwritten.

For each future run, add: date; question; command; revision and dirty state;
environment and reward definition; method/config/seed; outputs; observed
metrics; interpretation and limits.

2026-12-21: Added `experiments/A_and_B/train_online_credit.py`, a shared
feedforward actor / centralized critic PPO integration with separate STAS,
TAR², and terminal modes, plus `evaluate_online_credit.py` for independent
checkpoint evaluation and a step-by-step credit HTML table. Each online
run records config, environment hash, code revision/dirty state, reward
model updates, policy metrics, checkpoints, exported evaluation credit, and
whether the success stop rule was met. Default stopping rule: sampled
evaluation success rate 1.0 over three consecutive windows; finite
`max_episodes` prevents an endless run. Native wall penalties are excluded.
This is a custom integration, not a reproduction of either paper's complete
trainer. The optional scripted bootstrap directly teaches a success path.

Verified short STAS/TAR² runs, reward-model and PPO updates, checkpoints,
and independent checkpoint loading. An initial bounded bootstrapped run for
each method used 160 online episodes and the default PPO rate/4 epochs;
neither met the three-window stop rule. Their final sampled success rates
were 0.91 (STAS) and 0.77 (TAR²), though both greedy policies won.
Those runs are in `results/alice_bob_online_{stas,tarr}_bootstrap_seed123/`.

Then ran one command per method, replacing `<method>` with `stas` and `tarr`:
`XDG_CACHE_HOME=/tmp/alice-xdg MPLCONFIGDIR=/tmp/alice-mpl /home/rachmiel/miniconda3/envs/stas/bin/python experiments/A_and_B/train_online_credit.py --method <method> --output-dir results/alice_bob_online_<method>_bootstrap_gentle_seed123 --seed 123 --max-episodes 160 --episodes-per-update 16 --ppo-epochs 1 --policy-lr 3e-5 --eval-every 16 --eval-episodes 100 --stop-success-rate 1.0 --stop-patience 3 --bootstrap-expert-steps 1000 --bootstrap-reward-episodes 64 --reward-min-successes 10`
at Git HEAD `883173c` with a dirty working tree. Reward is 1 on treasure,
0 otherwise, with a 25-step cap. Both runs stopped at 48 online episodes
after three consecutive 100/100 sampled evaluation windows. Each had 15
reward-model updates. Independent verification used
`XDG_CACHE_HOME=/tmp/alice-xdg MPLCONFIGDIR=/tmp/alice-mpl /home/rachmiel/miniconda3/envs/stas/bin/python experiments/A_and_B/evaluate_online_credit.py --checkpoint results/alice_bob_online_<method>_bootstrap_gentle_seed123/checkpoint_ep0000048.pt --output-dir results/alice_bob_online_<method>_bootstrap_gentle_seed123/verification_seed999 --episodes 1000 --seed 999`.
Both checkpoints won 993/1000 sampled episodes and the greedy policy won
in 14 steps. Greedy credit sums were 1.769 (STAS) and 1.168 (TAR²) for
team return 1; these learned values are not exactly return conserving.
Colored per-step Alice/Bob credit tables are saved as
`verification_seed999/greedy_credit_heatmap.html` in each gentle run.
The bootstrap made success likely before reward-based policy updates, so
the result does not show that STAS or TAR² learned to explore from sparse
rewards. The 100/100 windows do not guarantee future episodes succeed;
the separate 1000-episode test observed seven failures per method.

2026-12-21: Planned a shared replay viewer in `REPLAY_VIEWER_PLAN.md`.
The first dependency is an export contract with T+1 renderable states for
T actions. Existing online evaluation NPZ files contain only pre-action
states, so they cannot yet show the final post-action state accurately.
The plan stages grid navigation, synchronized reward curves and time cursor,
LBF support, then optional 3D exploration. No viewer code was changed.

2026-12-21: Simplified `A_and_B/` for the online research stage. The active
training and evaluation scripts now import `alice_bob_support.py` for the
environment loader, optional scripted path, reward-model construction, and
tensor conversion. Moved the earlier offline fixture, reward-model smoke,
and HTML viewer scripts to `experiments/archive/A_and_B/`; updated their
repository-root defaults. Removed the old one-command HTTP-server helper
and generated Python bytecode. Existing result files and checkpoints were
not changed. This is a code-organization change, not a new research result.
Historical commands above that name the old offline script paths should
use `experiments/archive/A_and_B/` if rerun.
Focused checks: both active CLI help commands and both archived CLI help
commands exited successfully. Synthetic data produced identical scripted
actions, padded arrays, tensor axes, and STAS/TAR² parameter shapes through
the new support module and the archived implementations. No training or
checkpoint evaluation was run during this cleanup.

2026-12-21: Implemented the Alice and Bob replay viewer in `visualisation/`.
Question: can saved online STAS/TAR² checkpoint episodes be shown with exact
grid states and per-agent credit at every action? Input: the two existing
`verification_seed999/` directories under the gentle bootstrap runs and
their saved checkpoints. Export command from the repository root:
`MPLCONFIGDIR=/tmp/marl-credit-mpl /home/rachmiel/miniconda3/envs/marl-credit/bin/python -m visualisation.export_alice_bob results/alice_bob_online_stas_bootstrap_gentle_seed123/verification_seed999 results/alice_bob_online_tarr_bootstrap_gentle_seed123/verification_seed999`.
Git HEAD `883173c`, dirty working tree. Training seed 123; evaluation seed
999. Environment source hash is checked against each checkpoint. Reward is
1 on treasure and 0 otherwise, with native wall penalties excluded and a
25-step cap. The exporter replays actions and verifies every saved pre-action
observation, global state, and event; it captures the final post-action state.
Output: four JSON episodes and `index.json` in `visualisation/public/data/`.
Observed: both greedy episodes had 14 actions and 15 frames, team return 1;
both sampled failures first occurred at sample index 248, had 25 actions
and 26 frames, team return 0. STAS credit sums were 1.769350 (success) and
6.736465 (failure); TAR² sums were 1.167828 and 0. The difference between
these sums and team return is shown, without rescaling. These are raw model
outputs, not causal contributions. The policies were bootstrapped with a
scripted success, so these observations do not show sparse-reward discovery.
No new training was run.

Frontend: React/TypeScript/Vite with a grid, prev/play/next and range slider,
shared chart cursor, agent/team evidence selector, event markers, and exact
selected-step values. `npm run build` passed; the Vite server returned the
four-item episode index at `127.0.0.1:8765`. A browser screenshot was not
completed. The viewer uses the `marl-credit` Conda environment. An initial
Node install into `stas` was rolled back to its prior Conda revision;
`stas38` was untouched. Node and Matplotlib were installed into
`marl-credit`; React/Vite dependencies are local to `visualisation/`.

2026-12-21: Prepared `automation/` with a bounded Codex CLI runner, an
explicit task queue, and an instruction prompt for one reviewable task per
round. It reads this research log and stops on a blocker, failure, stop file,
or the configured maximum number of rounds. This is workflow setup only:
the runner has not been launched and no further research result was observed.
The weekly usage percentage must be checked interactively; the runner does
not claim an automatic 20% cutoff.

2026-12-21: Viewer task, partial step. Question: can agent markers move across
saved frames without changing the Alice and Bob board's cell sizes or escaping
their cells? Input: existing replay JSON frames with grid dimensions and
agent positions; output: the rendered board. Changed
`visualisation/src/renderers/AliceBobBoard.tsx` to set explicit equal grid
rows and `visualisation/src/style.css` to make cells clip content and position
markers inside each cell. Ran
`/home/rachmiel/miniconda3/bin/conda run -n marl-credit npm run build` from
`visualisation/` at Git HEAD `883173c` with a dirty working tree; TypeScript
and Vite build passed. No episode was visually inspected, so marker behavior
in a browser remains unverified. No training or result data was changed.

2026-12-22: Viewer layout revision. Question: can the existing Alice and Bob
replays be examined in a compact, fixed-viewport research workspace like
`visualisation/image.png`? Input: the four existing success/failure JSON
replays; output: the browser layout and per-transition table. At Git HEAD
`883173c` with a dirty working tree, changed `visualisation/src/App.tsx`,
`visualisation/src/style.css`, `visualisation/src/components/` (toolbar,
episode list, map pane, splitters, transition table, step details, timeline),
and `visualisation/README.md`. Added three draggable, keyboard-accessible
pane dividers, a compact top toolbar, a table of actions/events/reward/credit,
and a square map constrained to its pane. The page is sized to the viewport;
the table and episode list scroll within their panes. Team-level evidence
shows exact team credit in the table. Ran
`env PATH=/home/rachmiel/miniconda3/envs/marl-credit/bin:$PATH npm run build`
from `visualisation/`; TypeScript and Vite passed. Checked the four JSON
bundles directly: greedy episodes each have 14 transitions/15 frames and
return 1; sampled failures each have 25 transitions/26 frames and return 0.
The Vite server served the four-item index at `127.0.0.1:8765`. Headless
Firefox screenshot attempts failed because this host's Snap Firefox cannot
run with available permissions, so success/failure views and splitter/marker
behavior have not yet been visually verified. No training was run and no
result data was changed.

2026-12-22: Viewer interaction fix. The user observed a blank page after a
second drag of either the top time slider or timeline. Both controls update
the same cursor. Replaced `scrollIntoView` on every cursor change in
`visualisation/src/components/TransitionTable.tsx` with scrolling limited to
the transition table pane. Also guarded pointer-capture release in
`visualisation/src/components/Splitter.tsx`. Checked all four JSON replays
have one frame per cursor state and one evidence row per transition; ran
`env PATH=/home/rachmiel/miniconda3/envs/marl-credit/bin:$PATH npm run build`
from `visualisation/`, which passed. After refreshing, the user confirmed
the repeated drag no longer blanks the page. The exact browser exception was
not captured, so the table auto-scroll is the likely cause rather than a
proven stack trace. No training or result data was changed.

2026-12-22: New-repository TAR² environment and training check at Git HEAD
`a47205264b254692dca8d133d17391ea0904c713`, clean working tree at
launch. `marl-credit` is Python 3.9.25 with torch 2.8.0+cu128. The Alice and
Bob trainer explicitly constructs models and tensors on CPU;
`CUDA_VISIBLE_DEVICES=0` does not make it a GPU run. GPU 0 was an RTX 4090
with 24,564 MiB total and 21,046 MiB used at the preflight check, so no
claim of under-4-GB GPU headroom is made. `pip check` reported
`opencv-python 5.0.0.93` requiring NumPy >=2 while NumPy is 1.26.4. No
packages were changed.

Focused smoke command (run from new repository root):
`env CUDA_VISIBLE_DEVICES=0 MPLCONFIGDIR=/tmp/marl-credit-mpl XDG_CACHE_HOME=/tmp/marl-credit-cache /home/rachmiel/miniconda3/envs/marl-credit/bin/python experiments/A_and_B/train_online_credit.py --method tarr --output-dir /tmp/alice_bob_tarr_migration_smoke_20261222 --seed 123 --max-episodes 16 --episodes-per-update 16 --eval-every 16 --eval-episodes 10 --reward-min-successes 1 --bootstrap-reward-episodes 4 --reward-updates 1`.
Observed: exit 0, 16 episodes, one TAR² reward-model update, credit
reconstruction MAE 0, sampled success 0/10. Peak process RSS was 791,000 KB.
This small run verified the pipeline only.

Bounded bootstrap-assisted run command:
`env CUDA_VISIBLE_DEVICES=0 MPLCONFIGDIR=/tmp/marl-credit-mpl XDG_CACHE_HOME=/tmp/marl-credit-cache /home/rachmiel/miniconda3/envs/marl-credit/bin/python experiments/A_and_B/train_online_credit.py --method tarr --output-dir results/alice_bob_tarr_migration_gentle_seed123 --seed 123 --max-episodes 160 --episodes-per-update 16 --ppo-epochs 1 --policy-lr 3e-5 --eval-every 16 --eval-episodes 100 --stop-success-rate 1.0 --stop-patience 3 --bootstrap-expert-steps 1000 --bootstrap-reward-episodes 64 --reward-min-successes 10`.
Observed: exit 0, stopped at 144 episodes after three consecutive 100%
sampled evaluations; 45 TAR² reward-model updates, greedy success 1.
Environment reward was terminal 1 on treasure and 0 otherwise, with native
wall penalties excluded. The scripted actor and reward-model bootstrap
confound any claim of unassisted sparse-reward learning. Outputs are in the
new `results/` directory and are ignored by Git.

An unassisted TAR² run was launched in detached tmux session
`alice-bob-tarr-unassisted` with command:
`env CUDA_VISIBLE_DEVICES=0 MPLCONFIGDIR=/tmp/marl-credit-mpl XDG_CACHE_HOME=/tmp/marl-credit-cache /home/rachmiel/miniconda3/envs/marl-credit/bin/python -u experiments/A_and_B/train_online_credit.py --method tarr --output-dir results/alice_bob_tarr_unassisted_seed123_20261222 --seed 123 --max-episodes 20000 --episodes-per-update 16 --ppo-epochs 4 --eval-every 500 --eval-episodes 100 --reward-min-successes 10 --entropy-coeff 0.01`.
At the 2,000-episode observation, training was still active: replay had zero
successes, reward-model updates 0, credit source `terminal_warmup`, and
sampled evaluation success 0. The outcome after 2,000 episodes is pending;
check `status.json`, `metrics.csv`, and
`/tmp/alice-bob-tarr-unassisted-20261222.log` before claiming a result.

Historical results from the old checkout were copied into ignored
`results/legacy_20261221/` in the new repo. All 104 files were present and
SHA-256 identical to the originals. The old checkout still contains
uncommitted code and logs; do not delete it without a separate audit. The
old hourly Codex tmux session was stopped; no autonomous task runner was
started in the new repo.

2026-12-22: Completed the unassisted TAR² Alice and Bob run in the new repo.
Observed `status.json`: 20,000 episodes, stop rule false, final sampled
success rate 0, greedy success 0. `metrics.csv` has 40 evaluation windows;
the highest sampled success rate was 0.03. TAR² reward-model updates began
at the 12,512-episode evaluation and accumulated to 515. TAR² credit was
used in three logged evaluation windows (12,512, 13,008, 13,504). By the
14,000-episode evaluation, replay successes had fallen to zero and training
returned to `terminal_warmup`; the final window also had zero successes.
This demonstrates that the reward model did update briefly, not that it
improved policy learning. The final checkpoint's training status does not
show successful sparse-reward discovery.

Independent final-checkpoint evaluation command (same repo root and
`marl-credit` environment):
`env CUDA_VISIBLE_DEVICES=0 MPLCONFIGDIR=/tmp/marl-credit-mpl XDG_CACHE_HOME=/tmp/marl-credit-cache /home/rachmiel/miniconda3/envs/marl-credit/bin/python experiments/A_and_B/evaluate_online_credit.py --checkpoint results/alice_bob_tarr_unassisted_seed123_20261222/checkpoint_ep0020000.pt --output-dir results/alice_bob_tarr_unassisted_seed123_20261222/verification_seed999 --episodes 1000 --seed 999`.
Observed exit 0, 0/1,000 sampled successes, greedy failure at 25 steps,
greedy credit sum 0 and return 0. The evaluator scored the final checkpoint
with its TAR² reward model because it had 515 prior updates; the policy's
last training window had used terminal warmup credit. This is one seed and
one environment, not a method-wide result.

2026-12-22: Moved the optional Codex automation runner into the new repo.
It reads root `TASKS.md`, uses relative repository paths, and is paused by an
ignored `.codex-stop`. A one-round paused-mode check exited before invoking
Codex. The old hourly tmux runner was stopped; no automation is running.
Updated the ignored STAS, TAR² and LBF checkouts' Git remotes to their
public upstream URLs. They have no symlinks or Git object alternates pointing
to the old checkout. Current training and viewer code has no old-repo path
imports. The historical replay exporter and checkpoint evaluator now fall
back to the new repo's pinned source/checkpoint paths when old recorded
paths are absent. Verified the fallback by exporting an existing TAR² greedy
episode from a test summary with a deliberately missing old checkpoint path.
No result files were modified and the old checkout was not deleted.
