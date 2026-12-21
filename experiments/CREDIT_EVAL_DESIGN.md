# Credit evaluation design (draft)

## Goal

Evaluate what a method assigns to each agent and time step, as well as
whether those assignments improve learning. Start with Alice and Bob and
the existing LBF work. Add environments and methods only after the first
end-to-end comparison is validated.

## Keep three experiments distinct

1. **Fixed-trajectory diagnosis.** Train a reward/credit model on a fixed
   collection of episodes and evaluate its outputs on held-out episodes.
   This isolates allocation quality from changes in the behavior policy.
2. **Policy learning.** Run each method with the same environment reward,
   interaction budget, evaluation protocol, and seed list. Record policy
   success and sample efficiency separately from credit quality.
3. **Counterfactual diagnosis.** Where a simulator can restore a prefix,
   change one agent's action, hold the other actions or continuation policy
   fixed as appropriate, and repeat over environment randomness. State the
   intervention and resulting estimand explicitly. Do not call a single
   alternative rollout ground-truth credit.

## Minimal data contract

Save complete episodes, including environment version, seed, policy/source,
reward definition, termination versus time limit, and action availability.
Use named axes in documentation and shape checks in code:

- `obs[t, agent, feature]`, `actions[t, agent]`
- `state[t, feature]` when global state is available
- `valid[t, agent]` for padding and inactive agents
- `team_reward[t]`, `terminal_return`, `done[t]`, `truncated[t]`
- `diagnostics[t, agent, event]` as evaluation-only data, never model input

Store observations at action time and final observations separately. Freeze
agent order and document whether a reported allocation sums across agents
or represents a team reward copied to each agent.

## Method adapter output

Each method may keep its own original training code. An adapter reads saved
episodes and exports `credit[episode, time, agent]`, a valid mask, and any
method-specific scores/weights. Record output meaning: redistributed reward,
value attribution, advantage, or ranking score. These are not automatically
equivalent. Record whether the output conserves the episode return and the
exact convention used for that check. For methods that multiply weights by
terminal reward, export weights or raw scores too; zero-return credit may be
identically zero even when weights differ.

## First diagnostics

- Reconstruction or conservation error where the method claims it.
- Allocation by event and by time, including same-return trajectory pairs.
- Ranking agreement with held-out event labels, reported as a diagnostic
  rather than proof of causal contribution.
- Action-intervention agreement where controlled replay is possible.
- Variance across seeds, including whether there are enough successes to
  train or assess the method.

Evaluation-only labels must be defined before inspecting method outputs.
Separate failures with useful partial progress from failures without it.
Do not use native shaping rewards as both a training target and an oracle
for judging a terminal-only method.

## Implementation order

1. Specify Alice and Bob's terminal-only reward, timeout rule, event labels,
   and environment source/version. The current environment has a wall penalty.
2. Save and inspect a few complete scripted episodes. Verify shapes, event
   times, terminal returns, and replay determinism.
3. Add terminal and uniform allocation baselines, then one existing method
   (STAS or TAR²) through an adapter. Compare allocations on the same held-out
   episodes.
4. Add AREL, then other methods one at a time after checking their required
   inputs, output semantics, source code, and computational cost.
5. Only after diagnosis works, run matched-budget policy-learning studies.

`A_and_B/train_online_credit.py` now provides a minimal shared PPO online
integration for STAS and TAR² reward models, with an independent checkpoint
evaluator. Its optional scripted bootstrap is for functional verification;
it is a confound for claims about sparse-reward discovery. Early stopping
checks sampled policy success over repeated evaluation windows. This is not
the original full training pipeline of either paper.

Existing code in this repository includes AREL, STAS, and TAR² components;
the sibling STAS checkout has its own Alice and Bob runner. CAST, MACCA,
MARDKT, ATLAS, GP-LRR, and Counterfactual Shapley are research candidates,
not yet established as local runnable implementations. Some methods may
require an offline dataset or different outputs, so adapter availability
does not imply that a matched online learning comparison is appropriate.
