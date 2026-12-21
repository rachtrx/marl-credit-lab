# Research tasks

## Overnight run: Alice and Bob, 2026-12-22

- [x] Confirm `marl-credit` can import the STAS/TAR² models and step LBF; check GPU 0 and Python packages. Alice and Bob trainer is CPU-only. `pip check` reports an OpenCV/NumPy conflict that does not block these focused checks.
- [x] Run a bounded TAR² smoke in the new repo: 16 episodes, one reward-model update, exit 0. Output: `/tmp/alice_bob_tarr_migration_smoke_20261222`.
- [x] Run a bootstrap-assisted TAR² training check: seed 123, 144 episodes, 45 reward-model updates, three consecutive sampled evaluation success rates of 1.0. Output: `results/alice_bob_tarr_migration_gentle_seed123`. This checks functionality; it is not evidence of unassisted sparse-reward discovery.
- [x] Preserve historical result files before deleting the old checkout: 104 files copied byte-for-byte to ignored `results/legacy_20261221/`.
- [x] Inspect the unassisted TAR² run launched in tmux session `alice-bob-tarr-unassisted`. Input: the STAS Alice and Bob environment, terminal-only reward (1 on treasure, 0 otherwise), seed 123, no bootstrap. Output: `results/alice_bob_tarr_unassisted_seed123_20261222/`. Check `status.json`, `metrics.csv`, reward-model update count, sampled success rate, and the log at `/tmp/alice-bob-tarr-unassisted-20261222.log`. Observed at completion: 20,000 episodes, 515 reward-model updates in a short window, peak sampled evaluation success 3%, final sampled success 0%. The final training credit source was `terminal_warmup` after successes left the replay buffer. The stop rule was not met.
- [x] Independently evaluate the final unassisted checkpoint `checkpoint_ep0020000.pt` with seed 999 and 1,000 sampled episodes. Observed 0/1,000 sampled successes and greedy failure; verification output is in `results/alice_bob_tarr_unassisted_seed123_20261222/verification_seed999/`. This one seed is not a method-wide conclusion.

## Next small steps

- [ ] Diagnose why the sparse run obtained occasional successes but did not retain them: inspect the replay success counts, reward-model update window, policy entropy, and checkpoint evaluations before changing exploration or reward-model settings.

- [ ] Check whether the old checkout contains any remaining unique work before deleting it. The historical result copy is verified, but the old repo still has uncommitted code and logs. Keep the old checkout until that audit is done.
- [ ] Decide and test the fresh Python 3.11 environment for self-authored STAS, TAR², and AREL implementations. Keep the working Python 3.9 `marl-credit` environment intact until the new one passes focused checks. Do not upgrade it in place overnight.
- [ ] Define one documented episode/evidence contract, then implement one credit method at a time with shape and semantic checks. Review layers and losses during implementation; label shared-PPO integrations separately from original paper training pipelines.
- [ ] Inspect one LBF trajectory and build its viewer adapter after Alice and Bob run provenance is clear.

## Morning commands

From `/home/rachmiel/fyp/marl-credit-lab`:

```bash
tail -n 5 /tmp/alice-bob-tarr-unassisted-20261222.log
cat results/alice_bob_tarr_unassisted_seed123_20261222/status.json
cat results/alice_bob_tarr_unassisted_seed123_20261222/verification_seed999/summary.json
```

Training finished and its tmux session exited. The old hourly Codex automation was stopped; no autonomous task runner is active.
