# Research tasks

## Overnight run: Alice and Bob, 2026-12-22

- [x] Confirm `marl-credit` can import the STAS/TAR² models and step LBF; check GPU 0 and Python packages. Alice and Bob trainer is CPU-only. `pip check` reports an OpenCV/NumPy conflict that does not block these focused checks.
- [x] Run a bounded TAR² smoke in the new repo: 16 episodes, one reward-model update, exit 0. Output: `/tmp/alice_bob_tarr_migration_smoke_20261222`.
- [x] Run a bootstrap-assisted TAR² training check: seed 123, 144 episodes, 45 reward-model updates, three consecutive sampled evaluation success rates of 1.0. Output: `results/alice_bob_tarr_migration_gentle_seed123`. This checks functionality; it is not evidence of unassisted sparse-reward discovery.
- [x] Preserve historical result files before deleting the old checkout: 104 files copied byte-for-byte to ignored `results/legacy_20261221/`.
- [x] Inspect the unassisted TAR² run launched in tmux session `alice-bob-tarr-unassisted`. Input: the STAS Alice and Bob environment, terminal-only reward (1 on treasure, 0 otherwise), seed 123, no bootstrap. Output: `results/alice_bob_tarr_unassisted_seed123_20261222/`. Check `status.json`, `metrics.csv`, reward-model update count, sampled success rate, and the log at `/tmp/alice-bob-tarr-unassisted-20261222.log`. Observed at completion: 20,000 episodes, 515 reward-model updates in a short window, peak sampled evaluation success 3%, final sampled success 0%. The final training credit source was `terminal_warmup` after successes left the replay buffer. The stop rule was not met.
- [x] Independently evaluate the final unassisted checkpoint `checkpoint_ep0020000.pt` with seed 999 and 1,000 sampled episodes. Observed 0/1,000 sampled successes and greedy failure; verification output is in `results/alice_bob_tarr_unassisted_seed123_20261222/verification_seed999/`. This one seed is not a method-wide conclusion.

## Next small steps

- [ ] Specify the shared episode and credit interface for `[batch, time, agent, feature]` inputs and `[batch, time, agent]` outputs, with masks, team-only credit, axis names, and a tiny shape example. Trace one Alice and Bob trajectory through the existing environment, buffer, reward model, and PPO update. Record the intended files and one focused contract check before changing an experiment. This is the first task for the delayed Codex rounds.
- [ ] Reimplement TAR² locally from the paper, with attribution and independently written code. Review its layers, loss, normalization, masks, and checkpoint format with focused shape and return-equivalence checks. Connect Alice and Bob training, evaluation, and viewer export to the local module. Do not call attention weights causal credit.
- [ ] Reimplement STAS locally from the paper, including the temporal model and approximate Shapley allocation, with attribution and independently written code. Verify tensor axes, masks, loss, training, evaluation, viewer export, and checkpoint loading. Document any differences from the paper.
- [ ] Reimplement AREL locally from the paper with attribution and independently written code. Verify its agent/time credit semantics and loss, then integrate it with the shared PPO trainer. Clearly label this as a MAPPO/PPO integration rather than an original AREL trainer reproduction.
- [ ] Make Alice and Bob environment code and all active Alice and Bob/LBF experiment imports independent of `external/STAS` and `external/TAR2`. Remove the TAR² source-file hash dependency from run metadata. Verify a fresh checkout can run focused training, evaluation, checkpoint loading, and viewer export with those two directories absent. Only then remove the ignored source checkouts; keep their upstream URLs/revisions and attribution documented.
- [ ] Decide and test a fresh Python 3.11 environment for the self-authored methods. Keep the working Python 3.9 `marl-credit` environment intact until focused checks pass. Do not install or upgrade packages in the delayed Codex round.
- [ ] Diagnose why the unassisted sparse TAR² run obtained occasional successes but did not retain them: inspect replay success counts, reward-model update window, policy entropy, and checkpoint evaluations before changing exploration or reward-model settings. Repeat only after the local implementation is validated; keep historical and new results distinct.
- [ ] Inspect one LBF trajectory and build its viewer adapter after Alice and Bob run provenance is clear.

## Morning commands

From `/home/rachmiel/fyp/marl-credit-lab`:

```bash
tail -n 5 /tmp/alice-bob-tarr-unassisted-20261222.log
cat results/alice_bob_tarr_unassisted_seed123_20261222/status.json
cat results/alice_bob_tarr_unassisted_seed123_20261222/verification_seed999/summary.json
```

Training finished and its tmux session exited. See `automation/README.md` for tonight's delayed, six-round task runner and its live status.
