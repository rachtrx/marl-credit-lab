# Alice and Bob: active online experiment

| File | Role |
| --- | --- |
| `train_online_credit.py` | Collect policy rollouts, train PPO and the selected STAS/TAR² reward model, save checkpoints and evaluation episodes. `terminal` is the sparse-reward baseline. |
| `evaluate_online_credit.py` | Load a checkpoint, run independent sampled episodes, export one greedy episode and its agent credit, and write the current HTML credit table. |
| `alice_bob_support.py` | Load the Alice and Bob environment, construct reward models, and convert saved `[batch, time, agent, feature]` arrays to model input axes. The scripted success path is used only when bootstrap flags are set. |

The evaluator still writes a simple per-step HTML table. The interactive
grid replay and linked timeline are implemented separately in
`../../visualisation/`. Its exporter replays saved actions in the source
environment, verifies observations/states/events, and captures the final
state without retraining.

The earlier offline fixture collector, reward-model smoke trainer, and HTML
viewer are kept in `../archive/A_and_B/` to reproduce the old diagnostic
results. They are not imported by the active online experiment.

The environment and STAS model come from `external/STAS`; TAR² comes from
`external/TAR2/MAPPO/TARR/`. Run `./setup_sources.sh` from the repository root first. The optional
bootstrap flags teach a scripted success and confound claims about learning
from sparse rewards alone. Use a new output directory for each run; the
scripts refuse to overwrite one.
