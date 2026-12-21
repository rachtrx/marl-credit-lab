# Credit Replay viewer

Open `http://localhost:8765/` through VS Code's forwarded port while the
development server runs on the SSH machine:

```bash
conda activate marl-credit
cd visualisation
npm install
npm run dev -- --port 8765
```

The included historical sample data contains four episodes from the existing online
STAS and TAR² checkpoint evaluations: one greedy success and one sampled
failure per method. To build the frontend after edits, run `npm run build`.
No training is performed by the viewer.

The viewer fills the browser viewport. Use the toolbar to choose an episode,
evidence series, channel, or state. Drag the three narrow dividers to resize
the episode list, map/table split, and timeline; a focused divider also moves
with its arrow keys. The transition table scrolls inside its pane, and a row
click seeks that state. Left/right arrow keys seek states when a control is
not focused. The timeline can also be clicked or dragged. Exact credit values
are shown in the table and below the chart, including team credit when a
team-level evidence series is selected.

## Where each piece lives

| Path                                | Job                                                                                                                |
| ----------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| `export_alice_bob.py`             | Read existing online checkpoint evaluations and export replay bundles.                                             |
| `adapters/alice_bob.py`           | Replay actions in the source environment; verify saved observations, states, and events; capture every grid frame. |
| `schema.py`                       | Check the versioned episode and evidence shapes.                                                                   |
| `src/data.ts`, `src/types.ts`   | Load and type the shared browser data contract.                                                                    |
| `src/renderers/AliceBobBoard.tsx` | Draw Alice and Bob's grid from a frame.                                                                            |
| `src/components/`                 | Timeline and per-step details.                                                                                     |
| `src/App.tsx`                     | Keep episode, evidence, and time cursor in sync.                                                                   |

The exporter can be rerun from the repository root with fresh output path:

```bash
conda activate marl-credit
python -m visualisation.export_alice_bob \
  results/legacy_20261221/alice_bob_online_stas_bootstrap_gentle_seed123/verification_seed999 \
  results/legacy_20261221/alice_bob_online_tarr_bootstrap_gentle_seed123/verification_seed999 \
  --output-dir /tmp/alice_bob_viewer_export
```

It refuses to overwrite existing bundles. To replace the viewer's sample
data, export to a new directory, inspect it, then copy the intended files
into `visualisation/public/data/` deliberately.

## Data axes

Each JSON file is **one episode**. With `T` transitions, it has `T+1`
frames. Frame 0 is reset; transition `t` goes from frame `t` to `t+1`.
The chart value at cursor `k` belongs to transition `k-1`; cursor 0 has no
preceding credit.

Agent evidence is `[time, agent, value]`; team evidence is `[time, value]`.
Stacking equal-length episodes adds the leading batch axis. For example,
two 14-step Alice and Bob episodes with one credit channel would form
`[batch=2, time=14, agent=2, value=1]`. Variable-length episodes stay
separate in the viewer, so no padding is needed in the JSON. The `scope`
field keeps team values distinct from agent values. The viewer shows model
credit sums and their difference from team return without altering values.

The current renderer supports Alice and Bob. To add LBF, export its frames
and evidence through a separate Python adapter, then add an environment
renderer in `src/renderers/`. The playback controls and timeline use the
shared contract. The sampled failures come from policies trained with
scripted bootstrap; they do not establish sparse-reward discovery.
