# Credit replay viewer plan

## Current status (2026-12-21)

The Alice and Bob viewer is implemented in `../visualisation/` using React,
TypeScript, Vite, and a Python export adapter. Four verified bundles (STAS
and TAR², greedy success and sampled failure) have T+1 frames and linked
credit curves. The next environment adapter is LBF. The optional 3D view
remains future work. Existing saved online NPZ files still omit the final
state; the exporter recovers it by replaying actions against the checked
environment source and verifying each recorded pre-action state and event.

## Purpose

Inspect a saved multi-agent episode as a sequence of states, with the actual
credit assigned to each agent at each transition. Alice and Bob is the first
renderer; the replay format and controls should also support LBF and later
environments. The viewer is an analysis tool. It does not train models or
compute credit inside the browser.

## First screen

```
Episode / run / method selectors                 outcome and credit-sum check
┌───────────────────────────────┬──────────────────────────────────────────┐
│ Environment at state k        │ Step k: actions, events, agent values    │
│ Alice and Bob: 9×9 grid       │ selected agent and method metadata       │
└───────────────────────────────┴──────────────────────────────────────────┘
Reward by step: Alice ─────  Bob ─────  zero line ─────  event markers
                   │ shared vertical time cursor
             [previous] [play/pause] [next]
             ←──────── draggable time control ────────→
```

One state variable, `cursor`, drives the board, chart marker, step details,
and controls. Clicking or dragging in the chart changes the same cursor as
the slider. Arrow keys step backward/forward; play advances until the final
state. Method changes update credit curves without changing the episode or
cursor.

## Time and data contract

Use a versioned viewer bundle exported by Python from saved experiment data.
For an episode with `T` actions and `A` agents:

- `frames[0..T]` has **T+1** renderable states. `frames[0]` is the reset
  state; `frames[k]` is the state *after* transition `k-1` for `k >= 1`.
- `transitions[0..T-1]` has actions, environment reward, termination/time
  limit, and diagnostic events. Transition `t` maps frame `t` to frame
  `t+1`.
- `credit.values[t][agent]` is the method's value for transition `t`.
  The chart labels this as step `t+1`. At cursor `k`, highlight the credit
  for transition `k-1`; at cursor 0, show no preceding credit.
- Agent IDs and order are fixed for the episode. Store an active mask for
  agents that can become inactive. Keep missing credit distinct from zero.
- Credit metadata records method, checkpoint, seed, whether it is a
  redistributed reward or another score, raw units, and whether it should
  sum to the team return. Show the actual sum and error; do not silently
  rescale model output.
- Run metadata records environment/version, reward definition, source
  hashes, policy source, bootstrap use, and whether the episode was a
  fixture, training rollout, or held-out evaluation.

The browser receives only the fields needed for display. The Python exporter
reads the existing NPZ/checkpoint artifacts and writes one JSON bundle per
episode plus optional image frames. Existing online evaluation data contains
only pre-action states; update collection to save the post-final state before
claiming terminal-frame replay. Validate bundle lengths, agent order, finite
values, masks, and metadata before publishing a bundle.

## Rendering contract

The shared controls use only `frames`, `transitions`, `credit`, and metadata.
An environment renderer receives `(frame, environment_metadata)` and draws
the scene:

- Alice and Bob: render the 9×9 occupancy grid, agent locations, keys,
  doors, walls, and treasure. The saved state must contain enough information
  to show which doors/keys remain at each frame.
- LBF: render its field, players, food, and levels from saved environment
  state or a compact render snapshot recorded during rollout.
- Environments without a simple grid can provide a recorded image/video
  frame or a renderer-specific snapshot. A state-vector dump is a fallback,
  not a fabricated map.

The viewer never infers a causal event from color or a model's attention.
Event labels are shown as diagnostics, separately from learned credit.

## Build sequence

### 0. Make one complete replay bundle

Update the Alice and Bob exporter to record `T+1` states and agent positions.
Convert one success and one zero-return failure to the versioned viewer
format. Write a small validator. Check every action/event/credit step against
the existing NPZ files; verify the newly collected final state and a timeout
against the environment trace.

### 1. Chess-style grid navigation

Create a shared `viewer/` folder at repository root. Use a small static
TypeScript app (Vite's `vanilla-ts` template), with separate data, controls,
timeline, and renderer modules. Start with the Alice and Bob grid, episode
selector, previous/next, keyboard arrows, play/pause, and a native range
input. Verify that state 0, a key pickup, and the terminal state match the
saved trajectory. Keep the initial build usable through the existing SSH
localhost port-forwarding workflow.

### 2. Put credit curves behind the time control

Use SVG for two lines at first, with a zero line, stable agent colors,
event markers, exact-value hover labels, and a vertical cursor. Put a
transparent draggable interaction layer over the chart and synchronize it
with the native range input. Preserve keyboard access. On method switch,
keep the cursor and show the new method's raw values and credit-sum error.
Test a success and two failures with the same terminal return, including
positive, negative, zero, and unavailable values.

### 3. Broaden environments and episode sizes

Add LBF through a new renderer and export adapter, without modifying the
shared cursor or chart logic. Add agent visibility toggles and a time-by-agent
heatmap when many lines become unreadable. For long episodes, fetch one
episode at a time and downsample only the overview curve; keep exact values
and exact frame selection at the cursor. Add method comparison only after
output meanings and scales are shown clearly.

### 4. Optional 3D exploration

Plot `(time, agent index, credit)` as a line or points per agent, with a
zero plane and linked cursor. Make rotation, zoom, and hover optional beside
the 2D view. Agent index is categorical, so a smooth surface between agents
would suggest continuity that does not exist. Plotly's `scatter3d` supports
3D lines and markers; evaluate it only after the 2D viewer and export
contract work. The 2D chart remains the precise-value reference.

## Practical boundaries

The first release is a static site and JSON exporter, with no database or
server-side application. Training scripts continue writing their existing
artifacts; the exporter translates them for display. Do not load PyTorch
checkpoints in the browser. Do not make the 3D view a prerequisite for
Alice and Bob or LBF analysis.

## References for implementation choices

- [Vite vanilla TypeScript template](https://vite.dev/guide/)
- [Native range input and keyboard interaction](https://developer.mozilla.org/en-US/docs/Web/Accessibility/ARIA/Reference/Roles/slider_role)
- [Pointer capture for chart dragging](https://developer.mozilla.org/en-US/docs/Web/API/Pointer_events)
- [Plotly `scatter3d` reference](https://plotly.com/javascript/reference/scatter3d/)
