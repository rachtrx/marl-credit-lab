"""Independently evaluate an online Alice and Bob PPO checkpoint."""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
from pathlib import Path

import numpy as np
import torch

from alice_bob_support import build_models, load_environment, resolve_environment_source
from train_online_credit import ActorCritic, assign_credit, rollout


def write_view(path, episode, credit, method):
    parts = [
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>Alice and Bob online evaluation</title><style>'
        'body{font:16px system-ui;max-width:900px;margin:2rem auto;padding:0 1rem;color:#17212b}'
        'table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #ddd;padding:.4rem;text-align:left}'
        '.v{text-align:right;font-variant-numeric:tabular-nums}.note{color:#53606c}'
        '</style></head><body><h1>Alice and Bob evaluation credit</h1>',
        f'<p>Greedy policy outcome: {"treasure success" if episode.terminal_return else "timeout"}; '
        f'{len(episode.actions)} steps. Credit source: {html.escape(method)}.</p>',
        f'<p>Sum of displayed credit: {float(credit.sum()):.4f}; '
        f'team return: {episode.terminal_return:.1f}.</p>',
        '<p class="note">Event codes are evaluation diagnostics. Credit is model output, not causal ground truth.</p>',
        '<table><thead><tr><th>Step</th><th>Alice action</th><th>Alice event</th><th>Alice credit</th>'
        '<th>Bob action</th><th>Bob event</th><th>Bob credit</th></tr></thead><tbody>',
    ]
    events = {-1: "wall", 0: "", 2: "key 0", 3: "key 1", 7: "treasure"}
    scale = max(float(np.abs(credit).max()), 1e-6)
    for t in range(len(episode.actions)):
        cells = [f"<td>{t + 1}</td>"]
        for agent in range(2):
            event = events.get(int(episode.events[t, agent]), str(int(episode.events[t, agent])))
            value = float(credit[t, agent])
            strength = min(0.8, abs(value) / scale * 0.75)
            color = f"rgba(30,110,215,{strength:.3f})" if value >= 0 else f"rgba(210,60,65,{strength:.3f})"
            cells += [f"<td>{int(episode.actions[t, agent])}</td>",
                      f"<td>{html.escape(event)}</td>",
                      f'<td class="v" style="background:{color}">{value:.4f}</td>']
        parts.append("<tr>" + "".join(cells) + "</tr>")
    parts.append("</tbody></table></body></html>")
    path.write_text("\n".join(parts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=999)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"output directory already exists: {args.output_dir}")
    if args.episodes < 1:
        parser.error("episodes must be positive")
    torch.set_num_threads(1)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    source = resolve_environment_source(config)
    actual_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    if actual_hash != config["env_sha256"]:
        raise ValueError("Environment source changed since training; refusing mismatched evaluation")
    env_class = load_environment(source)
    policy = ActorCritic(config["hidden"])
    policy.load_state_dict(checkpoint["policy"])
    policy.eval()
    model = None
    if config["method"] != "terminal":
        model = build_models(config["max_steps"])[config["method"]]
        model.load_state_dict(checkpoint["reward_model"])
        model.eval()

    generator = torch.Generator().manual_seed(args.seed)
    trials = [rollout(env_class, policy, config["max_steps"], greedy=False, generator=generator)
              for _ in range(args.episodes)]
    greedy = rollout(env_class, policy, config["max_steps"], greedy=True)
    credit_source = config["method"] if checkpoint["reward_model_updates"] else "terminal"
    torch.manual_seed(args.seed + 1)  # Fix STAS coalition sampling for this display.
    credit, _ = assign_credit([greedy, greedy], credit_source, model, config["max_steps"])
    grid = credit[0, :len(greedy.actions)]

    args.output_dir.mkdir(parents=True)
    summary = {
        "checkpoint": str(args.checkpoint.resolve()),
        "training_episode": checkpoint["episode"],
        "method": config["method"],
        "credit_source": credit_source,
        "reward_model_updates": checkpoint["reward_model_updates"],
        "sampled_evaluation_seed": args.seed,
        "sampled_evaluation_episodes": args.episodes,
        "sampled_successes": int(sum(ep.terminal_return for ep in trials)),
        "sampled_success_rate": float(np.mean([ep.terminal_return for ep in trials])),
        "greedy_success": bool(greedy.terminal_return),
        "greedy_episode_length": len(greedy.actions),
        "greedy_credit_sum": float(grid.sum()),
        "greedy_return": greedy.terminal_return,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(args.output_dir / "greedy_episode.npz",
                        obs=greedy.obs, state=greedy.state, actions=greedy.actions,
                        event_diagnostic=greedy.events, credit=grid,
                        terminal_return=np.asarray(greedy.terminal_return))
    with (args.output_dir / "sampled_episodes.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("episode", "success", "length"))
        writer.writeheader()
        for index, ep in enumerate(trials):
            writer.writerow({"episode": index, "success": int(ep.terminal_return), "length": len(ep.actions)})
    write_view(args.output_dir / "greedy_credit_view.html", greedy, grid, credit_source)
    print(summary)


if __name__ == "__main__":
    main()
