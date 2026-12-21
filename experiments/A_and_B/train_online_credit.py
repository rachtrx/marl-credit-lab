"""Online PPO + STAS or TAR^2 reward redistribution for Alice and Bob.

This is a shared, minimal PPO integration for testing credit and policy
learning. It is not the original training pipeline of either paper.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from alice_bob_support import (ROOT, STAS_ROOT, action_scripts, as_arrays,
                               build_models, load_environment, predict, tensors)


@dataclass
class Episode:
    obs: np.ndarray                 # [time, agent, 19], before each action
    state: np.ndarray               # [time, 81], before each action
    actions: np.ndarray             # [time, agent]
    events: np.ndarray              # [time, agent], diagnostic only
    logp: np.ndarray                # [time, agent]
    values: np.ndarray              # [time, agent]
    terminal_return: float          # 1 on treasure, 0 on timeout

    def reward_tuple(self):
        return self.obs, self.state, self.actions, self.events, self.terminal_return


class ActorCritic(nn.Module):
    """Shared local actor and centralized value estimate, both agent aware."""

    def __init__(self, hidden: int):
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(21, hidden), nn.Tanh(),
                                   nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 4))
        self.critic = nn.Sequential(nn.Linear(83, hidden), nn.Tanh(),
                                    nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def logits(self, obs):
        # obs [..., agent=2, feature=19]; append two one-hot agent IDs.
        ids = torch.eye(2, device=obs.device).expand(*obs.shape[:-2], 2, 2)
        return self.actor(torch.cat((obs, ids), dim=-1))

    def values(self, state):
        # state [..., 81]; make one critic input per agent.
        shared = state.unsqueeze(-2).expand(*state.shape[:-1], 2, 81)
        ids = torch.eye(2, device=state.device).expand(*state.shape[:-1], 2, 2)
        return self.critic(torch.cat((shared, ids), dim=-1)).squeeze(-1)


def rollout(env_class, policy, max_steps, greedy, generator=None, scripted=None):
    env = env_class()
    current = np.asarray(env.reset(), dtype=np.float32)
    obs, states, actions, events, logps, values = [], [], [], [], [], []
    won = False
    for step in range(max_steps):
        state = np.asarray(env.get_state(), dtype=np.float32)
        with torch.no_grad():
            logits = policy.logits(torch.from_numpy(current))
            dist = Categorical(logits=logits)
            if scripted is not None:
                action = torch.as_tensor(scripted[step], dtype=torch.long)
            elif greedy:
                action = logits.argmax(dim=-1)
            elif generator is not None:
                action = torch.multinomial(dist.probs, 1, generator=generator).squeeze(-1)
            else:
                action = dist.sample()
            value = policy.values(torch.from_numpy(state))
        pair = action.cpu().numpy()
        subsequent, _native_rewards, done, info = env.step(pair)
        obs.append(current.copy())
        states.append(state.copy())
        actions.append(pair.copy())
        events.append(info)
        logps.append(dist.log_prob(action).cpu().numpy())
        values.append(value.cpu().numpy())
        current = np.asarray(subsequent, dtype=np.float32)
        won = bool(all(done))
        if won:
            break
    return Episode(np.stack(obs), np.stack(states), np.stack(actions),
                   np.asarray(events, dtype=np.int16), np.stack(logps),
                   np.stack(values), float(won))


def bootstrap_actor(policy, env_class, max_steps, steps, lr):
    """Optional behavior cloning on one scripted success; a research confound."""
    if steps == 0:
        return None
    expert = rollout(env_class, policy, max_steps, greedy=False,
                     scripted=action_scripts(max_steps)["success"])
    assert expert.terminal_return == 1.0
    obs = torch.from_numpy(expert.obs)
    actions = torch.from_numpy(expert.actions)
    optimizer = torch.optim.Adam(policy.actor.parameters(), lr=lr)
    for _ in range(steps):
        loss = F.cross_entropy(policy.logits(obs).reshape(-1, 4), actions.reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        accuracy = float((policy.logits(obs).argmax(dim=-1) == actions).float().mean())
    return accuracy


def reward_update(model, method, optimizer, replay, rng, max_steps, batch_size, updates):
    model.train()
    data = as_arrays([ep.reward_tuple() for ep in replay], max_steps)
    losses = []
    for _ in range(updates):
        indices = rng.integers(0, len(replay), size=batch_size)
        obs, state, actions, mask, lengths, returns = tensors(data, indices)
        credit, action_logits = predict(model, method, (obs, state, actions, mask, lengths, returns))
        reconstruction = F.mse_loss(credit.sum(dim=(1, 2)), returns)
        if method == "tarr":
            action_loss = F.cross_entropy(action_logits.reshape(-1, 4), actions.reshape(-1), reduction="none")
            dynamics = (action_loss * mask.permute(0, 2, 1).reshape(-1)).sum() / mask.sum()
            loss = reconstruction + 0.05 * dynamics
        else:
            loss = reconstruction
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()
        losses.append(float(loss.item()))
    return float(np.mean(losses))


def assign_credit(episodes, method, reward_model, max_steps):
    """Return [episode, time, agent] rewards and reconstruction error."""
    data = as_arrays([ep.reward_tuple() for ep in episodes], max_steps)
    if method == "terminal":
        credit = np.zeros_like(data["mask"])
        for j, ep in enumerate(episodes):
            credit[j, len(ep.actions) - 1, :] = ep.terminal_return
        return credit, 0.0
    reward_model.eval()
    with torch.no_grad():
        output, _ = predict(reward_model, method, tensors(data, slice(None)))
    credit = output.cpu().numpy() * data["mask"]
    error = float(np.mean(np.abs(credit.sum(axis=(1, 2)) - data["returns"])))
    return credit, error


def policy_batch(episodes, credit, gamma, gae_lambda, max_steps):
    count = len(episodes)
    obs = np.zeros((count, max_steps, 2, 19), dtype=np.float32)
    state = np.zeros((count, max_steps, 81), dtype=np.float32)
    actions = np.zeros((count, max_steps, 2), dtype=np.int64)
    old_logp = np.zeros((count, max_steps, 2), dtype=np.float32)
    old_values = np.zeros((count, max_steps, 2), dtype=np.float32)
    mask = np.zeros((count, max_steps, 2), dtype=np.float32)
    advantages = np.zeros_like(mask)
    targets = np.zeros_like(mask)
    for j, ep in enumerate(episodes):
        n = len(ep.actions)
        obs[j, :n], state[j, :n], actions[j, :n] = ep.obs, ep.state, ep.actions
        old_logp[j, :n], old_values[j, :n], mask[j, :n] = ep.logp, ep.values, 1
        gae = np.zeros(2, dtype=np.float32)
        for t in range(n - 1, -1, -1):
            next_value = ep.values[t + 1] if t + 1 < n else 0.0
            delta = credit[j, t] + gamma * next_value - ep.values[t]
            gae = delta + gamma * gae_lambda * gae
            advantages[j, t] = gae
            targets[j, t] = gae + ep.values[t]
    active = mask.astype(bool)
    selected = advantages[active]
    advantages[active] = (selected - selected.mean()) / (selected.std() + 1e-6)
    return (torch.from_numpy(obs), torch.from_numpy(state), torch.from_numpy(actions),
            torch.from_numpy(old_logp), torch.from_numpy(old_values),
            torch.from_numpy(mask), torch.from_numpy(advantages), torch.from_numpy(targets))


def ppo_update(policy, optimizer, batch, epochs, clip, value_coeff, entropy_coeff):
    obs, state, actions, old_logp, _old_values, mask, advantage, targets = batch
    count = mask.sum()
    final = {}
    for _ in range(epochs):
        dist = Categorical(logits=policy.logits(obs))
        logp = dist.log_prob(actions)
        ratio = torch.exp(logp - old_logp)
        clipped = ratio.clamp(1.0 - clip, 1.0 + clip)
        actor_loss = -(torch.minimum(ratio * advantage, clipped * advantage) * mask).sum() / count
        values = policy.values(state)
        critic_loss = ((values - targets).square() * mask).sum() / count
        entropy = (dist.entropy() * mask).sum() / count
        loss = actor_loss + value_coeff * critic_loss - entropy_coeff * entropy
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
        optimizer.step()
        final = {"ppo_loss": float(loss.item()), "policy_loss": float(actor_loss.item()),
                 "value_loss": float(critic_loss.item()), "entropy": float(entropy.item())}
    return final


def evaluate(env_class, policy, max_steps, episodes, seed):
    generator = torch.Generator().manual_seed(seed)
    trials = [rollout(env_class, policy, max_steps, greedy=False, generator=generator)
              for _ in range(episodes)]
    greedy_episode = rollout(env_class, policy, max_steps, greedy=True)
    return {"sampled_success_rate": float(np.mean([e.terminal_return for e in trials])),
            "greedy_success": int(greedy_episode.terminal_return),
            "mean_length": float(np.mean([len(e.actions) for e in trials]))}, greedy_episode


def checkpoint(path, policy, reward_model, optimizer, reward_optimizer, episode, config, reward_updates_total):
    torch.save({"policy": policy.state_dict(),
                "reward_model": reward_model.state_dict() if reward_model is not None else None,
                "policy_optimizer": optimizer.state_dict(),
                "reward_optimizer": reward_optimizer.state_dict() if reward_optimizer is not None else None,
                "episode": episode, "config": config,
                "reward_model_updates": reward_updates_total}, path)


def git_state():
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT))
        return {"revision": revision, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"revision": None, "dirty": None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("terminal", "stas", "tarr"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--env-source", type=Path, default=STAS_ROOT / "envs/alice_and_bob/alice_and_bob.py")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--max-steps", type=int, default=25)
    parser.add_argument("--max-episodes", type=int, default=20000)
    parser.add_argument("--episodes-per-update", type=int, default=16)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--stop-success-rate", type=float, default=1.0)
    parser.add_argument("--stop-patience", type=int, default=3)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--policy-lr", type=float, default=3e-4)
    parser.add_argument("--reward-lr", type=float, default=1e-3)
    parser.add_argument("--reward-batch-size", type=int, default=16)
    parser.add_argument("--reward-updates", type=int, default=5)
    parser.add_argument("--reward-replay-size", type=int, default=1024)
    parser.add_argument("--reward-min-successes", type=int, default=10)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--ppo-clip", type=float, default=0.2)
    parser.add_argument("--value-coeff", type=float, default=0.5)
    parser.add_argument("--entropy-coeff", type=float, default=0.0)
    parser.add_argument("--bootstrap-expert-steps", type=int, default=0,
                        help="optional behavior cloning on scripted success; confounds research comparison")
    parser.add_argument("--bootstrap-lr", type=float, default=3e-4,
                        help="actor learning rate during optional behavior cloning")
    parser.add_argument("--bootstrap-reward-episodes", type=int, default=0,
                        help="optional scripted successes in reward-model replay; confounds research comparison")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"output directory already exists: {args.output_dir}")
    if args.max_steps < 14 or args.episodes_per_update < 2 or args.reward_batch_size < 2:
        parser.error("max-steps >=14 and episode/reward batches >=2 are required")
    if args.max_episodes < args.episodes_per_update or args.eval_every < 1 or args.eval_episodes < 1:
        parser.error("increase max-episodes, eval-every, and eval-episodes")
    if not 0 < args.stop_success_rate <= 1 or args.stop_patience < 1:
        parser.error("stop-success-rate must be in (0,1] and stop-patience >=1")

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    env_class = load_environment(args.env_source)
    policy = ActorCritic(args.hidden)
    reward_model = build_models(args.max_steps)[args.method] if args.method != "terminal" else None
    policy_optimizer = torch.optim.Adam(policy.parameters(), lr=args.policy_lr)
    reward_optimizer = torch.optim.Adam(reward_model.parameters(), lr=args.reward_lr) if reward_model else None
    bootstrap_accuracy = bootstrap_actor(policy, env_class, args.max_steps,
                                         args.bootstrap_expert_steps, args.bootstrap_lr)

    args.output_dir.mkdir(parents=True)
    config = vars(args).copy()
    config["output_dir"] = str(args.output_dir.resolve())
    config["env_source"] = str(args.env_source.resolve())
    config["env_sha256"] = hashlib.sha256(args.env_source.read_bytes()).hexdigest()
    config["stas_model_sha256"] = hashlib.sha256(
        (STAS_ROOT / "models/reward_model/mard/mard.py").read_bytes()).hexdigest()
    config["tarr_model_sha256"] = hashlib.sha256(
        (ROOT / "external/TAR2/MAPPO/TARR/TARR.py").read_bytes()).hexdigest()
    config["git"] = git_state()
    config["training_reward"] = "terminal 1 on treasure, 0 otherwise; native wall penalty excluded"
    config["stop_rule"] = "sampled evaluation success rate threshold over consecutive evaluation windows"
    config["bootstrap_actor_accuracy_on_script"] = bootstrap_accuracy
    (args.output_dir / "manifest.json").write_text(json.dumps(config, indent=2) + "\n")

    replay = []
    if args.bootstrap_reward_episodes:
        script = action_scripts(args.max_steps)["success"]
        for _ in range(args.bootstrap_reward_episodes):
            replay.append(rollout(env_class, policy, args.max_steps, greedy=False, scripted=script))
    rows = []
    successful_windows = 0
    reward_updates_total = 0
    next_evaluation = args.eval_every
    episode_count = 0
    while episode_count < args.max_episodes:
        batch_count = min(args.episodes_per_update, args.max_episodes - episode_count)
        if batch_count < 2:
            break
        episodes = [rollout(env_class, policy, args.max_steps, greedy=False)
                    for _ in range(batch_count)]
        episode_count += batch_count
        replay.extend(episodes)
        replay = replay[-args.reward_replay_size:]
        success_count = sum(ep.terminal_return for ep in replay)
        reward_loss = None
        if reward_model is not None and len(replay) >= args.reward_batch_size and success_count >= args.reward_min_successes:
            reward_loss = reward_update(reward_model, args.method, reward_optimizer, replay, rng,
                                        args.max_steps, args.reward_batch_size, args.reward_updates)
            reward_updates_total += args.reward_updates
            credit, reconstruction_error = assign_credit(episodes, args.method, reward_model, args.max_steps)
            credit_source = args.method
        else:
            credit, reconstruction_error = assign_credit(episodes, "terminal", None, args.max_steps)
            credit_source = "terminal_warmup" if reward_model is not None else "terminal"
        batch = policy_batch(episodes, credit, args.gamma, args.gae_lambda, args.max_steps)
        ppo = ppo_update(policy, policy_optimizer, batch, args.ppo_epochs, args.ppo_clip,
                         args.value_coeff, args.entropy_coeff)

        if episode_count >= next_evaluation or episode_count >= args.max_episodes:
            evaluation, greedy_ep = evaluate(env_class, policy, args.max_steps,
                                             args.eval_episodes, args.seed + 100000 + episode_count)
            successful_windows = (successful_windows + 1
                                  if evaluation["sampled_success_rate"] >= args.stop_success_rate else 0)
            row = {"episode": episode_count,
                   "train_success_rate": float(np.mean([e.terminal_return for e in episodes])),
                   "replay_successes": int(success_count), "credit_source": credit_source,
                   "reward_model_loss": reward_loss, "reward_model_updates": reward_updates_total,
                   "credit_reconstruction_mae": reconstruction_error,
                   **ppo, **evaluation, "successful_windows": successful_windows}
            rows.append(row)
            print(row, flush=True)
            with (args.output_dir / "metrics.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            checkpoint(args.output_dir / f"checkpoint_ep{episode_count:07d}.pt", policy, reward_model,
                       policy_optimizer, reward_optimizer, episode_count, config, reward_updates_total)
            # Export a complete greedy evaluation episode for later R_it display.
            eval_credit, _ = assign_credit([greedy_ep, greedy_ep],
                                           args.method if reward_updates_total else "terminal",
                                           reward_model, args.max_steps)
            np.savez_compressed(args.output_dir / f"eval_ep{episode_count:07d}.npz",
                                obs=greedy_ep.obs, state=greedy_ep.state,
                                actions=greedy_ep.actions, events_diagnostic=greedy_ep.events,
                                terminal_return=np.asarray(greedy_ep.terminal_return),
                                credit=eval_credit[0, :len(greedy_ep.actions)],
                                credit_source=np.asarray(credit_source))
            next_evaluation += args.eval_every
            if successful_windows >= args.stop_patience:
                break

    status = {"episodes_completed": episode_count,
              "stopped_on_success_rule": successful_windows >= args.stop_patience,
              "last_sampled_success_rate": rows[-1]["sampled_success_rate"] if rows else None,
              "last_greedy_success": rows[-1]["greedy_success"] if rows else None}
    (args.output_dir / "status.json").write_text(json.dumps(status, indent=2) + "\n")
    print(status, flush=True)


if __name__ == "__main__":
    main()
