"""Standalone LBF runner using the repository's original TAR^2 model.

The existing MAPPO entry points are deliberately untouched.  This runner uses
the TARR transformer as the reward-redistribution model and a small shared
actor for LBF.  It supports terminal and uniform baselines as well as TARR.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
LBF_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../external/lb-foraging"))
TAR2_ROOT = os.path.join(ROOT, "external/TAR2")
if TAR2_ROOT not in sys.path:
    sys.path.insert(0, TAR2_ROOT)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if LBF_ROOT not in sys.path:
    sys.path.insert(0, LBF_ROOT)

import gymnasium as gym
import lbforaging  # noqa: F401

from MAPPO.TARR.TARR import Time_Agent_Transformer


@dataclass
class Episode:
    obs: np.ndarray       # [T, A, D]
    global_obs: np.ndarray  # [T, A*D]
    actions: np.ndarray   # [T, A]
    reward: float
    length: int
    max_progress: float
    forced_failure: bool


class LBFEnv:
    def __init__(self, seed: int, max_steps: int, ambiguous: bool, ambiguity: str = "mixed"):
        self.rng = np.random.default_rng(seed)
        self.max_steps = max_steps
        self.ambiguous = ambiguous
        self.ambiguity = ambiguity
        # Two foods create meaningful partial trajectories, while the learner
        # still receives one binary terminal outcome for the whole episode.
        self.env = gym.make("Foraging-8x8-2p-2f-coop-v3", max_episode_steps=max_steps, normalize_reward=False)
        self.deadline = max_steps
        self.initial_food_count = 2
        self._previous_agent_progress = np.zeros(2, dtype=np.float32)

    def reset(self):
        obs, _ = self.env.reset(seed=int(self.rng.integers(2**31 - 1)))
        if self.ambiguous:
            if self.ambiguity == "early":
                low, high = 4, max(5, self.max_steps // 4)
            elif self.ambiguity == "late":
                low, high = max(5, (3 * self.max_steps) // 4), self.max_steps
            else:
                low, high = max(4, self.max_steps // 8), self.max_steps
            self.deadline = int(self.rng.integers(low, high + 1))
        else:
            self.deadline = self.max_steps
        self._collected_count = 0
        self._previous_agent_progress = self._agent_progress()
        return np.asarray(obs, dtype=np.float32)

    def _agent_progress(self):
        raw = self.env.unwrapped
        food = np.argwhere(np.asarray(raw.field) > 0)
        if len(food) == 0:
            return np.ones(2, dtype=np.float32)
        values = []
        for player in raw.players:
            distance = min(float(np.abs(np.asarray(player.position) - f).sum()) for f in food)
            values.append(float(np.clip(1.0 - distance / (2 * raw.field.shape[0]), 0.0, 1.0)))
        return np.asarray(values, dtype=np.float32)

    def progress(self) -> float:
        raw = self.env.unwrapped
        remaining = int(np.count_nonzero(np.asarray(raw.field)))
        collected = 1.0 - min(1.0, remaining / float(self.initial_food_count))
        return float(np.clip(0.5 * collected + 0.5 * self._agent_progress().mean(), 0.0, 1.0))

    def step(self, actions):
        obs, rewards, terminated, truncated, _ = self.env.step(actions)
        forced = self.ambiguous and not terminated and self.env.unwrapped.current_step >= self.deadline
        rewards = np.asarray(rewards, dtype=np.float32)
        current_agent_progress = self._agent_progress()
        positive_progress = np.maximum(0.0, current_agent_progress - self._previous_agent_progress)
        collected_now = int(self.initial_food_count - np.count_nonzero(np.asarray(self.env.unwrapped.field)))
        collected_delta = max(0, collected_now - getattr(self, "_collected_count", 0))
        self._collected_count = collected_now
        if collected_delta and rewards.sum() > 0:
            collection_credit = collected_delta * (rewards / rewards.sum())
        else:
            collection_credit = np.zeros(2, dtype=np.float32)
        oracle_credit = positive_progress + collection_credit
        self._previous_agent_progress = current_agent_progress
        if forced:
            terminated, truncated, rewards = True, False, [0.0, 0.0]
            oracle_credit = np.asarray(oracle_credit, dtype=np.float32)
        success = bool(not forced and self.env.unwrapped.field.sum() == 0)
        # The learner sees only a binary episode outcome. Native per-item
        # rewards remain privileged diagnostics in the info dictionary.
        return np.asarray(obs, dtype=np.float32), float(success), bool(terminated or truncated), {
            "success": success,
            "forced_failure": forced,
            "progress": self.progress(),
            "oracle_credit": np.asarray(oracle_credit, dtype=np.float32),
            "privileged_native_item_rewards": rewards.copy(),
            "collected_items": collected_now,
        }

    def close(self):
        self.env.close()


class SharedActor(nn.Module):
    def __init__(self, obs_dim: int, n_agents: int, n_actions: int, hidden: int = 128):
        super().__init__()
        self.n_agents = n_agents
        self.net = nn.Sequential(
            nn.Linear(obs_dim + n_agents, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, obs):
        # obs: [T, A, D]
        t, a, _ = obs.shape
        ids = torch.eye(self.n_agents, device=obs.device)[None].expand(t, -1, -1)
        return self.net(torch.cat([obs, ids], dim=-1))


def pad_episodes(episodes: List[Episode], max_steps: int):
    b, a, d = len(episodes), episodes[0].obs.shape[1], episodes[0].obs.shape[2]
    obs = np.zeros((b, max_steps, a, d), dtype=np.float32)
    glob = np.zeros((b, max_steps, a * d), dtype=np.float32)
    actions = np.zeros((b, max_steps, a), dtype=np.int64)
    masks = np.zeros((b, max_steps, a), dtype=np.float32)
    lengths = np.zeros(b, dtype=np.int64)
    returns = np.zeros(b, dtype=np.float32)
    for i, ep in enumerate(episodes):
        t = ep.length
        obs[i, :t] = ep.obs
        glob[i, :t] = ep.global_obs
        actions[i, :t] = ep.actions
        masks[i, :t] = 1.0
        lengths[i] = t
        returns[i] = ep.reward
    return obs, glob, actions, masks, lengths, returns


def tarr_rewards(model, optimizer, episodes, max_steps, device, train=True):
    obs, glob, actions, masks, lengths, returns = pad_episodes(episodes, max_steps)
    # TARR's original GFootball branch is observation-agnostic; reuse it for
    # LBF by treating local observations as ally observations and the
    # concatenated observation as the common/global observation.
    ally = torch.from_numpy(obs).permute(0, 2, 1, 3).to(device)
    common = torch.from_numpy(glob).to(device)
    acts = torch.from_numpy(actions).permute(0, 2, 1).to(device)
    agent_masks = torch.from_numpy(masks).to(device)
    episodic = torch.from_numpy(returns).to(device)
    result = model(ally, None, common, acts, episodic, agent_masks)
    rewards, temporal_weights, agent_weights, _, _, action_prediction = result
    dynamic = 0.05 * (nn.functional.cross_entropy(
        action_prediction.reshape(-1, action_prediction.shape[-1]),
        acts.reshape(-1), reduction="none") * agent_masks.permute(0, 2, 1).reshape(-1)
    ).sum() / (agent_masks.sum() + 1e-6)
    prediction = nn.functional.mse_loss((rewards * agent_masks).sum(dim=(1, 2)), episodic)
    loss = prediction + dynamic
    if train:
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()
    return (rewards.detach().cpu().numpy(), float(loss.detach().cpu()), float(prediction.detach().cpu()))


def policy_update(actor, optimizer, episodes, redistributed, gamma, device):
    losses = []
    for ep, reward_matrix in zip(episodes, redistributed):
        obs = torch.from_numpy(ep.obs).to(device)
        acts = torch.from_numpy(ep.actions).long().to(device)
        logits = actor(obs)
        logp = Categorical(logits=logits).log_prob(acts)
        returns = np.zeros_like(reward_matrix, dtype=np.float32)
        running = np.zeros(reward_matrix.shape[1], dtype=np.float32)
        for t in reversed(range(ep.length)):
            running = reward_matrix[t] + gamma * running
            returns[t] = running
        advantage = torch.from_numpy(returns).to(device)
        losses.append(-(logp * advantage).sum() / max(1, ep.length))
    loss = torch.stack(losses).mean()
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
    optimizer.step()
    return float(loss.detach().cpu())


def run(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    env = LBFEnv(args.seed, args.max_steps, args.ambiguous)
    initial = env.reset()
    obs_dim = initial.shape[-1]
    actor = SharedActor(obs_dim, 2, 6, args.hidden).to(device)
    actor_optim = torch.optim.Adam(actor.parameters(), lr=args.policy_lr)
    tarr = Time_Agent_Transformer(
        environment="GFootball", ally_obs_shape=obs_dim,
        enemy_obs_shape=1, obs_shape=obs_dim * 2, action_shape=6,
        heads=args.heads, depth=args.depth, seq_length=args.max_steps,
        n_agents=2, n_enemies=1, agent=True, dropout=0.0, wide=True,
        linear_compression_dim=args.embedding, device=device,
    ).to(device)
    tarr_optim = torch.optim.Adam(tarr.parameters(), lr=args.tarr_lr)
    os.makedirs(args.output_dir, exist_ok=True)
    path = os.path.join(args.output_dir, f"lbf_tarr_{args.mode}_seed{args.seed}.csv")
    rows = []
    batch = []
    for episode in range(1, args.episodes + 1):
        obs = env.reset()
        states, actions, progresses = [], [], [env.progress()]
        done, info, reward = False, {}, 0.0
        epsilon = max(args.epsilon_end, args.epsilon_start * (1 - episode / args.epsilon_decay_episodes))
        for _ in range(args.max_steps):
            states.append(obs.copy())
            with torch.no_grad():
                logits = actor(torch.from_numpy(obs[None]).to(device))[0]
                if np.random.random() < epsilon:
                    action = np.random.randint(0, 6, size=2)
                else:
                    action = Categorical(logits=logits).sample().cpu().numpy()
            actions.append(action)
            obs, reward, done, info = env.step(action)
            progresses.append(info["progress"])
            if done:
                break
        states = np.asarray(states, dtype=np.float32)
        actions = np.asarray(actions, dtype=np.int64)
        batch.append(Episode(states, states.reshape(len(states), -1), actions, reward, len(states), max(progresses), info.get("forced_failure", False)))

        if len(batch) >= args.update_batch:
            if args.mode == "tarr":
                redistributed, reward_loss, prediction_loss = tarr_rewards(tarr, tarr_optim, batch, args.max_steps, device, train=True)
                redistributed = [redistributed[i, :ep.length] for i, ep in enumerate(batch)]
                # TARR returns [B,T,A].
            else:
                redistributed = []
                for ep in batch:
                    if args.mode == "terminal":
                        r = np.zeros((ep.length, 2), dtype=np.float32)
                        r[-1] = ep.reward
                    else:
                        r = np.full((ep.length, 2), ep.reward / max(1, ep.length), dtype=np.float32)
                    redistributed.append(r)
                reward_loss = prediction_loss = 0.0
            policy_loss = policy_update(actor, actor_optim, batch, redistributed, args.gamma, device)
            batch = []
        else:
            reward_loss = prediction_loss = policy_loss = 0.0

        rows.append({"episode": episode, "mode": args.mode, "return": reward, "success": int(info.get("success", False)), "forced_failure": int(info.get("forced_failure", False)), "length": len(states), "max_progress": max(progresses), "reward_loss": reward_loss, "prediction_loss": prediction_loss, "policy_loss": policy_loss})
        if args.log_every and episode % args.log_every == 0:
            recent = rows[-args.log_every:]
            print(f"episode={episode} mode={args.mode} success={np.mean([r['success'] for r in recent]):.3f}", flush=True)
    env.close()
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(path, flush=True)


def make_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("terminal", "uniform", "tarr"), required=True)
    p.add_argument("--episodes", type=int, default=30000)
    p.add_argument("--max-steps", type=int, default=50)
    p.add_argument("--update-batch", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--ambiguous", action="store_true")
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--embedding", type=int, default=64)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--policy-lr", type=float, default=3e-4)
    p.add_argument("--tarr-lr", type=float, default=5e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--epsilon-start", type=float, default=1.0)
    p.add_argument("--epsilon-end", type=float, default=0.05)
    p.add_argument("--epsilon-decay-episodes", type=int, default=20000)
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--output-dir", default="results/lbf_tarr")
    return p


if __name__ == "__main__":
    run(make_parser().parse_args())
